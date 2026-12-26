"""Which config a CuTe kernel runs when nothing is searched.

``autotune_effort="none"`` compiles one config: the spec's default
(``ConfigSpec.default_config``), or a compiler seed where one of
``CANDIDATES`` has one that is better for the kernel.  They are asked in
order, and the first answer runs::

    for i in hl.tile(m):  # sibling rows: both in packets
        a[i] = x[i, :].sum(-1)
    for j in hl.tile(n):
        b[j] = y[j, :].sum(-1)

    for j in hl.tile(m):  # a row beside a carry: one pass for both sums
        row = x[j, :]
        out[j], acc = row.sum(-1), acc + row.sum(0)

    for i in hl.tile(m):  # sibling points: both in packets
        a[i] = x[i] + y[i]
    for i, j in hl.tile([m, n]):
        b[i, j] = z[i, j] + w[j]

    for t in hl.tile(n):  # a flat gather: full CTAs
        out[t] = table[ids[t]]

    for i in hl.tile(n):  # gathered rows: fewer lanes repeat each lookup
        out[i] = table[offsets[ids[i]], :].sum(-1)

    for i in hl.tile(n):  # a column sum: the columns on every SM
        for j in hl.tile(m):
            acc = acc + x[j, i].sum(0)
        out[i] = acc

    for t in hl.tile(x.shape):  # one direct grid: a packet per thread
        out[t] = x[t] + y[t]

Each has its own conditions, such as aliases and occupancy, and names the seeds
that meet them, best first.  A seed is an answer where the lowering takes it,
which a trial render shows: not every place that reads the default tries
another config when it is refused (``to_code``, an exported template).

A search judges the accuracy of its configs by the reference config, not by the
answer: ``ConfigSpec.untuned_seed`` holds it apart from the spec's default.  The
one answer that becomes the default is a baseline where the reference does not
render (``settle``).
"""

from __future__ import annotations

import contextlib
import logging
from typing import TYPE_CHECKING
from typing import Any
from typing import NamedTuple

from ....exc import BackendUnsupported
from ....exc import InvalidConfig
from ..state import cute_env_state

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

    from ....runtime.config import Config
    from ....runtime.kernel import BoundKernel

log = logging.getLogger(__name__)


def _sibling_rows(bound: BoundKernel[Any]) -> list[Config]:
    from .heuristics.cute_row_packets import CuteSiblingGridRowsHeuristic

    return CuteSiblingGridRowsHeuristic.unsearched_defaults(bound)


def _resident_row(bound: BoundKernel[Any]) -> list[Config]:
    from .heuristics.cute_resident_reductions import CuteResidentReductionHeuristic

    return CuteResidentReductionHeuristic.unsearched_defaults(bound)


def _sibling_points(bound: BoundKernel[Any]) -> list[Config]:
    from .heuristics.cute import CutePointwiseVecHeuristic

    return CutePointwiseVecHeuristic.unsearched_defaults(bound)


def _flat_gather(bound: BoundKernel[Any]) -> list[Config]:
    from .heuristics.cute_launch_bounds import flat_gather_default

    assert bound.host_function is not None
    seed = flat_gather_default(bound.env, bound.host_function.device_ir)
    return [] if seed is None else [seed]


def _gathered_row(bound: BoundKernel[Any]) -> list[Config]:
    from .heuristics.cute_row_packets import CuteGatheredRowHeuristic

    return CuteGatheredRowHeuristic.unsearched_defaults(bound)


def _column_sum(bound: BoundKernel[Any]) -> list[Config]:
    from .heuristics.cute_column_sum_default import column_sum_defaults

    return column_sum_defaults(bound)


def _plain_points(bound: BoundKernel[Any]) -> list[Config]:
    from .heuristics.cute import CutePointwiseVecHeuristic

    return CutePointwiseVecHeuristic.single_grid_defaults(bound)


class Candidate(NamedTuple):
    #: The seeds that meet the candidate's conditions, best first.
    seeds: Callable[[BoundKernel[Any]], list[Config]]
    #: What the code of a seed holds where the lowering follows it.  A resident
    #: seed that it does not follow renders the ordinary code.
    marker: str = ""
    #: Whether it also answers for a kernel whose default a heuristic promoted.
    over_promoted: bool = False


CANDIDATES = (
    Candidate(_sibling_rows),
    Candidate(_resident_row, marker="resident_state"),
    Candidate(_sibling_points),
    Candidate(_flat_gather),
    # Centering a gathered row can already have a promoted register tile.
    Candidate(_gathered_row, over_promoted=True),
    # The register tile of a column sum is promoted at any number of columns.
    Candidate(_column_sum, over_promoted=True),
    Candidate(_plain_points),
)


def unsearched_default(bound: BoundKernel[Any]) -> Config:
    """The config that ``bound`` runs when nothing is searched, before the
    user's overrides."""
    spec = bound.config_spec
    seed = _chosen_seed(bound)
    return spec.default_config() if seed is None else spec.default_config_from(seed)


def settle(bound: BoundKernel[Any], args: tuple[object, ...]) -> None:
    """Choose for a new binding while its arguments ``args`` are at hand.

    A search learns of the resident row alone: that row defends its title in the
    final selection, so that tuning does not end below the untuned kernel.  The
    accuracy of the search's configs is judged by the reference config, and by
    the resident row only where the reference does not render.
    ``acc = acc + (row - row.sum(-1, True)).sum(1)`` is such a kernel: the scalar
    reference would add a partial row sum, and the lowering refuses it."""
    spec = bound.config_spec
    kind = bound.kernel._fixed_config_kind()
    searched = kind is None
    if kind == "given" or (searched and not spec.cute_resident_reduction_blocks):
        return
    seed = _chosen_seed(bound, args)
    if seed is None or (searched and seed.get("cute_reduction_schedule") is None):
        return
    if searched:
        with _probing(bound, args):
            renders = _trial(bound, spec.autotune_reference_config()) is not None
        if not renders:
            spec.compiler_default_config = seed
            return
    spec.untuned_seed = seed


def _chosen_seed(
    bound: BoundKernel[Any], args: tuple[object, ...] = ()
) -> Config | None:
    """The first candidate's answer, asked once a binding: several places read
    the default, and each answer costs a render."""
    if bound.host_function is None:
        return None
    promoted = bound.config_spec.compiler_default_config is not None
    state = cute_env_state(bound.env)
    if state.unsearched_seed is None:
        state.unsearched_seed = (_first_answer(bound, args), promoted)
    seed, was_promoted = state.unsearched_seed
    # A default promoted since, such as the baseline of ``settle``, stands.
    return seed if promoted == was_promoted else None


def _first_answer(
    bound: BoundKernel[Any], args: tuple[object, ...] = ()
) -> Config | None:
    promoted = bound.config_spec.compiler_default_config is not None
    with _probing(bound, args):
        for candidate in CANDIDATES:
            if promoted and not candidate.over_promoted:
                # A tensor-core seed, say.
                continue
            try:
                seeds = candidate.seeds(bound)
            except Exception:
                # As a seed that fails to generate: no answer.
                log.debug("%s failed", candidate, exc_info=True)
                continue
            for seed in seeds:
                try:
                    config = bound.config_spec.default_config_from(seed)
                except InvalidConfig:
                    log.debug("%s is no default", seed, exc_info=True)
                    continue
                code = _trial(bound, config)
                if code is not None and candidate.marker in code:
                    return seed
    return None


def _trial(bound: BoundKernel[Any], config: Config) -> str | None:
    """The code of ``config``, rendered within ``_probing``; None where it does
    not render.  Whatever its error, it is not the bind's; one that is no
    refusal is a bug, and logged."""
    try:
        return bound.to_code(config)
    except (BackendUnsupported, InvalidConfig):
        log.debug("The lowering refuses %s", config, exc_info=True)
    except Exception:
        log.warning("Trial render of %s failed", config, exc_info=True)
    return None


@contextlib.contextmanager
def _probing(bound: BoundKernel[Any], args: tuple[object, ...]) -> Iterator[None]:
    """Try configs on ``bound`` and leave its shape and storage facts as they
    were.

    The storage facts prove packets aligned and tensors apart.  A cached bind
    records them after its hooks, so in a hook they are read from ``args``."""
    env = bound.env
    storage = env.bound_runtime_input_specialization_results
    shapes = env.codegen_facts()
    try:
        if args and not storage:
            env.snapshot_runtime_input_specialization_results(
                dict(zip(bound.kernel.signature.parameters, args, strict=False))
            )
        yield
    finally:
        env.bound_runtime_input_specialization_results = storage
        env.restore_codegen_facts(shapes)

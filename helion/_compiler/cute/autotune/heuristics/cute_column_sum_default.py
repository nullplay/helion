"""The default of an untuned sum over the rows of a tile of columns::

    for tile_x in hl.tile(64):                  for tile_x in hl.tile(1000):
        acc = hl.zeros([tile_x])                    out[tile_x] = x[:, tile_x].sum(0)
        for tile_y in hl.tile(15625):
            acc = acc + x[tile_y, tile_x].sum(0)
        out[tile_x] = acc

The reference config of the left one tiles both by 32: 2 CTAs read the million
values in 489 serial steps while every other SM is idle.  That of the right one
launches a CTA per column, which reads 4 bytes of a row: an SM runs up to 7 of
them.  The seeds of the column heuristics include, for the left one, a column
and all of its rows per CTA, and for the right one packets of 4 columns.
"""

from __future__ import annotations

import contextlib
import math
from operator import itemgetter
from typing import TYPE_CHECKING
from typing import Any
from typing import NamedTuple

from .....language.memory_ops import load as language_load
from ....unflattened_loops import block_size_value_block_ids
from ...thread_budget import MAX_THREADS_PER_BLOCK
from .cute import CuteColumnReductionHeuristic
from .cute import CuteStridedReductionHeuristic
from .cute import _device_num_sm
from .cute_launch_bounds import packets_keep_their_base

if TYPE_CHECKING:
    from .....runtime.config import Config
    from .....runtime.kernel import BoundKernel

# The reads that an SM starts while one of them is under way: about one a cycle,
# and a read takes on the order of a thousand cycles.  A serial step with fewer
# takes as long, and a kernel of less than two such trips has nothing to gain: on
# B200, 100 partials of 8 columns (800 reads) took 1.86 us at the reference
# config and 2.08 us in more CTAs, 257 x 8 (2,056) 2.40 and 2.08 us.
_READS_IN_FLIGHT = 1024
# The threads of a CTA below which its launch costs more than the reads it
# saves, where CTAs wait for each other: 100 x 32768 partials took 6.1 us at the
# reference config and 11.9 us in 4x fewer reads by CTAs of 64 threads, 14 to an
# SM.  With an SM to itself a small CTA is no worse: 700 x 16 partials took 2.3
# us in CTAs of one column and 64 threads, 3.4 in ones of four and 128.
_MIN_THREADS = 128


class _Work(NamedTuple):
    """What a config leaves to the busiest SM, in the order of preference."""

    #: The larger of its reads and of what its serial steps have room for.
    cost: int
    #: A packet is one read.
    reads: int
    #: Negative, for more threads first.
    threads: int
    #: The cost with what its threads take to start and to end.
    whole: int


def column_sum_defaults(bound: BoundKernel[Any]) -> list[Config]:
    """The seed with the least work for the busiest SM, where that is at most
    half of the default's (``autotune.unsearched_default``): the reference
    config's, or that of the register tile that a heuristic promoted."""
    env, spec = bound.env, bound.config_spec
    assert bound.host_function is not None
    device_ir = bound.host_function.device_ir
    num_sm = _device_num_sm(env)
    if (
        not num_sm
        or not env.settings.static_shapes
        or env.settings.disable_autotuner_heuristics
        or env.settings.autotune_config_overrides
        or env.process_group_name is not None
        or spec.has_explicit_pdl
        or bound.kernel._fixed_config_kind() != "default"
        or any(len(item.block_ids) != 1 for item in spec.block_sizes)
    ):
        return []
    match = CuteColumnReductionHeuristic._match(
        env, device_ir
    ) or CuteStridedReductionHeuristic.strided_reduction(env, device_ir)
    if match is None:
        return []
    column, row, _ = match
    # The loop over the rows is one of the kernel, or a reduction's own.
    row_loop = row in spec.block_sizes.valid_block_ids()
    loops = spec.block_sizes if row_loop else spec.reduction_loops
    rows = max(1, loops.block_id_lookup(row).size_hint)
    (grid,) = device_ir.grid_block_ids
    extents = {
        block: max(1, spec.block_sizes.block_id_lookup(block).size_hint)
        for block in grid
    }
    loads = sum(
        node.target is language_load
        for info in device_ir.graphs
        if row in getattr(info, "block_ids", ())
        for node in info.graph.nodes
    )

    def tile(config: Config, block: int) -> int:
        return spec.block_sizes.config_get(config.block_sizes, block)

    def packet(config: Config) -> int:
        widths = config.get("cute_vector_widths")
        if not isinstance(widths, list):
            return 1
        return spec.cute_vector_widths.config_get(widths, column, 1)

    def ctas(config: Config) -> int:
        return math.prod(-(-size // tile(config, b)) for b, size in extents.items())

    def work(config: Config) -> _Work:
        tiles = {b: min(size, tile(config, b)) for b, size in extents.items()}
        tiles[column] = -(-tiles[column] // packet(config))
        points = math.prod(tiles.values())
        sizes = config.block_sizes if row_loop else config.reduction_loops
        chunk = min(rows, loops.config_get(sizes, row) or rows)
        threads = math.prod(
            spec.num_threads.config_get(config.num_threads or [], block) or 1
            for block in (*grid, row)
        )
        if threads == 1:
            # The lowering chooses them.
            threads = min(points * chunk, 256 if row_loop else MAX_THREADS_PER_BLOCK)
        steps = -(-rows // chunk)
        if loads > 1:
            # A thread issues the reads of all its rows ahead of the sum where
            # they are one packet each.  With x[row, col] * w[row], w is read
            # between two additions: 3000 x 160 took 16.8, 8.3 and 4.6 us in
            # packets of 8 columns on 128, 256 and 1024 threads.
            steps = max(steps, -(-points * rows // threads))
        waves = -(-ctas(config) // num_sm)
        reads = waves * points * rows * max(1, loads)
        steps *= _READS_IN_FLIGHT
        # Starting a thread and folding its sum take about as long as a read:
        # CTAs of one column with a thread for each of 187 rows take 0.16 us
        # each, of 1024 rows 0.97.
        whole = max(reads + waves * threads, steps)
        return _Work(max(reads, steps), reads, -threads, whole)

    old = work(spec.default_config())
    if old.reads < 2 * _READS_IN_FLIGHT:
        return []
    better = [
        (new, seed)
        for seed in spec.compiler_seed_configs
        if 2 * (new := work(seed)).whole <= old.whole
        and not (-new.threads < _MIN_THREADS and ctas(seed) > num_sm)
    ]
    if not better:
        return []
    environment = contextlib.nullcontext() if env.has_current() else env
    with environment, bound.host_function:
        # ``acc + tile_y.block_size`` is another value in another tile.
        if block_size_value_block_ids(device_ir.graphs):
            return []
    if not packets_keep_their_base(env, device_ir):
        better = [(new, seed) for new, seed in better if packet(seed) == 1]
    # One seed: a trial render can take most of a small kernel's bind.
    return [min(better, key=itemgetter(0))[1]] if better else []

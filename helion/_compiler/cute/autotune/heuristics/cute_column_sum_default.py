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

import ast
import logging
import math
import operator
from typing import TYPE_CHECKING
from typing import Any
from typing import NamedTuple

from .....language.memory_ops import load as language_load
from ....autotuner_heuristics.common import matches_hardware
from ...packet_access import match_packet_access
from ...pdl_release import resident_ctas_per_sm
from ...sink_vector_loops import _is_constexpr_loop
from ...thread_budget import MAX_THREADS_PER_BLOCK
from .cute import CuteColumnReductionHeuristic
from .cute import CuteRegisterTileHeuristic
from .cute import CuteSplitColumnReductionHeuristic
from .cute import CuteStridedReductionHeuristic
from .cute import _device_num_sm
from .cute_default_seed import _sizes
from .cute_default_seed import packets_keep_their_base
from .cute_default_seed import same_in_any_tile
from .cute_default_seed import storage_facts

if TYPE_CHECKING:
    from .....runtime.config import Config
    from .....runtime.kernel import BoundKernel
    from ....device_ir import DeviceIR
    from ....device_ir import ForLoopGraphInfo
    from ....device_ir import GraphInfo

log = logging.getLogger(__name__)

# The prices below are from B200 (sm100, 148 SMs).  GB200 (sm100, 152 SMs) took 0.87 to
# 1.14 times as long for 98% of 566 configs.  GB300 (sm103) is included as the closest
# other target; nothing was measured there.
_TARGETS = (("cuda", "sm100"), ("cuda", "sm103"))
# What a kernel takes, in reads: one element, or one packet, for one thread.  The choice
# changed 4872 of 14486 random shapes.  Each of them was timed, and the lowest two are
# 0.98x: 2.24 us before and 2.29 after, and 14.3 and 14.7.  With any one of these prices
# 1.5 times as large or as small at most two more are slower than that, 0.64x at worst.
#
# A step of a thread, which waits for one read before it makes the next:
#     for tile_offset_1 in range(0, 15625, 32):
#         load = x[tile_offset_1 + thread_y, thread_x]
#         acc = acc + _cute_grouped_reduce_warp(load, "sum", ...)
# A round trip to the memory takes as long for 1,024 threads, the most that a CTA can
# have, as for fewer.
_READS_PER_STEP = MAX_THREADS_PER_BLOCK
# The bytes that the memory hands out at once, however few of them a CTA uses.  14374
# rows of 7508 fp32 columns took 298 us in tiles of 8 columns with a fifth of the reads
# of the default's 32, which took 268.
_ATOM_BYTES = 64
_READS_PER_ATOM = 3
# A CTA of the grid, ``_launcher(_helion_loop, (20000,), ..., block=(8, 4, 1))``.  2000
# splits of 17 rows of 300 bf16 columns took 13.0 us in 20,000 CTAs of 32 threads and
# 22.2 us in 38,000.
_READS_PER_CTA = 640
# The part of a thread in the fold of a value, 8 values for a packet of 8 columns:
#     _cute_grouped_reduce_shared_two_stage_fragment(sums, results, "sum", ..., count=8)
# With 256 threads in each of those 20,000 CTAs it was 34.6 us.
_READS_PER_FOLD = 2
# The values of the busiest SM below which a kernel takes little more than its launch:
# 349 rows of 3 bf16 columns took 1.6 us, and 1.95 in a CTA per column.
_FEW_VALUES = 2560
# How many times the work of a seed the default has to leave.
_LESS_WORK = 2


class _Work(NamedTuple):
    """What a config leaves to the busiest SM.  The first four fields rank the seeds
    that are worth it, in this order."""

    #: The larger of what it fetches and of the steps of a thread, in reads.
    cost: int
    reads: int
    #: Negative, for more threads first: 9000 x 2048 maxima took 18.5 us with 1,024
    #: threads for the reads of an SM and 29.0 us with 512.
    threads: int
    #: The cost with what its CTAs take to start and to fold.
    whole: int
    #: The elements of its columns that it loads: eight for one that the loop over the
    #: rows adds, where that takes the rows eight at a time.
    values: int
    #: Whether CTAs wait for an SM and use less than an atom of a row each.  239 splits
    #: of 8387 rows of 21 fp32 columns took 2422 us in tiles of one, and 1975 before.
    refetches: bool


class _Loads(NamedTuple):
    """The loads that each grid has for a row."""

    all: int
    #: How many of them wait for each other.
    chained: int
    #: How many have an element for each column: ``x[tile_y, tile_x]``, and not
    #: ``w[tile_y]`` or ``b[tile_x]``.
    of_columns: int


def _loops_over(row: int, device_ir: DeviceIR) -> list[ForLoopGraphInfo] | None:
    """The loops over ``row``, those of ``x[:, tile_x].sum(0)`` too, which no graph
    calls; None where several grids do not run as many of them each."""
    from ....device_ir import ForLoopGraphInfo
    from ...row_reduction_carry import phase_region

    loops = [
        info
        for info in device_ir.graphs
        if isinstance(info, ForLoopGraphInfo) and row in info.block_ids
    ]
    if len(device_ir.root_ids) == 1:
        return loops
    for root in device_ir.root_ids:
        called = {info.graph_id for info in phase_region(device_ir.graphs, root)}
        own = sum(loop.graph_id in called for loop in loops)
        if own * len(device_ir.root_ids) != len(loops):
            return None
    return loops


def column_sum_default(
    bound: BoundKernel[Any], args: tuple[object, ...]
) -> Config | None:
    """Of the seeds that leave the busiest SM at most half of the default's work, the
    one that leaves it the least: the untuned kernel's config
    (``promote_column_sum_default``).  The default is the reference config, or a
    promoted register tile."""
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
        or not matches_hardware(env, _TARGETS)
        or (
            spec.compiler_default_config is not None
            and CuteRegisterTileHeuristic.name not in spec.autotuner_heuristics
        )
    ):
        return None
    match = (
        CuteColumnReductionHeuristic._match(env, device_ir)
        or CuteStridedReductionHeuristic.strided_reduction(env, device_ir)
        or CuteSplitColumnReductionHeuristic._match(env, device_ir)
    )
    if match is None:
        return None
    column, row, source = match
    # The loop over the rows is one of the kernel, or a reduction's own.
    row_loop = row in spec.block_sizes.valid_block_ids()
    if row_loop:
        rows = max(1, spec.block_sizes.block_id_lookup(row).size_hint)
    else:
        rows = max(1, spec.reduction_loops.block_id_lookup(row).size_hint)
    # Sibling folds of one shape are grids over the same tile, each with its loop
    # over the rows.
    grid = device_ir.grid_block_ids[0]
    if not row_loop and len(grid) > 1:
        # ``out[tile_b, tile_x] = x[tile_b, :, tile_x].sum(1)``: the rows of a split are
        # close together, and the default reads them well.  1536 splits of 112 rows of
        # 120 columns took 119 us, and 234 to 487 in packets with a quarter of the reads.
        return None
    siblings = len(device_ir.grid_block_ids)
    row_loops = _loops_over(row, device_ir)
    if (
        row_loops is None
        or any(ids != grid for ids in device_ir.grid_block_ids)
        or any(len(item.block_ids) != 1 for item in spec.block_sizes)
        or not set(grid) <= set(spec.block_sizes.valid_block_ids())
    ):
        return None
    extents = {
        block: max(1, spec.block_sizes.block_id_lookup(block).size_hint)
        for block in grid
    }

    # A loop loads the rows of its tile, and ``x[:, tile_x]`` all of them.
    row_sizes = {env.block_sizes[row].symbol(), rows}
    column_size = env.block_sizes[column].symbol()

    def loads_of(graphs: list[GraphInfo], grids: int) -> _Loads:
        """The loads of each of the ``grids`` that run ``graphs``."""
        loads = [
            [node for node in info.graph.nodes if node.target is language_load]
            for info in graphs
        ]
        loaded = [[node.args[0] for node in nodes] for nodes in loads]
        of_columns = [
            node
            for nodes in loads
            for node in nodes
            if column_size in (sizes := _sizes(node.meta["val"]))
            and not row_sizes.isdisjoint(sizes)
        ]
        # A thread issues the loads of one tensor for a row together, all eight of
        #     (x[r, 0, c] + x[r, 1, c]) + ... + (x[r, 6, c] + x[r, 7, c])
        # and waits for them once.  It uses w[r] of ``x[r, c] * w[r]`` before the next.
        return _Loads(
            max(1, sum(len(tensors) for tensors in loaded) // grids),
            max(1, sum(len(set(tensors)) for tensors in loaded) // grids),
            max(1, len(of_columns) // grids),
        )

    in_loops = loads_of(list(row_loops), siblings)
    # Without a loop over the rows a CTA holds them all in registers, and a sum and a
    # store of ``v = x[:, tile_x] * 0.5`` load them once.  In loops each loads them.
    at_once = loads_of([device_ir.graphs[device_ir.root_ids[0]]], 1)

    def tile(config: Config, block: int) -> int:
        return spec.block_sizes.config_get(config.block_sizes, block, 1)

    def widths(config: Config) -> list[int]:
        value = config.get("cute_vector_widths")
        return value if isinstance(value, list) else []

    def work(config: Config) -> _Work:
        ctas = math.prod(-(-size // tile(config, b)) for b, size in extents.items())
        waves = -(-siblings * ctas // num_sm)
        tiles = {b: min(size, tile(config, b)) for b, size in extents.items()}
        packet = spec.cute_vector_widths.config_get(widths(config), column) or 1
        packets = -(-tiles[column] // packet)
        width = tiles[column] * source.dtype.itemsize
        if row_loop:
            loop = chunk = min(rows, tile(config, row))
        else:
            loop = spec.reduction_loops.config_get(config.reduction_loops, row)
            chunk = min(rows, loop or rows)
        chunks = -(-rows // chunk)
        loads, chained, of_columns = in_loops if loop else at_once
        # The rows that a CTA loads, and the reads that they take.
        lines = math.prod(tiles.values()) // tiles[column] * rows * loads
        reads = waves * lines * packets
        if row_loop and len(grid) == 1 and (siblings > 1 or tile(config, row) % 32):
            # Only a single grid with 32 rows or a multiple puts the rows on the
            # threads of a warp (``_plan_warp_per_row_execution``).  Without that the
            # warp reads neighbours, and 16 bytes of them are one read like a packet.
            # (A grid over splits reads neighbours too, and is priced without this: none
            # of the seeds chosen there was slower.)
            reads = waves * lines * -(-width // max(16, packet * source.dtype.itemsize))
        points = math.prod(tiles.values()) // tiles[column] * packets * chunk
        if config.num_threads:
            # 0 is a thread for each element of the tile.
            elements = {**tiles, column: packets, row: chunk}
            points = math.prod(
                spec.num_threads.config_get(config.num_threads, block, 1) or size
                for block, size in elements.items()
            )
        elif points > MAX_THREADS_PER_BLOCK and row_loop:
            # ``block=(16, 16, 1)`` and a loop over 16 rows in the thread, but
            # ``block=(32, 32, 1)`` for 32 columns and 32 rows.
            points //= chunk
        threads = min(points, MAX_THREADS_PER_BLOCK)
        waits = waves > resident_ctas_per_sm(threads, 0)
        # The rows of a tensor start anywhere in an atom, at a multiple of a packet.
        atoms = _ATOM_BYTES + width - packet * source.dtype.itemsize
        # A CTA that waits for an SM fetches atoms again that others before it have
        # used in part.
        fetched = max(
            reads + reads // 2 if waits else reads,
            waves * lines * atoms * _READS_PER_ATOM // _ATOM_BYTES,
        )
        # A register tile, packets without a loop over the rows, reads them at once.
        steps = chunks
        if packet == 1 or loop:
            steps = max(chunks, -(-lines * packets * chained // (threads * loads)))
        latency = steps * _READS_PER_STEP
        # ``acc = acc + x[tile_y, tile_x].sum(0)`` folds in every chunk of rows.
        every_chunk = row_loop and not config.get("cute_defer_tile_reduce")
        folds = threads * packet * (chunks if every_chunk else 1)
        overhead = waves * (_READS_PER_CTA + folds * _READS_PER_FOLD)
        return _Work(
            max(fetched, latency),
            reads,
            -threads,
            max(fetched + overhead, latency),
            waves * math.prod(tiles.values()) * rows * of_columns,
            waits and width < _ATOM_BYTES and tiles[column] < extents[column],
        )

    old = work(spec.default_config())
    if old.values < _FEW_VALUES:
        return None
    # A seed of a knob alone keeps the tiles of the default.
    tiled = [s for s in spec.compiler_seed_configs if "block_sizes" in s.config]
    better = [
        (new, seed)
        for new, seed in ((work(seed), seed) for seed in tiled)
        if _LESS_WORK * new.cost <= old.cost
        and _LESS_WORK * new.whole <= old.whole
        and not new.refetches
    ]
    if not better:
        return None
    with storage_facts(bound, args):
        if not same_in_any_tile(bound):
            return None
    if not packets_keep_their_base(bound):
        better = [
            (new, seed) for new, seed in better if max(widths(seed), default=1) == 1
        ]
    # One seed: a trial render can take most of a small kernel's bind.
    return min(better, key=operator.itemgetter(0))[1] if better else None


def _reads_packets(code: str) -> bool:
    """Whether each sum of the generated ``code`` reads packets.

    Where the lowering cannot read one, as with a mask for each element, a thread walks
    the rows once for each of its columns::

        for vec_lane_1 in cutlass.range_constexpr(4):
            for tile_offset_3 in range(0, 4096, 1024):
                load_1 = (y.iterator + ...).load() if v_0 else cutlass.Float32(0)
    """

    def has_a_packet(tree: ast.AST) -> bool:
        accesses = map(match_packet_access, ast.walk(tree))
        return any(access is not None and access.is_vector for access in accesses)

    tree = ast.parse(code)
    return has_a_packet(tree) and all(
        has_a_packet(lanes)
        for lanes in ast.walk(tree)
        if _is_constexpr_loop(lanes) is not None
        and any(
            isinstance(rows, ast.For) and _is_constexpr_loop(rows) is None
            for rows in ast.walk(lanes)
        )
    )


def promote_column_sum_default(
    bound: BoundKernel[Any], args: tuple[object, ...]
) -> None:
    """Make ``column_sum_default`` the default of an untuned kernel, if the lowering
    takes it."""
    if bound.host_function is None:
        return
    spec = bound.config_spec
    default = spec.compiler_default_config
    try:
        seed = column_sum_default(bound, args)
        if seed is not None:
            spec.compiler_default_config = seed
            with storage_facts(bound, args):
                code = bound.to_code(spec.default_config())
            packets = max(seed.get("cute_vector_widths") or [1])  # pyrefly: ignore
            if packets > 1 and not _reads_packets(code):
                # The seed was chosen for its packets.
                spec.compiler_default_config = default
    except Exception:
        # A seed is optional: its error is not the bind's.
        spec.compiler_default_config = default
        log.debug("Could not probe the default of a column sum", exc_info=True)

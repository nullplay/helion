"""Additive coverage of the CuTe launch-bounds option (``cute_min_blocks_per_mp``):
a coverage group for matmul kernels, compiler seeds for flat pointwise ones,
and a choice of those layouts for unsearched gathers."""

from __future__ import annotations

import contextlib
from copy import deepcopy
from typing import TYPE_CHECKING

from .....autotuner.compiler_coverage import CompilerCoverageGroup
from .....autotuner.compiler_coverage import CoverageWitness
from .....autotuner.compiler_coverage import same_value
from .....autotuner.config_fragment import EnumFragment
from .....exc import InvalidConfig
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ...reduction_lanes import WARP_THREADS
from .cute_nest_storage import host_tensor_accesses
from .cute_nest_storage import lanes_may_reorder

if TYPE_CHECKING:
    from .....autotuner.config_generation import ConfigGeneration
    from ....autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR


MIN_BLOCKS_KEY = "cute_min_blocks_per_mp"
MATMUL_MIN_BLOCKS_CHOICES = (0, 1)
# A pointwise kernel's tile at one element per thread in 128-thread CTAs, and
# the resident CTAs per SM that its witness asks for: 10 caps the registers at
# 48 (40 warps per SM), where ptxas may leave a long chain at 60 (8 CTAs).
POINTWISE_THREADS = 128
POINTWISE_MIN_BLOCKS = 10
# The resident CTAs per SM that ptxas is taken to reach on its own.  This is an
# estimate, not a hardware maximum: a chain at 60 registers fits 8, one at 80
# fits 6, one at 48 or fewer 10.  A grid of no more CTAs than that per SM runs
# in one wave already, so the cap adds no warps; past it, the cap's 10 per SM
# can fold a second wave into the first.
POINTWISE_RESIDENT_CTAS = 8
# The fewest CTAs per SM to give an unsearched gather packets of four elements
# instead of two: most of that wave, so that all SMs stay busy.
PACKED_CTAS = 6


def register_matmul_min_blocks_coverage(
    env: CompileEnvironment, device_ir: DeviceIR
) -> None:
    """Pair one existing complete default with a one-block minimum hint.

    The automatic domain is deliberately narrower than the direct-config API.
    Neither normalization nor the launcher changes: previously supported
    explicit positive values remain available outside this automatic pair.
    """
    spec = env.config_spec
    if (
        env.backend_name != "cute"
        or not spec.matmul_facts
        or spec.cute_flash_search_enabled
        or spec.cute_scaled_mma_available
        or not spec.supports_config_key(MIN_BLOCKS_KEY)
        or MIN_BLOCKS_KEY in spec._flat_fields()
    ):
        return
    overrides = env.settings.autotune_config_overrides
    if MIN_BLOCKS_KEY in overrides and not any(
        same_value(overrides[MIN_BLOCKS_KEY], value)
        for value in MATMUL_MIN_BLOCKS_CHOICES
    ):
        # Global overrides apply to every coverage group. Keep the old schema
        # when this explicit request is outside our automatic domain, so an
        # unrelated group's strict transfer still accepts the existing option.
        # Seed-local requests do not constrain other groups or disable this pair.
        return
    try:
        previous = spec.create_config_generation()
        _, carrier = previous.canonicalize_flat(previous.default_flat())
        previous.strict_config_pair(carrier)
    except InvalidConfig:
        return
    if MIN_BLOCKS_KEY in carrier.config or any(
        not same_value(carrier.config.get(group.key, group.legacy), group.legacy)
        for group in spec.compiler_coverage_groups
    ):
        return

    # Expose the field and register its group together. A failed strict transfer
    # must leave the old field layout and any earlier coverage groups intact.
    spec.cute_matmul_min_blocks_search_enabled = True
    try:
        generation = spec.create_config_generation()
        for value in MATMUL_MIN_BLOCKS_CHOICES:
            requested = Config.from_dict(
                deepcopy(carrier.config) | {MIN_BLOCKS_KEY: value}
            )
            _, effective = generation.strict_config_pair(requested)
            if (
                not same_value(effective.config.get(MIN_BLOCKS_KEY), value)
                or _without_count(effective) != carrier.config
            ):
                spec.cute_matmul_min_blocks_search_enabled = False
                return
    except InvalidConfig:
        spec.cute_matmul_min_blocks_search_enabled = False
        return
    spec.register_compiler_coverage_group(
        CompilerCoverageGroup(
            mechanism="cute.matmul_min_blocks",
            version=1,
            key=MIN_BLOCKS_KEY,
            domain=MATMUL_MIN_BLOCKS_CHOICES,
            legacy=0,
            witnesses=tuple(
                CoverageWitness(carrier, value) for value in MATMUL_MIN_BLOCKS_CHOICES
            ),
        )
    )


def _pointwise_tile(env: CompileEnvironment) -> bool:
    """Whether the kernel's one loop is a one-dimensional root tile, with no
    reduction and no matmul, whose search offers ``POINTWISE_MIN_BLOCKS``:
    the kernels ``pointwise_min_blocks_seeds`` may seed, whatever the SM
    count and the tile's extent decide."""
    spec = env.config_spec
    fragment = spec._flat_fields().get(MIN_BLOCKS_KEY)
    paths = spec.cute_tile_loop_paths
    return (
        env.backend_name == "cute"
        and not spec.matmul_facts
        and not spec.reduction_block_ids
        and isinstance(fragment, EnumFragment)
        and POINTWISE_MIN_BLOCKS in fragment.choices
        and len(spec.block_sizes) == 1
        and len(spec.num_threads) == 1
        and len(paths) == 1
        and len(paths[0]) == 1
        and len(paths[0][0]) == 1
    )


class CutePointwiseMinBlocksHeuristic(AutotunerHeuristic):
    """``pointwise_min_blocks_seeds``, appended after every other seed
    (``postprocess_seed_configs``).  Whether they fire depends on the SM
    count (``ConfigSpec.num_sm``), so every kernel they may seed keys its
    binding on it, one below the cutoff included: the kernel binds again on
    a device with fewer SMs and gets a population of its own.  Under dynamic
    shapes the first binding's extent decides, as for every seed that reads
    a size hint; both seeds stay valid at any extent, so the binding keeps
    its shape buckets (``input_tensor_metadata`` would also make its hints
    proofs for code generation)."""

    name = "cute_pointwise_min_blocks"
    backend = "cute"
    CACHE_SPECIALIZATION_FACTS = frozenset({"config_num_sm"})

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        if not _pointwise_tile(env):
            return frozenset()
        return cls.CACHE_SPECIALIZATION_FACTS

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return bool(pointwise_min_blocks_seeds(env))


def pointwise_min_blocks_seeds(env: CompileEnvironment) -> list[Config]:
    """A pointwise kernel's default, retiled to one element per thread in
    ``POINTWISE_THREADS``-thread CTAs, at ``POINTWISE_MIN_BLOCKS`` resident
    CTAs per SM, and the same config at 0 (its control): compiler seeds, or
    none for another kernel.

    The search draws the count from its whole SIMT domain, but seldom beside
    the tile where the register cap pays off: a latency-bound chain at one
    element per thread.  The two seeds are measured like any other
    candidate, so a kernel that spills at the cap keeps its control, and
    the field stays in every random draw.  Only a kernel whose one loop is
    a one-dimensional root tile, with no reduction and no matmul, qualifies,
    and only while that tile spans more such CTAs than fit at
    ``POINTWISE_RESIDENT_CTAS`` per SM.
    """
    spec = env.config_spec
    if (
        not _pointwise_tile(env)
        or spec.block_sizes[0].size_hint
        <= POINTWISE_THREADS * POINTWISE_RESIDENT_CTAS * spec.num_sm
    ):
        return []
    generation = spec.create_config_generation()
    carrier = _pointwise_control(generation)
    if carrier is None:
        return []
    try:
        _, witness = generation.strict_config_pair(
            Config.from_dict(
                deepcopy(carrier.config) | {MIN_BLOCKS_KEY: POINTWISE_MIN_BLOCKS}
            )
        )
    except InvalidConfig:
        return []
    if not same_value(
        witness.config.get(MIN_BLOCKS_KEY), POINTWISE_MIN_BLOCKS
    ) or _without_count(witness) != _without_count(carrier):
        return []
    return [witness, carrier]


def _hinted_loads(config: Config) -> dict[str, object]:
    """The knobs that keep an element load in one instruction, as the packet
    seeds have them.

    ``x = ptr.load() if mask else 0`` of a 64-bit integer becomes two 32-bit
    loads. With 15 edges or more every probe of a binary search then loads
    twice: 200,000 int64 queries over 65,535 edges take 18.2 us on B200 instead
    of 11.6. For other types a predicated load saves the branch around it."""
    slots = config.config.get("load_eviction_policies")
    return {
        "load_eviction_policies": ["l2_last"]
        * (len(slots) if isinstance(slots, list) else 0),
        "cute_scalar_load_hints": True,
    }


def _pointwise_control(
    generation: ConfigGeneration,
    threads: int = POINTWISE_THREADS,
    *,
    hinted: bool = False,
) -> Config | None:
    try:
        _, default = generation.canonicalize_flat(generation.default_flat())
        requested = deepcopy(default.config) | {
            "block_sizes": [threads],
            "num_threads": [threads],
        }
        if hinted:
            requested |= _hinted_loads(default)
        _, carrier = generation.strict_config_pair(Config.from_dict(requested))
    except InvalidConfig:
        return None
    if (
        carrier.config.get("block_sizes") != [threads]
        or carrier.config.get("num_threads") != [threads]
        or not same_value(carrier.config.get(MIN_BLOCKS_KEY, 0), 0)
    ):
        return None
    return carrier


def _reads_only_positions(env: CompileEnvironment, device_ir: DeviceIR) -> bool:
    """Whether another tile changes where a kernel computes its elements, and
    nothing else.

    In ``out[t] = table[ids[t]] + t.block_size`` it changes ``load + 32`` to
    ``load + 512``, not just the addresses."""
    from ....unflattened_loops import block_size_value_block_ids

    if (
        env.config_spec.pointwise_facts[0].relied_block_ids
        or lanes_may_reorder(env, device_ir)
        or device_ir.host_function is None
    ):
        return False
    environment = contextlib.nullcontext() if env.has_current() else env
    with environment, device_ir.host_function:
        return not block_size_value_block_ids(device_ir.graphs)


def _is_search(env: CompileEnvironment, blocks: tuple[int, ...]) -> bool:
    """Whether a chain of loads for each element of the tile ``blocks`` decides
    where in one tensor to look next, as in a binary search. Every probe but
    the first two loads ``in1[mid]`` with a ``mid`` that an earlier load of
    ``in1`` decided. A gather ``in1[in0[tile_x]]`` has no such chain. The facts
    do not say which load decided an index, so two independent gathers from one
    table count as a chain, too."""
    probes = [
        op.tensor_name
        for op in env.config_spec.memory_op_facts
        if op.kind == "load" and op.loaded_index_block_ids == blocks
    ]
    return len(set(probes)) < len(probes)


def _nested_search_control(
    env: CompileEnvironment, device_ir: DeviceIR
) -> Config | None:
    """``POINTWISE_THREADS`` for each CTA of a search over a tile that does not
    merge into a flat one, as where rows of 1,742 are stored 1,744 apart::

        for tile_y, tile_x in hl.tile([3248, 1742]):
            i = binary_search(in0[tile_y, tile_x], in1, ...)
            out0[tile_y, tile_x] = i

    The reference tile is [32, 32], 1,024 threads. With 12 edges that takes
    80 us on B200, [4, 32] takes 25: a warp for 32 elements of the innermost
    axis, four warps for the next one. [1, 128] is as fast here but takes 34
    where in0 is a transposed matrix. What a short axis leaves goes to the
    others.
    """
    spec = env.config_spec
    blocks = tuple(block.block_id for block in spec.block_sizes)
    if (
        not spec.pointwise_facts
        or spec.matmul_facts
        or spec.reduction_block_ids
        or spec.cute_tile_loop_paths != ((blocks,),)
        or not _is_search(env, blocks)
        or not _reads_only_positions(env, device_ir)
    ):
        return None
    extents = [1 << (b.size_hint - 1).bit_length() for b in spec.block_sizes]
    outer = range(-2, -len(extents) - 1, -1)
    sizes = [1] * len(extents)
    left = POINTWISE_THREADS
    for axis, most in ((-1, WARP_THREADS), *((o, left) for o in outer), (-1, left)):
        size = min(sizes[axis] * left, most, extents[axis])
        left //= size // sizes[axis]
        sizes[axis] = size
    generation = spec.create_config_generation()
    try:
        _, default = generation.canonicalize_flat(generation.default_flat())
        tile = {"block_sizes": sizes} | _hinted_loads(default)
        if "num_threads" in default.config:
            tile["num_threads"] = sizes
        _, config = generation.strict_config_pair(
            Config.from_dict(deepcopy(default.config) | tile)
        )
    except InvalidConfig:
        return None
    return config if config.config.get("block_sizes") == sizes else None


def flat_gather_default(env: CompileEnvironment, device_ir: DeviceIR) -> Config | None:
    """A pointwise seed for an unsearched flat, dependent load.

    ``out[t] = table[ids[t]]`` at the reference tile launches one warp per
    CTA. Take the pointwise control's full CTA instead, when there is one
    for every SM. As long as every element can have a thread of its own, give
    it one, in CTAs of 256 near a full wave: 300,000 searches of 65,535 edges
    take 12.2 us on B200, 12.5 in CTAs of 128 and 13.0 in packets.

    On larger grids ``i = load_vec(ids + 4 * tid); ... table[i[lane]]`` gives a
    thread independent reads to issue while it waits on a chain. Take packets
    of four where they leave ``PACKED_CTAS`` for every SM, else of two:
    524,288 searches of 4,095 edges take 10.8 us with four elements for each
    thread, 10.9 with two and 12.7 with one. 400,000 take 9.9, 9.6 and 11.1.
    Keep the control there even though the cap it controls is not seeded.
    """
    from ...promote_output_axis import preserved_host_allocations
    from ...search_surface import single_axis_pure_pointwise_warp_block

    spec = env.config_spec
    if (
        not env.settings.static_shapes
        or env.settings.disable_autotuner_heuristics
        or env.settings.autotune_config_overrides
        or env.process_group_name is not None
        or spec.compiler_default_config is not None
        or spec.has_explicit_pdl
        or len(device_ir.graphs) != 1
    ):
        return None
    if len(spec.block_sizes) > 1:
        return _nested_search_control(env, device_ir)
    block = single_axis_pure_pointwise_warp_block(spec)
    if (
        block is None
        or not _pointwise_tile(env)
        or block.size_hint < POINTWISE_THREADS * spec.num_sm
    ):
        return None
    fact = spec.pointwise_facts[0]
    # With ``a[t] = left[ids[t]]; b[t] = right[ids[t]]`` a thread can
    # already issue independent loads. Packing both chains can just reduce
    # the number of warps in flight. Leave those kernels to the search. The
    # probes of two binary searches still wait for one another: for 400,000
    # queries over 15 and 31 edges packets take 3.2 us on B200, blocks of 32
    # threads 9.0.
    stores = [op for op in spec.memory_op_facts if op.kind == "store"]
    if (
        fact.max_op_slab_numel != 1
        or not stores
        or len(stores) > 1
        and not _is_search(env, (block.block_id,))
        or any(
            op.subscript_block_ids != (block.block_id,) or op.subscript_strides != (1,)
            for op in stores
        )
        or not any(
            op.kind == "load" and op.loaded_index_block_ids == (block.block_id,)
            for op in spec.memory_op_facts
        )
        or not _reads_only_positions(env, device_ir)
    ):
        return None
    generation = spec.create_config_generation()
    # 2,048 threads for each SM.
    wave = 2 * POINTWISE_RESIDENT_CTAS * POINTWISE_THREADS * spec.num_sm
    if wave // 2 < block.size_hint <= wave:
        return _pointwise_control(generation, 2 * POINTWISE_THREADS, hinted=True)
    if block.size_hint <= wave:
        return _pointwise_control(generation, hinted=True)
    for seed in spec.compiler_seed_configs:
        widths = seed.config.get("cute_vector_widths")
        if (
            seed.config.get("num_threads") == [POINTWISE_THREADS]
            and isinstance(widths, list)
            and widths[0] > 1
            and seed.block_sizes == [POINTWISE_THREADS * widths[0]]
        ):
            # Count the CTAs after packing: 524288 elements launch 4096
            # scalar CTAs but only 1024 with four elements per thread.
            width = widths[0]
            least = POINTWISE_THREADS * PACKED_CTAS * spec.num_sm
            while width > 2 and block.size_hint < width * least:
                width //= 2
            # Pack only accesses to arguments. For an fp32 input x[3:]
            # the static stand-in starts at 0. A wrapper's absolute view
            # v = x.as_strided((n,), (1,), 5) can then get a 16-byte
            # load_vec(v + 4 * tid): (3 + 5) * 4 looks aligned, but the
            # actual offset is 5 * 4. The same holds for a packet store.
            # Even a direct argument can move before launch:
            # x.as_strided_(x.shape, x.stride(), x.storage_offset() // 4)
            # maps offset 4 to 1 at run time but 0 to 0 on the stand-in,
            # leaving that load_vec unguarded.
            accesses = host_tensor_accesses(device_ir)
            environment = contextlib.nullcontext() if env.has_current() else env
            with environment, device_ir.host_function:
                if (
                    accesses is None
                    or preserved_host_allocations(device_ir.host_function) is None
                    or any(
                        env.tensor_input_source(tensor) is None
                        for tensor in accesses.tensors.values()
                    )
                ):
                    break
            if width == widths[0]:
                pair = generation.transfer_seed(seed)
            else:
                narrow = {
                    "block_sizes": [POINTWISE_THREADS * width],
                    "cute_vector_widths": [width],
                }
                try:
                    pair = generation.strict_config_pair(
                        Config.from_dict(deepcopy(seed.config) | narrow)
                    )
                except InvalidConfig:
                    pair = None
            if pair is not None:
                return pair[1]
    return _pointwise_control(generation, hinted=True)


def _without_count(config: Config) -> dict[str, object]:
    return {key: value for key, value in config.config.items() if key != MIN_BLOCKS_KEY}

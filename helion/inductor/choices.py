from __future__ import annotations

from contextvars import ContextVar
import copy
import dataclasses
import math
import operator
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
import weakref

import sympy
import torch
from torch._inductor import config as inductor_config
from torch._inductor.choices import FusionScore
from torch._inductor.choices import InductorChoices
from torch._inductor.choices import Sortable
from torch._inductor.codegen.simd_kernel_features import SIMDKernelFeatures
from torch._inductor.dependencies import MemoryDep
from torch._inductor.ir import BaseView
from torch._inductor.ir import ComputedBuffer
from torch._inductor.ir import FlexibleLayout
from torch._inductor.ir import InputBuffer
from torch._inductor.ir import MutableBox
from torch._inductor.ir import Pointwise
from torch._inductor.ir import Reduction
from torch._inductor.ir import ReinterpretView
from torch._inductor.ir import Scatter
from torch._inductor.ir import StorageBox
from torch._inductor.ir import TensorBox
from torch._inductor.loop_body import MemoryUsageType
from torch._inductor.runtime.hints import DeviceProperties
from torch._inductor.runtime.runtime_utils import next_power_of_2
from torch._inductor.scheduler import BaseSchedulerNode
from torch._inductor.scheduler import FusedMixOrderReductions
from torch._inductor.scheduler import FusedSchedulerNode
from torch._inductor.scheduler import MixOrderReduction
from torch._inductor.scheduler import OutputNode
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.scheduler import refresh_group_node_dependencies
from torch._inductor.sizevars import join_dimensions
from torch._inductor.utils import decompose_index
from torch._inductor.utils import is_view
from torch._inductor.utils import sympy_product
from torch._inductor.utils import sympy_subs
from torch._inductor.virtualized import V
from torch.fx.operator_schemas import normalize_function
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import Identity
from torch.utils._sympy.functions import ModularIndexing

from .._compat import target_device_capability
from .._compiler.autotuner_heuristics.triton import TritonReductionHeuristic
from .._compiler.backend import Backend
from .._compiler.backend_registry import get_backend
from .._compiler.inductor_matmul import MatmulFacts
from .._compiler.inductor_matmul import MatmulPlan
from .._compiler.metal._constants import MAX_THREADS_PER_THREADGROUP
from . import config
from .codegen.bucketize import wave_of_threads
from .codegen.kernel import MATMUL_WELFORD
from .codegen.kernel import ONE_TRIP_PACKET_BYTES
from .codegen.kernel import PARTS_KEPT_WHOLE
from .codegen.kernel import RDIM_SEGMENT_MIN
from .codegen.kernel import RDIM_SEGMENTS_MAX
from .codegen.kernel import SPLIT_LAYOUT
from .codegen.kernel import UNROLL_RUNS_MAX
from .codegen.kernel import HelionKernel
from .codegen.kernel import binade_sums_exact
from .codegen.kernel import kept_whole
from .codegen.kernel import matmul_welford_stage
from .codegen.kernel import partial_is_result
from .codegen.tiling import PACKET_BYTES
from .codegen.tiling import REDUCTION_RUNS_MAX
from .codegen.tiling import UNROLLED_RDIM_MAX
from .fusion_traffic import Access
from .fusion_traffic import compare_layouts
from .fusion_traffic import fusion_savings
from .fusion_traffic import is_split
from .fusion_traffic import needs
from .fusion_traffic import neighbors
from .fusion_traffic import own_reads
from .fusion_traffic import sharing_reads
from .fusion_traffic import split_reads
from .support import MATMUL_DTYPES
from .support import MIX_ORDER_FINISHES
from .support import MIX_ORDER_REDUCTION
from .support import dot_layouts
from .support import factory_names_rdim
from .support import mix_order_split
from .support import native_matmul_enabled
from .support import python_wrapper

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Sequence

    from torch._inductor.codegen.simd import SIMDScheduling
    from torch._inductor.ir import IRNode
    from torch._inductor.loop_body import LoopBody
    from torch._inductor.scheduler import Scheduler

    from .codegen.scheduling import HelionScheduling


# The reductions that keep Triton's rule for a persistent rdim
# (should_use_persistent_reduction()): a matmul's dot, whose K loop accumulates
# into acc, and those whose loop over tile_r reads each rdim once, combining as
# it goes, where the rdim written as one block reduces it twice (an argmax's
# max, then the first index of it: HelionKernel.arg_reduce()).
LOOPED_REDUCTIONS = OrderedSet(
    [
        "dot",
        "welford_reduce",
        "welford_combine",
        "online_softmax_reduce",
        "argmax",
        "argmin",
    ]
)

# The longest rdim of an online-softmax reduction that the CuTe backend reads as
# one block all the same, in a kernel that reads each rdim again after it
# (rereads_rdim()): its max, its sum of exps and the rest each pass over an rdim
# the autotuner can keep in registers (cute_reduction_reloads), or in a
# cluster's, where the loop reads it twice. Rdims of 262144 (a softmax over
# [8192, 262144] bf16) are the longest measured faster so.
PERSISTENT_SOFTMAX_RDIM = 2**18
# The same for a Welford reduction, as a LayerNorm's var_mean before the pass
# that normalizes each element: one block computes the mean, then the sum of
# squared deviations from it and the normalized values, each over an rdim the
# autotuner can keep in registers, where the loop reads the rdim twice (its
# Welford pass, then the normalize pass). A LayerNorm with dropout over rdims
# of 1536 ([4096, 1536] bf16, its RNG draws in the normalize pass) took half
# the time of the loop (GB300).
PERSISTENT_WELFORD_RDIM = 2**18
# The longest rdim stock Inductor's persistent kernel takes under
# config.triton.multi_kernel, as better-benchmark's inductor_cdmk compiles it:
# InductorChoices.should_use_persistent_reduction()'s threshold (1024 elements
# for a ReductionHint.INNER reduction, 64 otherwise), which multi_kernel raises
# 16-fold (stock_persistent_variant() asks that rule of a kernel's features;
# HelionChoices.parts_stay_persistent() asks it while lowering, where only the
# split's inner_reduction is known).
STOCK_PERSISTENT_RDIM = {"inner": 1024 * 16, "other": 64 * 16}


def rereads_rdim(features: SIMDKernelFeatures, reduction_type: str) -> bool:
    """Whether a kernel with a reduction of ``reduction_type`` (an online
    softmax or a Welford reduction) reads each rdim again after it: another
    reduction over the rdim or a value of each element of it that depends on
    the reduction's results, as the output of softmax(x, -1) or the sum of it,
    or a LayerNorm's normalized values. Its loop then reads the rdim twice,
    where one block reads it once; a kernel that only reduces the rdim, as
    cross-entropy's max and log-sum-exp, reads it once either way, and one
    block of 262144 lanes is slower than the loop for them. So does one that
    also writes a value of each element the reduction's results do not reach,
    as the logits y = x * 2 that a cross-entropy of y returns beside its loss:
    the loop writes it in the pass that reduces the rdim."""
    total = sympy.Mul(features.numel, features.reduction_numel)
    nodes = features.scheduler_nodes()
    # The buffers the reduction's results reach, in kernel order: its own, then
    # those of the nodes that read one of them.
    reached = OrderedSet(
        name
        for node in nodes
        if isinstance(node.node, ComputedBuffer)
        and node.node.get_reduction_type() == reduction_type
        for name in node.get_buffer_names()
    )
    for node in nodes:
        if not isinstance(node.node, ComputedBuffer) or not any(
            dep.name in reached for dep in node.read_writes.reads
        ):
            continue
        if node.is_reduction() or V.graph.sizevars.statically_known_equals(
            sympy_product(node.get_ranges()[0]), total
        ):
            return True
        reached.update(node.get_buffer_names())
    return False


def rereads_one_pass_rdim(features: SIMDKernelFeatures) -> bool:
    """Whether a kernel of sums, maxes and the like, none in LOOPED_REDUCTIONS
    or split, reads its rdim again after a reduction over it (rereads_rdim())
    and the rdim fits one pass of a Metal threadgroup, one element a thread
    (MAX_THREADS_PER_THREADGROUP). Triton's rule loops such a kernel above 64
    elements unless its reduction hint is INNER, and the loop stores each
    value its second pass reads: T5's attention backward, whose position bias
    is read with a stride along the rdim, wrote the softmax backward's fp32
    [8, 8, 1024, 1024] product in the first pass and read it in the second,
    256 MiB each way. One block keeps it in registers. A longer rdim keeps the
    loop, the form the Metal backend's heuristics seed and default (one row
    per threadgroup, counted scans)."""
    if not V.graph.sizevars.statically_known_leq(
        features.reduction_numel, MAX_THREADS_PER_THREADGROUP
    ):
        return False
    types = OrderedSet[str]()
    for node in features.scheduler_nodes():
        if not isinstance(node.node, ComputedBuffer):
            continue
        if node.node._split_size is not None:
            return False
        if (reduction_type := node.node.get_reduction_type()) is not None:
            types.add(reduction_type)
    return (
        bool(types)
        and not any(t in LOOPED_REDUCTIONS for t in types)
        and any(rereads_rdim(features, t) for t in types)
    )


# The shortest contiguous run a split reduction's chunk is made of
# (HelionChoices.layout_split()): over fewer values, the first kernel's
# partials cost about what its reductions over r do.
MIN_SPLIT_RUN = 32
# The fewest values a reduction that Inductor would not split reads for
# HelionChoices.layout_split() to split it all the same, which adds a kernel
# and a workspace: var_mean_42fad's NCHW [32, 128, 28, 28], 3.2M values, went
# from 0.20x to 0.88x of inductor_cd split, and a BatchNorm over [2, 64, 8,
# 8], 8192 values, keeps its one kernel, whose launch the second's would
# double.
MIN_LAYOUT_SPLIT_VALUES = 2**20
# Below WIDE_LAYOUT_SPLIT_VALUES values, the layout split under the CuTe
# backend also needs an rdim longer than MAX_UNSPLIT_RDIM
# (layout_split_pays()): the unsplit kernel
# reduces each output in one CTA, which reads a short rdim faster than the
# split's two kernels and launch, and a long one slower (it then also has
# fewer than 256 outputs to spread over the SMs). BatchNorms in training
# over NCHW bf16 on a GB300 (full autotune, trace timer, unsplit vs split):
# rdims of 1568-6144 over 192-1024 channels 0.68-0.86x the split's time
# ([8, 1024, 14, 14] 6.19 vs 7.36 us, [96, 256, 8, 8] 5.26 vs 7.44, [8, 640,
# 16, 16] 3.94 vs 5.81); rdims of 9408-32768 over 32-160 channels mostly
# 1.25-2.2x ([16, 96, 28, 28] 10.25 vs 6.44, [128, 32, 16, 16] 14.35 vs
# 6.67), two of seven searches drawing a faster unsplit config; from 2.3M
# values the split wins ([18, 512, 16, 16] 10.06 vs 7.58). For BatchNorms
# in training these figures are out of date: batch_norm_stays_whole() now
# keeps them whole below WHOLE_BATCH_NORM_VALUES, and [18, 512, 16, 16]
# (with its running statistics, a residual and a ReLU) reads 4.03 us with
# its one kernel against 7.35 split.
WIDE_LAYOUT_SPLIT_VALUES = 2**21
MAX_UNSPLIT_RDIM = 8192
# Under the CuTe backend, a BatchNorm in training keeps its one kernel where
# layout_split_pays() would split it (batch_norm_stays_whole()), below
# WHOLE_BATCH_NORM_VALUES values over at most WHOLE_BATCH_NORM_OUTPUTS
# channels: since the measurements above, its one kernel, which loops over
# the rdim, has become faster than the split's three kernels. Both bounds
# come from 24 train points of the better-benchmark corpus, BatchNorms in
# training over NCHW bf16 on a GB300 (full autotune, trace timer, median of
# 3 processes; the one kernel's time over the split's):
#
#   values  channels  shape: one / split
#   1.0M    32        [128, 32, 16, 16]: 0.69 and 0.91 (two graphs)
#   1.8M    72        [32, 72, 28, 28]: 0.60
#   2.9M    116       [128, 116, 14, 14]: 0.63
#   3.1M    128       [96, 128, 16, 16]: 0.57
#   3.2M    128, 512  [32, 128, 28, 28]: 0.61, [32, 512, 14, 14]: 0.53
#   3.2M    2048      [32, 2048, 7, 7]: 1.05
#   3.6M    192, 576  [96, 192, 14, 14]: 0.79, [32, 576, 14, 14]: 0.53
#   4.5M    960       [96, 960, 7, 7]: 0.88
#   5.8M    232       [128, 232, 14, 14]: 0.89
#   6.4M    256-1024  [32, 256, 28, 28]: 0.81, [128, 256, 14, 14]: 0.84,
#                     [32, 1024, 14, 14]: 0.68
#   7.2M    384       [96, 384, 14, 14]: 0.90
#   12.8M   512-2048  [128, 512, 14, 14]: 1.02, [32, 512, 28, 28]: 0.96,
#                     [128, 2048, 7, 7]: 1.45
#   25.7M   1024      [128, 1024, 14, 14]: 1.30
#   51.4M   512       [128, 512, 28, 28]: 1.15
#
# [32, 512, 14, 14]'s one kernel (4.70 us) is also faster than stock
# Inductor's persistent kernel (4.74). The values bound falls between 7.2M,
# where every point but the 2048-channel one wins, and 12.8M, where the
# advantage is gone. The outputs bound rests on one point, [32, 2048, 7, 7],
# against 0.68 at 1024 channels and 0.88 at 960: a conservative edge. A
# BatchNorm over a cat (2.45) and two sums (2.32, 1.09) keep the split. A
# BatchNorm backward's sums (gradient_sum_of_normalize()) take the same
# bounds on the evidence of NCHW bf16 points of 2.1M-4.2M values (128 images
# of 16 x 16 over 64-128 channels), whose one kernel ran 6-30% faster than
# the split (GB300); past that the bounds are the forward's.
WHOLE_BATCH_NORM_VALUES = 2**23
WHOLE_BATCH_NORM_OUTPUTS = 1024
# The fewest channels per SM for which a BatchNorm in training whose channel
# one trip cannot hold keeps its persistent kernel (fills_the_sms()). That
# kernel puts each channel on one CTA, and past ONE_TRIP_PACKET_BYTES its runs
# unroll into a block that holds the whole channel in registers
# (one_trip_runs()): each CTA runs alone on its SM, its loads, block sums and
# stores one after the other, where the layout split spreads N x C runs over
# the SMs. A bf16 [8, 256, 56, 56] with a residual, 256 channels (1.7 per SM)
# of 25088 values on the 152 SMs of a GB300, read 9.4 us in its one kernel
# where the split's three kernels took 8.0 to 8.5 us (11.9 against 11.3 us for
# the graph; better-benchmark's var_mean_0c1c9fc832f4_39fb619f, each at its
# searched configs). The bound is that point's side of 2 channels per SM: no
# train point of the corpus has a channel one trip cannot hold at more, and
# where it is unmeasured, at 2 channels per SM or more, the one kernel the
# earlier rules chose stays.
PERSISTENT_CHANNELS_PER_SM = 2
# The Welfords HelionKernel reads by runs when it is persistent and unrolls them
# (HelionKernel.rdim_runs(), unroll_runs()).
WELFORD_RUN_REDUCTIONS = OrderedSet([torch.ops.aten.var_mean])
# The reductions HelionKernel reads as a tile of their runs (rdim_runs()):
# those whose partials of the runs combine as their blocks' do.
RUN_REDUCTIONS = OrderedSet(
    [
        torch.ops.aten.sum,
        torch.ops.aten.mean,
        torch.ops.aten.prod,
        torch.ops.aten.amax,
        torch.ops.aten.amin,
        torch.ops.aten.any,
    ]
)

# The most chunks a layout split takes where no count of them is within a
# factor of 2 of Inductor's split, as a multiple of that split
# (HelionChoices.split_runs()): the reduction over the partials, which
# Inductor does not split again (create_multilayer_helper()), reads that many
# per output.
MAX_SPLIT_RUNS_OVERSHOOT = 16


def contiguous_run(value: torch.Tensor, dims: Sequence[int], *, stride: int = 1) -> int:
    """The number of values in `value`'s last reduced `dims`, by dim index,
    that are one contiguous run of memory: H and W, 3136 values, of an NCHW
    [32, 256, 56, 56] reduced over N, H and W; 1 when the last reduced dim
    is not the innermost of memory, as NHWC's C, or of a permuted layout
    whose dims are not in memory order (x.transpose(2, 3)), which then keeps
    Inductor's split. Dims of size 1 do not count. For a column reduction,
    start with the contiguous row of `stride` values kept by the reduction."""
    run = stride
    for dim in sorted({d % value.dim() for d in dims}, reverse=True):
        if value.shape[dim] == 1:
            continue
        if value.stride(dim) != run:
            break
        run *= value.shape[dim]
    return run


# Keep the ordinary split for small matrices. On GB300, grouping
# 256 rows at a time took 7.71 vs 6.71 us for a [4096, 512] output.
# At [8192, 1024] it took 11.01 vs 11.25 us and at [4096, 2048]
# it took 9.70 vs 10.33 us (BF16, quick tuning).
MIN_MATMUL_WELFORD_ROWS = 4096
MIN_MATMUL_WELFORD_COLUMNS = 128
MIN_MATMUL_WELFORD_VALUES = 2**22
# Aim for 256 independent row groups without cutting below 256 rows
# for parallelism alone. On [65536, 256], 256 rows per group took
# 21.06 us end to end, 1024 took 26.15 us. On [25088, 384], 256
# rows took 11.46 us and 128 took 12.67 us. Use a smaller group to
# fit a whole number of groups, as for 6272 rows (49 groups of 128).
MATMUL_WELFORD_TARGET = 256
MAX_MATMUL_WELFORD_RDIM = 1024


def matmul_welford_parts(
    x: torch.fx.Node, value: torch.Tensor, dims: Sequence[int], rows: int, columns: int
) -> int | None:
    """Split a tall matmul's column statistics into two persistent reductions.

    For [65536, 256] the first reads in0[tile_y, :, tile_x] over 256
    rows and the second in0[:, tile_x] over 256 partials. Inductor's
    recursive split takes three kernels over 128, 128 and 4 rows.
    """
    if (
        rows < MIN_MATMUL_WELFORD_ROWS
        or columns < MIN_MATMUL_WELFORD_COLUMNS
        or rows * columns < MIN_MATMUL_WELFORD_VALUES
        or value.dtype != torch.float32
        or len(dims) + 1 != value.ndim
        or (columns, 1) not in zip(value.shape, value.stride(), strict=True)
        or contiguous_run(value, dims, stride=columns) != value.numel()
    ):
        return None
    # Views and casts of the matmul may feed the reduction. Codegen
    # keeps the casts and the guarded mean of a layout split.
    while isinstance(x.target, torch._ops.OpOverload) and (
        x.target.is_view or x.target in CONVERSIONS
    ):
        source = x.all_input_nodes[0]
        # A bitcast can reinterpret pairs of BF16 values as full FP32.
        if x.target.is_view:
            before, after = source.meta.get("val"), x.meta.get("val")
            if (
                not isinstance(before, torch.Tensor)
                or not isinstance(after, torch.Tensor)
                or before.dtype != after.dtype
            ):
                return None
        x = source
    if x.target not in (
        torch.ops.aten.mm.default,
        torch.ops.aten.bmm.default,
        torch.ops.aten.addmm.default,
    ):
        return None
    if not isinstance(product := x.meta.get("val"), torch.Tensor):
        return None
    # A constant column must sum exactly. Otherwise subtracting its
    # rounded mean can give a nonzero (even infinite) variance.
    target = max(MATMUL_WELFORD_TARGET, rows // MATMUL_WELFORD_TARGET)
    for group in (MAX_MATMUL_WELFORD_RDIM, 512, 256, 128):
        if group <= target and rows % group == 0:
            parts = rows // group
            if parts <= MAX_MATMUL_WELFORD_RDIM and binade_sums_exact(
                product.dtype, group
            ):
                return parts
            return None
    return None


def _backend() -> Backend | None:
    """The backend whose kernels helion.inductor emits (config.backend), if it
    plans matmuls (overrides Backend.inductor_matmul_plan)."""
    backend = get_backend(config.backend)
    if type(backend).inductor_matmul_plan is Backend.inductor_matmul_plan:
        return None
    return backend


def _tf32(dtype: torch.dtype) -> bool:
    return (
        dtype == torch.float32 and torch.backends.cuda.matmul.fp32_precision == "tf32"
    )


def _facts(
    dtype: torch.dtype,
    device: torch.device,
    out_dtype: torch.dtype | None = None,
    **sizes: Any,  # noqa: ANN401
) -> MatmulFacts:
    props = DeviceProperties.create(device)
    return MatmulFacts(
        dtype=dtype,
        out_dtype=dtype if out_dtype is None else out_dtype,
        tf32=_tf32(dtype),
        major=props.major,
        sm_count=props.multi_processor_count,
        **sizes,
    )


def _dot_plans(features: SIMDKernelFeatures) -> Iterator[MatmulPlan]:
    """The backend's plan for each dot of a kernel on a GPU, with cuda_backend
    "helion"."""
    backend = _backend()
    if backend is None or inductor_config.cuda_backend != "helion":
        return
    for node in features.node_schedule:
        if not (
            isinstance(node, SchedulerNode)
            and isinstance(node.node, ComputedBuffer)
            and node.node.get_reduction_type() == "dot"
        ):
            continue
        reduction = node.node.data
        assert isinstance(reduction, Reduction)
        device = node.node.get_device_or_error()
        if device.type != "cuda":
            continue
        facts = _facts(reduction.src_dtype, device, reduction.dtype)
        if not backend.inductor_matmul_plan(facts).may_rewrite:
            continue
        size = node.node.get_size()
        m, n = (int(dim) for dim in size[-2:])
        (k,) = (int(dim) for dim in node.node.get_reduction_size())
        yield backend.inductor_matmul_plan(
            dataclasses.replace(facts, rank=len(size), m=m, n=n, k=k)
        )


def dot_keeps_k_loop(features: SIMDKernelFeatures) -> bool:
    """Whether a kernel's dot keeps its loop over K however short K is
    (MatmulPlan.keep_k_loop): K in one block is written as a stored
    torch.mm / torch.bmm, which a backend may run on another path."""
    return any(plan.keep_k_loop for plan in _dot_plans(features))


def dot_reads_k_whole(features: SIMDKernelFeatures) -> bool:
    """Whether a kernel's dot reads K as one block where Inductor's rule would
    loop over it (MatmulPlan.whole_k)."""
    return inductor_config.triton.persistent_reductions and any(
        plan.whole_k for plan in _dot_plans(features)
    )


def memory_order(
    index: sympy.Expr, variables: Sequence[sympy.Symbol], ranges: dict[Any, Any]
) -> list[sympy.Symbol] | None:
    """`variables` (those of more than one element) in the order of their
    strides in `index`, outermost first, when `index` lays them out in C order
    and contiguous, each element once at an offset of 0: 100352*y + c + 64*r
    over y of 1024, c of 64 and r of 1568 is [y, r, c]. None for any other
    index: a stride that leaves gaps or overlaps, a // or %, an offset."""
    index = sympy.expand(index.replace(Identity, lambda arg: arg))
    index = index.xreplace({v: sympy.S.Zero for v in variables if ranges[v] == 1})
    kept = [v for v in variables if ranges[v] != 1]
    # A symbolic range (a dynamic size) fails the int() below.
    if not all(isinstance(ranges[v], (int, sympy.Integer)) for v in kept):
        return None
    strides = {v: index.coeff(v) for v in kept}
    if not all(isinstance(s, sympy.Integer) and s > 0 for s in strides.values()):
        return None
    if sympy.expand(index - sum(s * v for v, s in strides.items())) != 0:
        return None
    order = sorted(kept, key=lambda v: -strides[v])
    step = 1
    for v in reversed(order):
        if strides[v] != step:
            return None
        step *= int(ranges[v])
    return order


def body_indices(node: SchedulerNode, name: str, *, stores: bool) -> list[sympy.Expr]:
    """The indices at which `node`'s loop body accesses buffer `name`: its
    stores (with `stores`), then its loads."""
    body = node._body
    kinds = (MemoryUsageType.STORE, MemoryUsageType.STORE_REDUCTION) if stores else ()
    return [
        body.indexing_exprs[entry.index_name]
        for kind in (*kinds, MemoryUsageType.LOAD)
        for entry in body.memory_usage[kind]
        if entry.buffer_name == name
    ]


def shared_inner_loop(snodes: list[SchedulerNode], name: str) -> int | None:
    """The position, among the loops of the nodes of a pointwise node all
    reindexed onto a reduction's loops, of the loop along the contiguous dim
    of buffer `name`, read from the first node that accesses it; None when
    none does in a layout of its loops (memory_order())."""
    for sn in snodes:
        body = sn._body
        iter_vars = list(body.iter_vars)
        shared = body_indices(sn, name, stores=True)
        order = memory_order(shared[0], iter_vars, body.var_ranges) if shared else None
        if order:
            return iter_vars.index(order[-1])
    return None


def transposes_onto(node: SchedulerNode, name: str, inner_loop: int) -> bool:
    """Whether `node`, reindexed onto a reduction's loops, accesses some buffer
    other than `name` (the buffer the reduction shares) along loop
    `inner_loop`, the one along the contiguous dim of `name`
    (shared_inner_loop()), with a stride of more than one element, while
    another of its loops is the buffer's contiguous dim: a transposing copy.
    A node of a fused one that does not access `name` itself is checked
    against the loop of the node that does.

    The [32, 4, 128, 768] copy of sum_35b8acdece58 reads its input contiguous
    along r (x0[z, y, r, x] at 393216*z + 128*y + r + 512*x) and writes the
    buffer the split sum over r reads contiguous along x. On its own the copy is
    a pointwise kernel, which the CuTe backend tiles with a transpose through
    shared memory (7.6 us on GB300), and the split reads the copy back (3.1
    us). Fused, the reduction kernel reads x0 512 elements apart along x, one
    element of each 32-byte sector it fetches, in 18.0 us."""
    body = node._body
    iter_vars = list(body.iter_vars)
    inner = iter_vars[inner_loop]
    loops = [v for v in iter_vars if body.var_ranges[v] != 1]
    origin: dict[sympy.Expr, Any] = dict.fromkeys(loops, sympy.S.Zero)
    for entry in (
        body.memory_usage[MemoryUsageType.LOAD]
        + body.memory_usage[MemoryUsageType.STORE]
    ):
        if entry.buffer_name == name:
            continue
        # The index's step along each loop from the first element: the
        # input's view's strides, which a // or % of the reindexed loops
        # (512*p1 + 393216*(p0//4) + ModularIndexing(128*p0 + p2, 1, 512) for
        # the copy above) keeps from sympy's coefficients.
        index = body.indexing_exprs[entry.index_name]
        first = sympy_subs(index, origin)
        steps = {
            v: sympy_subs(index, {**origin, v: 1}) - first  # pyrefly: ignore [unsupported-operation]
            for v in loops
        }
        step = steps.get(inner)
        if (
            isinstance(step, sympy.Integer)
            and abs(step) > 1
            and any(steps[v] == 1 for v in loops if v != inner)
        ):
            return True
    return False


class PointwiseLoops:
    """The pointwise loops and group before or after trying a split."""

    def __init__(self, node: BaseSchedulerNode) -> None:
        self.node = node
        self.group = node.group
        self.states = [
            (sn, sn.snapshot_loop_state())
            for sn in node.get_nodes()
            if isinstance(sn, SchedulerNode)
        ]

    def install(self) -> None:
        for sn, state in self.states:
            sn.restore_loop_state(state)
        if isinstance(self.node, FusedSchedulerNode):
            self.node.group = self.group
            refresh_group_node_dependencies(self.node)


@dataclasses.dataclass
class SplitReindex:
    score: FusionScore
    loops: PointwiseLoops
    reads: set[Access]
    x: sympy.Expr | None
    full_bytes: int = 0


def split_backend(
    scheduler: Scheduler, node1: BaseSchedulerNode, node2: BaseSchedulerNode
) -> HelionScheduling | None:
    if (
        inductor_config.cuda_backend == "helion"
        and not node1.is_reduction()
        and node2.is_reduction()
        and (device := node1.get_device()) is not None
        and device.type == "cuda"
    ):
        return cast("HelionScheduling", scheduler.get_backend(device))
    return None


def compare_split(
    scheduler: Scheduler,
    backend: HelionScheduling,
    pointwise: BaseSchedulerNode,
    reduction: BaseSchedulerNode,
    reads: set[Access],
    x: sympy.Expr | None,
    *,
    tie: bool,
) -> bool | None:
    """Whether a split should take stores that other nodes read as well, None
    if none of those can. Compare the arrays that the kernels of either plan
    load and store. `reads` are those of the stores in the split's loops, x
    its contiguous dim, if that is not the sum's. `tie` decides between plans
    that load and store as much.

    With y = x * w, return y, y.sum(-1), y - y.mean(0), the sum over r and the
    split of y.mean(0) both read y. The last store waits for the mean, so it
    never shares a kernel with y. The sum over r can go with it:
        out0[tile_y, tile_r, tile_x] = tmp2
        acc = acc + torch.sum(tmp2, -2)
        ...
        tmp0 = in0[tile_x, :]
        out0[tile_x] = torch.sum(tmp0, -1)
        out1[tile_x, :] = tmp0 - tmp1
    Taking y and y.sum(-1) together leaves two more kernels that read y.

    With t = x.relu(), y = t + u0 + ... + u9, return t, t.sum(0),
    y.sum(-1). There are enough reads to realize y before fusion.
    Taking t and y together can make the split materialize y:
        out1[tile_y, tile_r, tile_x] = tmp3
    Instead, let the split store t. The other kernel reads t but not y:
        tmp0 = in0[tile_x, :]
        out0[tile_x] = torch.sum(tmp0 + tmp1 + tmp2, -1)
    A standalone y must join t first: the split can still take both.

    With y = x - x.sum(-1, True), return y, (y * w).sum(-1), (y * x).sum(0),
    (y * t).sum(0), the two sums over r save as much as the splits, and y
    makes one kernel of them:
        tmp1 = torch.sum(tmp0, -1)
        tmp3 = tmp0 - tmp1.reshape([tile_x, 1])
        out0[tile_x, :] = tmp3
        out1[tile_x] = torch.sum(tmp3 * tmp4, -1)
    """
    total = pointwise.group[1][0]
    written = pointwise.get_buffer_names()
    if not isinstance(total, sympy.Integer) or any(
        not isinstance(sn, SchedulerNode)
        or not isinstance(sn.node, ComputedBuffer)
        or type(sn.node.data) is not Pointwise
        for sn in pointwise.get_nodes()
    ):
        return None
    # A split that waits for another full-size array has a producer of its own.
    if any(
        dep.name not in written and V.graph.get_numel(dep.name) == total
        for dep in reduction.unmet_dependencies
    ):
        return None
    stores = cast("list[SchedulerNode]", pointwise.get_nodes())
    numel = int(total)
    readers = full_readers(scheduler, backend)

    near = neighbors(stores, readers, numel)
    shared = next(iter(written & reduction.read_writes.buffer_names()), None)
    inner_loop = None if shared is None else shared_inner_loop(stores, shared)
    names = pointwise.get_operation_names()
    sums_of_stores = {
        sn.get_name() for sn in near if sn.is_reduction() and names & sn.ancestors
    }

    def follows(sn: SchedulerNode) -> bool:
        """Whether this reader can go with the stores into the split."""
        return (
            not sn.is_reduction()
            and shared is not None
            and inner_loop is not None
            and sn._sizes == stores[0]._sizes
            and sums_of_stores.isdisjoint(sn.ancestors)
            and not transposes_onto(sn, shared, inner_loop)
            and not (
                x is not None
                and any(
                    splits_sectors(reduction, x, out) for out in sn.get_buffer_names()
                )
            )
        )

    # What this split's kernel can hold besides the stores: its siblings. With
    # y = v * w after v, the split of y.sum(0) can share that of v.sum(0).
    ordered = sorted(near, key=lambda sn: sn.min_order)
    summed = {
        read
        for sn in reduction.get_nodes()
        if isinstance(sn, SchedulerNode) and is_split(sn)
        for read in own_reads(sn)
    }
    splits = sharing_reads(
        [
            sn
            for sn in ordered
            if is_split(sn)
            and sn.group == reduction.group
            and sn.get_name() not in pointwise.ancestors
        ],
        summed
        | reads
        | {
            read._replace(name=out)
            for read in summed
            if read.name == shared
            for sn in filter(follows, ordered)
            for out in sn.get_buffer_names()
        },
    )[0]
    near = {
        sn
        for sn in near - splits - set(stores)
        if sympy_product(cast("tuple[sympy.Expr, ...]", sn.group[1])) == total
        and not (is_split(sn) and sn.get_name() in pointwise.ancestors)
    }
    taken = {sn.get_name() for sn in splits}
    # Without y, the splits of y.sum(0) and x.sum(0) have nothing in common.
    apart = sharing_reads(splits)[1:]
    if isinstance(reduction, SchedulerNode) and (
        # The splits of y.sum(0) and y.amax(0) do. If one of them took y before
        # they join, the other could go and mix with y.sum(-1).
        any(
            reduction in group
            and any(sn.get_name() in backend.mix_splits for sn in group)
            for group in apart
        )
        # y * w can follow y into a split only in one step with it.
        or any(needs(splits, [sn]) for sn in near if follows(sn))
    ):
        return None
    late = {sn for sn in near if not taken.isdisjoint(sn.ancestors)}

    def competes(sn: SchedulerNode) -> bool:
        """Whether this neighbor can take the stores, but not go with them
        into the split."""
        if sn in late:
            return not any(
                split.get_name() in sn.ancestors and names & split.ancestors
                for split in splits
            )
        return not follows(sn)

    if not any(map(competes, near)):
        return None
    # A sum over r and the splits may still mix in one kernel.
    free = {
        name
        for name in taken
        if not isinstance(
            scheduler.get_fused_node(scheduler.name_to_node[name]),
            FusedMixOrderReductions,
        )
    }
    mixes = {row for row, partners in backend.mix_siblings.items() if free & partners}
    plan, best = compare_layouts(
        stores, splits, near, late, set(filter(follows, near)), mixes, numel
    )
    # Less than an array of 16-bit values, such as a dropout mask, decides
    # nothing. On a tie a store that waits for a sum over r stays with it,
    # which saves storing that sum.
    if any(
        sn.is_reduction() and sn.get_name() in pointwise.ancestors for sn in near - late
    ):
        tie = False
    if abs(plan[0] - best[0]) >= torch.bfloat16.itemsize * numel:
        return plan < best
    if plan[0] == best[0] and plan[1] != best[1]:
        return plan[1] < best[1]
    return tie


def strands_value(split: BaseSchedulerNode, value: BaseSchedulerNode) -> bool:
    """Whether a split's kernel would store a value that its readers can hold.

    With v = x.float(), w = v - v.mean(), return w.mean(),
    w - w.mean(1, True) * v, the split of w.mean() stores v. With w in it as
    well, the sum over r would read w back:
        out0[tile_x, tile_r] = tmp1
        out1[tile_x, tile_r] = tmp3
    With its two readers w stays in the tile:
        tmp1 = tmp0 - in1[()]
        tmp2 = torch.sum(tmp1, -1)
        out0[tile_x, :] = tmp1 - tmp2 * tmp0
    """
    if not (
        type(split) is FusedSchedulerNode
        and any(
            isinstance(sn, SchedulerNode) and is_split(sn) for sn in split.get_nodes()
        )
        and isinstance(value, SchedulerNode)
        and isinstance(value.node, ComputedBuffer)
        and type(value.node.data) is Pointwise
    ):
        return False
    users = [user.node for output in value.get_outputs() for user in output.users]
    sums = [
        user
        for user in users
        if isinstance(user, SchedulerNode) and user.is_reduction()
    ]
    return bool(sums) and all(
        isinstance(user, SchedulerNode)
        and not is_split(user)
        and (
            user.group == sums[0].group and MixOrderReduction.is_contiguous_node(user)
            if user.is_reduction()
            else user._sizes == value._sizes
        )
        for user in users
    )


def joins_a_sum(
    scheduler: Scheduler, backend: HelionScheduling, pointwise: BaseSchedulerNode
) -> bool:
    """Whether another reduction that is no split can still take these stores,
    if only in the last round, in which Inductor reorders loops. A mixed
    kernel, for one, takes no producer once it has formed."""
    readers = full_readers(scheduler, backend)
    loops = PointwiseLoops(pointwise)
    for sums in OrderedSet(
        scheduler.get_fused_node(sn)
        for array in sorted(pointwise.read_writes.buffer_names())
        for sn in readers.get(array, ())
        if sn.is_reduction() and not is_split(sn)
    ):
        if isinstance(sums, FusedMixOrderReductions):
            continue
        try:
            if scheduler.can_fuse(
                pointwise, sums, can_reorder=True
            ) or scheduler.can_fuse(sums, pointwise, can_reorder=True):
                return True
        finally:
            loops.install()
    return False


def live_nodes(scheduler: Scheduler) -> Iterator[SchedulerNode]:
    """The computed nodes that Inductor still generates. name_to_node keeps
    those without a user as well."""
    for name, node in scheduler.name_to_node.items():
        if (
            name not in V.graph.removed_operations
            and isinstance(node, SchedulerNode)
            and isinstance(node.node, ComputedBuffer)
        ):
            yield node


def full_readers(
    scheduler: Scheduler, backend: HelionScheduling
) -> dict[str, list[SchedulerNode]]:
    """The nodes that read each buffer in full, once per element."""
    if backend.full_readers is None:
        readers: dict[str, list[SchedulerNode]] = {}
        for node in live_nodes(scheduler):
            for read in node.read_writes.reads:
                if isinstance(read, MemoryDep) and read.get_numel() == (
                    V.graph.get_numel(read.name)
                ):
                    readers.setdefault(read.name, []).append(node)
        backend.full_readers = readers
    return backend.full_readers


def split_readers(
    scheduler: Scheduler, backend: HelionScheduling
) -> dict[tuple[Any, MemoryDep], list[SchedulerNode]]:
    """The first kernels of splits that read each input, by their loops."""
    if backend.split_readers is None:
        readers: dict[tuple[Any, MemoryDep], list[SchedulerNode]] = {}
        for node in filter(is_split, live_nodes(scheduler)):
            for read in node.read_writes.reads:
                if isinstance(read, MemoryDep):
                    readers.setdefault((node.group, read), []).append(node)
        backend.split_readers = readers
    return backend.split_readers


def sibling_split_bytes(
    scheduler: Scheduler,
    backend: HelionScheduling,
    pointwise: BaseSchedulerNode,
    reduction: SchedulerNode,
) -> int:
    """Bytes that joining a compatible split saves beyond the output read.

    For y = x * x.sum(-1, keepdim=True), return y, y.sum(0), x.sum(0),
    attaching y to the first sum leaves two split kernels reading y and
    x. Attaching y to its split can share the load of x with x.sum(0):
        tmp0 = in0[tile_y, tile_r, tile_x]
        acc = acc + torch.sum(tmp0, -2)
        tmp2 = tmp0 * tmp1.reshape([tile_y, tile_r, 1])
        out0[tile_y, tile_r, tile_x] = tmp2
        acc1 = acc1 + torch.sum(tmp2, -2)
    Count each such input once, in the reindexed layout. With no sibling
    x.sum(0), the split would have to read x again to compute y. Without
    a pending input, the same credit can decide which split takes the
    producer. For y = x * w, a sibling x.sum(0) can share the load of x
    in y.sum(0)'s tile even when both x and w are graph inputs.
    """
    names = pointwise.get_operation_names() | reduction.get_operation_names()
    return sum(
        scheduler.dep_size_hint(dep)
        for dep in pointwise.read_writes.reads
        if isinstance(dep, MemoryDep)
        and dep not in reduction.read_writes.reads
        and any(
            (other := scheduler.get_fused_node(sn)).group == reduction.group
            and dep in other.read_writes.reads
            and not names & other.ancestors
            and not other.get_operation_names() & reduction.ancestors
            for sn in split_readers(scheduler, backend).get((reduction.group, dep), ())
        )
    )


def splits_sectors(splits: BaseSchedulerNode, x: sympy.Expr, name: str) -> bool:
    """Whether Triton's default for `splits`, over [y, r, x], takes less than a
    32-byte sector of this array at a time.

    On an H100 or B200 that default holds r and cuts [y, x] into at least 64
    programs for each SM, as square as y allows. For fp32 [524288, 64] it has
    blocks [8, 1, 1024], one x:
        for tile_y, tile_x in hl.tile([512, 64], block_size=[8, 1]):
            for tile_r in hl.tile(1024, block_size=1024):
                tmp0 = in0[tile_y, tile_r, tile_x]
    Every element then costs a sector.
    """
    if config.backend != "triton" or config.autotune_effort != "none":
        return False
    device = splits.get_device()
    capability = target_device_capability(device) if device is not None else None
    yx = cast("sympy.Expr", splits.group[1][0])
    if (
        capability is None
        or ("cuda", "sm{}{}".format(*capability))
        not in (TritonReductionHeuristic.PROMOTE_TARGETS or ())
        or not isinstance(yx, sympy.Integer)
        or not isinstance(x, sympy.Integer)
    ):
        return False
    programs = 64 * DeviceProperties.create(device).multi_processor_count
    y = int(yx) // int(x)
    block = int(x) * min(y, math.sqrt(programs)) / programs
    itemsize = V.graph.get_dtype(name).itemsize
    return block * itemsize < 2 * PACKET_BYTES <= x * itemsize


def adds_part_sectors(
    scheduler: Scheduler,
    backend: HelionScheduling,
    pointwise: BaseSchedulerNode,
    splits: BaseSchedulerNode,
    x: sympy.Expr,
) -> bool:
    """Whether `pointwise` costs the default of `splits` more than it saves.

    Take t = a + b, return t, t.sum(0). A pointwise kernel has blocks
    [2, 1024]. The split has one x (splits_sectors()):
        tmp2 = in0[tile_y, tile_r, tile_x] + in1[tile_y, tile_r, tile_x]
        out0[tile_y, tile_r, tile_x] = tmp2
        acc = acc + torch.sum(tmp2, -2)
    With t in a kernel of its own the split reads only t in such pieces: fp32
    [524288, 64] 250 us instead of 1,283 us (B200). So does a second store:
        out1[tile_y, tile_r, tile_x] = (tmp2 * tmp3).to(torch.bfloat16)
    A search finds a wider x and fuses them.

    Not if nobody else needs t, which would add its store. An input that a
    split with these loops reads as well stays there either way, unless t
    needs that split first: x in t = x - x.mean(0). With less than one such
    element for each thread of the GPU the launch costs more: for one input
    0.91x at [4096, 64] and 1.11x at [8192, 64], bf16 and fp32 alike.
    """
    inside = splits.get_operation_names()
    for out in pointwise.get_outputs():
        users = [user for user in out.users if not user.is_weak]
        if any(user.get_name() in inside for user in users) and all(
            isinstance(user.node, SchedulerNode) and user.node.group == splits.group
            for user in users
        ):
            return False
    total = pointwise.group[1][0]
    if not isinstance(total, sympy.Integer):
        return False
    summed = splits.read_writes.buffer_names()
    readers = split_readers(scheduler, backend)
    extra = [
        dep
        for dep in pointwise.read_writes.reads - splits.read_writes.reads
        if isinstance(dep, MemoryDep)
        and not any(
            scheduler.get_fused_node(sn).group == splits.group
            and sn.get_name() not in splits.ancestors
            for sn in readers.get((splits.group, dep), ())
        )
    ] + [
        dep
        for dep in pointwise.read_writes.writes
        if isinstance(dep, MemoryDep)
        and dep.name not in summed
        and not scheduler.can_buffer_be_removed_through_fusion(
            dep.name, pointwise.get_operation_names() | inside
        )
    ]
    count = sum(
        1
        for dep in extra
        if dep.get_numel() == total
        and V.graph.sizevars.statically_known_geq(
            sympy.sympify(V.graph.get_numel(dep.name)), total
        )
        and splits_sectors(splits, x, dep.name)
    )
    if not count:
        return False
    props = DeviceProperties.create(splits.get_device())
    threads = props.max_threads_per_multi_processor
    return (
        threads is not None
        and int(total) * count >= threads * props.multi_processor_count
    )


def reindex_onto_reduction(
    scheduler: Scheduler, node1: BaseSchedulerNode, node2: BaseSchedulerNode
) -> int:
    """With cuda_backend "helion", reindex a pointwise node onto the loops of
    a reduction it shares a buffer with, when both access the buffer once per
    element in different orders, so that the two fuse; the bytes the fusion
    then saves (Scheduler.score_fusion_memory()), or 0 when it declines. The
    scheduler needs the new loops for its dependency check. Restore the
    original loops after that check (HelionScheduling.can_fuse_vertical()),
    keeping the score and the new loops for this pair alone until fuse().

    For channels-last fp32 a and b of shape [32, 128, 64, 64], take
    t = a + b and return t, t.sum((0, 2, 3)). The producer writes t in
    flat order. The first kernel of the split sum reads it in [y, x, r]
    order, at 16384*y + x + 128*r. A flat reindex preserves the order
    and a permutation cannot split a single loop. Without this reindex:

        for tile_x in hl.tile(16777216):
            ...
            out0[tile_x] = tmp2
        for tile_y, tile_x in hl.tile([1024, 128]):
            for tile_r in hl.tile(128):
                tmp0 = in0[tile_y, tile_r, tile_x]
                acc = acc + torch.sum(tmp0, -2)

    Split the flat loop into [y, r, x] in memory order, then permute it
    to [y, x, r]. The producer can now join the split sum. It still stores
    t for the caller, but the sum no longer reads it back:

        for tile_y, tile_x in hl.tile([1024, 128]):
            for tile_r in hl.tile(128):
                tmp0 = in0[tile_y, tile_r, tile_x]
                tmp1 = in1[tile_y, tile_r, tile_x]
                tmp2 = tmp0 + tmp1
                out0[tile_y, tile_r, tile_x] = tmp2
                acc = acc + torch.sum(tmp2, -2)

    Declines unless the pointwise node (or every node of a fused one, all of
    one iteration) and the reduction, a node of its own, access one buffer as
    contiguous C-order layouts of all their loops (memory_order()): a
    pointwise node that writes or reads the buffer once per element in some
    order of its loops, a reduction that reads it once per element. That is
    what makes the reindex a bijection between their iterations. A pointwise
    node that mutates or aliases a buffer keeps its loops too, except for a
    scatter update that reads and writes the very elements the reduction
    reads."""
    backend = split_backend(scheduler, node1, node2)
    if backend is None:
        return 0
    pointwise, reduction = node1, node2
    # For z = x * w + b, q = z * g, the splits of q.sum(0) and
    # (q*x).sum(0) can join each other before either takes z. Retry
    # using a split's loops, not its old score or its saved state:
    #     tmp0 = in0[tile_y, :, tile_x]
    #     tmp1 = tmp0 * w + b
    # instead of storing z in a separate kernel and reading z and x.
    # The scheduler still checks the producer against the whole group.
    #
    # A pending full-size input ties the producer to the node computing it.
    # The mean in y = x - x.mean(0) does not: y waits for 64 numbers, and
    # the splits of (y * y).sum(0) and (y * t).sum(0) can still take it.
    if (
        type(node2) is FusedSchedulerNode
        and not any(
            V.graph.get_numel(dep.name) == pointwise.group[1][0]
            for dep in pointwise.unmet_dependencies
        )
        and all(
            isinstance(pw, SchedulerNode)
            and isinstance(pw.node, ComputedBuffer)
            and type(pw.node.data) is Pointwise
            and (
                pw.get_name() in node2.ancestors
                or not any(
                    isinstance(user.node, BaseSchedulerNode)
                    and user.node.get_name() not in pointwise.get_operation_names()
                    for out in pw.get_outputs()
                    for user in out.users
                )
            )
            for pw in pointwise.get_nodes()
        )
    ):
        reduction = next(
            (
                sn
                for sn in node2.get_nodes()
                if any(
                    (pw, sn) in backend.split_reindexes for pw in pointwise.get_nodes()
                )
            ),
            node2,
        )
    if not isinstance(reduction, SchedulerNode) or reduction._body is None:
        return 0
    if not all(isinstance(sn, SchedulerNode) for sn in pointwise.get_nodes()):
        return 0
    # Only a reduction that depends on the pointwise node (reads its output,
    # directly or through other nodes, whose fusion the scheduler's cycle
    # check then decides) takes it. Two nodes that only read a common input
    # fuse horizontally, which Inductor decides on its own count of their
    # shared data (InductorChoices.can_fuse_horizontal()), 0 here: the
    # reindex would be rolled back.
    if not pointwise.get_operation_names() & reduction.ancestors:
        return 0
    # For an ordinary pointwise producer, reindex only onto the first
    # kernel of a split (Inductor marks it with _split_size). Its chunks
    # give the fused kernel a tile_r loop and a pointwise grid. Without
    # the split, fusing a GELU backward into a sum over y would load both
    # inputs as in0[:, tile_x] and in1[:, tile_x] in one persistent tile,
    # leaving less parallel work than a separate pointwise kernel.
    #
    # A disjoint add can forward its result into a whole reduction, as a
    # full functional output or an update that reads its own store address.
    # For bf16 x[0, z, y], a separate x[tile_x] = tmp and sum(x[:, tile_x], 0)
    # took 27.36 us vs 22.90 us for the update and sum together (B200,
    # Z=2048, Y=10240). Do not extend this to plain overwrites.
    # Match the actual write below, not a shared input. memory_order()
    # proves the store and the reduction read each visit every element once.
    pointwise_store = (
        isinstance(pointwise, SchedulerNode)
        and isinstance(pointwise.node, ComputedBuffer)
        and isinstance(pointwise.node.data, Scatter)
        and pointwise.node.data.scatter_mode is None
    )
    if not (
        isinstance(reduction.node, ComputedBuffer)
        and (reduction.node._split_size is not None or pointwise_store)
    ):
        return 0
    # A pointwise node that reads another pointwise node's output keeps its
    # loops, which that fusion needs. Reindexed onto a split mean's first
    # kernel, the SiLU of a BatchNorm's output y = silu(bn(x)) (y read by the
    # mean) fused with the split instead of with bn, and bn's fp32 output was
    # stored and read back where y alone, in bf16, had been. Once bn and silu
    # are one node, its inputs are the graph's or reductions' and the reindex
    # takes both, when their loops have one size: with
    # config.loop_ordering_after_fusion off, Inductor fuses pointwise nodes
    # of one numel that keep loops of different sizes, and such a group keeps
    # its kernel. A smaller output, 0.1 * x.mean(0), fuses with neither.
    for dep in pointwise.unmet_dependencies:
        # A buffer's defining op is the node that wrote it, never a fused group.
        producer = scheduler.name_to_buf[dep.name].defining_op
        if (
            isinstance(producer, SchedulerNode)
            and not producer.is_reduction()
            and V.graph.get_numel(dep.name) == pointwise.group[1][0]
        ):
            return 0
    snodes = cast("list[SchedulerNode]", pointwise.get_nodes())
    if (pointwise.has_aliasing_or_mutation() and not pointwise_store) or any(
        sn._sizes != snodes[0]._sizes for sn in snodes
    ):
        return 0
    # Keep a masked producer's loops. For t = torch.cat([a, b], 1) with
    # bf16 inputs [32, 64, 64, 128], reindexing for t.sum((0, 1, 2))
    # moves the choice of input into the reduction loop (reshapes omitted):
    #     tmp0 = 4 * tile_y.index + tile_r.index // 64
    #     tmp4 = tmp0 < 64
    #     tmp5 = hl.load(in0, [...], extra_mask=tmp4)
    # CuTe can lose its packet loads there. The separate pointwise kernel
    # keeps the choice independent of tile_x and can load a whole packet:
    #     tmp5 = in0[tile_z, tile_y, tile_x].to(torch.float32)
    # A pad's masked input has the same risk.
    if any(masked_loads(sn) for sn in pointwise.get_nodes()):
        return 0
    body = reduction._body
    red_vars = [*body.iter_vars, *body.reduce_vars]
    red_ranges = body.var_ranges
    total = sympy_product(red_ranges.values())
    pw_sizes = snodes[0]._sizes
    if pw_sizes[1] or not V.graph.sizevars.statically_known_equals(
        sympy_product(pw_sizes[0]), total
    ):
        return 0
    common = sorted(
        pointwise.read_writes.buffer_names() & reduction.read_writes.buffer_names(),
        key=lambda name: (
            -V.graph.sizevars.optimization_hint(
                V.graph.get_buffer(name).get_numel(), fallback=0
            )
        ),
    )
    plan = None
    for name in common:
        if pointwise_store and name not in pointwise.get_buffer_names():
            continue
        # After x.index_put_(), the dependence is on the mutation buffer
        # but the loop body still loads x by its original name.
        read = scheduler.mutation_real_name.get(name, name) if pointwise_store else name
        if pointwise_store and read != name:
            # An in-place update reads the very element it writes. Keep the
            # old schedule for a plain overwrite, or a read at another index.
            assert isinstance(pointwise, SchedulerNode)
            reads = body_indices(pointwise, read, stores=False)
            write = pointwise._body.get_write_expr(name)
            if not reads or any(index != write for index in reads):
                continue
        red_indices = body_indices(reduction, read, stores=False)
        if not red_indices or any(i != red_indices[0] for i in red_indices):
            continue
        red_order = memory_order(red_indices[0], red_vars, red_ranges)
        if red_order is None:
            continue
        for sn in snodes:
            pw_indices = body_indices(sn, name, stores=True)
            if not pw_indices or any(i != pw_indices[0] for i in pw_indices):
                continue
            pw_vars = list(sn._body.iter_vars)
            pw_order = memory_order(pw_indices[0], pw_vars, sn._body.var_ranges)
            if pw_order is not None:
                plan = (name, red_order, pw_vars, pw_order)
                break
        if plan is not None:
            break
    if plan is None:
        return 0
    shared, red_order, pw_vars, pw_order = plan
    original = PointwiseLoops(pointwise)

    def restore() -> int:
        original.install()
        return 0

    # 1. The pointwise loops in the shared buffer's memory order (loops of one
    # element first), so that the flat index of the loops is the element's.
    in_memory_order = [
        *(i for i, v in enumerate(pw_vars) if v not in pw_order),
        *(pw_vars.index(v) for v in pw_order),
    ]
    # 2. The flat index cut into the reduction's dims, in memory order, and
    # 3. those dims permuted into the reduction's loop order.
    red_dims = [red_ranges[v] for v in red_order]
    red_loops = [v for v in red_vars if red_ranges[v] != 1]
    to_reduction = [red_order.index(v) for v in red_loops]
    for sn in snodes:
        if in_memory_order != sorted(in_memory_order):
            sn.apply_new_loop_order(in_memory_order)
        sn.apply_loop_reindexing(red_dims)
        if to_reduction != sorted(to_reduction):
            sn.apply_new_loop_order(to_reduction)
    inner_loop = shared_inner_loop(snodes, shared)
    if inner_loop is None or any(
        transposes_onto(sn, shared, inner_loop) for sn in snodes
    ):
        return restore()
    if not inductor_config.loop_ordering_after_fusion:
        # The reduction's dependencies are normalized then, and the
        # reindexed ones are not (apply_loop_reindexing()), which
        # score_fusion_memory() compares exactly; no loop is reordered
        # later (Scheduler._try_reindex_pointwise_for_reduction() does the
        # same).
        for sn in snodes:
            sn.refresh_dependencies(normalize=True, need_clear_tiling_cache=False)
    if isinstance(pointwise, FusedSchedulerNode):
        pointwise.group = snodes[0].group
        refresh_group_node_dependencies(pointwise)
    score = scheduler.score_fusion_memory(node1, node2)
    if score <= 0:
        return restore()
    ranking = cast("FusionScore", InductorChoices.score_fusion(scheduler, node1, node2))
    sibling = (
        sibling_split_bytes(scheduler, backend, pointwise, reduction)
        if reduction is node2
        else 0
    )
    # For t = x.transpose(1, 2).contiguous() with x of [64, 4, 512, 64], the
    # split of t.sum((0, 1)) cuts the 512 into tiles of 128 rows. With t in it
    # no tile covers what it reads of x:
    #     tmp0 = in0[tile_x.index + 64*((tile_r.index + 128*tile_z.index) % 512)]
    # If it reads nothing else of that size, CuTe goes one element at a time
    # without a search. Let the copy keep its kernel. The split then reads t
    # in packets:
    #     acc = acc + torch.sum(in0[tile_y, tile_r, tile_x], -2)
    # Keep a group of sums together: a sibling x.sum(0) can share the
    # load of x and would otherwise need its own kernel.
    if (
        config.backend == "cute"
        and config.autotune_effort == "none"
        and reduction is node2
        and not sibling
        and red_order[-1] in body.iter_vars
        and reduction.node.get_reduction_type() == "sum"
        and body.op_counts.keys()
        <= {"load", "to_dtype", "reduction", "store_reduction", "output"}
        and all(
            any(
                isinstance(term.args[0], sympy.Add)
                for term in sn._body.indexing_exprs[entry.index_name].atoms(
                    ModularIndexing
                )
            )
            for sn in snodes
            for entry in sn._body.memory_usage[MemoryUsageType.LOAD]
            if entry.buffer_name is not None
            and V.graph.get_numel(entry.buffer_name) == total
        )
    ):
        return restore()
    saved = (
        fusion_savings(pointwise, node2, total) + sibling
        if isinstance(total, sympy.Integer)
        else 0
    )
    x = (
        cast("sympy.Expr", red_ranges[red_order[-1]])
        if red_order[-1] in body.iter_vars
        else None
    )
    if x is not None and adds_part_sectors(scheduler, backend, pointwise, node2, x):
        return restore()
    # A first trial only ranks the pair. By now the splits have joined each
    # other, or the stores have, so the ranking has done its part.
    outer = sum(v in body.iter_vars for v in red_loops)
    reads = split_reads(pointwise.read_writes.reads, outer)
    if reduction is not node2 or isinstance(pointwise, FusedSchedulerNode):
        trial = PointwiseLoops(pointwise)
        original.install()
        # Stores that have joined each other on the way to a sum over a middle
        # dim read whole tiles there, x[tile_y, :, tile_x]. A flat split reads
        # what is broadcast over that dim at an index of its own. That costs
        # CuTe more, but Triton without a search reads such tiles a few
        # values at a time, and the split's rows in full.
        tie = reduction is not node2 or config.backend == "triton"
        takes = compare_split(scheduler, backend, pointwise, node2, reads, x, tie=tie)
        if takes is False and joins_a_sum(scheduler, backend, pointwise):
            return 0
        trial.install()
    backend.split_reindexes[node1, node2] = SplitReindex(
        dataclasses.replace(
            ranking,
            memory_score=ranking.memory_score + sibling,
            node_type_score=1
            if sibling
            and pointwise.unmet_dependencies
            and all(
                not isinstance(user.node, BaseSchedulerNode) or user.node is reduction
                for output in pointwise.get_outputs()
                for user in output.users
            )
            else ranking.node_type_score,
        ),
        original,
        reads,
        x,
        saved,
    )
    return score


# A speculative reindex keeps the original loops and the names of the
# operations reindexed together. Neither holds a scheduler node, so an
# unclaimed entry expires with its node and scheduler.
_UNFUSED_REINDEX: weakref.WeakKeyDictionary[
    SchedulerNode, tuple[frozenset[str], tuple[Any, ...]]
] = weakref.WeakKeyDictionary()


def fused_reindex(node: BaseSchedulerNode) -> None:
    """Forget the loops before the reindex of the nodes of `node` when it
    holds a reduction: they fused as reindexed."""
    if node.is_reduction():
        for sn in node.get_nodes():
            if isinstance(sn, SchedulerNode):
                _UNFUSED_REINDEX.pop(sn, None)


def restore_unfused_reindex(node: BaseSchedulerNode) -> None:
    """Restore a rejected producer's loops if its group is still intact.
    A group that fused with other nodes keeps the loops it fused with.
    Once the kernel is emitted, discard all its saved loop states."""
    nodes = [sn for sn in node.get_nodes() if isinstance(sn, SchedulerNode)]
    entries = [_UNFUSED_REINDEX.pop(sn, None) for sn in nodes]
    if node.is_reduction() or not entries or any(e is None for e in entries):
        return
    names = frozenset(node.get_operation_names())
    if any(entry[0] != names for entry in entries if entry is not None):
        return
    for sn, entry in zip(nodes, entries, strict=True):
        assert entry is not None
        sn.restore_loop_state(entry[1])
    if isinstance(node, FusedSchedulerNode):
        refresh_group_node_dependencies(node)


# Inductor's own mix test can call back into this backend. When comparing
# producer placement we need the answer *before* that same preference,
# for the pair being priced only. Real fusion must always see the veto.
mix_input_probe: ContextVar[tuple[BaseSchedulerNode, BaseSchedulerNode] | None] = (
    ContextVar("mix_input_probe", default=None)
)


def strands_mix_producer(
    inner: BaseSchedulerNode, split: BaseSchedulerNode, numel: sympy.Expr
) -> bool:
    """Would taking the sums now leave more [x, r] traffic than taking a
    pointwise input of the sum over r? Inductor will not add a preceding
    producer to an existing mix. For u = (a + b) * (c + d), v = u * w,
    reducing u and u * z over x, v and v * z over r can give
        out0[tile_y, tile_x] = tmp6 * tmp7
    and then, in the mixed loop, a load of v and a second computation of u.
    Leave v for the sum over r first. The pair can then form with
        tmp8 = tmp6 * tmp7
        tmp9 = torch.sum(tmp8, -1)
        part1 = part1 + torch.sum(tmp6, 1)
    or stay separate if the producer doesn't fit. Unlike score_fusion's
    preference for individual nodes, this check sees the groups at the
    time the scheduler is about to join the sums.
    """
    scheduler = inner.scheduler
    # can_take_terms() probes individual sums. Count the inputs and users
    # of the current groups, not just those of the two subnodes.
    inner = scheduler.get_fused_node(inner)
    split = scheduler.get_fused_node(split)

    def pointwise(sn: BaseSchedulerNode) -> bool:
        return (
            isinstance(sn, SchedulerNode)
            and isinstance(sn.node, ComputedBuffer)
            and isinstance(sn.node.data, Pointwise)
            and sn.node.get_numel() == numel
        )

    producers = {
        scheduler.get_fused_node(sn)
        for dep in inner.unmet_dependencies
        if (sn := scheduler.name_to_buf[dep.name].defining_op) is not None
        and pointwise(sn)
    }
    if not producers or inner.get_buffer_names() & V.graph.no_fuse_buffer_names:
        return False

    def can_join(producer: BaseSchedulerNode, consumer: BaseSchedulerNode) -> bool:
        # Don't price a load we cannot eliminate. A read v[i, r - 1 - j]
        # cannot consume v[i, j] in the producer's tile. A permutation of
        # the loops, however, can line up the accesses on the reorder pass.
        # Scheduler.can_fuse can *apply* that reorder to a pair we haven't
        # chosen yet. Check the limits for this shared edge directly (node
        # count, peak memory and I/O buffers), then the dependencies.
        if not InductorChoices.can_fuse(scheduler, producer, consumer, int(numel)):
            return False
        if scheduler.will_fusion_create_cycle(producer, consumer):
            return False
        if scheduler.can_fuse_vertical(producer, consumer):
            return True
        if not inductor_config.loop_ordering_after_fusion:
            return False
        # Discount just the dependencies that line up after reordering.
        # An unmatched read or an intervening node must still veto fusion.
        writes = {dep.name: dep for dep in producer.read_writes.writes}
        trial = copy.copy(consumer)
        trial.unmet_dependencies = OrderedSet(
            dep
            for dep in consumer.unmet_dependencies
            if dep.name not in writes
            or not scheduler.deps_match_normalized(dep, writes[dep.name])
        )
        return scheduler.can_fuse_vertical(producer, trial)

    def reads(group: BaseSchedulerNode) -> set[str]:
        return {
            dep.name
            for dep in group.read_writes.reads
            if isinstance(dep, MemoryDep) and V.graph.get_numel(dep.name) == numel
        }

    a, b = reads(inner), reads(split)
    # v can feed both the sum and its immediate epilogue, e.g.
    #     tmp10 = tmp8 - tmp9.reshape([tile_y, tile_x, 1])
    # Count that private edge even if the epilogue has not joined yet.
    # We can look one step ahead if either end of the edge is ready:
    # the producer has no dependencies or outputs for the split, or the
    # sum is waiting only for this producer's private outputs. In the
    # latter case the split may still need a different output of the
    # producer, e.g. the unweighted derivative rather than tmp8. A
    # shared, returned input can also stay outside the tile: no need
    # to fuse its producer to avoid the store (preserve_mix_input()).
    epilogue = {
        user.node.get_name(): consumer
        for out in inner.get_outputs()
        for user in out.users
        if isinstance(user.node, SchedulerNode)
        and pointwise(user.node)
        and (consumer := scheduler.get_fused_node(user.node)) is not inner
        and not consumer.get_buffer_names() & V.graph.no_fuse_buffer_names
        and can_join(inner, consumer)
    }
    pending = {dep.name for dep in inner.unmet_dependencies}
    returned = {
        name
        for name in pending & a & b
        if any(
            isinstance(user.node, OutputNode)
            for user in scheduler.name_to_buf[name].users
        )
    }
    for pw in producers:
        if pw.is_reduction() or pw.get_buffer_names() & V.graph.no_fuse_buffer_names:
            continue
        writes = set(pw.get_buffer_names())
        private = writes & (a - b)
        ready = (
            pending <= private
            or (not pw.unmet_dependencies and not writes & b)
            or returned & reads(pw)
        )
        # For t = sin(a), y = t * t.sum(-1, True), returning t along
        # with both sums of y requires the store of t, not the reload:
        #     out0[tile_x] = torch.sin(tmp0)
        #     ...
        #     tmp0 = in0[tile_y, tile_x, :]
        # When the split takes an inner result and all their shared
        # loads come from this ready producer, let it join first. Both
        # sums can then take tmp1 = torch.sin(tmp0) from the same tile.
        shared = returned & writes
        keep = (
            shared
            and not pw.unmet_dependencies
            and (a & b) <= writes
            and inner.get_operation_names() & split.ancestors
            and MixOrderReduction.is_contiguous_node(pw)
        )
        take_input = fusion_savings(
            pw,
            inner,
            numel,
            by_name=True,
            extra_users=epilogue if ready else (),
            forward=private | shared if keep else private,
            private_only=not keep,
        )
        mix = fusion_savings(
            inner, split, numel, by_name=True, common=(a & b) - writes, forward=()
        )
        # A producer and an epilogue can share a load not used by the
        # sum itself. With u = (b + w * x - mean) * inv and an epilogue
        # multiplying the gradient by w, mixing the sums first can leave
        #     out1[tile_y, tile_x] = tmp10  # u in a separate kernel
        # Taking u first can keep it in the tile and use w twice:
        #     tmp3 = tmp2 * tmp0   # w * x
        #     tmp21 = tmp20 * tmp2  # gradient * w
        # Count the best single epilogue, not all possible consumers.
        if (
            epilogue
            and writes & a & b
            and not pw.unmet_dependencies
            and not whole_mix_order_splits(inner)
        ):
            common = reads(pw) - a
            take_input += max(
                fusion_savings(pw, consumer, numel, common=common, forward=())
                for consumer in set(epilogue.values())
            )
        if take_input > mix and can_join(pw, inner):
            return True
    return False


def whole_mix_order_splits(contiguous: BaseSchedulerNode) -> bool:
    xnumel, _ = MixOrderReduction.get_numel_rnumel(contiguous)
    device = contiguous.get_device()
    assert device is not None
    return int(xnumel) % mix_order_split(int(xnumel), device) == 0


def supports_mix_order_tail(
    contiguous: BaseSchedulerNode, *groups: BaseSchedulerNode
) -> bool:
    """Does a mix with a short last split pay, and take these operations?

    Leave divisible splits alone. Otherwise Triton needs a search: at its
    default config, the sums of a bf16 [8191, 8191] over x and over r take
    64.7 us apart and 93.1 us in a mix on a B200. It also needs a kernel for
    the fold, as
        buf3 = workspace_0[...].view(774, 1024).sum(dim=0)
    costs more than the second stage of an ordinary split sum. On CuTe, the
    kernel of the full splits relies on sums in registers across tile_x.
    Require sums in both directions and restrict their results and all
    floating reads to fp16, bf16 and fp32. A product carry, an atomic
    update such as
        hl.atomic_add(out0, [indices], tmp0)
    or a load of an fp8 fragment prevents that schedule. Keep separate
    kernels rather than reread the inputs in the full kernel's loop.
    """
    if whole_mix_order_splits(contiguous):
        return True
    if config.backend != "cute":
        return MIX_ORDER_FINISHES and config.autotune_effort != "none"
    dtypes = (torch.float16, torch.bfloat16, torch.float32)
    for group in groups:
        nodes = group.get_nodes()
        if group.scheduler._any_atomic_add(nodes):
            return False
        for sn in nodes:
            if sn.is_reduction() and not (
                isinstance(sn.node, ComputedBuffer)
                and sn.node.get_reduction_type() == "sum"
                and sn.node.get_dtype() in dtypes
            ):
                return False
            for read in sn.read_writes.reads:
                if isinstance(read, MemoryDep):
                    dtype = V.graph.get_dtype(read.name)
                    if dtype.is_floating_point and dtype not in dtypes:
                        return False
    return True


def holds_reduction_prologue(*groups: BaseSchedulerNode) -> bool:
    """Whether `groups` hold a pointwise node one of their reductions reads, a
    producer fused before it (reindex_onto_reduction()): Inductor's
    mix-order codegen emits every pointwise node of a pair's non-contiguous
    node after the pair's reductions, as their epilogue
    (SIMDScheduling._split_mix_order_reduction_epilogue()); the contiguous
    node's run before them."""
    nodes = [sn for group in groups for sn in group.get_nodes()]
    pointwise = OrderedSet(sn.get_name() for sn in nodes if not sn.is_reduction())
    return any(sn.is_reduction() and pointwise & sn.ancestors for sn in nodes)


def orders_partials(node: BaseSchedulerNode) -> bool:
    """Whether the wrapper can put the values of `node`'s reductions over x in
    their places, as the partials of a mix-order pair. PyTorch 2.16 reduces the
    partials itself, and only gives the result the shape of its buffer
    (kernel.in_buffer_order())."""
    return MIX_ORDER_FINISHES or all(
        isinstance(term.node, ComputedBuffer)
        and static_layout(term.node)
        and partial_is_result(term)
        for term in node.get_nodes()
        if isinstance(term, SchedulerNode) and term.is_reduction()
    )


def static_layout(node: IRNode) -> bool:
    """Whether node's sizes are constants, as HelionKernel's tiles need
    (supports_tiling()), and for a buffer or view, its offset and the strides of
    its dims of more than one element, as its indices do (unsupported()'s
    dynamic_index). An operand that is still a Pointwise, a prologue, has no
    layout yet."""
    exprs = [*node.get_size()]
    if (layout := node.maybe_get_layout()) is not None:
        dims = zip(layout.size, layout.stride, strict=True)
        exprs += [stride for size, stride in dims if size != 1]
        exprs.append(layout.offset)
    return all(isinstance(expr, (int, sympy.Integer)) for expr in exprs)


def storage_offset(node: IRNode) -> int:
    """The storage offset, in elements, of the tensor a kernel receives for
    operand `node`: its layout's offset plus that of the graph input or
    constant it is or views, whose buffer Inductor builds at offset 0 (a
    symbolic one by its hint, which Dynamo does not guard on)."""
    hint = V.graph.sizevars.optimization_hint
    offset = hint(node.get_layout().offset)
    while isinstance(node, (MutableBox, BaseView)):
        node = node.data
    if isinstance(node, InputBuffer):
        name = node.get_name()
        if name in V.graph.constants:  # (a real tensor)
            offset += int(V.graph.constants[name].storage_offset())
        else:
            offset += hint(V.graph.graph_input_storage_offsets.get(name, 0))
    return offset


# These pointwise operations can cost more than a separate pass once
# each operand tile is recomputed for many output tiles.
EXPENSIVE_PROLOGUE_OPS = (
    "erf",
    "exp",
    "exp2",
    "log",
    "tanh",
    "sigmoid",
    "sin",
    "cos",
    "sqrt",
    "rsqrt",
)


def dot_operand_reductions(pw: Pointwise) -> set[str | None]:
    """The reductions feeding a computed operand. None denotes a pointwise input."""
    return {
        buf.get_reduction_type()
        for name in pw.get_read_names()
        if isinstance(buf := V.graph.try_get_buffer(name), ComputedBuffer)
    }


def padded_operand(pw: Pointwise) -> bool:
    # A pad reads a single tensor. A concatenation can read multiple
    # tensors through masks in one K loop.
    return "masked" in pw.inner_fn_opcount().used_ops and len(pw.get_read_names()) == 1


def fuse_repeated_operand(pw: Pointwise, read: MemoryDep, extent: int) -> bool:
    """Use N for a left operand and M for a right operand.

    At N=1024 and K=4096 on GB300, gelu(a) @ b took 53.25 us
    fused and 67.20 us separate at M=8192, but 21.86 us fused and
    12.92 us separate at M=1024 (sustained). Cheap math can repeat
    farther. Don't charge a cast or gather like a dense map of an
    input of the same dtype.
    """
    if extent == 1:
        return True
    ops = pw.inner_fn_opcount().used_ops
    expensive = any(op in ops for op in EXPENSIVE_PROLOGUE_OPS)
    if expensive and extent > 2048:
        return False
    names = pw.get_read_names()
    if len(names) != 1 or ops == OrderedSet(["load"]):
        return True
    name = next(iter(names))
    if V.graph.get_dtype(name) != pw.get_dtype():
        return True
    if not expensive:
        return extent <= 4096
    if len(read.size) != 3:
        return True
    rows, cols, k = map(int, read.size)
    if extent <= 512:
        # With a long K, computing an expensive prologue in every
        # tile can cost more than a separate pass even over a short
        # output axis. Favor skinny products with many independent
        # rows of A (columns of B). At N=512 and K=4096, GELU fused
        # into A lost at M=256 through 4096 and won at M=8192.
        return k <= 512 or max(rows, cols) >= 16 * extent
    # A wide cooperative GEMM can share the transformed tile across
    # 1024 outputs. It needs full clusters and enough independent
    # output tiles to fill the GPU. At N=1024, GELU on the input won
    # for M=8192 and 16384 and lost for M=256, 1024 and 4096.
    return extent % 1024 == 0 and rows * cols >= 32 * 256 * 1024


def realize_dot_operand(operand: IRNode) -> None:
    """Expose a pointwise operand to fusion, also under a reshape or transpose.

    For gelu(a @ b) @ c this gives the scheduler a chance to attach gelu to
    the first dot, where it runs once per element. Inlined into the second
    dot, it would run once per output column tile.

    A plain view of an input has no computation to expose.
    """
    if not isinstance(operand, TensorBox):
        return
    storage = operand.data
    while isinstance(storage, BaseView):
        storage = storage.data
    if not isinstance(storage, StorageBox) or not isinstance(storage.data, Pointwise):
        return
    storage.realize()


def projected_operand(node: BaseSchedulerNode) -> bool:
    """A pending broadcast can fuse only into its consumer. In any other
    kernel several tiles would write each element. Check the current loop
    size since Inductor can roll back a failed fusion trial."""
    return (
        isinstance(node, SchedulerNode)
        and node in _UNFUSED_REINDEX
        and isinstance(node.node, ComputedBuffer)
        and node.group[1][0] != node.node.get_numel()
    )


def reduce_matmul_side_output(
    scheduler: Scheduler, pointwise: BaseSchedulerNode, reduction: BaseSchedulerNode
) -> bool:
    """Whether to break a fusion tie in favor of the row reduction.

    For h = a @ b + r, return h, h.float().square().mean(-1), either pair
    shares a full matrix. When the output does not tile by 128, staging r
    in the dot requires smaller tiles or SIMT loads. Keep the plain store
    and load r when computing the row statistics:

        out0[tile_y, tile_x] = acc.to(torch.bfloat16)
        ...
        tmp0 = in0[tile_x, :].to(torch.float32)
        tmp1 = in_out0[tile_x, :].to(torch.float32)
        tmp2 = tmp0 + tmp1
        in_out0[tile_x, :] = tmp2.to(torch.bfloat16)
        tmp3 = tmp2 * tmp2
        tmp4 = torch.sum(tmp3, -1)

    At M=1008, N=1024 with K=2048 this took 7.1 us vs 13.4 us on GB300
    sustained. At M=1152, N=1024 the dot epilogue won (7.1 us vs 7.4).
    A broadcast bias needs no full-matrix load. Leave it with the dot.

    Limit this to implicit bfloat16 arithmetic. As in Inductor, tmp3
    reads the float32 sum, skipping a bfloat16 rounding step. For fp16,
    tmp2 = 65504 + 32 would store inf but square to a finite value.
    Keep explicit cast boundaries and unequal memory scores unchanged.
    """
    if not (
        inductor_config.cuda_backend == "helion"
        and config.backend == "cute"
        and isinstance(pointwise, SchedulerNode)
        and isinstance(pointwise.node, ComputedBuffer)
        and pointwise.node.get_dtype() == torch.bfloat16
        and not pointwise._body.op_counts["to_dtype"]
        and not pointwise.is_reduction()
        and (device := pointwise.get_device()) is not None
        and device.type == "cuda"
        and isinstance(reduction, SchedulerNode)
        and reduction.is_reduction()
        and isinstance(reduction.node, ComputedBuffer)
        and not reduction.is_native_matmul()
        and len(pointwise.read_writes.writes) == 1
        and pointwise.read_writes.writes == reduction.read_writes.reads
    ):
        return False
    rows, width = reduction.group[1]
    if not (
        isinstance(rows, sympy.Integer)
        and isinstance(width, sympy.Integer)
        and min(rows, width) >= 128
        and (rows % 128 or width % 128)
        and MixOrderReduction.is_contiguous_node(reduction)
    ):
        return False
    (write,) = pointwise.read_writes.writes
    (output,) = pointwise.get_outputs()
    if (
        not isinstance(write, MemoryDep)
        or len(output.users) != 2
        or not any(isinstance(user.node, OutputNode) for user in output.users)
    ):
        return False
    dense = {
        read.name
        for read in pointwise.read_writes.reads
        if isinstance(read, MemoryDep) and read.index == write.index
    }
    return len(dense) >= 2 and any(
        dep.name in dense
        and isinstance(
            producer := scheduler.name_to_buf[dep.name].defining_op, SchedulerNode
        )
        and isinstance(producer.node, ComputedBuffer)
        and producer.is_native_matmul()
        and tuple(producer.get_ranges()[0]) == (rows, width)
        for dep in pointwise.unmet_dependencies
    )


def project_dot_prologue(
    scheduler: Scheduler, producer: SchedulerNode, consumer: BaseSchedulerNode
) -> int:
    """Match a private pointwise operand to the dot's broadcast read.

    relu(a) @ b writes an [M, K] temporary at m*K + k. The dot reads
    it at the same address over [M, N, K]. Expressing the producer in
    those coordinates lets Inductor prove the dependency and remove
    the store. The Helion operand still has just two tile axes:

        tmp = torch.relu(in0[tile_y, tile_r].to(torch.float32))
        acc = torch.addmm(acc, tmp.to(torch.bfloat16), b)

    Where a producer reads a prior GEMM, leave it available to fuse with
    that GEMM's epilogue. Never broadcast a pad. With equal volumes
    ordinary fusion can still use it without repeating it.
    """
    if (
        not isinstance(producer.node, ComputedBuffer)
        or not isinstance(producer.node.data, Pointwise)
        # A copy inserted by lowering for TMA alignment has no source op.
        # Inlining it would turn in0[tile_y, tile_r] back into a misaligned
        # read such as in0[tile_y, tile_r.index + 1].
        or (
            producer.node.get_origin_node() is None
            and producer.node.data.inner_fn_opcount().used_ops == OrderedSet(["load"])
        )
        or "dot" in dot_operand_reductions(producer.node.data)
        or producer.has_aliasing_or_mutation()
        or producer.has_side_effects()
        or padded_operand(producer.node.data)
        or len(producer.read_writes.writes) != 1
    ):
        return 0
    write = next(iter(producer.read_writes.writes))
    if not (
        isinstance(write, MemoryDep)
        and write.mode is None
        and scheduler.can_buffer_be_removed_through_fusion(
            write.name, consumer.get_operation_names()
        )
    ):
        return 0
    reads = [r for r in consumer.unmet_dependencies if r.name == write.name]
    if len(reads) != 1 or not isinstance(reads[0], MemoryDep):
        return 0
    if not consumer.is_reduction():
        # [1, 1] @ [1, N] loses its one-trip K reduction. Its scalar read
        # buf[0] also loses every loop axis. Reintroduce one to emit
        # relu(in0[()]) * in1[tile_x] in the product's pointwise kernel.
        extent = consumer.group[1][0]
        aten = torch.ops.aten
        if not (
            isinstance(extent, (int, sympy.Integer))
            and extent > 1
            and write.index == reads[0].index == 0
            and any(
                origin.target in (aten.mm.default, aten.mm.dtype, aten.addmm.default)
                for sn in consumer.get_nodes()
                if isinstance(sn.node, ComputedBuffer)
                and isinstance(sn.node.data, Pointwise)
                and write.name in sn.used_buffer_names()
                for origin in sn.node.get_origins()
            )
        ):
            return 0
        state = producer.snapshot_loop_state()
        producer.apply_loop_reindexing([sympy.S.One])
        producer.expand_dimension_for_pointwise_node(0, int(extent))
        score = scheduler.score_fusion_memory(producer, consumer)
        if score <= 0:
            producer.restore_loop_state(state)
            return 0
        _UNFUSED_REINDEX.setdefault(
            producer, (frozenset(producer.get_operation_names()), state)
        )
        return score
    if not any(
        sn.is_native_matmul() and write.name in sn.used_buffer_names()
        for sn in consumer.get_nodes()
    ):
        return 0
    read = reads[0]
    used = [v for v in read.var_names if v in read.index.free_symbols]
    if (
        not used
        or read.index.free_symbols - set(used)
        or len(read.var_names) - len(used) > 1
    ):
        return 0
    order = memory_order(read.index, used, read.ranges) or used
    body = producer._body
    original = list(body.iter_vars)
    (store,) = body_indices(producer, write.name, stores=True)
    store_order = memory_order(store, original, body.var_ranges)
    if store_order is None:
        return 0
    dims = [read.ranges[v] for v in order]
    if sympy_product(dims) != producer.group[1][0]:
        return 0
    perm = [order.index(v) if v in order else len(order) for v in read.var_names]
    # For A with N=1 (or B with M=1), the dot has no broadcast axis.
    axis = perm.index(len(order)) if len(order) < len(perm) else None
    extent = int(read.size[axis]) if axis is not None else 1
    if not fuse_repeated_operand(producer.node.data, read, extent):
        return 0

    state = producer.snapshot_loop_state()
    # A contiguous [K, N] buffer can be produced in [N, K] loop order.
    # Reindex the flat offset in storage order before splitting into tiles.
    store_perm = [
        *(i for i, v in enumerate(original) if v not in store_order),
        *(original.index(v) for v in store_order),
    ]
    if store_perm != sorted(store_perm):
        producer.apply_new_loop_order(store_perm)
    producer.apply_loop_reindexing([*dims, sympy.S.One] if axis is not None else dims)
    producer.apply_new_loop_order(perm)
    if axis is not None:
        producer.expand_dimension_for_pointwise_node(axis, extent)
    # A transpose followed by flatten(0, 1) packs batch and head
    # into z. A permutation alone writes (z * M + m) * K + k,
    # whereas the dot reads ((z // H * M + m) * H + z % H) * K + k.
    # Recover the producer's coordinates from that exact read offset,
    # including for other inputs such as a per-head scale.
    body = producer._body
    variables: dict[sympy.Expr, Any] = dict(
        zip(read.var_names, body.iter_vars, strict=True)
    )
    target = sympy_subs(read.index, variables)
    flat = body_indices(producer, write.name, stores=True)[0]
    if flat != target:
        indices = decompose_index(target, dims)
        sub = dict(zip((variables[v] for v in order), indices, strict=True))

        def reindex(expr: sympy.Expr) -> sympy.Expr:
            if expr == flat:
                return target
            mapped = V.graph.sizevars.simplify_with_ranges(
                sympy_subs(expr, sub), body.var_ranges
            )
            return cast(
                "sympy.Expr", mapped.replace(lambda part: part.is_Add, join_dimensions)
            )

        producer.apply_indexing_exprs(
            {key: reindex(expr) for key, expr in body.indexing_exprs.items()}
        )
    producer.refresh_dependencies(
        normalize=not inductor_config.loop_ordering_after_fusion,
        need_clear_tiling_cache=True,
    )
    score = scheduler.score_fusion_memory(producer, consumer)
    if score <= 0:
        producer.restore_loop_state(state)
        return 0
    _UNFUSED_REINDEX.setdefault(
        producer, (frozenset(producer.get_operation_names()), state)
    )
    return score


def search_steps(node: BaseSchedulerNode | None) -> int:
    """How many edges a thread probes in turn for the binary searches of
    `node`: 11 for one bucketize(x, edges) over 1,024 edges."""
    if not isinstance(node, SchedulerNode) or (body := node._body) is None:
        return 0
    if not body.op_counts["bucketize"]:
        return 0
    # ops.bucketize(x, ("arg1_1", get_index("index1"), ...), ...)
    lengths = [
        body.indexing_exprs[n.args[2][1].args[0]]
        for n in body.get_nodes()
        if n.target == "bucketize"
    ]
    return sum(int(length).bit_length() for length in lengths)


def loop_extents(node: BaseSchedulerNode) -> tuple[int, ...]:
    """What a kernel of `node` alone loops over: (rows, r) for a sum over r."""
    hint = V.graph.sizevars.optimization_hint
    return tuple(hint(n) for n in cast("tuple[sympy.Expr, ...]", node.group[1]))


def search_outside_sum(
    scheduler: Scheduler, node1: BaseSchedulerNode, node2: BaseSchedulerNode
) -> bool:
    """Should a binary search keep a kernel of its own beside a sum over r?

    table[bucketize(x, edges)].sum(-1) can fuse as
        i = binary_search(x[tile_x], ...)
        out[tile_x] = torch.sum(table[i, :], -1)
    One kernel saves a launch and a round trip of i through memory. But it
    searches in the grid of the sum: all the lanes that hold r for an x probe
    the edges for that x, and its row waits for them. While the rows fit one
    wave of threads those lanes would be idle. With more rows a kernel of its
    own gives every lane another x:
        out0[tile_x] = binary_search(x[tile_x], ...)
    """
    if (
        inductor_config.cuda_backend != "helion"
        # With bounds checks, keep the search's range in the kernel:
        # table[indices[tile_x], :] instead loses the proof 0 <= i <=
        # len(edges) and fails to compile with Unsupported: check_bounds.
        or inductor_config.assert_indirect_indexing
        or node1.is_reduction() == node2.is_reduction()
    ):
        return False
    group, sums = (node2, node1) if node1.is_reduction() else (node1, node2)
    searches = [sn for sn in group.get_nodes() if search_steps(sn)]
    if (
        not searches
        or (device := group.get_device()) is None
        or device.type != "cuda"
        or not wave_of_threads(device)
    ):
        return False
    apart = (
        default_grid_starves_search
        if config.autotune_effort == "none"
        else row_lanes_repeat_search
    )
    return any(
        apart(scheduler, search, reduction, device)
        for search in searches
        for reduction in sums.get_nodes()
        if reduction.is_reduction()
    )


def steps_before(
    scheduler: Scheduler, search: BaseSchedulerNode, reduction: BaseSchedulerNode
) -> int:
    """The steps of all the searches that `reduction` waits for, `search`
    among them, whichever the scheduler offers to fuse first. The sum of
    z = left[i] + right[j] reads i and j itself, or z if z is stored too, and
    the search for j may read i."""
    pointwise = OrderedSet([search])
    pending = [search, reduction]
    while pending:
        for dep in pending.pop().read_writes.reads:
            if dep.name not in scheduler.name_to_buf:
                continue
            producer = scheduler.name_to_buf[dep.name].defining_op
            if (
                isinstance(producer, SchedulerNode)
                and not producer.is_reduction()
                and producer not in pointwise
            ):
                pointwise.add(producer)
                pending.append(producer)
    return sum(map(search_steps, pointwise))


def long_rows_idle_sms(rows: int, r: int, device: torch.device) -> bool:
    """Does a sum over rows of 4,096 elements or more, at most a block for each,
    leave more than half of the SMs idle? A full sum has rows of 8,192, so the
    mean of table[bucketize(x, edges)] over 65,536 elements runs on 8 SMs. For
    255 edges a B200 takes 9.5 us with the search inside, tuned for Triton, and
    6.7 us with the search on all SMs first."""
    sms = DeviceProperties.create(device).multi_processor_count
    return r >= 4096 and 2 * rows < sms


def row_loads(
    nodes: Iterable[BaseSchedulerNode], rows: int
) -> list[tuple[int, bool]]:
    """What `nodes` load for each of `rows`, tensor by tensor: the bytes, and
    whether packets of 16 bytes can load them. A sum of 128 fp32 elements of
    table[i[tile_x], :] loads (8, False) and (512, True).

    table[i, ::2] is read at 128*indirect0 + 2*d1, no packet. Nor is there one
    if its rows are 130 elements apart, or start 1 past a packet:
    130*indirect0 + d1 + 1. An indirect load counts dep.size, the rows that it
    picks, not dep.get_numel(), which is all of `table`."""
    count = V.graph.sizevars.optimization_hint
    loads = []
    for dep in OrderedSet(dep for node in nodes for dep in node.read_writes.reads):
        if not isinstance(dep, MemoryDep) or not dep.var_names:
            continue
        itemsize = V.graph.get_buffer(dep.name).get_dtype().itemsize
        nbytes = math.prod(map(count, dep.size)) // rows * itemsize
        steps = dict(dep.index.as_coefficients_dict())
        packets = steps.pop(dep.var_names[-1], 0) == 1 and all(
            itemsize * step % 16 == 0 for step in (nbytes // itemsize, *steps.values())
        )
        loads.append((nbytes, packets))
    return loads


def row_lanes_repeat_search(
    scheduler: Scheduler,
    search: BaseSchedulerNode,
    reduction: BaseSchedulerNode,
    device: torch.device,
) -> bool:
    """search_outside_sum() for a tuned sum that waits for its searches.

    One search for each row: tuning gives a lane 64 bytes of it, so 8 lanes
    hold 128 fp32 elements. On a B200, for the RMS norm of
        left[bucketize(a, edges)] + right[bucketize(b, bins)]
    added to that of another row, with 14 + 12 probes, tuned for CuTe,
        32,768 rows (one wave) take 10.8 us in one kernel, 11.4 in two;
        1,048,576 rows take 204 us in one kernel, 159 in two.

    The traffic of the rows hides a few probes, fewer if no packet of 16 bytes
    loads them and a lane takes 32 bytes one element at a time. For table[i, :]
    minus its mean, 1,048,576 rows, in one kernel and in two:
        r = 100: 5 probes 67.1 and 71.7 us, 12 probes 104.7 and 87.8,
        r = 127: 3 probes 86.0 and 86.5 us, 5 probes 94.7 and 86.4,
        r = 40: 12 probes 59.5 and 49.8 us.
    With more probes a few rows gain up to 9% in one kernel (17 probes and
    r = 128: 134 and 145 us), most lose. A row that one lane holds is searched
    once either way.

    A search that picks a row from each of several tables may take more, a probe
    for every 32 bytes that a lane loads: 12 in front of sums over rows of 128
    from 4 tables take 113 us in one kernel and 112 in two.
    """
    rows, r = loop_extents(reduction)
    queries = loop_extents(search)[0]
    if search.get_name() not in reduction.ancestors:
        return False
    if queries == rows * r:
        return long_rows_idle_sms(rows, r, device)
    if queries != rows:
        return False
    readers = OrderedSet(
        user.node
        for output in search.get_outputs()
        for user in output.users
        if isinstance(user.node, SchedulerNode)
    )
    row, packets = max(row_loads([reduction], rows), default=(0, False))
    lanes = math.ceil(row / (64 if packets else 32))
    if lanes <= 1 or rows * lanes <= wave_of_threads(device):
        return False
    loaded = sum(nbytes for nbytes, _ in row_loads(readers, rows))
    hidden = max(7 if packets else 3, loaded // lanes // 32)
    return steps_before(scheduler, search, reduction) > hidden


def default_grid_starves_search(
    scheduler: Scheduler,
    search: BaseSchedulerNode,
    reduction: BaseSchedulerNode,
    device: torch.device,
) -> bool:
    """search_outside_sum() without tuning, where the sum's default grid runs
    the search.

    Triton's gives 128 lanes 4,096 elements, or one longer row. Several lanes
    then repeat the search for a row of 48, and a full sum leaves most SMs
    idle. On a B200 the LayerNorm of table[bucketize(x, edges)] over 1,048,576
    rows and 2,048 edges takes 92 us in one kernel and 66 in two for rows of
    48, 455 and 179 for rows of 33. Always take two.

    CuTe's gives at best a warp to each of 32 rows, sometimes 16 lanes to all.
    Two kinds of search do well in it, both with one for each element: after a
    sum, as in bucketize(x.softmax(-1), edges), and before a large sum, with
    two waves of searches, a block for each SM and no more than 10 probes. The
    chunks of a longer sum do worse, as in table[bucketize(x, edges)].sum(0):
    for x of [65536, 64] 73.5 us in one kernel, 43.5 in two.
    """
    if config.backend != "cute":
        return True
    rows, r = loop_extents(reduction)
    queries = loop_extents(search)[0]
    if queries == rows:
        return True
    if reduction.get_name() in search.ancestors:
        return False
    if search.get_name() not in reduction.ancestors:
        return True
    sms = DeviceProperties.create(device).multi_processor_count
    chunk = any(
        user.node.is_reduction() and loop_extents(user.node)[0] < rows
        for output in reduction.get_outputs()
        for user in output.users
        if isinstance(user.node, SchedulerNode)
    )
    return (
        chunk
        or steps_before(scheduler, search, reduction) > 10
        or rows < 32 * sms
        or queries < 2 * wave_of_threads(device)
    )


def masked_loads(sn: BaseSchedulerNode) -> int:
    """How many masked subblocks (ops.masked(): a cat's parts, a pad's
    source) the body of pointwise node `sn` has; 0 for any other node."""
    if not (isinstance(sn, SchedulerNode) and sn._body is not None):
        return 0
    return 0 if sn.is_reduction() else len(sn._body.subblocks)


# The comparisons of an Inductor loop body (its op_counts).
COMPARISONS = ("lt", "le", "gt", "ge", "eq", "ne")


def segments_masked_parts(node: BaseSchedulerNode) -> bool:
    """Whether `node` is a pointwise node, or a group of them, with one
    member that loads under a mask (masked_loads()), computing one cat
    whose parts are all it loads under a mask: 2 to RDIM_SEGMENTS_MAX equal
    parts of RDIM_SEGMENT_MIN or more elements along one dim, a masked
    subblock each (Inductor's pointwise_cat()), which the kernel of `node`
    emits as segments of that dim whose loads carry no mask
    (HelionKernel.pointwise_segments()). That kernel cuts an axis at every
    comparison of an index with an integer in any member
    (HelionKernel.note_predicate()), and gets no segments when another
    comparison cuts a second axis, when two cats cut theirs where the cuts
    leave unequal segments, or when the cat is read through a gather. So the
    cat's own masks, a >= and a < per part as pointwise_cat() builds them,
    must be all the members compare, and none may index indirectly: z =
    torch.where(w < 4608, cat, 0) over a W index w fuses as before, in the
    cat's node or beside it. The count is deliberately conservative: a
    comparison of values (a ReLU backward's <=) keeps the veto off as well,
    and its cat fuses as before. A pad, a cat of unequal parts and other
    masked loads keep their masks in a kernel of their own too."""
    members = node.get_nodes()
    if any(sn.is_reduction() for sn in members):
        # A group that holds a reduction is no pointwise kernel: whether its
        # cat fuses into a reduction that loops is masked_into_looped_split()'s
        # call.
        return False
    cats = [sn for sn in members if masked_loads(sn)]
    if len(cats) != 1:
        return False
    (sn,) = cats
    masked = masked_loads(sn)
    bodies = [m._body for m in members if isinstance(m, SchedulerNode)]
    if (
        len(bodies) != len(members)
        or sn.node is None
        or any(body is None or body.indirect_vars for body in bodies)
        or sum(body.op_counts[op] for body in bodies if body for op in COMPARISONS)
        != 2 * masked
    ):
        return False
    origins = [
        origin
        for origin in sn.node.get_origins()
        if origin.target is torch.ops.aten.cat.default
    ]
    if len(origins) != 1:
        return False
    cat = origins[0]
    parts = cast("list[torch.fx.Node]", cat.args[0])
    # A post-grad pass may pass dim as a keyword (normalization_aten_pass).
    dim = cast("int", cat.args[1] if len(cat.args) > 1 else cat.kwargs.get("dim", 0))
    # A symbolic size (a SymInt, which does not hash) is no length: a dynamic
    # cat fails "TypeError: unhashable type: non-nested SymInt" without this,
    # rather than "Unsupported: dynamic_shape".
    sizes = OrderedSet(
        size if isinstance(size := part.meta["val"].shape[dim], int) else None
        for part in parts
    )
    return (
        masked == len(parts)
        and 2 <= len(parts) <= RDIM_SEGMENTS_MAX
        and len(sizes) == 1
        and isinstance(size := next(iter(sizes)), int)
        and size >= RDIM_SEGMENT_MIN
    )


def looped_split_first_kernel(node: BaseSchedulerNode) -> bool:
    """Whether `node` holds the first kernel of a split reduction (Inductor's
    _split_size) whose chunks are longer than UNROLLED_RDIM_MAX values. Such
    a kernel keeps Triton's rule (HelionChoices.should_use_persistent_reduction()),
    under which it loops over chunks that long whatever its reduction hint.
    The rule loops over shorter chunks too for a hint other than INNER (past
    64 values): those first kernels are not held here."""
    return any(
        isinstance(sn, SchedulerNode)
        and isinstance(sn.node, ComputedBuffer)
        and sn.node._split_size is not None
        and V.graph.sizevars.statically_known_gt(
            sympy_product(sn.node.get_reduction_size()), UNROLLED_RDIM_MAX
        )
        for sn in node.get_nodes()
    )


def reads_long_runs(node: BaseSchedulerNode) -> bool:
    """Whether `node` holds reductions whose kernel reads their runs as a
    tile, runs of more than UNROLLED_RDIM_MAX values that it reads in a loop
    or in a block Helion rolls, as a looped split's first kernel reads its
    chunks: HelionKernel.rdim_runs(), asked of the kernel of the nodes of
    `node` (a kernel with an argmax reads the flat rdim). Not a Welford's,
    whose runs HelionKernel.rdim_runs() takes only to unroll them in a
    persistent kernel without masked parts, which loops over no run."""
    if not node.is_reduction() or isinstance(node, FusedMixOrderReductions):
        return False
    if any(
        isinstance(sn, SchedulerNode)
        and cast("ComputedBuffer", sn.node).get_reduction_type() == "welford_reduce"
        for sn in node.get_nodes()
    ):
        return False
    # masked_into_looped_split() asks on a CUDA device with cuda_backend
    # "helion": HelionScheduling, a SIMD backend, whose group is the node's
    # numel and reduction numel.
    scheduling = cast(
        "SIMDScheduling", V.graph.scheduler.get_backend(node.get_device())
    )
    numel, rnumel = cast("tuple[sympy.Expr, sympy.Expr]", node.group[1])
    node_schedule = scheduling.generate_node_schedule(node.get_nodes(), numel, rnumel)
    features = SIMDKernelFeatures(node_schedule, numel, rnumel)
    runs = HelionKernel.rdim_runs(features)
    return runs is not None and runs[1] > UNROLLED_RDIM_MAX


def reduction_beside_parts_kept_whole(
    node1: BaseSchedulerNode, node2: BaseSchedulerNode
) -> bool:
    """Whether fusing node1 and node2 puts another reduction into the kernel of
    a BatchNorm over a cat of channels that HelionChoices.parts_stay_persistent()
    kept as one kernel (kept_whole()). The lowering gave up the layout split for
    one persistent block, which HelionScheduling.rolls_factory_rdim() holds only
    while the kernel's sums add 16-bit values (HelionKernel.rdim_sums_exact).
    With the sum of squares of the same cat beside it,

        x = torch.cat([a, b], 1)  # bf16 [4, 64 + 32, 56, 56]
        return F.batch_norm(x, m, v, w, b, True), x.float().square().sum((0, 2, 3))

    the one kernel would add float32 squares too and loop over every part
    behind its mask (for tile_r in hl.tile(12544): ...), the form that took
    25.4 us where the block took 4.27; the sum takes a kernel of its own."""

    def marked(node: BaseSchedulerNode) -> bool:
        return any(
            isinstance(snode, SchedulerNode) and kept_whole(snode)
            for snode in node.get_nodes()
        )

    def other_reduction(node: BaseSchedulerNode) -> bool:
        return any(
            snode.is_reduction()
            and not (isinstance(snode, SchedulerNode) and kept_whole(snode))
            for snode in node.get_nodes()
        )

    return (marked(node1) and other_reduction(node2)) or (
        marked(node2) and other_reduction(node1)
    )


def masked_into_looped_split(
    node1: BaseSchedulerNode, node2: BaseSchedulerNode
) -> bool:
    """Whether fusing node1 and node2 puts the cat of equal parts a pointwise
    node computes under masks (segments_masked_parts()) into a reduction
    kernel that loops over chunks or runs of more than UNROLLED_RDIM_MAX
    values, a split's first kernel (looped_split_first_kernel()) or a
    reduction over runs (reads_long_runs()). The pointwise kernel emits a
    cat's equal parts as segments of their axis, whose loads carry no mask
    and serve every part (HelionScheduling.with_pointwise_segments()); the loop
    evaluates each part's masked loads per element, and each part's own:
    sum_9680481803dd's GLU backward, the cat of two [4, 64, 95696] halves
    computed from three inputs and its sum over N and W, took 100.9 us in one
    kernel over 512 runs of 95696, against 40.3 us for the cat's kernel and
    11.0 us for the split's first kernel reading its output (GB300). A
    persistent first kernel, of chunks of up to UNROLLED_RDIM_MAX, emits the
    parts as segments too: sum_456bcf55ec29's cat of two [4, 1024, 372]
    halves stays in its split's first kernel. A reduction over runs reads
    them the same way: the GLU backward of sum_39ea00f83135, the cat of two
    [4, 256, 5802] halves and its sum over N and W, took 29.1 us with the cat
    in the kernel that reads the 4 runs of 5802 of each channel as a tile,
    where the layout split's first kernel had taken 24.06 us with it. A
    pad's source, or a cat of unequal parts, keeps its masked loads in a
    kernel of its own as well, and fuses: the loop then saves the pass that
    reads its output back. (A looped kernel's segment loops,
    HelionKernel.pointwise_segments(), take no rdim that an index divides or
    that the kernel reads as runs, as the chunks and runs above are; the
    veto does not ask for them.)"""
    # HelionChoices handles every compile once helion.inductor is imported:
    # stock Inductor keeps its fusion.
    device = node1.get_device()
    if not (
        device is not None
        and device.type == "cuda"
        and inductor_config.cuda_backend == "helion"
    ):
        return False
    return any(
        segments_masked_parts(pointwise)
        and (looped_split_first_kernel(reduction) or reads_long_runs(reduction))
        for pointwise, reduction in ((node1, node2), (node2, node1))
    )


# The aten reductions of a post-grad graph (reads_reduction()).
REDUCTIONS_OF_GRAPH = OrderedSet(
    [
        *RUN_REDUCTIONS,
        torch.ops.aten.var,
        torch.ops.aten.var_mean,
        torch.ops.aten.std,
        torch.ops.aten.std_mean,
        torch.ops.aten.max,
        torch.ops.aten.min,
        torch.ops.aten.argmax,
        torch.ops.aten.argmin,
        torch.ops.aten.logsumexp,
        torch.ops.prims.var,
    ]
)
# The FX nodes reads_reduction() looks through before it gives up (and
# answers yes).
READS_REDUCTION_NODES = 64


def reads_reduction(node: torch.fx.Node) -> bool:
    """Whether FX node `node` computes on the result of a reduction: one
    among the nodes its inputs are computed from, followed through up to
    READS_REDUCTION_NODES nodes (a graph that has more counts as one that
    does)."""
    seen: OrderedSet[torch.fx.Node] = OrderedSet()
    stack = list(node.all_input_nodes)
    while stack:
        current = stack.pop()
        if current in seen or current.op != "call_function":
            continue
        if len(seen) >= READS_REDUCTION_NODES:
            # Past the cap, as 80 ops (x * 1.0001 + 0.5, 40 times) before
            # x.sum((0, 2)) of [4, 1024, 512]: counted as reading one, the
            # sum takes the layout split's two kernels, where the walk to its
            # end would find none and read the runs as a tile in one kernel.
            return True
        seen.add(current)
        target = current.target
        if (
            isinstance(target, torch._ops.OpOverload)
            and target.overloadpacket in REDUCTIONS_OF_GRAPH
        ):
            return True
        stack.extend(current.all_input_nodes)
    return False


# The FX users normalized_by() follows from a reduction before it gives up
# (and answers no): the normalization reads the statistics a few nodes after
# them (getitem, a broadcast, rsqrt(var + eps)).
NORMALIZED_BY_NODES = 16
# The most nodes normalize_region() takes in. One BatchNorm backward's
# region (its two sums, a ReLU mask, the mean's subtraction, the scales and
# dx) holds about 30; a whole-model graph adds what g is computed from (a
# ResNet's residual stream, about 3 nodes a block above it) and, where the
# input gradients of several BatchNorms are added (a pre-activation ResNet's
# identity adds), their backwards as well.
REGION_NODES = 4096
# The FX node meta key under which normalize_region() keeps a sum's region,
# which each sum of the region shares.
NORMALIZE_REGION = "helion_normalize_region"


# The dtype conversions input_sources() looks through: a bf16 BatchNorm's
# var_mean reads x converted to float32, and its normalization reads x itself,
# sub(arg0_1, getitem_1), whose promotion converts it.
CONVERSIONS = OrderedSet(
    [torch.ops.prims.convert_element_type.default, torch.ops.aten._to_copy.default]
)


def input_sources(node: torch.fx.Node) -> list[torch.fx.Node]:
    """FX node `node`'s input, then the value each conversion converts."""
    sources = node.all_input_nodes[:1]
    while sources and sources[-1].target in CONVERSIONS and sources[-1].all_input_nodes:
        sources.append(sources[-1].all_input_nodes[0])
    return sources


def normalized_by(node: torch.fx.Node) -> bool:
    """Whether the input of FX node `node`, a var_mean, is read again by a
    node that reads `node`'s outputs too, among the first NORMALIZED_BY_NODES
    nodes computed from them: the normalization of a BatchNorm or LayerNorm,
    (x - mean) * rsqrt(var + eps), which reads the rdim again after its
    statistics and makes their kernel persistent under the CuTe backend
    (PERSISTENT_WELFORD_RDIM, rereads_rdim()). The input counts before its
    dtype conversions as well (input_sources()). The graph's output, which
    may return the input beside its statistics, computes nothing from them."""
    sources = input_sources(node)
    computed: OrderedSet[torch.fx.Node] = OrderedSet()
    queue = list(node.users)
    while queue and len(computed) < NORMALIZED_BY_NODES:
        current = queue.pop(0)
        if current in computed or current.op == "output":
            continue
        computed.add(current)
        queue.extend(current.users)
    return any(
        user is not node and user in computed
        for source in sources
        for user in source.users
    )


def gradient_sum_of_normalize(node: torch.fx.Node) -> bool:
    """Whether FX node `node` is a sum over dims that its result normalizes
    again: a node of the input's size, among the first NORMALIZED_BY_NODES
    computed from the sum (breadth first, the graph's output left out),
    combines it with a value computed within a few pointwise steps
    (operand_sweep()) from a value of that size the sum adds up, as the
    input gradient of a BatchNorm or LayerNorm in training does with its two
    sums, sum(g) and sum(g * (x - mean)):

        dx = (g - sum(g) / n - (x - mean) * sum(g * (x - mean)) * rstd**2 / n) * w * rstd

    Its one kernel reads g and x again after the sums, as a BatchNorm's
    normalize reads x again after its statistics (normalized_by())."""
    numels = sum_numels(node) if is_sum(node) else None
    if numels is None:
        return False
    numel = numels[0]
    operands = operand_sweep(node.all_input_nodes[0], OrderedSet())
    full_operands = OrderedSet(n for n in operands if full_size(n, numel))
    computed: OrderedSet[torch.fx.Node] = OrderedSet()
    queue = list(node.users)
    while queue and len(computed) < NORMALIZED_BY_NODES:
        current = queue.pop(0)
        if current in computed or current.op == "output":
            continue
        computed.add(current)
        queue.extend(current.users)
    for current in computed:
        if not full_size(current, numel):
            continue
        others = [n for n in current.all_input_nodes if n not in computed]
        if any(operand_sweep(other, computed) & full_operands for other in others):
            return True
    return False


def full_size(node: torch.fx.Node, numel: int) -> bool:
    """Whether FX node `node` is a tensor of `numel` elements, its size
    static (a symbolic one would take a guard to compare)."""
    value = node.meta.get("val")
    return (
        isinstance(value, torch.Tensor)
        and isinstance(value.numel(), int)
        and value.numel() == numel
    )


def gradient_sums_stay_whole(node: torch.fx.Node) -> bool:
    """Whether FX node `node` is a sum of a BatchNorm's input gradient (or a
    sibling sum reducing the same pre-conversion tensor over the same dims)
    that keeps its one kernel on 16-bit values: its region
    (normalize_region()) reads 16-bit values (sums_16bit_reads()), and one of
    the region's sums of as many values into as many outputs as `node` is a
    gradient sum of a normalize (gradient_sum_of_normalize()). Every such sum
    of the region, the region being the same from each of its sums, answers
    alike: the backward's sums and their sibling sums keep one kernel or take
    the layout split together."""
    key = sum_numels(node) if is_sum(node) else None
    if key is None:
        return False
    region = normalize_region(node)
    if region is None or not sums_16bit_reads(node, region):
        return False
    if key not in region.normalizes:
        region.normalizes[key] = any(
            gradient_sum_of_normalize(other)
            for other in region.nodes
            if is_sum(other) and sum_numels(other) == key
        )
    return region.normalizes[key]


def is_sum(node: torch.fx.Node) -> bool:
    """Whether FX node `node` is an aten.sum of a tensor."""
    return (
        isinstance(node.target, torch._ops.OpOverload)
        and node.target.overloadpacket is torch.ops.aten.sum
        and bool(node.all_input_nodes)
    )


def sum_numels(node: torch.fx.Node) -> tuple[int, int] | None:
    """The numels of FX node `node`'s input and of its result, or None
    unless both are static."""
    value, result = node.all_input_nodes[0].meta.get("val"), node.meta.get("val")
    if isinstance(value, torch.Tensor) and isinstance(result, torch.Tensor):
        numels = value.numel(), result.numel()
        if all(isinstance(numel, int) for numel in numels):
            return numels
    return None


def in_region(node: torch.fx.Node) -> bool:
    """Whether FX node `node` can join a region (normalize_region()): a
    pointwise op or one of NORMALIZE_VIEW_OPS, which a kernel computes from
    what it reads, or a sum."""
    target = node.target
    return node.op == "call_function" and (
        target in NORMALIZE_VIEW_OPS
        or (
            isinstance(target, torch._ops.OpOverload)
            and (
                torch.Tag.pointwise in target.tags
                or target.overloadpacket is torch.ops.aten.sum
            )
        )
    )


@dataclasses.dataclass
class NormalizeRegion:
    """A region of sums (normalize_region()) and what it reads."""

    nodes: OrderedSet[torch.fx.Node]
    # Whether a cat or a pad is among the tensors it reads.
    masked_parts: bool
    # The dtypes of the floating tensors of static size it reads, by numel.
    read_dtypes: dict[int, OrderedSet[torch.dtype]]
    # gradient_sums_stay_whole()'s answers, by sum_numels().
    normalizes: dict[tuple[int, int], bool]


def sum_reduced_dims(node: torch.fx.Node) -> frozenset[int] | None:
    """The canonical non-negative dims FX node `node`, an aten.sum, reduces,
    or None unless its input tensor rank and reduced dims are static ints."""
    assert callable(node.target)
    normalized = normalize_function(
        node.target, node.args, node.kwargs, normalize_to_only_use_kwargs=True
    )
    if normalized is None:
        return None
    inp = normalized.kwargs.get("input")
    if not isinstance(inp, torch.fx.Node) or not isinstance(
        value := inp.meta.get("val"), torch.Tensor
    ):
        return None
    ndim = value.ndim
    dims = normalized.kwargs.get("dim")
    if isinstance(dims, int):
        dims = [dims]
    if dims is None:
        return frozenset(range(ndim))
    if not isinstance(dims, (list, tuple)):
        return None
    if not dims:
        return frozenset(range(ndim))
    if ndim == 0 or not all(isinstance(d, int) for d in dims):
        return None
    return frozenset(d % ndim for d in dims)


def sibling_sums(node: torch.fx.Node) -> list[torch.fx.Node]:
    """Other aten.sum nodes reducing the same pre-conversion tensor
    (input_sources()[-1]) over the same dims (sum_reduced_dims()): e.g. a
    bfloat16 sum of a ReLU backward's output alongside a BatchNorm backward's
    float32 sum of that same output. Walking forward only through CONVERSIONS
    keeps the relation symmetric — two sums match iff they share
    (input_sources()[-1], sum_reduced_dims()) — without pulling in unrelated
    users such as a ResNet residual add."""
    dims = sum_reduced_dims(node)
    sources = input_sources(node)
    if dims is None or not sources:
        return []
    source = sources[-1]
    seen: OrderedSet[torch.fx.Node] = OrderedSet()
    pending = [source]
    siblings: list[torch.fx.Node] = []
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        for user in current.users:
            if user.target in CONVERSIONS:
                pending.append(user)
            elif (
                user is not node
                and is_sum(user)
                and input_sources(user)[-1] is source
                and sum_reduced_dims(user) == dims
            ):
                siblings.append(user)
    return siblings


def normalize_region(node: torch.fx.Node) -> NormalizeRegion | None:
    """The region of FX node `node`, a sum, or None past REGION_NODES nodes:
    the nodes that can join it (in_region()) reached from `node` through
    their operands, through the users of the nodes computed from a sum, and
    through sibling sums reducing the same pre-conversion tensor over the same
    dims (sibling_sums()). It holds the sums, what they add up and is computed
    from (g and x of a BatchNorm backward, and what g is computed from), and
    what is computed from them (dx, which combines a backward's two sums); a
    user of g that computes nothing from a sum, such as a ResNet's shortcut
    add, stays out. Graph inputs and the outputs of other ops (a convolution's,
    a getitem's, a cat's) are what it reads.

    The region is the same from each of its sums: a path between two sums
    runs through nodes computed from a sum (and backwards through their
    operands) or between sibling sums sharing (input_sources()[-1],
    sum_reduced_dims()), both symmetric, so each sum reaches the other. The
    region is kept in each sum's meta (NORMALIZE_REGION), and a region past
    the cap is past it from each of its sums."""
    if NORMALIZE_REGION in node.meta:
        return node.meta[NORMALIZE_REGION]
    found: OrderedSet[torch.fx.Node] = OrderedSet()
    computed: OrderedSet[torch.fx.Node] = OrderedSet()
    queue: list[tuple[torch.fx.Node, bool]] = [(node, True)]
    complete = True
    while queue:
        current, from_sum = queue.pop()
        if not in_region(current):
            continue
        if current not in found:
            if len(found) == REGION_NODES:
                complete = False
                break
            found.add(current)
            queue.extend((operand, False) for operand in current.all_input_nodes)
        if (from_sum or is_sum(current)) and current not in computed:
            # Computed from a sum: what it computes joins the region too, as do
            # sibling sums over the same pre-conversion tensor and dims.
            computed.add(current)
            queue.extend((user, True) for user in current.users)
            if is_sum(current):
                queue.extend((sibling, True) for sibling in sibling_sums(current))
    region = None
    if complete:
        reads = OrderedSet(
            operand
            for current in found
            for operand in current.all_input_nodes
            if operand not in found
        )
        read_dtypes: dict[int, OrderedSet[torch.dtype]] = {}
        for read in reads:
            value = read.meta.get("val")
            if isinstance(value, torch.Tensor) and value.is_floating_point():
                numel = value.numel()
                # A read of symbolic size is no full-size read of a static sum.
                if isinstance(numel, int):
                    read_dtypes.setdefault(numel, OrderedSet()).add(value.dtype)
        region = NormalizeRegion(
            found,
            any(read.target in MASKED_PART_OPS for read in reads),
            read_dtypes,
            {},
        )
    for current in found:
        if is_sum(current):
            current.meta[NORMALIZE_REGION] = region
    return region


def sums_16bit_reads(
    node: torch.fx.Node, region: NormalizeRegion | None = None
) -> bool:
    """Whether the full-size tensors that `region`, FX node `node`'s
    (normalize_region()) if None, reads are float16 or bfloat16, none of
    them a cat or a pad: the tensors of the input size of `node`, a sum,
    that the region reads, g and x of a BatchNorm's input gradient, the same
    for both of its sums. Its one kernel sums them in float32 as accurately
    as stock Inductor's kernel does; float64 values keep the layout split (a
    float64 BatchNorm backward over [32, 512, 16, 16] had dx's "offset"
    error at 1.96 float64 spacings as one kernel, against stock's 0.31 and
    the split's 0.34; H100, sweep_variants.py), and float32 values keep it
    too, where the sweep found the one kernel as accurate as the split but
    not everywhere as stock. A cat or a pad among the reads (a BatchNorm
    over DenseNet's cat of channels) is read behind its masks, in every
    part, where the layout split reads each part's runs as views
    (parts_stay_persistent())."""
    if region is None:
        region = normalize_region(node)
    numels = sum_numels(node)
    if region is None or region.masked_parts or numels is None:
        return False
    dtypes = region.read_dtypes.get(numels[0], OrderedSet())
    return bool(dtypes) and all(
        dtype in (torch.float16, torch.bfloat16) for dtype in dtypes
    )


def operand_sweep(
    start: torch.fx.Node, stop: OrderedSet[torch.fx.Node]
) -> OrderedSet[torch.fx.Node]:
    """`start` and the values it is computed from by pointwise ops, views and
    conversions (computed_in_kernel()), breadth first through at most
    NORMALIZED_BY_NODES nodes, not entering `stop`: what one sweep of a
    kernel over `start`'s elements reads or computes."""
    found: OrderedSet[torch.fx.Node] = OrderedSet()
    queue = [start]
    while queue and len(found) < NORMALIZED_BY_NODES:
        current = queue.pop(0)
        if current in found or current in stop:
            continue
        found.add(current)
        if computed_in_kernel(current):
            queue.extend(current.all_input_nodes)
    return found


# The view ops a BatchNorm's normalize reads its statistics through (the
# [1, C, 1, 1] statistics squeezed for the running statistics and unsqueezed
# for the normalize), which rdim_operand_bytes() walks past as it does past
# pointwise ops.
NORMALIZE_VIEW_OPS = OrderedSet(
    [
        torch.ops.aten.squeeze.dims,
        torch.ops.aten.squeeze.dim,
        torch.ops.aten.squeeze.default,
        torch.ops.aten.unsqueeze.default,
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten.expand.default,
    ]
)
# The most nodes rdim_operand_bytes() walks from a var_mean's outputs, and the
# most reads_back_to() reads back from each operand to see whether the operand
# comes from those outputs through another kernel.
RDIM_OPERAND_NODES = 4 * NORMALIZED_BY_NODES


def computed_in_kernel(node: torch.fx.Node) -> bool:
    """Whether a kernel computes FX node `node` from what it reads, rather
    than reading it as some kernel stored it: a pointwise op, a getitem or
    one of NORMALIZE_VIEW_OPS, against a graph input or the output of a
    convolution, a matmul, a reduction or a copy_."""
    target = node.target
    return node.op == "call_function" and (
        target is operator.getitem
        or target in NORMALIZE_VIEW_OPS
        or (
            isinstance(target, torch._ops.OpOverload)
            and torch.Tag.pointwise in target.tags
        )
    )


def reads_back_to(
    operand: torch.fx.Node, node: torch.fx.Node, ends: OrderedSet[torch.fx.Node]
) -> bool:
    """Whether FX node `operand` is computed from a node of `ends`, nodes
    computed from FX node `node`: a breadth-first walk of its inputs that
    leaves out the nodes before `node` in the graph, which nothing computed
    from `node` can precede (a graph input, a block's residual computed
    before its BatchNorm). Past RDIM_OPERAND_NODES nodes after `node` it
    answers yes, so rdim_operand_bytes() counts no operand it could not
    clear."""
    seen: OrderedSet[torch.fx.Node] = OrderedSet()
    queue = [operand]
    while queue:
        current = queue.pop(0)
        if current in ends:
            return True
        if current in seen or current < node:
            continue
        if len(seen) == RDIM_OPERAND_NODES:
            return True
        seen.add(current)
        queue.extend(current.all_input_nodes)
    return False


def rdim_operand_bytes(node: torch.fx.Node) -> int:
    """The bytes of an element of each tensor that the one kernel of FX node
    `node`, a var_mean whose statistics normalize its input, reads along its
    rdim: the input as stored (input_sources()) and every other operand of
    the input's size that the pointwise ops and views computed from the
    statistics read (getitem, the normalize, a ResNet block's residual added
    after it, the ReLU), each tensor once. These are the buffers whose
    packets one trip over the flat rdim keeps (one_trip_runs()). The walk
    stays in that kernel: it stops at a node with an operand computed from
    the kernel's values through another kernel (reads_back_to(): the next
    block's residual add, whose other operand a convolution and its
    BatchNorm compute from this block's output, or a squeeze-and-excitation
    product, whose scale a mean over the output computes), after
    RDIM_OPERAND_NODES nodes, and at every node a kernel does not compute
    from what it reads (computed_in_kernel(): a copy_ into a running
    statistic, a convolution)."""
    source = input_sources(node)[-1]
    value = source.meta.get("val")
    if not isinstance(value, torch.Tensor):
        return 0
    computed: OrderedSet[torch.fx.Node] = OrderedSet([node])
    operands: OrderedSet[torch.fx.Node] = OrderedSet([source])
    queue = list(node.users)
    while queue and len(computed) < RDIM_OPERAND_NODES:
        current = queue.pop(0)
        if current in computed or not computed_in_kernel(current):
            continue
        others = [
            operand for operand in current.all_input_nodes if operand not in computed
        ]
        if any(reads_back_to(operand, node, computed) for operand in others):
            continue
        computed.add(current)
        queue.extend(current.users)
        for operand in others:
            other = operand.meta.get("val")
            if not isinstance(other, torch.Tensor) or other.numel() != value.numel():
                continue
            # A conversion of a stored tensor (a graph input, a convolution's
            # output) reads that tensor in its own dtype; a conversion of a
            # value a kernel computes (another BatchNorm's output, added as a
            # downsampling block's residual) counts in the converted dtype.
            if operand.target in CONVERSIONS and operand.all_input_nodes:
                stored = input_sources(operand)[-1]
                if not computed_in_kernel(stored):
                    operand = stored
            operands.add(operand)
    return sum(
        cast("torch.Tensor", operand.meta["val"]).dtype.itemsize
        for operand in operands
        if isinstance(operand.meta.get("val"), torch.Tensor)
    )


def fills_the_sms(
    node: torch.fx.Node,
    runs: int,
    reduction_numel: int,
    numel: int,
    device: torch.device,
    one_trip: bool = True,
) -> bool:
    """Whether the one kernel of FX node `node`, a var_mean (or, without
    `one_trip`, a BatchNorm backward's sum or sibling sum,
    gradient_sums_stay_whole()) over
    `numel` channels of `runs` runs and `reduction_numel` values whose
    statistics normalize its input, keeps the SMs of `device` busy. Its persistent
    kernel (an rdim of up to PERSISTENT_WELFORD_RDIM) puts each channel on
    one CTA and unrolls up to UNROLL_RUNS_MAX runs into one block; where one
    trip over the rdim cannot hold its packets either (next_power_of_2(
    reduction_numel) times rdim_operand_bytes() past ONE_TRIP_PACKET_BYTES,
    one_trip_runs()), that block holds the whole channel in registers and its
    CTA runs alone on its SM, so the channels need to be at least
    PERSISTENT_CHANNELS_PER_SM per SM. A loop over the rdim (also with
    config.triton.persistent_reductions off), more runs read flat, or a
    channel one trip holds keep the SMs busy as they are. The sums of a
    BatchNorm backward and any sibling sum read different operands (g, and g
    and x), which would weigh one trip differently for each: without `one_trip`
    the channel count alone decides, the same for all of them, so their kernel
    stays one."""
    if (
        runs > UNROLL_RUNS_MAX
        or reduction_numel > PERSISTENT_WELFORD_RDIM
        or not inductor_config.triton.persistent_reductions
    ):
        return True
    if (
        one_trip
        and next_power_of_2(reduction_numel) * rdim_operand_bytes(node)
        <= ONE_TRIP_PACKET_BYTES
    ):
        return True
    sms = DeviceProperties.create(device).multi_processor_count
    return numel >= PERSISTENT_CHANNELS_PER_SM * sms


# The ops whose output is masked parts (ops.masked()): a cat's, a pad's.
MASKED_PART_OPS = OrderedSet(
    [torch.ops.aten.cat.default, torch.ops.aten.constant_pad_nd.default]
)


def reads_masked_parts(node: torch.fx.Node) -> bool:
    """Whether the input of FX node `node`, before its dtype conversions
    (input_sources()), is a cat or a pad: a BatchNorm over a cat of channels,
    whose kernel reads masked parts, which HelionKernel.rdim_runs() does not
    unroll (masked_parts())."""
    sources = input_sources(node)
    return bool(sources) and sources[-1].target in MASKED_PART_OPS


def cat_of_kept_dim(node: torch.fx.Node) -> bool:
    """Whether the input of FX node `node`, a var_mean, before its dtype
    conversions (input_sources()), is a cat along a dim the var_mean keeps:
    a BatchNorm over a cat of channels (DenseNet's), whose masked parts cut
    its kernel's pointwise axis, where a cat along a reduced dim would cut
    the rdim."""
    sources = input_sources(node)
    if not sources or sources[-1].target is not torch.ops.aten.cat.default:
        return False
    cat = sources[-1]
    value = cat.meta.get("val")
    dims = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")
    if not isinstance(value, torch.Tensor) or not isinstance(dims, (list, tuple)):
        return False
    rank = value.dim()
    cat_dim = cat.args[1] if len(cat.args) > 1 else cat.kwargs.get("dim", 0)
    reduced = [dim for dim in dims if isinstance(dim, int)]
    if not isinstance(cat_dim, int) or len(reduced) != len(dims):
        return False
    return cat_dim % rank not in {dim % rank for dim in reduced}


def late_rdim_reads(node: torch.fx.Node) -> int:
    """How many tensors of the size of FX node `node`'s input, a var_mean's,
    the first NORMALIZED_BY_NODES nodes of that size computed from its
    statistics read beside them and that input: the residual a BatchNorm's
    output adds, relu(batch_norm(x)) + r, which its one kernel would read
    along the rdim only after its reductions (HelionScheduling.late_reads()).
    The statistics' own nodes, their running copies and the per-channel
    weight and bias, are smaller; they are walked through but not counted
    (a BatchNorm in training reaches r's add 20 nodes after its var_mean,
    the 7th of its input's size)."""
    sources = input_sources(node)
    value = sources[0].meta.get("val") if sources else None
    if not isinstance(value, torch.Tensor):
        return 0
    numel = value.numel()

    def full(current: torch.fx.Node) -> bool:
        other = current.meta.get("val")
        return isinstance(other, torch.Tensor) and other.numel() == numel

    seen: OrderedSet[torch.fx.Node] = OrderedSet()
    computed: OrderedSet[torch.fx.Node] = OrderedSet()
    queue = list(node.users)
    while (
        queue
        and len(computed) < NORMALIZED_BY_NODES
        and len(seen) < 4 * NORMALIZED_BY_NODES
    ):
        current = queue.pop(0)
        if current in seen or current.op == "output":
            continue
        seen.add(current)
        if full(current):
            computed.add(current)
        queue.extend(current.users)
    reads: OrderedSet[torch.fx.Node] = OrderedSet(
        arg
        for current in computed
        for arg in current.all_input_nodes
        if arg is not node and arg not in seen and arg not in sources and full(arg)
    )
    return len(reads)


def batch_norm_over_parts(node: torch.fx.Node) -> bool:
    """Whether FX node `node` is a BatchNorm's var_mean in training (its
    statistics normalize its input, normalized_by()) over a cat along a dim
    it keeps (cat_of_kept_dim()): DenseNet's BatchNorm over a cat of
    channels."""
    return (
        isinstance(node.target, torch._ops.OpOverload)
        and node.target.overloadpacket in WELFORD_RUN_REDUCTIONS
        and normalized_by(node)
        and cat_of_kept_dim(node)
    )


def batch_norm_in_training(node: torch.fx.Node) -> bool:
    """Whether FX node `node` is a BatchNorm's var_mean in training: a
    var_mean whose statistics normalize its input (normalized_by()), not over
    a cat or a pad (reads_masked_parts()). HelionChoices.reads_runs() and
    HelionChoices.batch_norm_stays_whole() keep such a reduction's one kernel
    where the layout split would pay."""
    return (
        isinstance(node.target, torch._ops.OpOverload)
        and node.target.overloadpacket in WELFORD_RUN_REDUCTIONS
        and normalized_by(node)
        and not reads_masked_parts(node)
    )


class HelionChoices(InductorChoices):
    """Inductor's heuristics, with the changes the methods below make for
    cuda_backend "helion". The first: the matmuls a Helion kernel emits are
    lowered to dot reductions. relu(a @ b + c) is then one Helion kernel:

        helion_fused_add_mm_relu_0(arg0_1, arg1_1, arg2_1, buf1)

    instead of cuBLAS and a Helion epilogue:

        extern_kernels.mm(arg0_1, arg1_1, out=buf0)
        helion_fused_add_relu_0(reinterpret_tensor(buf1, ...), arg2_1, ...)
    """

    def use_native_matmul(self, mat1: IRNode, mat2: IRNode) -> bool:
        """With cuda_backend "helion", lower mat1 @ mat2 to a dot when a Helion
        kernel emits it; otherwise decide as InductorChoices does.

        A dot that HelionScheduling cannot emit fails the compile, so this
        declines what is known at lowering time not to become a Helion kernel,
        which keeps its extern kernel: e.g. relu(a @ b) with a dynamic dim of a,
        or relu(h[:, -1] @ b) with a dynamic dim 1 of h, whose size s is in the
        stride (64*s) and offset (64*s - 64) of h[:, -1]. What only scheduling
        shows still fails: an operand with an indirect load that needs a bounds
        check, as in a[i] @ b with an i of unknown range, or a fused epilogue
        that Helion does not emit, as in a @ b + torch.tensor(2.0) with the
        scalar on the CPU.

        CuTe exposes computed operands to the scheduler for fusion."""
        device = mat1.get_device_or_error()
        if not (device.type == "cuda" and inductor_config.cuda_backend == "helion"):
            return super().use_native_matmul(mat1, mat2)
        native = (
            native_matmul_enabled()
            and python_wrapper()
            and mat1.get_dtype() in MATMUL_DTYPES
            and static_layout(mat1)
            and static_layout(mat2)
            # The CuTe path restores the matrix axes Inductor drops for a
            # single row or column (dot_layouts), including a decode GEMV.
            and min(int(n) for n in (*mat1.get_size()[-2:], mat2.get_size()[-1]))
            >= (1 if config.backend == "cute" else 2)
        )
        if native and config.backend == "cute":
            # Expose competing placements to fusion (realize_dot_operand).
            # A pad is computed by its own kernel, and the dot reads its buffer
            # as tiles. For a @ b with b [512, 197951] column-major, whose N
            # pad_mm pads to 197952:
            #     # helion_fused_mm_0: the pad
            #     for tile_y, tile_x in hl.tile([512, 197952]):
            #         ...
            #         out0[tile_y, tile_x] = tmp12.to(torch.bfloat16)
            #     # helion_fused_mm_1: the matmul
            #         tmp1 = in1[tile_r, tile_x]
            #         acc = torch.addmm(acc, tmp0, tmp1)
            # Inlined in the dot, each [tile_r, tile_x] tile of the pad is
            # recomputed for every tile_y, by a masked flat load of b:
            #     tmp6 = hl.load(in1, [tile_r.index.reshape([tile_r, 1]) + 512*(tile_x.index)], extra_mask=tmp5).to(torch.float32)
            #     tmp8 = torch.where(tmp5, tmp6, tmp7)
            #     ...
            #     acc = torch.addmm(acc, tmp0, tmp14)
            # which CuTe runs on its SIMT dot: 50.5 ms against 1.0 ms for both
            # kernels (256 x 197951 x 512 on a B200, default configs). Triton
            # keeps the pad in the dot, where it costs the mask arithmetic of
            # loads the dot makes anyway: 125 us, against 486 us for both
            # kernels, whose pad reads and writes all of b.
            for operand in (mat1, mat2):
                realize_dot_operand(operand)
        return native

    @staticmethod
    def _plan(
        mat1: IRNode, mat2: IRNode | None = None, operands: Sequence[int] = ()
    ) -> MatmulPlan:
        """The backend's plan for mat1 @ mat2 (torch.bmm at rank 3). Without mat2
        it reads mat1's dtype and device only; with it, the sizes, which
        static_layout() proved constant, and the strides and storage offsets of
        `operands` (0: mat1, 1: mat2), whose layouts the caller has."""
        backend = _backend()
        if backend is None:
            return MatmulPlan()
        sizes: dict[str, Any] = {}
        if mat2 is not None:
            *batch, m, k = (int(size) for size in mat1.get_size())
            n = int(mat2.get_size()[-1])
            # Static layout permits symbolic strides on singleton dimensions.
            # GEMV and outer products need none of the dense-GEMM rewrites.
            if 1 in (m, n, k):
                return MatmulPlan()
            sizes.update(
                rank=2 + len(batch),
                batch=batch[0] if batch else None,
                m=m,
                n=n,
                k=k,
            )
            for operand in operands:
                mat = (mat1, mat2)[operand]
                # BaseView.get_layout() returns its source layout. After
                # exposing a pointwise operand, e.g. (x * scale).flatten(0, 1),
                # that can have four strides for a three-axis bmm. Only a
                # ReinterpretView carries strides for the view itself.
                view = mat.data if isinstance(mat, TensorBox) else mat
                if isinstance(view, BaseView) and not isinstance(view, ReinterpretView):
                    return MatmulPlan()
                # A prologue on a graph input can disappear into the dot.
                # Its tentative strides are no basis for transposing
                # gelu(a) @ b into b.T @ gelu(a).T. A buffer computed by
                # an earlier dot's epilogue will be stored either way.
                # A direct pad also keeps its plan, since the scheduler
                # never broadcasts it across the other operand's axis.
                if (
                    isinstance(mat.get_layout(), FlexibleLayout)
                    and isinstance(
                        buf := V.graph.try_get_buffer(mat.get_name()), ComputedBuffer
                    )
                    and isinstance(buf.data, Pointwise)
                    and not padded_operand(buf.data)
                    and "dot" not in dot_operand_reductions(buf.data)
                ):
                    return MatmulPlan()
                name = "ab"[operand]
                strides = tuple(int(stride) for stride in mat.get_layout().stride)
                sizes[f"{name}_strides"] = strides
                sizes[f"{name}_offset"] = storage_offset(mat)
        facts = _facts(mat1.get_dtype(), mat1.get_device_or_error(), **sizes)
        return backend.inductor_matmul_plan(facts)

    def transpose_matmul(self, mat1: IRNode, mat2: IRNode) -> bool:
        """Whether helion.inductor lowers mat1 @ mat2 as its transposed product
        (lowering/mm.py, MatmulPlan.transpose). Asks use_native_matmul() first,
        which may realize a computed operand. Inert outside cuda_backend "helion",
        as are the other matmul questions below."""
        if not (
            mat1.get_device_or_error().type == "cuda"
            and inductor_config.cuda_backend == "helion"
            and self._plan(mat1).may_transpose
            and self.use_native_matmul(mat1, mat2)
        ):
            return False
        if mat1.maybe_get_layout() is None or mat2.maybe_get_layout() is None:
            return False
        return self._plan(mat1, mat2, (0, 1)).transpose

    def transpose_bmm(self, mat1: IRNode, mat2: IRNode) -> bool:
        """Whether helion.inductor lowers torch.bmm(mat1, mat2) as its transposed
        product (lowering/mm.py, MatmulPlan.transpose)."""
        if not self._rewritable(mat1, mat2):
            return False
        if mat1.maybe_get_layout() is None or mat2.maybe_get_layout() is None:
            return False
        if int(mat1.get_size()[0]) == 1:
            # (one matrix is no batch, and static_layout() leaves its stride open)
            return False
        return self._plan(mat1, mat2, (0, 1)).transpose

    def copy_matmul_b(self, mat1: IRNode, mat2: IRNode) -> bool:
        """Whether helion.inductor lowers mat1 @ mat2 over a K-major copy of mat2
        (lowering/mm.py, MatmulPlan.copy_b_k_major)."""
        if not self._rewritable(mat1, mat2):
            return False
        if mat1.maybe_get_layout() is None or mat2.maybe_get_layout() is None:
            return False
        return self._plan(mat1, mat2, (0, 1)).copy_b_k_major

    @staticmethod
    def may_rewrite(mat1: IRNode) -> bool:
        """Whether the backend may copy, stage or pad the operands of a matmul of
        mat1, or transpose it as a bmm (MatmulPlan.may_rewrite). Reads no layout
        and realizes nothing, so lowering/mm.py asks it before it reads a zero
        pad's FX nodes."""
        return (
            mat1.get_device_or_error().type == "cuda"
            and inductor_config.cuda_backend == "helion"
            and HelionChoices._plan(mat1).may_rewrite
        )

    def _rewritable(self, mat1: IRNode, mat2: IRNode) -> bool:
        """may_rewrite(), then use_native_matmul(), which may realize a
        computed operand."""
        return self.may_rewrite(mat1) and self.use_native_matmul(mat1, mat2)

    def stage_matmul_operand(
        self, mat1: IRNode, mat2: IRNode, operand: int
    ) -> int | None:
        """The row stride of an aligned copy of operand `operand` of mat1 @ mat2
        (0: mat1, 1: mat2) that helion.inductor writes ahead of the product, or
        None to read the operand as it is (lowering/mm.py, MatmulPlan.stage)."""
        if not self._rewritable(mat1, mat2):
            return None
        if (mat1, mat2)[operand].maybe_get_layout() is None:
            # a Pointwise not yet realized, whose strides are Inductor's to pick
            return None
        return self._plan(mat1, mat2, (operand,)).stage[operand]

    def pad_matmul_output(
        self, mat1: IRNode, mat2: IRNode, operand: int, *, exact: bool
    ) -> bool:
        """Whether helion.inductor computes mat1 @ mat2, the product of the source
        of pad_mm's zero pad of mat1's M (operand 0) or mat2's N (operand 1),
        into a padded output instead (lowering/mm.py, MatmulPlan.pad_output),
        for a product it lowers as written. With `exact`, something can read
        past the slices, so the pad holds eager's values, a reduction over the
        other operand: declined where that operand is larger than the source,
        which the pad kernel would copy."""
        if not self._rewritable(mat1, mat2):
            return False
        source, other = (mat1, mat2)[operand], (mat1, mat2)[1 - operand]
        if source.maybe_get_layout() is None:
            return False
        if exact and int(other.get_numel()) > int(source.get_numel()):
            return False
        return (
            self._plan(mat1, mat2, (operand,)).pad_output[operand]
            and self.stage_matmul_operand(mat1, mat2, 1 - operand) is None
            and not self.transpose_matmul(mat1, mat2)
            and not self.copy_matmul_b(mat1, mat2)
        )

    @staticmethod
    def should_use_persistent_reduction(
        features: SIMDKernelFeatures, cooperative_reduction: bool
    ) -> bool:
        """Whether a reduction kernel reads each row as one block, as
        HelionKernel.should_use_persistent_reduction() asks. With cuda_backend
        "helion" the answer is yes for a kernel of sums, maxes and the like,
        whatever the rdim's length or stride: the kernel writes the rdim as one
        block and leaves the choice between reading it whole and a loop over
        chunks of it to Config.reduction_loops, which the autotuner picks.
        x.sum(-1) of a [8192, 262144] x:

            for tile_x in hl.tile(8192):
                tmp0 = in0[tile_x, :]
                tmp1 = torch.sum(tmp0, -1)

        where the loop Triton's rule asks for (an inner reduction of up to 1024
        elements, another of up to 64) fixes the loop, its chunk and the
        reduction of each chunk in the generated code:

            for tile_x in hl.tile(8192):
                acc = hl.zeros([tile_x], dtype=torch.float32)
                for tile_r in hl.tile(262144):
                    tmp0 = in0[tile_x, tile_r]
                    acc = acc + torch.sum(tmp0, -1)

        A kernel with a matmul keeps Triton's rule, which loops over K, unless the
        backend's plan keeps its K loop or reads K whole (dot_keeps_k_loop(),
        dot_reads_k_whole()); so does a kernel with a Welford or online-softmax
        reduction: its loop reads each
        rdim once, combining as it goes, where an rdim written as one block
        computes the mean before the variance (and the max before the sum of
        exps), so a loop over the rdim reads it twice. The first kernel of every
        split reduction keeps Triton's rule too (Inductor marks it, _split_size,
        only with config.triton.mix_order_reduction on, its default outside
        fbcode): its chunks loop, the form measured, as the chunks of 125 of
        x.sum(0) over [100000, 96] do (reduction_split_factor(),
        test_split_reduction_loops); a chunk past UNROLLED_RDIM_MAX that no
        input's full rdim names loops anyway
        (HelionScheduling.create_kernel_choices()). With the CuTe backend, an
        online-softmax rdim of up to PERSISTENT_SOFTMAX_RDIM, and a Welford rdim
        of up to PERSISTENT_WELFORD_RDIM, is one block all the same in a kernel
        that reads each rdim again after it (rereads_rdim()), which the
        autotuner can keep in registers across those passes. Both kernels of
        a matmul's column Welford split (matmul_welford_stage()) also use
        one block. Otherwise a kernel that only reduces the rdim keeps the
        loop, which reads it once. With the Metal backend, a kernel of sums,
        maxes and the like over an rdim one threadgroup reads in one pass is
        one block where it reads the rdim again after the reduction
        (rereads_one_pass_rdim()). Other
        devices and backends keep Triton's rule, and
        config.triton.persistent_reductions off still asks for loops. The kernel
        keeps an rdim it cannot write as one block in a loop, whatever this says:
        a short rdim (factory_names_rdim()) of a tile's runs or a
        welford_reduce (HelionKernel.should_use_persistent_reduction()), or one that
        no input's full rdim names, and so does an rdim past UNROLLED_RDIM_MAX
        that no input's full rdim names (HelionScheduling.create_kernel_choices()),
        unless Helion can roll its factory dim
        (HelionScheduling.rolls_factory_rdim())."""
        if dot_keeps_k_loop(features):
            return False
        devices = {
            device.type
            for node in features.scheduler_nodes()
            if (device := node.get_device()) is not None
        }
        if (
            devices == {"cuda"}
            and inductor_config.cuda_backend == "helion"
            and inductor_config.triton.persistent_reductions
            and not cooperative_reduction
        ):
            looped = LOOPED_REDUCTIONS
            if config.backend == "cute":
                for reduction_type, longest in (
                    ("online_softmax_reduce", PERSISTENT_SOFTMAX_RDIM),
                    ("welford_reduce", PERSISTENT_WELFORD_RDIM),
                ):
                    if V.graph.sizevars.statically_known_leq(
                        features.reduction_numel, longest
                    ) and rereads_rdim(features, reduction_type):
                        looped = looped - OrderedSet([reduction_type])
            if not any(
                isinstance(node.node, ComputedBuffer)
                and (
                    node.node._split_size is not None
                    or (
                        node.node.get_reduction_type() in looped
                        and not (
                            config.backend == "cute"
                            and matmul_welford_stage(node.node, features)
                        )
                    )
                )
                for node in features.scheduler_nodes()
            ):
                return True
        if (
            devices == {"mps"}
            and config.backend == "metal"
            and inductor_config.cuda_backend == "helion"
            and inductor_config.triton.persistent_reductions
            and not cooperative_reduction
            and rereads_one_pass_rdim(features)
        ):
            return True
        return InductorChoices.should_use_persistent_reduction(
            features, cooperative_reduction
        ) or dot_reads_k_whole(features)

    @staticmethod
    def align_matmul_reduction(
        producer: BaseSchedulerNode, reader: BaseSchedulerNode
    ) -> int:
        """Give Inductor's loop matcher the reduction's read as the desired
        order. For (a @ b).sum(0), the dot writes N*i+j while the sum reads
        i+N*r. Reorder the dot's iteration loops together with any pointwise
        epilogue. Inductor normally skips two reductions here, but the dot
        reduces K, independent of both M and N.
        """
        if (
            inductor_config.cuda_backend != "helion"
            or config.backend != "cute"
            or not isinstance(reader, SchedulerNode)
            or not isinstance(reader.node, ComputedBuffer)
            or reader.node.get_reduction_type() not in ("sum", "max")
            or len(reader.read_writes.reads) != 1
        ):
            return 0
        parts = producer.get_nodes()
        if (
            not isinstance(producer, (SchedulerNode, FusedSchedulerNode))
            or not isinstance(parts[0], SchedulerNode)
            or not isinstance(parts[0].node, ComputedBuffer)
            or not parts[0].is_native_matmul()
            or any(
                not isinstance(sn, SchedulerNode)
                or not isinstance(sn.node, ComputedBuffer)
                or sn.is_reduction()
                for sn in parts[1:]
            )
        ):
            return 0
        (read,) = reader.read_writes.reads
        if not isinstance(read, MemoryDep):
            return 0
        for write in producer.read_writes.writes:
            if (
                isinstance(write, MemoryDep)
                and write.name == read.name
                and write != read
                and producer.reorder_loops_by_dep_pair(write, read)
            ):
                if HelionChoices.matmul_reduction([*parts, reader]):
                    return producer.scheduler.score_fusion_memory(producer, reader)
                break
        return 0

    @staticmethod
    def reduces_matrix_rows(dot: SchedulerNode) -> bool:
        assert isinstance(dot.node, ComputedBuffer)
        rows_on_x = any(rows for rows, _ in dot_layouts(dot))
        return rows_on_x != dot.node.get_layout().is_transposed()

    @staticmethod
    def full_reduction_width(n: int) -> bool:
        # Keep the last axis in one accumulator for
        #   acc = torch.addmm(acc, a[tile_x, tile_r], b[tile_r, :])
        return 32 <= n <= 128 and next_power_of_2(n) == n

    @staticmethod
    def full_row_pointwise(body: LoopBody) -> bool:
        # z = (a @ b) + arange(M)[:, None] needs tile_y.index,
        # which has no loop in a full row. Index-based epilogues
        # also lose the tensor-core path. Allow ordinary views,
        # including a broadcast bias, but no computed indices.
        if body.memory_usage[MemoryUsageType.INDEX_EXPR]:
            return False
        for index in body.indexing_exprs.values():
            rest = sympy.expand(index)
            for axis in body.iter_vars:
                stride = rest.coeff(axis)
                if not isinstance(stride, sympy.Integer) or stride < 0:
                    return False
                rest -= axis * stride
            if not isinstance(rest, sympy.Integer) or rest < 0:
                return False
        return True

    @staticmethod
    def matmul_reduction_pays(free: int, r: int, k: int, device: torch.device) -> bool:
        """The fold needs enough work for a second launch. A full row
        needs enough independent work to compensate for losing split K.
        """
        props = DeviceProperties.create(device)
        if props.major != 10 or free < 128 or free % 64 or k % 16:
            return False
        if HelionChoices.full_reduction_width(r):
            # At K=1024 and 512 free rows on GB300, full BF16 row
            # sums over 64 columns took 2.81 us versus 3.50 us apart.
            # With 128 columns they took 3.72 us versus 3.63 us.
            if k > 1024:
                return free >= 2 * k
            return k <= 512 or free >= k or (r <= 64 and 2 * free >= k)
        # The fold costs another launch. Look for enough useful work
        # to keep all SMs busy with roughly one 128 x 128 dot per SM.
        return r >= 256 and free * r >= props.multi_processor_count * 128 * 128

    @staticmethod
    def defer_matmul_reduction_split(r: int, free: int, device: torch.device) -> bool:
        # Splitting (a @ b).sum(0) at lowering can give the scheduler
        # a [2, N] sum over 128 rows followed by a second sum. Keep the
        # reduction visible if the dot can produce the partials itself.
        node = V.graph.current_node
        if (
            r < 256
            or node is None
            or node.target != torch.ops.aten.sum.dim_IntList
            or any(user.op != "output" for user in node.users)
        ):
            return False
        source = node.args[0]
        if not isinstance(source, torch.fx.Node):
            return False
        product = V.graph.env.get(source)
        # A transposed native matmul exposes its output via a view.
        while isinstance(product, (MutableBox, BaseView)):
            product = product.data
        # An inline expression becomes part of the reduction loader.
        # A multiply there cannot be dropped by a direct sum of the dot.
        promotion = None
        if isinstance(product, Pointwise):
            ops = product.inner_fn_opcount()
            if (
                product.get_dtype() != torch.float32
                or ops.num_ops > 2
                or set(ops.used_ops) - {"load", "to_dtype"}
            ):
                return False
            promotion = product.origin_node
        # The loader may promote a materialized value. The scheduler
        # accepts at most one materialized epilogue before the sum.
        for _ in range(2 if promotion is not None else 1):
            pw = product.data if isinstance(product, ComputedBuffer) else product
            if not isinstance(pw, Pointwise):
                break
            reads = pw.get_read_names()
            producers = [
                buf
                for name in reads
                if isinstance(buf := V.graph.try_get_buffer(name), ComputedBuffer)
                and buf.get_numel() == pw.get_numel()
            ]
            if len(producers) != 1:
                return False
            if isinstance(product, ComputedBuffer):
                # A returned epilogue z = y.float() + bias cannot use
                # the dot's partials for z.sum(0) when y is 16-bit.
                # Check the buffer's origins, since a transposed dot
                # returns a view and has no single origin_node.
                # Follow the inlined pointwise chain up to its store.
                # For instance, the only user of y may be
                # y.T, which can have two readers of its own. A reshape
                # can also change which axes the sum would reduce.
                origins = producers[0].get_origins()
                epilogue = pw.origin_node
                if (
                    epilogue is None
                    or (len(reads) > 1 and pw.get_dtype() != producers[0].get_dtype())
                    or "masked" in pw.inner_fn_opcount().used_ops
                ):
                    return False
                if epilogue not in origins:
                    if len(origins) != 1:
                        return False
                    (origin,) = origins
                    while origin is not epilogue:
                        uses = [u for u in origin.users if u.op != "output"]
                        if len(uses) != 1:
                            return False
                        (origin,) = uses
                        target = origin.target
                        if not isinstance(target, torch._ops.OpOverload) or is_view(
                            target
                        ):
                            return False
            product = producers[0]
        if (
            not isinstance(product, ComputedBuffer)
            or not isinstance(product.data, Reduction)
            or product.data.reduction_type != "dot"
            or product.get_dtype() not in (torch.float16, torch.bfloat16)
            or product.get_size() not in ([free, r], [r, free])
            or len(product.data.reduction_ranges) != 1
        ):
            return False
        (k,) = product.data.reduction_ranges
        if not isinstance(k, sympy.Integer) or not HelionChoices.matmul_reduction_pays(
            free, r, int(k), device
        ):
            return False
        result = node.meta.get("val")
        if (
            not isinstance(result, torch.Tensor)
            or result.dtype not in (product.get_dtype(), torch.float32)
            or not all(isinstance(size, int) for size in result.shape)
            or tuple(result.shape) not in ((free,), (free, 1), (1, free))
            or (promotion is not None and len(promotion.users) != 1)
            or not HelionChoices.only_matmul_sum(node, source, promotion)
        ):
            return False
        # An expanded operand or an offset slice can also rule out the
        # fusion. Check the same dense reads before and after scheduling.
        # Do not cache the store index on the original buffer before
        # layout selection. The final store may be transposed.
        _, body, _ = copy.copy(product).get_default_sizes_body()
        return HelionChoices.matrix_operands(product, body)

    @staticmethod
    def only_matmul_sum(
        node: torch.fx.Node,
        matrix: torch.fx.Node,
        promotion: torch.fx.Node | None,
    ) -> bool:
        """Keep the split for y.relu(), y.float().sum(0). A lone sum
        kernel reading y[:, tile_x] would have to reduce all rows at once
        when the scheduler declines the fusion. Start at the realized y to
        see both users and follow views to distinguish y.T from y.T.relu().
        """

        def view(n: torch.fx.Node) -> bool:
            target = n.target
            return (
                isinstance(target, torch._ops.OpOverload)
                and not target._schema.is_mutable
                and is_view(target)
            )

        while matrix is promotion or view(matrix):
            if len(matrix.all_input_nodes) != 1:
                return False
            matrix = matrix.all_input_nodes[0]

        seen: OrderedSet[torch.fx.Node] = OrderedSet()
        pending = list(matrix.users)
        while pending:
            user = pending.pop()
            if user in seen or user.op == "output":
                continue
            seen.add(user)
            if user is node:
                continue
            if user is not promotion and not view(user):
                return False
            pending.extend(user.users)
        if node not in seen:
            return False
        # The sum can drop singleton dimensions or transpose the two
        # coordinates. Reshaping [M, N] to [N, M] changes their strides.

        def axes(value: torch.fx.Node) -> list[tuple[int, int]] | None:
            tensor = value.meta.get("val")
            if not isinstance(tensor, torch.Tensor) or not all(
                isinstance(v, int) for v in (*tensor.shape, *tensor.stride())
            ):
                return None
            return sorted(
                (size, stride)
                for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
                if size != 1
            )

        order = axes(matrix)
        return order is not None and order == axes(node.all_input_nodes[0])

    @staticmethod
    def matrix_operands(
        dot: ComputedBuffer, body: LoopBody, *, transpose: bool = False
    ) -> bool:
        # The dot needs dense operands to use tensor cores.
        # An expanded operand or a cast in the dot
        # can turn it into a scalar reduction. Check both input alignment
        # and the actual access: a[:, 1:] can start off the TMA boundary
        # even when a itself is aligned.
        # Each load can be promoted once. A chain such as
        # a.to(torch.int8).bfloat16() also ends at the dot dtype, but
        # bakes scalar conversions into the K loop.
        ops = body.op_counts
        if (
            ops["load"] != 2
            or ops["to_dtype"] > ops["load"]
            or ops.keys()
            - {
                "load",
                "to_dtype",
                "dot",
                "reduction",
                "store_reduction",
                "output",
            }
        ):
            return False
        (r,) = body.reduce_vars
        for read in body.memory_usage[MemoryUsageType.LOAD]:
            index = body.indexing_exprs[read.index_name]
            axes = [v for v in body.iter_vars if index.has(v)]
            if (
                read.buffer_name is None
                or read.buffer_name in V.graph.unaligned_buffers
                or V.graph.get_dtype(read.buffer_name) != dot.get_dtype()
                or len(axes) != 1
                or (order := memory_order(index, [*axes, r], body.var_ranges)) is None
                # In b.T[tile_x, tile_r] @ a.T[tile_r, :], the slice of
                # a.T must be K-contiguous for a full-width MMA.
                or (transpose and axes[0] == body.iter_vars[-1] and order[-1] != r)
            ):
                return False
        return True

    @staticmethod
    def matmul_reduction(nodes: Sequence[BaseSchedulerNode]) -> bool:
        """One terminal reduction over the dot or its tile-local epilogue.
        The matrix may also be returned. A reduction reapplied to the matrix
        needs a different schedule.
        """
        if (
            inductor_config.cuda_backend != "helion"
            or config.backend != "cute"
            or len(nodes) not in (2, 3)
        ):
            return False
        dot, *siblings, row = nodes
        if (
            not isinstance(row, SchedulerNode)
            or not isinstance(row.node, ComputedBuffer)
            or not isinstance(row.node.data, Reduction)
            or row.node.data.reduction_type not in ("sum", "max")
            or not isinstance(dot, SchedulerNode)
            or not isinstance(dot.node, ComputedBuffer)
            or not dot.is_native_matmul()
            or dot.node.get_dtype() not in (torch.bfloat16, torch.float16)
            or row.node.get_dtype() not in (dot.node.get_dtype(), torch.float32)
            or any(sn.has_aliasing_or_mutation() for sn in nodes)
        ):
            return False
        rows_on_x = any(rows for rows, _ in dot_layouts(dot))
        sizes, reduction = dot.get_ranges()
        if (
            len(sizes) != 2
            or len(reduction) != 1
            or not all(isinstance(d, sympy.Integer) for d in (*sizes, *reduction))
            or dot.node.get_size() != list(sizes[::-1] if rows_on_x else sizes)
        ):
            return False
        m, n = sizes
        persistent = HelionChoices.full_reduction_width(int(n))
        if not HelionChoices.matmul_reduction_pays(
            int(m), int(n), int(reduction[0]), dot.node.get_device_or_error()
        ):
            return False
        # For (a @ b).sum(0), the row of a @ b runs on x after
        # align_matmul_reduction(). Lowering may have already expressed
        # the product as b.T @ a.T with a transposed output layout.
        layout = dot.node.get_layout()
        if not (layout.is_transposed() or layout.is_contiguous()):
            return False
        columns = HelionChoices.reduces_matrix_rows(dot)
        chained = bool(
            siblings and siblings[0].read_writes.writes == row.read_writes.reads
        )
        if columns and siblings and not chained:
            return False
        # A full-column sum transposes the product. Keep the original
        # output layout when the product or its epilogue is returned.
        if (
            columns
            and persistent
            and (siblings or dot.node.get_name() in V.graph.get_output_names())
        ):
            return False
        if not HelionChoices.matrix_operands(
            dot.node, dot._body, transpose=columns and persistent
        ):
            return False
        if (
            tuple(map(tuple, row.get_ranges())) != ((m,), (n,))
            or row.node.get_size() not in ([m], [m, 1], [1, m])
            or not row.node.get_layout().is_contiguous()
            or (not chained and row.read_writes.reads != dot.read_writes.writes)
            or (
                dot.node.get_name() not in V.graph.get_output_names()
                and not dot.scheduler.can_buffer_be_removed_through_fusion(
                    dot.node.get_name(), OrderedSet(sn.get_name() for sn in nodes)
                )
            )
        ):
            return False
        # Do not silently drop operations in a reduction's loader.
        ops = row._body.op_counts
        if (
            ops.keys() - {"load", "to_dtype", "reduction", "store_reduction", "output"}
            or ops["load"] != 1
            or ops["to_dtype"] > int(row.node.data.src_dtype == torch.float32)
        ):
            return False
        return all(
            isinstance(sn, SchedulerNode)
            and isinstance(sn.node, ComputedBuffer)
            and isinstance(sn.node.data, Pointwise)
            # A pad or cat may split the axis into separate loops whose
            # tile_x.id each start at 0, overwriting the same partials.
            and not masked_loads(sn)
            and (not persistent or HelionChoices.full_row_pointwise(sn._body))
            and tuple(sn.get_ranges()[0]) == tuple(sizes)
            and (
                sn.read_writes.reads == dot.read_writes.writes
                or (
                    chained
                    and dot.read_writes.writes <= sn.read_writes.reads
                    and sn.node.get_dtype() == dot.node.get_dtype()
                )
            )
            for sn in siblings
        ) and all(
            not isinstance(user.node, BaseSchedulerNode)
            for output in row.get_outputs()
            for user in output.users
        )

    @staticmethod
    def mix_order_reductions(
        node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        """Whether, with cuda_backend "helion" before PyTorch 2.17,
        helion.inductor fuses node1 and node2 itself. grouped_pair() checks
        a sum over x keeping [y, r] paired with an inner sum over r at each
        [x, y], which Inductor's check cannot represent. Otherwise they
        reduce one [x, r] array over r at each x and over x at each r, which
        HelionScheduling fuses into one kernel that reads the array once
        (codegen_mix_order_reduction()). RMSNorm's backward reads grad and x
        in its reduction over r, sum(grad * w * x, -1), and in its weight's
        gradient, sum(grad * x * rstd, 0), over x: unfused, the second reads
        them again. Inductor's check (MixOrderReduction.can_fuse()), which
        before PyTorch 2.17 it applies to its Triton kernels only: sibling
        reductions that read a common buffer in full, one over a contiguous
        r of up to 16384, the
        other a sum or product in a float dtype, over enough data that the
        second read would not come from L2 (5 * 2**20 elements, with an x of
        4096 or more), with config.triton.mix_order_reduction on. Helion's
        conditions (takes_mix_order_pair()): static, positive x and a static
        rdim a factory names (factory_names_rdim()). Neither node may be in
        a mix-order kernel, nor may the node that is not contiguous
        (FusedMixOrderReductions' node2) hold a producer of its reductions
        (holds_reduction_prologue()). A short last split on CuTe requires
        sums, no atomic adds and only fp16, bf16 or fp32 floating reads
        and reduction results (supports_mix_order_tail()). A pending
        pointwise input of the contiguous side can take precedence when
        taking it first saves more bytes (strands_mix_producer()). For
        both Triton and CuTe a short split must save full-size traffic
        against competing pointwise fusions (short_mix_pays()). can_fuse()
        checks the prologue and tail conditions again when extending a
        pair. Before BackendFeature.MIX_ORDER_REDUCTION, helion.inductor
        takes such a pair in can_fuse(), can_fuse_horizontal(), score_fusion()
        and HelionScheduling's can_fuse_horizontal() and fuse(). With the
        feature, Inductor's own check ends by asking HelionScheduling for
        Helion's conditions (can_fuse_mix_order()), and this is False.
        plain_pair() uses the appropriate check for either API when building
        a HelionMix that can take further sums of tile values."""
        if MIX_ORDER_REDUCTION is not None:
            return False
        if not HelionChoices.mix_order_candidates(node1, node2):
            return False
        from .mix_order import grouped_pair

        if grouped_pair(node1, node2):
            return True
        # Inductor's check before that, whose gate on the Triton backend
        # (_is_gpu_triton_backend()) is all that keeps it from Helion's
        # kernels.
        with inductor_config.patch(cuda_backend="triton"):
            if not MixOrderReduction.can_fuse(node1, node2):
                return False
        return HelionChoices.takes_mix_order_pair(node1, node2)

    @staticmethod
    def mix_order_candidates(
        node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        """Whether node1 and node2 are reductions of Helion's CUDA backend,
        neither already in a mix-order kernel: what mix_order_reductions()
        asks before Inductor's check, and from PyTorch 2.17 on what
        can_fuse_mix_order() asks at the end of it."""
        device = node1.get_device()
        return (
            node1.is_reduction()
            and node2.is_reduction()
            and device is not None
            and device.type == "cuda"
            and inductor_config.cuda_backend == "helion"
            and not any(
                isinstance(node.scheduler.get_fused_node(n), FusedMixOrderReductions)
                for node in (node1, node2)
                for n in node.get_nodes()
            )
        )

    @staticmethod
    def takes_mix_order_pair(
        node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        """Helion's conditions on a pair of candidates
        (mix_order_candidates()) that passes Inductor's check, as
        mix_order_reductions() lists them."""
        contiguous = node1 if MixOrderReduction.is_contiguous_node(node1) else node2
        split = node2 if contiguous is node1 else node1
        if holds_reduction_prologue(split):
            return False
        xnumel, rnumel = MixOrderReduction.get_numel_rnumel(contiguous)
        if not (
            isinstance(xnumel, sympy.Integer)
            and isinstance(rnumel, sympy.Integer)
            and int(xnumel) > 0
            and factory_names_rdim(int(rnumel))
            and supports_mix_order_tail(contiguous, node1, node2)
            and orders_partials(split)
        ):
            return False
        from .mix_order import default_mix_pays
        from .mix_order import short_mix_pays

        if mix_input_probe.get() == (contiguous, split):
            return default_mix_pays(contiguous, split)
        # Even if the pair itself would spill an epilogue, remember the
        # competing split. Otherwise it can take the shared producer and
        # its stores before the sum over r can reuse the same loads.
        if isinstance(contiguous, SchedulerNode) and isinstance(split, SchedulerNode):
            device = contiguous.get_device()
            assert device is not None
            backend = cast("HelionScheduling", contiguous.scheduler.get_backend(device))
            backend.remember_mix_sibling(contiguous, split)
        return (
            default_mix_pays(contiguous, split)
            and not strands_mix_producer(contiguous, split, xnumel * rnumel)
            and short_mix_pays(contiguous, split)
        )

    @staticmethod
    def can_fuse(
        scheduler: Scheduler,
        node1: BaseSchedulerNode,
        node2: BaseSchedulerNode,
        shared_data_score: int,
    ) -> bool:
        """InductorChoices.can_fuse(), which declines nodes that share no data
        by its count: a mix-order pair that helion.inductor fuses itself
        (mix_order_reductions(), before PyTorch 2.17) reads a common buffer
        along different dims, which the count misses. It counts for the pair
        the elements of its array, as Inductor counts the pairs it fuses. A
        pointwise node and a reduction that access a buffer in different
        orders share no data either until the pointwise node is reindexed onto
        the reduction's loops (reindex_onto_reduction()). A pointwise node
        computing a cat of equal parts stays out of a reduction kernel that
        loops over long chunks or runs (masked_into_looped_split()), and a
        reduction stays out of a BatchNorm over a cat kept as one kernel
        (reduction_beside_parts_kept_whole()). A mix-order pair's
        non-contiguous side takes no extension that would schedule a
        pointwise producer after its reduction (holds_reduction_prologue()).
        The contiguous side scores a pointwise epilogue by the full-size
        accesses that match after merging loops (fusion_savings()). A dot
        may take a private operand broadcast over one output axis
        (project_dot_prologue).
        The projected producer may only fuse into its consumer. A terminal
        matrix reduction finishes its group. A full row writes the
        result directly, a fold uses just its partials."""
        if config.backend == "cute" and any(
            isinstance(group, FusedSchedulerNode)
            and HelionChoices.matmul_reduction(group.get_nodes())
            for group in (node1, node2)
        ):
            return False
        if search_outside_sum(scheduler, node1, node2):
            return False
        if (
            config.backend == "cute"
            and inductor_config.cuda_backend == "helion"
            and (device := node1.get_device()) is not None
            and device.type == "cuda"
        ):
            if projected_operand(node2):
                return False
            if projected_operand(node1):
                if not scheduler.can_buffer_be_removed_through_fusion(
                    next(iter(node1.get_buffer_names())), node2.get_operation_names()
                ):
                    return False
            elif (
                isinstance(node1, SchedulerNode)
                and not node1.is_reduction()
                and (
                    (node2.is_reduction() and node2.is_native_matmul())
                    or (
                        not node2.is_reduction()
                        and node1.group[1][0] == 1
                        and isinstance(node2, (SchedulerNode, FusedSchedulerNode))
                    )
                )
            ):
                shared_data_score = (
                    project_dot_prologue(scheduler, node1, node2) or shared_data_score
                )
        if masked_into_looped_split(node1, node2) or (
            reduction_beside_parts_kept_whole(node1, node2)
        ):
            return False
        # FusedMixOrderReductions also asks can_fuse() about extending
        # either side of an existing pair. Check the extension for tail
        # support, and the combined non-contiguous side as
        # takes_mix_order_pair() does.
        # Otherwise, adding y = x * x and y.sum(0) to x.sum(1), x.sum(0)
        # makes the wrapper read y before its allocation (UnboundLocalError):
        #     helion_fused_sum_0(..., reinterpret_tensor(buf3, ...), ...)
        #     buf3 = empty_strided_cuda(...)
        #     helion_fused_mul_1(..., reinterpret_tensor(buf3, ...))
        if (
            inductor_config.cuda_backend == "helion"
            and node1.is_reduction()
            and (device := node1.get_device()) is not None
            and device.type == "cuda"
            and isinstance(
                pair := scheduler.get_fused_node(node1), FusedMixOrderReductions
            )
        ):
            if node1 is pair.node2 and (
                holds_reduction_prologue(node1, node2) or not orders_partials(node2)
            ):
                return False
            if not supports_mix_order_tail(pair.node1, node2):
                return False
            from .mix_order import mixed_epilogue_pays

            # The nested check on a mixed pair does not try loop reordering.
            # A sum over r reads a[x, r], but its epilogue can read the same
            # a[(z * Y + y), r]. Without a score it runs separately:
            #     out0[tile_y, tile_x] = torch.sum(tmp0, -1)
            #     ...  # another kernel reads a and the statistic back
            # Count normalized full-size accesses without changing any loops.
            # The usual vertical check must still match the statistic. For
            # (a * a.sum(-1, True)).view_as(skip) + skip we can then emit
            #     tmp1 = torch.sum(tmp0, -1).reshape([tile_y, tile_x, 1])
            #     out0[tile_y, tile_x, :] = tmp0 * tmp1 + tmp2
            if (
                shared_data_score == 0
                and node1 is pair.node1
                and mixed_epilogue_pays(node1, node2)
            ):
                total = sympy_product(MixOrderReduction.get_numel_rnumel(node1))
                if node2.group[1][0] == total:
                    shared_data_score = fusion_savings(node1, node2, total)
        if backend := split_backend(scheduler, node1, node2):
            # After discovery Inductor checks the surviving groups again.
            # This time the loops may already match without a reindex.
            backend.split_reindexes.pop((node1, node2), None)
        if HelionChoices.mix_order_reductions(node1, node2):
            shared_data_score = max(
                shared_data_score, MixOrderReduction.get_fusion_score(node1, node2)
            )
        elif shared_data_score == 0 or (
            # For v = g * s, return v.sum(), v.mean(), (v * g).sum(): the
            # split of v.sum() may compute v itself. It joins the others,
            # and then has the scalar s in common with v, 4 bytes. That is
            # no reason to store v and read it back:
            #     tmp0 = in0[tile_x, tile_r]  # v
            backend is not None
            and isinstance(total := node1.group[1][0], sympy.Integer)
            and shared_data_score < total
        ):
            shared_data_score = (
                reindex_onto_reduction(scheduler, node1, node2)
                or shared_data_score
                or HelionChoices.align_matmul_reduction(node1, node2)
            )
        if inductor_config.cuda_backend == "helion" and (
            strands_value(node1, node2) or strands_value(node2, node1)
        ):
            return False
        return InductorChoices.can_fuse(scheduler, node1, node2, shared_data_score)

    @staticmethod
    def can_fuse_horizontal(
        scheduler: Scheduler,
        node1: BaseSchedulerNode,
        node2: BaseSchedulerNode,
        shared_data_score: int,
    ) -> bool:
        """InductorChoices.can_fuse_horizontal(), and a mix-order pair that
        helion.inductor fuses itself (mix_order_reductions(), before PyTorch
        2.17) whatever the data it shares, as Inductor takes the pairs it
        fuses."""
        return HelionChoices.mix_order_reductions(
            node1, node2
        ) or InductorChoices.can_fuse_horizontal(
            scheduler, node1, node2, shared_data_score
        )

    @staticmethod
    def score_fusion(
        scheduler: Scheduler, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> Sortable:
        """InductorChoices.score_fusion(), which ranks a mix-order pair that
        helion.inductor fuses itself (mix_order_reductions(), before PyTorch
        2.17) by the elements of its array, as Inductor ranks the pairs it
        fuses (MixOrderReduction.get_fusion_score()), with the template and
        node-type scores Inductor gives them. Its buffer-overlap score stays
        the one InductorChoices computed, where Inductor's
        score_fusion_memory() gives such a pair 0: it only breaks ties of the
        memory score. When a matrix has both a pointwise reader and a
        terminal sum or maximum, prefer the dot and pointwise pair on a
        tie so both readers can use the dot tile. For a returned matmul
        epilogue read by a row reduction, break ties with the proximity
        score only (reduce_matmul_side_output()). A split alone receives the
        score of its reindexed trial, including loads that a sibling split
        can share (sibling_split_bytes()). If a pending epilogue feeds
        only this split and possibly the graph output, sharing a sibling
        load raises its trial to the rank of same-kind pairs (type 1).
        Prefer a ready producer with a competing reduction reader when
        the split saves at least as much full-size traffic (compare_split,
        type 2), unless a mixed pair can share the whole tile."""
        if backend := split_backend(scheduler, node1, node2):
            if trial := backend.split_reindexes.get((node1, node2)):
                # Preserve an opportunity to share the entire tile. Otherwise
                # prefer the split before sibling sums join one another and
                # use proximity, not broadcasts, to order tied siblings.
                if (
                    trial.full_bytes
                    and isinstance(node1, SchedulerNode)
                    and compare_split(
                        scheduler,
                        backend,
                        node1,
                        node2,
                        trial.reads,
                        trial.x,
                        tie=True,
                    )
                ):
                    return dataclasses.replace(
                        trial.score, node_type_score=2, memory_score=trial.full_bytes
                    )
                return trial.score
        # InductorChoices.score_fusion() returns a FusionScore, typed Sortable.
        score = cast(
            "FusionScore", InductorChoices.score_fusion(scheduler, node1, node2)
        )
        # A mix-order kernel never accepts an earlier producer. With
        # t = x.sigmoid(); return t, t.sum(0), t.sum(1), taking the sums
        # first leaves a separate sigmoid kernel:
        #     out0[tile_x] = torch.sigmoid(tmp0)
        #     ...
        #     tmp0 = in0[tile_y, tile_x, :]
        # A later y = x + x.sum(-1, True) can likewise be taken by the
        # split of y.sum(0) before it joins the tile that computes y.
        # Score the [x, r] computation ahead of either pair, unless it
        # needs every potential partner's finished sum over x. For groups
        # formed after this ranking see strands_mix_producer().
        pw, inner = (node2, node1) if node1.is_reduction() else (node1, node2)
        if (
            isinstance(inner, SchedulerNode)
            and isinstance(pw, SchedulerNode)
            and (backend := split_backend(scheduler, pw, inner)) is not None
            and (partners := backend.mix_siblings.get(inner))
            and partners - pw.ancestors
            and isinstance(pw.node, ComputedBuffer)
            and isinstance(pw.node.data, Pointwise)
            and pw.group[1][0] == MixOrderReduction.get_numel(inner)
            and backend.prefers_mix_tile(pw, inner)
        ):
            # A view can make the same read look different in the two
            # loops: x[i, j, k] and x[i, j * K + k]. Counting just a
            # common scale[i] loses even the node-type preference to
            # the much larger score of the two sums, leaving a separate
            # pointwise kernel to load x again. Count the common reads
            # after merging contiguous dimensions, as can_take_terms does.
            # A strided weight w[2 * k] would make the reduction group
            # non-contiguous, so the sums could no longer mix. Don't
            # give that pair any extra credit for the shared x.
            memory = score.memory_score
            numel = pw.group[1][0]
            if isinstance(
                numel, sympy.Integer
            ) and MixOrderReduction.is_contiguous_node(pw):
                memory = max(memory, fusion_savings(pw, inner, numel, forward=()))
            return dataclasses.replace(score, node_type_score=2, memory_score=memory)
        # For y = a @ b, return y.sum(-1), y.relu(), a tie by memory
        # can put the two readers together first. Attach the pointwise
        # to the dot first so its tile can also supply the partial sums.
        if (
            inductor_config.cuda_backend == "helion"
            and config.backend == "cute"
            and isinstance(node1, SchedulerNode)
            and isinstance(node1.node, ComputedBuffer)
            and node1.is_native_matmul()
            and not node2.is_reduction()
            and any(
                isinstance(user.node, SchedulerNode)
                and HelionChoices.matmul_reduction([node1, node2, user.node])
                for output in node1.get_outputs()
                for user in output.users
            )
        ):
            return dataclasses.replace(score, node_type_score=1)
        if HelionChoices.mix_order_reductions(node1, node2):
            return dataclasses.replace(
                score,
                template_score=1
                + (node1.is_template() == inductor_config.epilogue_fusion_first),
                node_type_score=1,
                memory_score=MixOrderReduction.get_fusion_score(node1, node2),
            )
        if reduce_matmul_side_output(scheduler, node1, node2):
            # Rank adjacent to the consumer, keeping Inductor's node-type,
            # memory and buffer-overlap preferences ahead of this tie break.
            return dataclasses.replace(score, proximity_score=0)
        return score

    def reduction_split_factor(
        self,
        device: torch.device,
        reduction_numel_hint: int,
        numel_hint: int,
        inner_reduction: bool,
    ) -> int:
        """Inductor's number of chunks for a split reduction, moved to the
        nearest number, within a factor of 2, that divides the rdim: the first
        kernel then reads whole chunks, with no mask past the end of the rdim.
        var_mean over N, H and W of a channels-last [128, 144, 56, 56], an rdim
        of 401408, in Inductor's 591 chunks of 680 (472 past the end):

            for tile_y, tile_x in hl.tile([591, 144]):
                for tile_r in hl.tile(680):
                    tmp3 = hl.load(in0, [tile_x.index.reshape([tile_x, 1])
                        + 144*(((tile_r.index + 680*tile_y.index.reshape(
                        [tile_y, 1, 1])) % 401408))], extra_mask=tmp2...)

        and in 512 chunks of 784, a tile of a view of in0 with no mask:

            for tile_y, tile_x in hl.tile([512, 144]):
                for tile_r in hl.tile(784):
                    tmp0 = in0[tile_y, tile_r, tile_x]"""
        split = super().reduction_split_factor(
            device, reduction_numel_hint, numel_hint, inner_reduction
        )
        if device.type != "cuda" or inductor_config.cuda_backend != "helion":
            return split
        if (
            split > 1
            and config.backend == "cute"
            and HelionChoices.defer_matmul_reduction_split(
                reduction_numel_hint, numel_hint, device
            )
        ):
            return 1
        node = V.graph.current_node
        # Inductor asks again when reducing the partial statistics.
        if node is not None and node.meta.get(MATMUL_WELFORD) == (
            numel_hint,
            reduction_numel_hint,
        ):
            return 1
        layout = HelionChoices.layout_split(reduction_numel_hint, numel_hint, split)
        if layout is not None and (
            split > 1
            or (
                HelionChoices.layout_split_pays(reduction_numel_hint, numel_hint)
                and not HelionChoices.reads_runs(
                    layout, reduction_numel_hint, numel_hint, device
                )
                and not HelionChoices.batch_norm_stays_whole(
                    layout, reduction_numel_hint, numel_hint, device, inner_reduction
                )
            )
        ):
            # The split's first kernel reduces runs or row groups of the input.
            # Stock Inductor reduces the whole rdim or its own chunks. Where it
            # is persistent, its Welford takes the loop's scaled mean where the
            # sum of a run overflows (HelionKernel.welford()). layout_split()
            # read the node. The mark is that kernel's shape, its numel and
            # rdim (HelionKernel.first_kernel_of_layout_split()).
            node.meta[SPLIT_LAYOUT] = (
                numel_hint * layout,
                reduction_numel_hint // layout,
            )
            return layout
        if split <= 1 or reduction_numel_hint % split == 0:
            return split
        divisors = [
            d
            for d in sympy.divisors(reduction_numel_hint)
            if max(2, split // 2) <= d <= 2 * split
        ]
        return min(divisors, key=lambda d: abs(d - split), default=split)

    @staticmethod
    def layout_split_pays(reduction_numel: int, numel: int) -> bool:
        """Whether a reduction Inductor would not split reads enough values
        for the layout split's second kernel to pay: MIN_LAYOUT_SPLIT_VALUES
        or more. Under the CuTe backend, whose unsplit kernel loads an NCHW
        flat tile's lanes as packets and reduces each output in one CTA,
        WIDE_LAYOUT_SPLIT_VALUES or more, or MIN_LAYOUT_SPLIT_VALUES or more
        over rdims longer than MAX_UNSPLIT_RDIM; the evidence for that bound
        (WIDE_LAYOUT_SPLIT_VALUES) is the CuTe backend's alone."""
        values = reduction_numel * numel
        if config.backend != "cute":
            return values >= MIN_LAYOUT_SPLIT_VALUES
        return values >= WIDE_LAYOUT_SPLIT_VALUES or (
            values >= MIN_LAYOUT_SPLIT_VALUES and reduction_numel > MAX_UNSPLIT_RDIM
        )

    @staticmethod
    def batch_norm_stays_whole(
        runs: int,
        reduction_numel: int,
        numel: int,
        device: torch.device,
        inner_reduction: bool,
    ) -> bool:
        """Whether the reduction V.graph.current_node lowers, which Inductor
        would not split and whose layout split would pay (layout_split_pays()),
        is a BatchNorm in training that keeps its one kernel under the CuTe
        backend: fewer than WHOLE_BATCH_NORM_VALUES values over at most
        WHOLE_BATCH_NORM_OUTPUTS outputs (whole_batch_norm_fits()), and,
        over a plain input (batch_norm_in_training()), where that kernel keeps
        the SMs busy over its `runs` runs (fills_the_sms()), over a cat of
        channels (batch_norm_over_parts()) where that kernel is persistent
        (parts_stay_persistent()). A sum of a BatchNorm's input gradient
        over 16-bit values (gradient_sums_stay_whole()) keeps it on the same
        values and outputs bounds where its channels keep the SMs busy
        (fills_the_sms() without one trip, the same for all sums in the
        region)."""
        if not HelionChoices.whole_batch_norm_fits(reduction_numel, numel):
            return False
        node = V.graph.current_node
        if node is not None and batch_norm_over_parts(node):
            whole = HelionChoices.parts_stay_persistent(
                node, reduction_numel, inner_reduction
            )
            # HelionScheduling.rolls_factory_rdim() holds the rdim as the one
            # block judged here (HelionKernel.parts_kept_whole()); a lowering
            # that judges otherwise clears the mark.
            node.meta[PARTS_KEPT_WHOLE] = whole
            return whole
        if node is None:
            return False
        if batch_norm_in_training(node):
            return fills_the_sms(node, runs, reduction_numel, numel, device)
        return gradient_sums_stay_whole(node) and fills_the_sms(
            node, runs, reduction_numel, numel, device, one_trip=False
        )

    @staticmethod
    def parts_stay_persistent(
        node: torch.fx.Node, reduction_numel: int, inner_reduction: bool
    ) -> bool:
        """Whether the one kernel of FX node `node`, a BatchNorm over a cat of
        channels (batch_norm_over_parts()), reads its rdim of `reduction_numel`
        values as one persistent block, the form stock Inductor's persistent
        kernel takes (each part loaded behind its channel range, flat over the
        rdim): stock compiles it persistent (STOCK_PERSISTENT_RDIM), the
        backend holds that masked rdim in one block
        (Backend.prefers_persistent_padded_reduction()), and the cat's values
        sum exactly within a binade in any order (binade_sums_exact(): bf16 and
        fp16). DenseNet's BatchNorm over a cat of 64 + 32 bf16 channels of 4
        images of 56 x 56 (rdim 12544): its layout split's three kernels ran
        7.12 us, the one persistent kernel 3.66 us (GB300, cold full searches).
        Past either bound the one kernel would loop over the rdim with every
        part behind its mask, and the layout split, which reads each part's
        runs as views, pays: 128 images of 16 x 16 (rdim 32768) keep their
        split. A float32 cat keeps it too: the CuTe backend sums a thread's
        lanes of the block in one chain where stock's Triton kernel sums in a
        tree (KNOWN_GAPS.md's cute-persistent-lane-sums-chain), and the float32
        cat of the shape above, one block, had a constant channel's output
        1006 float32 spacings off at its searched config (stock's 245), where
        the layout split's partial sums keep it exact."""
        value = input_sources(node)[-1].meta.get("val")
        stock = STOCK_PERSISTENT_RDIM["inner" if inner_reduction else "other"]
        return (
            isinstance(value, torch.Tensor)
            and binade_sums_exact(value.dtype, reduction_numel)
            and reduction_numel <= stock
            # A tensor its output adds, read only after the reductions, would
            # make the backend keep its default for the block, a loop over
            # every part behind its mask (late_rdim_reads()); the layout split
            # reads each part's runs as views.
            and not late_rdim_reads(node)
            and get_backend(config.backend).prefers_persistent_padded_reduction(
                reduction_numel, masked=True
            )
        )

    @staticmethod
    def whole_batch_norm_fits(reduction_numel: int, numel: int) -> bool:
        """The sizes at which a BatchNorm in training keeps its one kernel
        under the CuTe backend (batch_norm_stays_whole()): fewer than
        WHOLE_BATCH_NORM_VALUES values over at most WHOLE_BATCH_NORM_OUTPUTS
        outputs."""
        return (
            config.backend == "cute"
            and reduction_numel * numel < WHOLE_BATCH_NORM_VALUES
            and numel <= WHOLE_BATCH_NORM_OUTPUTS
        )

    @staticmethod
    def reads_runs(
        runs: int, reduction_numel: int, numel: int, device: torch.device
    ) -> bool:
        """Whether the reduction V.graph.current_node lowers, over `runs` runs
        of its input (layout_split()), is one HelionKernel reads as a tile of
        its runs (HelionKernel.rdim_runs()): a sum, mean, prod, amax, amin or
        any over at most REDUCTION_RUNS_MAX runs. Where Inductor would not split
        such a reduction and the layout split would pay (layout_split_pays()),
        it keeps its one kernel rather than take the layout split: the sum over
        N and W of a [4, 1024, 364] bf16 tensor beside its masked copy (Demucs's
        sum_a05c10ed018a, whose 1.5M values over rdims of 1456
        layout_split_pays() now leaves unsplit under the CuTe backend before
        this is asked) read the runs side by side in one kernel of 2.30 us on a
        GB300, where the split's two kernels took 1.82 and 1.09 us and a launch.
        Under the CuTe backend, not one whose input reads another reduction (the
        sum of (x - x.mean(...)) ** 2, a variance): HelionKernel.rdim_runs()
        leaves such a kernel to the flat rdim there, and the layout split, where
        it pays, reads its runs as views. Also under the CuTe backend, a
        var_mean over at most UNROLL_RUNS_MAX runs whose statistics normalize
        its input (normalized_by()), a BatchNorm in training, and not over a
        cat or a pad (reads_masked_parts()), where its kernel keeps the SMs
        busy (fills_the_sms()): its persistent kernel reads each run as a
        load of its own (unroll_runs()), or its flat rdim where the
        runs are whole packets that one trip keeps (flat_packet_runs()), as
        for an NCHW [16, 128, 28, 28] bf16 with its running statistics
        (better-benchmark's var_mean_0c1c9fc832f4_f584d38d), which ran faster
        than the layout split's three kernels (GB300). The layout split pays
        for a var_mean that only reduces, whose loop over the rdim
        HelionKernel.rdim_runs() reads flat, and for one over a cat or a pad,
        whose runs it does not unroll (masked_parts())."""
        # layout_split() took the node's op, an aten reduction.
        node = cast("torch.fx.Node", V.graph.current_node)
        target = cast("torch._ops.OpOverload", node.target)
        if target.overloadpacket in WELFORD_RUN_REDUCTIONS:
            return (
                config.backend == "cute"
                and runs <= UNROLL_RUNS_MAX
                and reduction_numel <= PERSISTENT_WELFORD_RDIM
                and not reads_reduction(node)
                and batch_norm_in_training(node)
                and fills_the_sms(node, runs, reduction_numel, numel, device)
            )
        return (
            runs <= REDUCTION_RUNS_MAX
            and target.overloadpacket in RUN_REDUCTIONS
            and not (config.backend == "cute" and reads_reduction(node))
        )

    @staticmethod
    def layout_split(reduction_numel: int, numel: int, split: int) -> int | None:
        """The split of the reduction V.graph.current_node lowers. A CuTe
        column Welford that Inductor splits may reduce whole groups of a
        matmul's rows (matmul_welford_parts()). Otherwise each chunk is
        one contiguous run of the input (contiguous_run()): sum, var_mean
        and the like over N, H and W of an NCHW [32, 256, 56, 56] in 32
        chunks of H * W. Inductor's split then reduces each run of 3136 values
        first, a tile of a view of the input, and the 32 partials of each
        channel after, with its own
        math (create_multilayer(), split Welford), where its split of the flat
        reduction index runs its chunks across N. The first kernel reads the
        runs as the 8192 rdims of a view (N and C, whose strides join):

            for tile_r in hl.tile(3136):
                tmp0 = in0[tile_x, tile_r].to(torch.float32)

        rather than in0[3136*tile_x + 802816*(tile_r.index // 3136) + ...],
        whose division and remainder keep the loads from being vectors. The
        split is asked of whether Inductor would split (one kernel reduces
        over N and H * W apart only as a tile of their runs,
        HelionKernel.rdim_runs(); reduction_split_factor() takes the split
        where Inductor would not only where layout_split_pays(), and not
        where the kernel reads the runs as that tile, reads_runs(), nor for a
        BatchNorm in training that keeps its one kernel,
        batch_norm_stays_whole()), but not of the second reduction, over the
        partials, nor of another reduction than the node's own: None then,
        and when the layout is not static. For the contiguous run split,
        the run must be at least MIN_SPLIT_RUN and shorter than the rdim.

        Where Inductor's `split` asks for more chunks than there are runs,
        each run is cut into equal pieces (split_runs()): the first kernel
        then has about Inductor's parallelism, and each chunk is still one
        contiguous piece of a run, a tile of a view. The sum over N and W of
        [4, 128, 23212], whose 4 runs per channel Inductor would split in 7,
        is split in 8 chunks of 11606: 1024 rdims for the first kernel where
        512 rdims of 23212 left the 152 SMs of a GB300 half idle."""
        node = V.graph.current_node
        if node is None or node.op != "call_function" or isinstance(node.target, str):
            return None
        normalized = normalize_function(
            node.target, node.args, node.kwargs, normalize_to_only_use_kwargs=True
        )
        if normalized is None:
            return None
        x, dims = normalized.kwargs.get("input"), normalized.kwargs.get("dim")
        if isinstance(dims, int):
            dims = [dims]
        if (
            not isinstance(x, torch.fx.Node)
            or not isinstance(value := x.meta.get("val"), torch.Tensor)
            or not isinstance(dims, (list, tuple))
            or not dims
            or not all(isinstance(n, int) for n in (*value.shape, *value.stride()))
        ):
            return None
        rnumel = math.prod(value.shape[d % value.dim()] for d in set(dims))
        if rnumel != reduction_numel or value.numel() != rnumel * numel:
            return None
        if (
            split > 1
            and config.backend == "cute"
            and inductor_config.triton.persistent_reductions
            and node.target
            in (torch.ops.aten.var_mean.correction, torch.ops.aten.var.correction)
        ):
            parts = matmul_welford_parts(x, value, dims, rnumel, numel)
            if parts is not None:
                node.meta[MATMUL_WELFORD] = (numel, parts)
                return parts
        run = contiguous_run(value, dims)
        if not MIN_SPLIT_RUN <= run < rnumel:
            return None
        return HelionChoices.split_runs(rnumel // run, run, split)

    @staticmethod
    def split_runs(runs: int, run: int, split: int) -> int:
        """The number of chunks of a layout split of `runs` contiguous runs
        of `run` values each, where Inductor's split asks for `split` chunks:
        the runs as they are when there are as many, else each run cut into
        k equal pieces (k a divisor of the run that leaves MIN_SPLIT_RUN
        values or more per piece), so that no chunk crosses a run and the
        first kernel reads the chunks as a tile of a view. Of the counts of
        chunks that gives:

        - the nearest to `split` within a factor of 2 of it, the window
          reduction_split_factor() also moves Inductor's split within to
          divide an rdim: x.mean((0, 2, 3)) of an NCHW [8, 32, 256, 256],
          8 runs of 65536 per channel, takes Inductor's 16 chunks as 2 per
          run (26 us on a B200, quick autotune, where one chunk per run took
          53 us); 4 runs of 23212 = 4 * 7 * 829 at a split of 64 take 56
          chunks of 1658, not 112. The nearest can lie below `split` and,
          before sm100, leave chunks that Inductor splits again (4 runs of
          20000 at a split of 10 take 8 chunks of 10000, past its 8192
          threshold for their 64 outputs), as reduction_split_factor()'s
          pieces did before this rule;
        - where the run's divisors skip that window, the fewest that reach
          `split`, up to MAX_SPLIT_RUNS_OVERSHOOT times it: the sum over N
          and W of a bf16 [4, 8, 371372] (better-benchmark's
          sum_a200e61c94a5), 4 runs of 371372 = 4 * 227 * 409 per channel at
          Inductor's split of 76, takes 908 chunks of 1636, two kernels with
          no division (4.8 us for the first on a GB300). The most below the
          window, 16 chunks of 92843, leave chunks Inductor splits again, in
          5 of 18569 under a tail mask, read through // and % of a flat view,
          with a third kernel (13.0 us for the first);
        - else the most up to twice `split`: 3 runs of 3165152 = 2**5 * 98911
          at a split of 203 take 96 chunks, not 296733 of 32 values, whose
          partials the second kernel would read 296733 per output."""
        if runs >= split:
            return runs
        counts = [runs * k for k in sympy.divisors(run) if run // k >= MIN_SPLIT_RUN]
        near = [c for c in counts if split <= 2 * c <= 4 * split]
        if near:
            return min(near, key=lambda c: abs(c - split))
        above = [c for c in counts if split <= c <= MAX_SPLIT_RUNS_OVERSHOOT * split]
        if above:
            return min(above)
        return max(c for c in counts if c <= 2 * split)

    def uuid(self) -> None:
        # The FX graph cache key already holds what these choices read:
        # Inductor's config (cuda_backend, triton.*), helion.inductor.config
        # (which helion.inductor registers with Inductor; its _source_hash covers
        # the backends' matmul rules), the device, by its name in the system
        # info, and torch.backends.cuda.matmul.fp32_precision (Inductor's own
        # cuda_matmul_settings).
        return None

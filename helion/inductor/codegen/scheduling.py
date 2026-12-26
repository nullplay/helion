from __future__ import annotations

import contextlib
import functools
from itertools import zip_longest
import math
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import sympy
import torch
from torch._inductor import config
from torch._inductor import lowering
from torch._inductor import metrics
from torch._inductor.codegen import triton_combo_kernel
from torch._inductor.codegen.common import BackendFeature
from torch._inductor.codegen.common import OpOverrides
from torch._inductor.codegen.common import WorkspaceZeroMode
from torch._inductor.codegen.simd import SIMDScheduling
from torch._inductor.codegen.simd_kernel_features import DisableReduction
from torch._inductor.codegen.simd_kernel_features import EnableReduction
from torch._inductor.codegen.triton import TritonScheduling
from torch._inductor.custom_graph_pass import CustomSchedulerPass
from torch._inductor.custom_graph_pass import get_hash_for_files
from torch._inductor.dependencies import WeakDep
from torch._inductor.ir import ComputedBuffer
from torch._inductor.ir import ConcatKernel
from torch._inductor.ir import Reduction
from torch._inductor.ops_handler import OpsHandler
from torch._inductor.runtime.hints import DeviceProperties
from torch._inductor.scheduler import BaseSchedulerNode
from torch._inductor.scheduler import ForeachKernelSchedulerNode
from torch._inductor.scheduler import FusedMixOrderReductions
from torch._inductor.scheduler import FusedSchedulerNode
from torch._inductor.scheduler import MixOrderReduction
from torch._inductor.scheduler import Scheduler
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.utils import get_fused_kernel_name
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import Where

from ..._compiler._inductor.template_buffer import HelionTemplateBuffer
from ..._compiler.backend import HandlerOpOverrides
from ..._compiler.backend_registry import get_backend
from ..._compiler.metal._constants import MAX_DIRECT_BUFFER_SLOTS
from ..._utils import next_power_of_2
from ...autotuner.config_spec import generic_block_size_default
from ...runtime.settings import Settings
from .. import config as helion_config
from ..choices import HelionChoices
from ..choices import PointwiseLoops
from ..choices import SplitReindex
from ..choices import fused_reindex
from ..choices import restore_unfused_reindex
from ..mix_order import HelionMix
from ..mix_order import blocks_tile_user
from ..mix_order import can_share_tile
from ..mix_order import can_take_terms
from ..mix_order import grouped_pair
from ..mix_order import lost_partners
from ..mix_order import plain_pair
from ..mix_order import preserve_mix_input
from ..mix_order import split_sum
from ..support import DTYPE_SHAPE_PROPAGATION
from ..support import MIX_ORDER_FINISHES
from ..support import MIX_ORDER_REDUCTION
from ..support import ONLINE_SOFTMAX
from ..support import UPCAST_TO_FP32
from ..support import dot_layouts
from ..support import factory_names_rdim
from ..support import joins_loops
from ..support import mix_order_split
from ..support import numerics_modes
from ..support import python_wrapper
from .kernel import ARG_REDUCTIONS
from .kernel import REDUCTIONS
from .kernel import SEGMENT_REDUCTIONS
from .kernel import GroupedFold
from .kernel import HelionKernel
from .kernel import MatmulReduction
from .kernel import masked_parts
from .kernel import partial_order
from .kernel import partials_sum_source
from .overrides import HelionOverrides
from .sequence import module_key
from .sequence import note_definition
from .sequence import predecessor
from .tiling import PACKET_BYTES
from .tiling import UNROLLED_RDIM_MAX
from .tiling import contiguous_reads
from .tiling import natural_tiling
from .tiling import runs_along_x
from .tiling import static_int

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Sequence

    from torch._inductor.codegen.multi_kernel import MultiKernel
    from torch._inductor.codegen.simd import SIMDKernel
    from torch._inductor.codegen.simd_kernel_features import SIMDKernelFeatures
    from torch._inductor.dependencies import MemoryDep
    from torch._inductor.loop_body import LoopBody
    from torch._inductor.tiling_utils import CoalesceVarAnalysis


# On PyTorch 2.16 builds predating the row epilogue hook,
# SIMDKernelFeatures need not have a separate indexing schedule.
_HAS_MATMUL_ROW_EPILOGUE = hasattr(
    SIMDScheduling, "_codegen_native_matmul_row_epilogue"
)


# Older Inductor versions need not have the feature builder and launch
# helper used by the partitioned combo path, or group the kernels that are
# left after fusion. Keep their separate launches.
_HAS_COMBO = (
    hasattr(triton_combo_kernel, "PartitionState")
    and hasattr(SIMDScheduling, "_kernel_features_from_nodes")
    and hasattr(SIMDScheduling, "_launch_kernel_and_cleanup")
    and hasattr(ForeachKernelSchedulerNode, "_filter_nodes_for_combo_kernel_grouping")
    and hasattr(Scheduler, "_combo_kernel_context_key")
)


# What a launch of its own costs, in waves of idle threads. On a B200 a loop
# over [n, 2], [n, 4] or [n, 8] beside one over [2048, 256] takes less time in
# a second launch from the point where its idle threads fill 4.0 to 4.5 waves
# of the device. The launch is 1.5 us.
LAUNCH_WAVES = 4


class GroupForeach:
    """Group the surviving loops of a list *after* ordinary fusion.

    For torch._foreach_mul([x, y], [x, x]), grouping first emits
        for tile_x in hl.tile(n, block_size=block_x):
            tmp0 = in0[tile_x]
            out0[tile_x] = tmp0 * tmp0
        for tile_x in hl.tile(n, block_size=block_x):
            tmp0 = in1[tile_x]
            tmp1 = in0[tile_x]
            out1[tile_x] = tmp0 * tmp1
    Normal fusion gives one loop that loads x once. It can also keep a
    sum with its producer, or a consumer with several members of a list.
    """

    def __init__(
        self, inner: Callable[[list[BaseSchedulerNode]], list[BaseSchedulerNode]] | None
    ) -> None:
        self.inner = inner

    def __call__(self, nodes: list[BaseSchedulerNode]) -> list[BaseSchedulerNode]:
        if self.inner is not None:
            nodes = self.inner(nodes)
        if (
            not nodes
            or not _HAS_COMBO
            or config.cuda_backend != "helion"
            or not joins_loops()
            or config.generate_intermediate_hooks
        ):
            return nodes
        # Don't request BackendFeature.FOREACH: that realizes each list
        # element before fusion. For a, b = torch._foreach_add([x, y], 1)
        # followed by a.sum(0), a.sum(1), it would store the entire a.
        # Ordinary lowering can emit in0[...] + 1 in both sums instead.
        # The FX operation identifies the list even after inlining.
        lists = {
            node for node in V.graph.graph.nodes if node.target in lowering.foreach_ops
        }
        # The other list Inductor registers is a cat's copies. A masked
        # pointwise cat needs no copies, and a pad can use ConcatKernel
        # for its fill and interior without taking a list of tensors.
        lists.update(
            origin
            for node in nodes
            if isinstance(node.node, ConcatKernel)
            for origin in node.node.get_origins()
            if origin.target is torch.ops.aten.cat.default
        )
        if not lists:
            return nodes
        scheduler = nodes[0].scheduler
        # Like Inductor's default combo grouping, only put siblings at
        # one topological level on the same device, stream and memory
        # pool in one launch. A list can itself have dependencies, e.g.
        # torch._foreach_add_([a, b], [b, a]).
        scheduler.nodes = nodes
        candidates = ForeachKernelSchedulerNode._filter_nodes_for_combo_kernel_grouping(
            nodes
        )
        members: dict[BaseSchedulerNode, object] = {}
        for node in ForeachKernelSchedulerNode.combinable_nodes(candidates):
            device = node.get_device()
            if device is None or device.type != "cuda":
                continue
            origins = (
                origin
                for sn in node.get_nodes()
                if isinstance(sn.node, ComputedBuffer)
                for origin in sn.node.get_origins()
                if origin in lists
            )
            if (op := next(origins, None)) is not None:
                members[node] = op
        if len(members) < 2:
            return nodes
        merged: dict[BaseSchedulerNode, BaseSchedulerNode] = {}
        for level in scheduler._topological_sort_nodes():
            groups: dict[tuple[Any, ...], list[BaseSchedulerNode]] = {}
            for node in level:
                if node in members:
                    key = (members[node], *scheduler._combo_kernel_context_key(node))
                    groups.setdefault(key, []).append(node)
            for (_, _, stream, pool), group in groups.items():
                if len(group) < 2:
                    continue
                combo = ForeachKernelSchedulerNode(
                    scheduler,
                    group,
                    use_custom_partition_algo=False,
                    enable_autotune=config.combo_kernels_autotune > 1,
                )
                scheduler.node_to_stream[combo] = stream
                scheduler.node_to_mempool[combo] = pool
                for name in combo.get_operation_names():
                    scheduler.name_to_fused_node[name] = combo
                merged.update(dict.fromkeys(group, combo))
        if not merged:
            return nodes
        return scheduler.topological_sort_schedule(
            list(dict.fromkeys(merged.get(n, n) for n in nodes))
        )


class CachedGroupForeach(GroupForeach, CustomSchedulerPass):
    def uuid(self) -> object:
        inner = None
        if isinstance(self.inner, CustomSchedulerPass):
            inner = self.inner.uuid()
            if inner is None:
                return None
        return get_hash_for_files((__file__,)), inner


def register_foreach() -> None:
    # Plain callable passes bypass Inductor's graph cache. Wrapping one in
    # a CustomSchedulerPass would make that graph cacheable by accident.
    inner = config._post_fusion_custom_pass
    if isinstance(inner, GroupForeach):
        return
    if inner is None or isinstance(inner, CustomSchedulerPass):
        config._post_fusion_custom_pass = CachedGroupForeach(inner)
    else:
        config._post_fusion_custom_pass = GroupForeach(inner)


# Ops HelionOverrides inherits from OpOverrides that mean the same in a Helion
# kernel: Python operators (BasicMathOpsMixin's a + b, a < b, ~a), which mean the
# same on torch tensors, and load_seed, ops.load(seeds, i), which reads seeds[i]
# through a 0-d view of the seed buffer, reinterpret_tensor(buf0, (), (), i):
#     tmp0 = in0[()]
# Not every inherited spelling does: BasicMathOpsMixin.mod writes a % b, which
# floors on torch tensors (-7 % 2 == 1) while Inductor's mod truncates (-1).
INHERITED_OPS = OrderedSet(
    [
        "load_seed",
        "add",
        "sub",
        "mul",
        "truediv",
        "neg",
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
        "and_",
        "or_",
        "xor",
        "bitwise_and",
        "bitwise_or",
        "bitwise_xor",
        "bitwise_not",
    ]
)
# Every op a Helion kernel emits: those HelionKernel (load, store, dot,
# check_bounds, ...) or HelionOverrides (exp, where, ...) implements, the
# inherited operators, SIMDKernel.store_reduction (which calls HelionKernel.store),
# indirect_indexing (whose symbol HelionKernel's indices read, see
# indirect_vars()) and the body's output. check_bounds, which the body of
# x.gather(1, arange-based index) holds next to its direct index, passes when
# Inductor proves the index in range (from its value ranges), and fails the
# compile with "Unsupported: check_bounds" otherwise.
HELION_OPS = (
    OrderedSet(
        name
        for cls in (HelionKernel, HelionOverrides)
        for name in vars(cls)
        if not name.startswith("_") and name in vars(OpsHandler)
    )
    | INHERITED_OPS
    | OrderedSet(["store_reduction", "indirect_indexing", "output"])
)


@functools.cache
def backend_ops(backend: str) -> OrderedSet[str]:
    """HELION_OPS less the ops that Helion's `backend` cannot compile.
    HelionOverrides writes an op as a torch call, e.g. torch.lgamma(x), which
    Helion compiles through the backend's Inductor op overrides. CuTe's have no
    lgamma, so a CuTe kernel with it would fail to compile with
    NotImplementedError; unsupported() names it instead: "Unsupported: lgamma".
    index_expr, value_expr and masked are HelionKernel code (hl.load, tile
    indices) rather than torch calls, rand is hl.rand(...), which CuTe
    compiles though its op overrides have no rand, and randn and randint64
    call helpers in rng.py."""
    cls = type(get_backend(backend).inductor_op_overrides())
    torch_calls = OrderedSet(
        name
        for name in vars(HelionOverrides)
        if name in vars(OpsHandler)
        and name
        not in ("index_expr", "value_expr", "masked", "rand", "randn", "randint64")
    )
    missing = OrderedSet(
        name for name in torch_calls if getattr(cls, name) is getattr(OpsHandler, name)
    )
    # Metal inherits a plain multiply, which can fuse with the next add.
    if cls.mul_rn is OpOverrides.mul_rn:
        missing.add("mul_rn")
    # hl._div_rn calls the backend's handler even under fast_math.
    handler = type(get_backend(backend).handler_op_overrides())
    if handler.div_rn is HandlerOpOverrides.div_rn:
        missing.add("div_rn")
    return HELION_OPS - missing


def has_dot(node: BaseSchedulerNode) -> bool:
    """Whether `node` holds a native matmul, which only HelionChoices lowers with
    cuda_backend "helion"."""
    return any(snode.is_native_matmul() for snode in node.get_nodes())


class Unsupported(RuntimeError):
    """A kernel that HelionKernel cannot emit yet. With cuda_backend "helion",
    it fails the compile, as HalideScheduling's Unsupported does."""


@functools.cache
def supported(backend: str) -> OrderedSet[str]:
    """The op and reduction names HelionKernel emits on Helion's `backend`."""
    return backend_ops(backend) | OrderedSet([*REDUCTIONS, "dot"])


def unsupported(node: SchedulerNode) -> list[str]:
    """What `node` uses that HelionKernel does not support: a dynamic shape, its
    op and reduction names that supported() lacks, e.g. "xor_sum",
    the numerics modes that are on (numerics_modes()), a CPU scalar input, a
    dynamic index, a direct index with a Where and an arg reduction over
    several dims."""
    body = node._body
    buffer = cast("ComputedBuffer", node.node)
    reduction_type = buffer.get_reduction_type()
    # HelionKernel tiles static sizes (supports_tiling()).
    if not all(isinstance(numel, (int, sympy.Integer)) for numel in node.group[1]):
        return ["dynamic_shape"]
    names = OrderedSet([*body.op_counts, *([reduction_type] if reduction_type else [])])
    # An arg reduction over several dims gets the flat index of its reduction
    # ranges, which loop reordering permutes: for torch.argmax(x) of a
    # transposed x, tile_r runs over x's storage, so its index is the storage
    # index of the max, not x's. Inductor passes the logical index along with
    # the value to Triton, MPS and C++, and to a backend with
    # BackendFeature.LOGICAL_INDEX_ARGREDUCE, which HelionScheduling does not
    # declare: HelionKernel.arg_reduce() reduces over tile_r's index.
    if isinstance(buffer.data, Reduction) and reduction_type in ARG_REDUCTIONS:
        dims = [size for size in buffer.data.reduction_ranges if size != 1]
        if len(dims) > 1:
            names.add("arg_reduction_over_dims")
    missing = [*sorted(names - supported(helion_config.backend)), *numerics_modes()]
    # x * torch.tensor(2.0): the kernel gets a CPU tensor, "Pointer argument
    # cannot be accessed from Triton (cpu tensor?)".
    if any(V.graph.is_unspec_arg(dep.name) for dep in node.read_writes.reads):
        missing.append("cpu_scalar_input")
    # x[:, :50] * 2 with a dynamic dim 1: the index holds that dim's stride,
    # "Unsupported Helion index: s27*((xindex//50)) + ...". An index may read
    # values (indirect0 in x.gather(1, i)), into a static dim: x[i] with a
    # dynamic dim 0 wraps a negative i by i + s0, "Unsupported Helion index: s0".
    known = OrderedSet([*body.var_ranges, *body.indirect_var_ranges])
    if not all(
        index.free_symbols <= known for index in body.indexing_exprs.values()
    ) or not all(
        isinstance(size, (int, sympy.Integer))
        for size in body.indirect_var_ranges.values()
    ):
        missing.append("dynamic_index")
    # x[torch.arange(10) - 1] wraps -1 at Where(p0 - 1 < 0, p0 + 9, p0 - 1),
    # which HelionKernel's index printer and bounds do not take.
    if any(index.has(Where) for index in body.indexing_exprs.values()):
        missing.append("where_index")
    return missing


def check_supported(nodes: Iterable[BaseSchedulerNode]) -> None:
    """Raises Unsupported for a C++ or FX wrapper, or for what one of `nodes`
    uses that HelionKernel does not support (unsupported())."""
    if not python_wrapper():
        raise Unsupported("cpp_wrapper" if V.graph.cpp_wrapper else "fx_wrapper")
    if missing := OrderedSet(
        name for node in nodes for name in unsupported(cast("SchedulerNode", node))
    ):
        raise Unsupported(", ".join(missing))


def define_partials_sum(
    splits: int,
    rnumel: int,
    casts: tuple[torch.dtype, ...] = (),
    *siblings: tuple[torch.dtype, ...],
) -> str:
    """The name of the wrapper's Helion kernel that sums a mix-order
    reduction's float32 [splits, rnumel] partials over the splits
    (HelionKernel.mix_order_partial_finishes()), defined once per shape
    and cast sequence and tuned on its first call alone."""
    source = partials_sum_source(splits, rnumel, casts, *siblings)
    wrapper = V.graph.wrapper_code
    if source in wrapper.src_to_kernel:
        return wrapper.src_to_kernel[source]
    name = f"helion_partials_sum_{wrapper.next_kernel_suffix()}"
    wrapper.src_to_kernel[source] = name
    wrapper.add_import_once("from torch._inductor.codecache import PyCodeCache")
    if helion_config.tune_in_sequence:
        wrapper.add_import_once(
            "from helion.inductor.kernel_sequence import "
            "in_sequence as helion_in_sequence"
        )
    wrapper.define_kernel(
        name,
        HelionScheduling.format_kernel_definition(name, source),
        gpu=False,
        standalone=True,
    )
    return name


class HelionScheduling(SIMDScheduling):
    """Inductor's CUDA scheduling for cuda_backend "helion", as HalideScheduling
    is for "halide", and the MPS device's under helion.backend "metal"
    (helion.inductor._register_mps()): every kernel is a Helion kernel, and a
    kernel HelionKernel cannot emit fails the compile with Unsupported."""

    kernel_type = HelionKernel  # pyrefly: ignore [bad-assignment]

    def __init__(self, scheduler: Scheduler | None) -> None:
        super().__init__(scheduler)
        self._template_scheduling = TritonScheduling(scheduler)
        self.mix_siblings: dict[SchedulerNode, OrderedSet[str]] = {}
        # A possible mixed partner outranks the shared-store tie rule
        # even when the partner does not sum, e.g. (x*y).prod(-1).
        self.mix_splits: OrderedSet[str] = OrderedSet()
        self.group_fold: GroupedFold | None = None
        self.mix_terms: dict[SchedulerNode, tuple[LoopBody, SchedulerNode]] = {}
        self.readers: dict[str, list[SchedulerNode]] | None = None
        self.full_readers: dict[str, list[SchedulerNode]] | None = None
        self.split_readers: dict[tuple[Any, MemoryDep], list[SchedulerNode]] | None = (
            None
        )
        self.split_reindexes: dict[
            tuple[BaseSchedulerNode, BaseSchedulerNode], SplitReindex
        ] = {}
        # For HelionKernel.partial_orders, by codegen_mix_order_reduction().
        self.partial_orders: dict[str, list[int]] = {}

    @functools.cached_property
    def settings(self) -> Settings:
        """What the environment gives every kernel of this graph."""
        return Settings(backend=helion_config.backend)

    @classmethod
    def get_backend_features(cls, device: torch.device) -> OrderedSet[BackendFeature]:
        # Only what HelionKernel emits: in-place buffers, where an output takes
        # over the storage of an input of the kernel (kernel_params()). Without
        # the others, Inductor lowers scan and sort to aten kernels rather than
        # to ops Helion lacks. BUCKETIZE gives both bucketize and searchsorted
        # to HelionKernel.bucketize(), which emits the search inside the fused
        # kernel on CUDA. Where Inductor gates its mix-order check on a
        # feature (PyTorch 2.17:
        # https://github.com/pytorch/pytorch/pull/207497; before that it
        # asked for the Triton backend by name, which
        # HelionChoices.mix_order_reductions() answers), the mix-order pairs
        # of codegen_mix_order_reduction(), which can_fuse_mix_order() picks;
        # where it gates them on features (#207499), the dtypes and shapes
        # CSEProxy propagates and the fp32 compute of fp16 and bf16
        # (HelionCSEProxy._default(), upcast_compute_type()); and where it
        # gates its online softmax rewrite on one (#207498), that rewrite,
        # whose online_softmax_reduce HelionKernel emits (HelionPostGradPass
        # applies a copy of the rewrite before 2.17).
        features = OrderedSet([BackendFeature.INPLACE_BUFFERS])
        if device.type == "cuda":
            features.add(BackendFeature.BUCKETIZE)
        for feature in (
            MIX_ORDER_REDUCTION,
            DTYPE_SHAPE_PROPAGATION,
            UPCAST_TO_FP32,
            ONLINE_SOFTMAX,
        ):
            if feature is not None:
                features.add(feature)
        return features

    @classmethod
    def get_tiling_and_scores(
        cls,
        node_schedule: list[Any],
        numel: sympy.Expr,
        reduction_numel: sympy.Expr = sympy.S.One,
        coalesce_analysis: CoalesceVarAnalysis | None = None,
    ) -> tuple[dict[str, sympy.Expr], dict[str, sympy.Expr] | None]:
        """The N-D tiling that splits the kernel's flat ranges into the dims its
        tensors are indexed by (natural_tiling()), if it has more dims than one
        pointwise and one reduction dim; else Inductor's. Helion tiles N-D
        natively, and the kernel then indexes its tensors by tile instead of by
        // and % of a flat index. For the mean over H and W of a channels-last
        [128, 1536, 18, 18] tensor, the 1-D tiling {"x": 196608, "r0_": 324}
        reads it at

            1536*r + 497664*(tile_x.index // 1536) + tile_x.index % 1536

        and this one, {"y": 128, "x": 1536, "r0_": 324}, at

            1536*r + 497664*tile_y.index + tile_x.index

        a tile of a [128, 324, 1536] view, which the kernel subscripts by its
        tiles. Helion lowers the // and % of a reshaped index with sign
        corrections (it no longer knows the index is non-negative), and the
        backend does not see that consecutive tile_x are consecutive addresses,
        so its loads do not vectorize. A schedule with a matmul keeps
        Inductor's tiling unless it dropped a unit axis (dot_layouts()) or
        loop merging flattened the matrix axes."""
        inductor_tiling, scores = super().get_tiling_and_scores(
            node_schedule, numel, reduction_numel, coalesce_analysis
        )
        for node in node_schedule:
            if isinstance(node, BaseSchedulerNode) and (layouts := dot_layouts(node)):
                ((rows_on_x, shape),) = layouts
                if shape:
                    return cls.create_tiling(shape, [reduction_numel]), scores
                if not isinstance(node, SchedulerNode):
                    return inductor_tiling, scores
                # When neither operand varies over M or N, Inductor can
                # merge both axes. In a 1-D loop the dot still emits
                #     tmp3 = tmp2.expand(tile_y, tile_r)
                # with no tile_y. Restore the axes from the dot's output.
                ranges, _ = node.get_ranges()
                *batch, m, n = cast("ComputedBuffer", node.node).get_size()
                # Keep [B*M, N] @ a shared weight a 2-D dot. Only
                # [M*N], [B, M*N] or [B*M*N] lost a matrix axis.
                if len(ranges) == 1 or (len(ranges) == 2 and batch == [ranges[0]]):
                    if rows_on_x:
                        m, n = n, m
                    size = [b for b in batch if b != 1] + [m, n]
                    tiling = cls.create_tiling(size, [reduction_numel])
                    if cls.tiling_is_compatible(
                        node_schedule, numel, reduction_numel, tiling
                    ):
                        return tiling, scores
                return inductor_tiling, scores
        if dims := natural_tiling(node_schedule, numel, reduction_numel):
            tiling = cls.create_tiling(*dims)
            # More than one pointwise dim beside r0_, of Integer sizes.
            if len(tiling) > 2 and cls.tiling_is_compatible(
                node_schedule, numel, reduction_numel, tiling
            ):
                # Inductor's scores, which say whether the reduction reads
                # contiguous memory (SIMDKernelFeatures.get_reduction_hint()):
                # without them an online softmax over rdims of 1001 elements
                # gets the hint DEFAULT, and Triton's rule (persistent up to 64
                # elements, not 1024) loops over them twice.
                return tiling, scores
        return inductor_tiling, scores

    @staticmethod
    def format_kernel_definition(
        name: str,
        source: str,
        after: str | None = None,
        after_key: str = "",
        *,
        followed: bool = False,
    ) -> str:
        escaped = source.replace("\\", "\\\\").replace('"""', '\\"""')
        # A kernel tuned behind another loads its module under that kernel's
        # source (after_key): PyCodeCache gives graphs with the same source
        # one module and one Kernel, whose config the first graph to call it
        # selects, so a graph that calls the kernel behind other work must
        # not get it. In the same graph's code, behind the same kernel, it is
        # the same module.
        load = (
            f"PyCodeCache.load({name}_source{f', {after_key!r}' if after_key else ''})"
        )
        definition = f'{name}_source = """\\\n{escaped}"""\n{name} = {load}.kernel'
        if helion_config.tune_in_sequence:
            # The kernel's first call is tuned behind the first call of
            # kernel ``after``, the Helion kernel call just before it, or
            # alone (helion.inductor.codegen.sequence).
            followed_arg = ", followed=True" if followed else ""
            definition += (
                f'\n{name} = helion_in_sequence({name}, globals(), "{name}", '
                f"after={after!r}{followed_arg})"
            )
        return definition

    def generate_node_schedule(
        self,
        nodes: Sequence[BaseSchedulerNode],
        numel: sympy.Expr,
        rnumel: sympy.Expr,
        *,
        required_post_reduction_index: int | None = None,
    ) -> list[Any]:
        # Keep the dots in one K loop, after their operand producers and
        # before any epilogue that reads the completed accumulators.
        if required_post_reduction_index is None and any(map(has_dot, nodes)):
            dots = [n for n in nodes if has_dot(n)]
            # For s = sum(x*x), y = x*s, y @ w, put *both* s and y
            # first. Looking only at direct reads computes y before s.
            inputs = {name for dot in dots for name in dot.ancestors}
            prologues = []
            epilogues = []
            for node in nodes:
                if not has_dot(node):
                    if inputs.intersection(node.get_operation_names()):
                        prologues.append(node)
                    else:
                        epilogues.append(node)
            nodes = [*prologues, *dots, *epilogues]
        return super().generate_node_schedule(
            nodes,
            numel,
            rnumel,
            required_post_reduction_index=required_post_reduction_index,
        )

    def codegen_node_schedule(
        self, kernel_features: SIMDKernelFeatures
    ) -> SIMDKernel[Any] | MultiKernel:
        check_supported(kernel_features.scheduler_nodes())
        return super().codegen_node_schedule(kernel_features)

    @staticmethod
    def _fits_fusion_resources(
        node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        """Whether a Metal kernel of node1 and node2 fused binds at most its
        MAX_DIRECT_BUFFER_SLOTS buffers (any pair fits on other backends):
        those its nodes read and none writes, and those they write that stay
        outside the kernel (read by another node, returned or mutated:
        Scheduler.can_buffer_be_removed_through_fusion()). Inductor's
        fusion_prevent_too_many_reads_and_writes() keeps only node1's writes
        inside, so its count depends on the order of the pair, which
        SIMDScheduling.can_fuse() swaps for a reduction and its epilogue
        (can_fuse_horizontal(epilogue, reduction)), and counts the buffers
        internal to a fused node2. Names are an estimate: a buffer read
        through several views, or a by-value scalar, takes a slot of its
        own."""
        if helion_config.backend != "metal":
            return True
        nodes = [*node1.get_nodes(), *node2.get_nodes()]
        fused = OrderedSet(node.get_name() for node in nodes)
        # A WeakDep orders a mutation after an earlier read and binds nothing.
        reads = OrderedSet(
            dep.name
            for node in nodes
            for dep in node.read_writes.reads
            if not isinstance(dep, WeakDep)
        )
        writes = OrderedSet(
            dep.name for node in nodes for dep in node.read_writes.writes
        )
        outside = OrderedSet(
            name
            for name in writes
            if not node1.scheduler.can_buffer_be_removed_through_fusion(name, fused)
        )
        return len((reads - writes) | outside) <= MAX_DIRECT_BUFFER_SLOTS

    def can_fuse(self, node1: BaseSchedulerNode, node2: BaseSchedulerNode) -> bool:
        """SIMDScheduling.can_fuse() without its check of a pointwise pair's
        tilings (config.triton.tiling_prevents_pointwise_fusion), which
        compares each node's tiling, from Inductor's select_tiling()
        (BaseSchedulerNode.get_tiling()), with the pair's, from
        natural_tiling() here (get_tiling_and_scores()): y = x.permute(0, 2,
        3, 1).contiguous() and y * 2, a pair natural_tiling() tiles [8, 1024,
        64], were two kernels, and y * 2 read y again. natural_tiling() cuts a
        fused kernel's space wherever any of its nodes' accesses need it, so
        the pair's tiling serves both nodes. Two native matmuls whose rows lie
        on different loop vars (a transposed product beside a plain one) never
        fuse: a kernel tiles its dots' rows on one axis
        (HelionKernel.dot_axes()). The same holds for two dots that restore
        different unit axes (dot_layouts())."""
        if not self._fits_fusion_resources(node1, node2):
            return False
        layouts = dot_layouts(node2)
        if len(dot_layouts(node1) | layouts) > 1:
            return False
        # The scalar axis dropped from the producer is restored inside
        # the dot. Fusing y = relu(a) into y @ b for b [128, 1], while
        # also returning y, asks for a store over [tile_y, tile_r, tile_x]
        # for a [tile_y, tile_r] value. Keep a separate producer.
        if any(shape for _, shape in layouts) and any(
            sn.is_native_matmul()
            and sn.used_buffer_names() & node1.get_buffer_names()
            and not all(
                node1.scheduler.can_buffer_be_removed_through_fusion(
                    name, node2.get_operation_names()
                )
                for name in node1.get_buffer_names()
            )
            for sn in node2.get_nodes()
        ):
            return False
        with config.patch({"triton.tiling_prevents_pointwise_fusion": False}):
            return super().can_fuse(node1, node2)

    def can_fuse_vertical(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        # Scheduler.can_fuse_vertical needs the reindexed write to match the
        # split's read. This is the last check on its success path; Inductor
        # rolls back earlier failures. Leaving the write reindexed would
        # change the score of another pair before either is selected. For
        # y = x * x.sum(-1, keepdim=True), return y, y.sum(0), that can give
        # the sum over r an output buffer that its own epilogue reads back:
        #     out0[tile_x] = torch.sum(in0[tile_x, :], -1)
        #     ...
        #     tmp0 = in0[tile_y, tile_r, tile_x]
        #     tmp1 = in1[tile_y, tile_r]
        trial = self.split_reindexes.pop((node1, node2), None)
        if trial is None:
            return not preserve_mix_input(node1, node2) and self.can_fuse(node1, node2)
        try:
            if not self.can_fuse(node1, node2):
                # A retry using Inductor's own flat reindex must not install
                # the layout that just failed this check.
                return False
            self.split_reindexes[node1, node2] = SplitReindex(
                trial.score,
                PointwiseLoops(node1),
                trial.reads,
                trial.x,
                trial.full_bytes,
            )
            return True
        finally:
            trial.loops.install()

    def _native_matmul_row_epilogue_can_fuse(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        return isinstance(node2, SchedulerNode) and HelionChoices.matmul_reduction(
            [*node1.get_nodes(), node2]
        )

    @staticmethod
    def describe_matmul_reduction(nodes: Sequence[SchedulerNode]) -> MatmulReduction:
        dot, row = nodes[0], nodes[-1]
        (product,) = row.read_writes.reads
        assert isinstance(row.node, ComputedBuffer)
        (_, width), _ = dot.get_ranges()
        persistent = HelionChoices.full_reduction_width(int(width))
        # For a short axis, transpose the product if needed to turn that
        # axis into a full row. Partial tiles keep the output orientation.
        outer = not persistent and HelionChoices.reduces_matrix_rows(dot)
        return MatmulReduction(
            product.name, row.node, "y" if outer else "x", persistent
        )

    def _codegen_native_matmul_row_epilogue(self, nodes: list[SchedulerNode]) -> Any:  # noqa: ANN401
        epilogue = self.describe_matmul_reduction(nodes)
        if epilogue.persistent:
            return super()._codegen_native_matmul_row_epilogue(nodes)
        # Reuse the original reduction's codegen over the partials. Build
        # the fold before finalizing the dot as that can remove its input
        # from the scheduler's live buffers.
        row = nodes[-1]
        features = self._kernel_features_from_nodes([row])
        fold = HelionKernel(
            self.create_tiling([features.numel], [features.reduction_numel]),
            features=features,
            override_persistent_reduction=True,
            override_cooperative_reduction=False,
            no_runs=True,
            fold=epilogue,
        )
        self.codegen_node_schedule_with_kernel(features.node_schedule, fold)
        kernel = super()._codegen_native_matmul_row_epilogue(nodes)
        with V.set_kernel_handler(fold):
            source = fold.codegen_kernel()
            fold.kernel_name = self.define_kernel(source, features.node_schedule, fold)
            self._launch_kernel_and_cleanup(fold, [row], free_buffers=False)
        V.graph.wrapper_code.writeline(f"del {epilogue.partials}")
        return kernel

    def _codegen_native_matmul_row_epilogue_with_kernel(
        self,
        nodes: list[SchedulerNode],
        kernel: HelionKernel,
        m: sympy.Expr,
        n: int,
        first_row_node: int,
    ) -> None:
        assert kernel.epilogue is not None
        with kernel:
            kernel.store_buffer_names.add(kernel.epilogue.output.get_name())
            self._codegen_node_schedule_body(kernel.features.node_schedule, kernel)
            kernel.codegen_body()

    def can_fuse_mix_order(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        """Helion's conditions on a pair that passes Inductor's mix-order
        check (MixOrderReduction.can_fuse(), which asks this last, from
        PyTorch 2.17 on), so that every caller of that check gets the answer
        that HelionChoices.mix_order_reductions() gives before 2.17:
        mix_order_candidates() and takes_mix_order_pair()."""
        return HelionChoices.mix_order_candidates(
            node1, node2
        ) and HelionChoices.takes_mix_order_pair(node1, node2)

    def can_fuse_horizontal(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        # SIMDScheduling asks MixOrderReduction, which before PyTorch 2.17
        # takes Triton kernels only.
        if not plain_pair(node1, node2):
            return self.can_fuse(node1, node2)
        # Remember the accepted splits before get_possible_fusions() sorts
        # the pairs. Either side can be a product. Giving a producer to
        # (x*y).prod(0) first prevents sharing x and y with (x*y).sum(-1).
        for node in (node1, node2):
            if (
                isinstance(node, SchedulerNode)
                and isinstance(node.node, ComputedBuffer)
                and node.node._split_size is not None
            ):
                self.mix_splits.add(node.get_name())
        return True

    def readers_of(self, names: Iterable[str]) -> Iterable[SchedulerNode]:
        """The nodes that read one of these buffers."""
        assert self.scheduler is not None
        if self.readers is None:
            self.readers = {}
            dead = V.graph.removed_operations  # e.g. an unused var_mean mean
            for name, node in self.scheduler.name_to_node.items():
                if isinstance(node, SchedulerNode) and name not in dead:
                    for read in node.read_writes.reads:
                        self.readers.setdefault(read.name, []).append(node)
        return dict.fromkeys(
            node for name in names for node in self.readers.get(name, ())
        )

    def remember_mix_sibling(self, inner: SchedulerNode, split: SchedulerNode) -> None:
        # A pair deferred for its producer still needs that producer to
        # join the inner sum first. Otherwise y = a + w can join y.sum(0)
        # and leave a separate tmp0 = in0[tile_x, :] in (a*y).sum(-1).
        if (
            split_sum(split)
            and isinstance(inner.node, ComputedBuffer)
            and inner.node.get_reduction_type() == "sum"
        ):
            self.mix_siblings.setdefault(inner, OrderedSet()).add(split.get_name())

    def prefers_mix_tile(self, pw: SchedulerNode, inner: SchedulerNode) -> bool:
        partners = self.mix_siblings.get(inner, OrderedSet())

        def feeds_split(value: SchedulerNode) -> bool:
            # For m = a.mean(0), the sum of a * w * m over x waits for the
            # kernel that sums a. It can't share the a * w of that kernel.
            return any(
                isinstance(user.node, SchedulerNode)
                and split_sum(user.node)
                and MixOrderReduction.has_mix_reduction_orders(inner, user.node)
                and not user.node.ancestors & partners
                for output in value.get_outputs()
                for user in output.users
            )

        if not can_share_tile(pw, inner):
            return False
        # Do not drag in a different producer's work before a legal pair
        # forms. A full-sized value is at risk of joining its split instead
        # of the tile that produces it. A preceding independent side store
        # can also be stranded when another value in the tile feeds a split.
        if pw.unmet_dependencies:
            return inner.get_name() in pw.ancestors and feeds_split(pw)
        if any(
            dep.name not in pw.get_buffer_names()
            and V.graph.get_numel(dep.name) == pw.group[1][0]
            for dep in inner.unmet_dependencies
        ):
            return False
        if blocks_tile_user(pw, inner) or not partners - lost_partners(inner, partners):
            return False
        return feeds_split(pw) or (
            pw.min_order < inner.min_order
            and any(
                isinstance(user.node, SchedulerNode)
                and not user.node.is_reduction()
                and feeds_split(user.node)
                for output in inner.get_outputs()
                for user in output.users
            )
        )

    def can_fuse_reduction_epilogue(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        return can_take_terms(node1, node2)

    def fuse(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> FusedSchedulerNode:
        if isinstance(node1, HelionMix):
            return node1.fuse_with(node2)
        if plain_pair(node1, node2) or can_take_terms(node1, node2):
            if groups := grouped_pair(node1, node2):
                pair = HelionMix.create(node2, node1)
                pair.fold_groups = groups
                return pair
            return HelionMix.create(node1, node2)
        if trial := self.split_reindexes.pop((node1, node2), None):
            trial.loops.install()
        fused = super().fuse(node1, node2)
        fused_reindex(fused)
        return fused

    def codegen_node(
        self, node: FusedSchedulerNode | SchedulerNode
    ) -> SIMDKernel[Any] | MultiKernel | None:
        # A projected pointwise operand that the dot did not take walks
        # its own loops again (project_dot_prologue()).
        restore_unfused_reindex(node)
        return super().codegen_node(node)

    def codegen_mix_order_reduction(self, node: FusedMixOrderReductions) -> None:
        """One kernel for full splits and, if needed, one for the last split
        of a mix-order pair, reductions over r and over x
        of one [x, r] array (can_fuse_mix_order(), or
        HelionChoices.mix_order_reductions() before PyTorch 2.17):
        SIMDScheduling's codegen, with Helion's split of x (mix_order_split(),
        a [splits, split, r] view and a shorter one for any tail) in place
        of its search over powers of two. The kernel tiles the splits
        (tile_y) and loops over the x of a split (tile_x), reading each rdim as
        one block; it sums the terms of the reduction over x across its split
        into a partial, which it writes to a workspace that the wrapper reduces
        over the splits. For RMSNorm's
        backward over [1152000, 512]:
            for tile_y in hl.tile(9000):
                rdim = hl.zeros([tile_y, 512]).size(1)
                part0 = hl.zeros([tile_y, rdim], dtype=torch.float32)
                for tile_x in hl.tile(128):
                    tmp3 = in2[tile_y, tile_x, :].to(torch.float32)
                    ...
                    out0[tile_y, tile_x, :] = tmp20.to(torch.bfloat16)
                    part0 = part0 + torch.sum(tmp25, 1)
                ws[0, tile_y, :] = part0
        and then (see ``HelionKernel.mix_order_partial_finishes()``)
            buf3 = helion_partials_sum_1(
                workspace_0[0 : 4608000].view(9000, 512)
            ).view([512])
        or, at ``autotune_effort="none"`` or with dynamic extents,
            buf3 = workspace_0[0 : 4608000].view(9000, 512).sum(dim=0).view([512])"""
        check_supported(node.get_nodes())
        numel, rnumel = MixOrderReduction.get_numel_rnumel(node.node1)
        device = node.node1.get_device()
        assert device is not None
        groups = node.fold_groups if isinstance(node, HelionMix) else 1
        split = mix_order_split(int(numel), device)
        # The kernel no longer sees where the reductions over x store.
        if MIX_ORDER_FINISHES:
            self.partial_orders = {
                term.get_outputs()[0].node.get_name(): partial_order(term)
                for term in node.node2.get_nodes()
                if isinstance(term, SchedulerNode) and term.is_reduction()
            }
        if groups > 1:
            # Keep the target number of splits for the whole grid, but
            # cut each group independently, never partway into another.
            length = int(numel) // groups
            split = min(split, length & -length)
            term, *others = node.node2.get_nodes()
            # Grow the grid only if a group already has multiple partials.
            # Otherwise, e.g. at length 32, another split can turn
            #     dw = workspace_0.view([groups, rdim])
            # into an extra launch, finish(ws.view(2, groups * rdim)).
            # An extra global term would also have to fold the additional
            # splits into just r outputs, e.g. finish(ws.view(1536, 128)).
            if not others and split < length:
                split = min(
                    split,
                    mix_order_split(int(numel), device, grouped_rdim=int(rnumel)),
                )
            # The ordinary conversion swaps [y, r] and [x], giving loops
            # [x, y, r]. Schedule these as [x*y, r] like the inner side,
            # not [x, y*r], which generate_node_schedule cannot place.
            term.group = (device, node.node1.group[1][::-1])
            # Inductor uses the first term to decide whether to remove
            # every split's fold. Here the first term is never split, so
            # we retire just the folds of the extra terms ourselves.
            rename = {}
            assert self.scheduler is not None
            for other in others:
                (buf,) = other.get_outputs()
                (user,) = buf.users
                assert isinstance(user.node, SchedulerNode)
                rename[buf.node.get_name()] = user.node.get_outputs()[0].node.get_name()
                self.scheduler.removed_ops.add(user.node.get_name())
                V.graph.removed_buffers.add(buf.node.get_name())
            self.group_fold = GroupedFold(
                groups, term.get_outputs()[0].node.get_name(), rename
            )
            try:
                with config.patch({"triton.mix_order_reduction_split_size": split}):
                    self._codegen_mix_order_reduction(node.node1, node.node2)
            finally:
                self.group_fold = None
            return
        with config.patch({"triton.mix_order_reduction_split_size": split}):
            if isinstance(node, HelionMix) and node.uses_tile_values():
                # The public entry requires independent siblings. Here the
                # one-way edges are proved local, so use the same split,
                # conversion to terms and folds after that check.
                assert not node.node1.ancestors & node.node2.get_operation_names()
                self._codegen_mix_order_reduction(node.node1, node.node2)
            else:
                super().codegen_mix_order_reduction(node)

    def codegen_template(
        self,
        template_node: BaseSchedulerNode,
        epilogue_nodes: Sequence[BaseSchedulerNode],
        prologue_nodes: Sequence[BaseSchedulerNode],
        **kwargs: Any,  # noqa: ANN401
    ) -> str | None:
        # Refused before rendering, which autotunes the Helion kernel: the
        # source it emits is Python (MetalScheduling refuses a C++ wrapper
        # there too).
        if not python_wrapper():
            raise Unsupported("cpp_wrapper" if V.graph.cpp_wrapper else "fx_wrapper")
        # A @helion.kernel called in the compiled function is Helion's own
        # template, which renders its Helion kernel and emits it through
        # TritonScheduling (emit_kernel_override), as with cuda_backend "triton".
        # Emitted as a generated kernel instead, its source fails to load:
        # "SyntaxError: expected '('". The prologues and epilogues fused into it
        # (torch_compile_fusion) need Inductor's dtype propagation for Triton,
        # without which "AssertionError: TritonCSEVariable must have dtype".
        # Other templates (CUTLASS's) are not Helion kernels.
        if not isinstance(template_node.node, HelionTemplateBuffer):
            raise Unsupported("template")
        with config.patch(cuda_backend="triton"):
            return self._template_scheduling.codegen_template(
                template_node, epilogue_nodes, prologue_nodes, **kwargs
            )

    def codegen_combo_kernel(
        self, combo_kernel_node: ForeachKernelSchedulerNode
    ) -> None:
        """Inductor groups the independent schedules, both for explicit
        foreach operations and, with config.combo_kernels, after fusion.
        Use its argument partitions but emit Helion loops, not the Triton
        program-id arithmetic of SIMDScheduling.generate_combo_kernel_code.
        """
        assert self.scheduler is not None
        # Older torch versions can form opt-in groups without asking for
        # FOREACH, e.g. on MPS with its smaller buffer-argument budget.
        device = combo_kernel_node.get_device()
        if device is None or device.type != "cuda" or not _HAS_COMBO:
            raise Unsupported("combo_kernels")
        # ComboKernel.horizontal_partition also partitions by Triton grid
        # rank. Helion's sibling loops need only its argument budget:
        #     for tile_y, tile_x in hl.tile([64, 128]): ...
        #     for tile_x in hl.tile(1000): ...
        state = triton_combo_kernel.PartitionState([], [], 0)
        candidates: dict[BaseSchedulerNode, SIMDKernelFeatures] = {}
        standalone: list[BaseSchedulerNode] = []
        for node in combo_kernel_node.get_subkernel_nodes():
            restore_unfused_reindex(node)
            nodes = [
                n
                for n in node.get_nodes()
                if n.get_name() not in self.scheduler.removed_ops
            ]
            if not nodes:
                continue
            # Keep schedules that use a partials buffer or a separate
            # matrix epilogue on their ordinary launch path.
            if (
                config.generate_intermediate_hooks
                # CuTe lays out `acc = torch.addmm(acc, a, b)` with a
                # collective. Beside `out[i] = x[i, :].sum(-1)` the shared
                # default can ask for 64 * 64 tile threads instead.
                or (helion_config.backend == "cute" and has_dot(node))
                or any(
                    isinstance(n.node, ComputedBuffer)
                    and n.node._split_size is not None
                    for n in nodes
                )
                or (
                    _HAS_MATMUL_ROW_EPILOGUE
                    and (split := self._native_matmul_row_split(nodes)) is not None
                    and split[2] < len(nodes)
                )
            ):
                standalone.append(node)
                continue
            check_supported(nodes)
            # Preserve the ordinary tiling scores. Without the inner hint
            # for layer_norm(x[ids]), stock_persistent() can turn false:
            # we emit four torch.sum calls instead of two for its variance.
            analysis = None
            if config.triton.coalesce_tiling_analysis:
                member = (
                    node
                    if len(nodes) == len(node.get_nodes())
                    else FusedSchedulerNode(self.scheduler, nodes)
                )
                analysis = member.get_coalesce_analysis()
            candidates[node] = self._kernel_features_from_nodes(nodes, analysis)
            rw = node.read_writes
            triton_combo_kernel.ComboKernel._update_partition(
                state, len(rw.reads) + len(rw.writes), node
            )
        state.finalize()
        for group in state.partitions:
            # In `out[i, j] = x[i, j]` beside `row[t] = y[t, :].sum(-1)`,
            # the untuned reduction budget can turn the copy's 32 x 32 tile
            # into 1 x 1. Even a search has to share the reduction's thread
            # axis across both grids. Keep different widths apart (a
            # pointwise member has width one).
            if (
                len(group) <= 1
                or not joins_loops()
                or (
                    helion_config.backend == "cute"
                    and len({candidates[n].reduction_numel for n in group}) > 1
                )
            ):
                standalone.extend(group)
            else:
                self._codegen_siblings([candidates[n] for n in group], device)
        # The scheduler's last uses are for the *whole* foreach. Calling
        # codegen_node twice must not emit `del y` after the first call in
        # `kernel0(x); kernel1(y)`.
        if standalone:
            pending = self.scheduler.buffer_names_to_free
            self.scheduler.buffer_names_to_free = OrderedSet()
            try:
                for node in standalone:
                    assert isinstance(node, (SchedulerNode, FusedSchedulerNode))
                    self.codegen_node(node)
            finally:
                self.scheduler.buffer_names_to_free = pending
        self.free_buffers_in_scheduler()

    def _codegen_siblings(
        self, pieces: list[SIMDKernelFeatures], device: torch.device
    ) -> None:
        # The first loop starts at pid 0. Put the most work there, leaving
        # the short tails together at the end of the launch.
        pieces.sort(key=lambda info: -int(info.numel * info.reduction_numel))
        roots: list[HelionKernel] = []
        for info in pieces:
            tiling, scores = self.get_tiling_and_scores(
                info.node_schedule,
                info.numel,
                info.reduction_numel,
                info.coalesce_analysis,
            )
            (root,) = self.create_kernel_choices(
                info, [tiling], {"features": info, "tiling_scores": scores}
            )
            assert isinstance(root, HelionKernel)
            roots.append(root)
        # CuTe can share one reduction axis across independent full slices.
        # A sum over runs instead has two axes:
        #   part = torch.sum(x[tile_x, tile_q, :], -1)
        #   out[tile_x] = torch.sum(part, -1)
        # An epilogue split into segments can add more full slices. A
        # nested `for tile_r in hl.tile(...)` also needs an independent
        # tile size, even beside a full slice of the same width.
        if helion_config.backend == "cute":
            if not pieces[0].is_reduction() and self._separate_pointwise(roots, device):
                for root in roots:
                    self._emit_siblings([root])
                return
            if helion_config.autotune_effort == "none" and not pieces[0].is_reduction():
                *apart, roots = self._share_threads(roots, device)
                for group in apart:
                    self._emit_siblings(group)
            multiple = sum(p.is_reduction() for p in pieces) > 1
            compatible = []
            strided = {}
            for root in roots:
                if (
                    multiple
                    and root.features.is_reduction()
                    and (
                        root.runs is not None
                        or root.segments
                        or not root.persistent_reduction
                    )
                ):
                    self._emit_siblings([root])
                    continue
                if root.axes[-2:] == ("r0_", "x") and root.persistent_reduction:
                    strided[root] = self._strided_bytes(root.features)
                compatible.append(root)
            roots = compatible
            if strided:
                props = DeviceProperties.create(device)
                threads = props.max_threads_per_multi_processor
                if threads is not None:
                    wave = PACKET_BYTES * threads * props.multi_processor_count
                    # torch.sum(in0[:, tile_x], -2) can put tile_x on
                    # thread_idx()[0] on its own. Siblings put r there, so
                    # adjacent lanes read a full stride apart. Keep that
                    # coalesced option for a wave of packets, not elements.
                    small = []
                    for root, size in strided.items():
                        if size >= wave:
                            self._emit_siblings([root])
                        else:
                            small.append(root)
                    # Give smaller sums that fill a wave together their own
                    # lane count, independent of in1[tile_x, :].sum(-1).
                    if sum(strided[root] for root in small) >= wave:
                        self._emit_siblings(small)
                    else:
                        for root in small:
                            del strided[root]
                    roots = [root for root in roots if root not in strided]
        if roots:
            self._emit_siblings(roots)

    @staticmethod
    def _separate_pointwise(roots: list[HelionKernel], device: torch.device) -> bool:
        # `for z, y, x in hl.tile([m, h, d])` can use all three thread
        # axes. Beside `for i, j in hl.tile([m, n])` the shared block can
        # leave entire planes of threads idle. Equal grids can use the
        # same tile. Keep small lists together to save the launches.
        volumes = [
            int(root.features.numel) for root in roots if len(root.outer_axes) >= 3
        ]
        if not volumes:
            return False
        shapes = {tuple(root.extents[a] for a in root.outer_axes) for root in roots}
        if len(shapes) == 1:
            return False
        props = DeviceProperties.create(device)
        threads = props.max_threads_per_multi_processor
        # Even at one byte per element this grid fills a wave of packets.
        return threads is not None and max(volumes) >= (
            PACKET_BYTES * threads * props.multi_processor_count
        )

    def _share_threads(
        self, roots: list[HelionKernel], device: torch.device
    ) -> list[list[HelionKernel]]:
        """Split pointwise loops that would leave most of the threads idle.

        Without a search a loop of a list takes at most 16 threads per axis,
        and all loops of a launch share one thread block. In

            for i, j in hl.tile([65536, 256]): ...  # 16 * 16 threads
            for k in hl.tile(1000000): ...  # 16 of these 256

        the flat loop needs 53 waves of the device, where 256 threads for it
        would need four. Put loops with equal tiles together in a launch if
        that saves more than ``LAUNCH_WAVES``.
        """
        props = DeviceProperties.create(device)
        threads = props.max_threads_per_multi_processor
        # All flat loops share one block size.
        flat = [root for root in roots if self._shares_block(root)]
        if threads is None or (
            # On SM100 the default of such a list is one 16-byte packet of x
            # per thread, `block=(128, 1, 1)` for the flat and the wide loops.
            props.major == 10
            and 0 < len(flat) < len(roots)
            and all(
                runs_along_x(root.features.node_schedule, int(root.features.numel))
                # An update in place keeps the scalar default.
                and not any(
                    node.has_aliasing_or_mutation()
                    for node in root.features.scheduler_nodes()
                )
                for root in roots
            )
        ):
            return [roots]
        wave = threads * props.multi_processor_count
        ndim = sum(len(root.outer_axes) for root in roots) - max(0, len(flat) - 1)
        cap = generic_block_size_default(ndim, 1)
        groups: dict[tuple[int, ...], list[HelionKernel]] = {}
        for root in roots:
            tile = (cap,)
            if root not in flat:
                extents = [int(root.extents[axis]) for axis in root.outer_axes]
                tile = tuple(min(cap, next_power_of_2(n)) for n in extents)
            groups.setdefault(tile, []).append(root)
        block = math.prod(max(n) for n in zip_longest(*groups, fillvalue=1))
        apart = []
        for tile, group in groups.items():
            used = math.prod(tile)
            numel = sum(int(root.features.numel) for root in group)
            if numel * (block - used) > LAUNCH_WAVES * used * wave:
                apart.append(group)
        rest = [root for root in roots if not any(root in group for group in apart)]
        return [*apart, rest] if rest else apart

    @staticmethod
    def _strided_bytes(features: SIMDKernelFeatures) -> int:
        x = static_int(features.numel)
        r = static_int(features.reduction_numel)
        if x is None or r is None:
            return 0
        reads = contiguous_reads(features.node_schedule, x, r)
        return reads[1] if reads is not None else 0

    @staticmethod
    def _shares_block(root: HelionKernel) -> bool:
        return (
            not root.features.is_reduction()
            and len(root.outer_axes) == 1
            and not root.axis_segments
        )

    def _emit_siblings(self, roots: list[HelionKernel]) -> None:
        first, *siblings = roots
        for root in roots:
            root.shared_x = len(roots) > 1 and self._shares_block(root)
            if root is not first:
                # Distinct indexing and CSE state per loop, but one parameter
                # list. For example x + a and y + a refer to the same in1,
                # and the second load of a is not a use of the first tmp1.
                root.args = first.args
                root.arguments = first.arguments
                metrics.generated_kernel_count -= 1
            self.process_kernel(root, root.features.node_schedule)
            root.codegen_body()
        for root in siblings:
            first.inplace_update_buffers.update(root.inplace_update_buffers)
            first.extra_imports.update(root.extra_imports)
            first.uses_rand |= root.uses_rand
            first.has_fp32_dot |= root.has_fp32_dot
            first.half_dot_dtypes.update(root.half_dot_dtypes)
        schedule: list[BaseSchedulerNode] = [
            n for root in roots for n in root.features.scheduler_nodes()
        ]
        with V.set_kernel_handler(first):
            source = first.codegen_kernel(siblings=siblings)
        first.kernel_name = self.define_kernel(source, schedule, first)
        self._launch_kernel_and_cleanup(first, schedule, free_buffers=False)

    def codegen_node_schedule_with_kernel(
        self, node_schedule: list[Any], kernel: SIMDKernel[Any]
    ) -> None:
        # The nodes create_kernel_choices() emits over segments of the rdim
        # (HelionKernel.rdim_segment()). A reduction runs its body for each
        # segment in turn and reduces them all together after the last
        # (reduce()). The pointwise nodes behind the reductions run all of them
        # for one segment, then the next, where a node reads an earlier one's
        # part of the segment through the CSE store cache: the first runs them,
        # the others run within it (codegen()).
        helion_kernel = cast("HelionKernel", kernel)
        helion_kernel.partial_orders = self.partial_orders
        group = [
            node
            for node in node_schedule
            if isinstance(node, SchedulerNode)
            and node.get_name() in helion_kernel.segment_nodes
        ]
        reductions = (
            list(helion_kernel.features.reduction_nodes())
            if helion_kernel.reduce_segments
            else []
        )
        if reductions or group:
            emits = {node: node.codegen for node in [*reductions, *group]}

            def reduce(node: SchedulerNode, index_vars: Any) -> None:  # noqa: ANN401
                # Collect one operand per segment. The last segment emits
                # the combined reduction and its one store (HelionCSEProxy).
                for lo, hi in helion_kernel.segments:
                    with helion_kernel.rdim_segment(lo, hi):
                        emits[node](index_vars)

            for node in reductions:
                setattr(node, "codegen", functools.partial(reduce, node))  # noqa: B010

            def codegen(index_vars: Any) -> None:  # noqa: ANN401
                ranges = {group[0]: index_vars}
                for node in group[1:]:
                    self._prepare_loop_body(node._body)
                    ranges[node] = helion_kernel.split_and_set_ranges(node.get_ranges())
                # Each segment starts from the store cache the group started
                # with: a node that stores a buffer the group reads (x.add_(...)
                # of a load of x) would otherwise hand the next segment its own
                # stored part as x.
                store_cache = dict(helion_kernel.cse.store_cache)
                for lo, hi in helion_kernel.segments:
                    helion_kernel.cse.store_cache.clear()
                    helion_kernel.cse.store_cache.update(store_cache)
                    with helion_kernel.rdim_segment(lo, hi):
                        for node in group:
                            emits[node](ranges[node])

            if group:
                setattr(group[0], "codegen", codegen)  # noqa: B010
            for node in group[1:]:
                setattr(node, "codegen", lambda index_vars: None)  # noqa: B010
        try:
            super().codegen_node_schedule_with_kernel(node_schedule, kernel)
        finally:
            for node in [*reductions, *group]:
                del node.codegen
        # What only emitting the kernel shows: an indirect index that needs a
        # bounds check (HelionKernel.check_bounds()), an op the kernel cannot
        # express (HelionKernel.randint64()).
        if helion_kernel.needs_bounds_check:
            raise Unsupported("check_bounds")
        if helion_kernel.unsupported_ops:
            raise Unsupported(", ".join(helion_kernel.unsupported_ops))

    def _codegen_node_schedule_body(
        self, node_schedule: list[Any], kernel: SIMDKernel[Any]
    ) -> None:
        """SIMDScheduling's emission of the node schedule, once for each
        segment of a segmented pointwise axis (HelionKernel.segment_axis()):
        every node of the kernel, for the first segment and then the next
        (HelionKernel.pointwise_segment()). Each segment starts from the store
        cache the first one started with, as an rdim's segments do, so that a
        load of a buffer the kernel stores reads its own segment's part."""
        helion_kernel = cast("HelionKernel", kernel)
        if kernel.mix_order_reduction:
            helion_kernel.group_fold = self.group_fold
        if kernel.mix_order_reduction and helion_config.backend == "cute":
            # CuTe may interchange the lane loop and the loop over tile_x,
            # then replay the body to finish the reduction over r. For
            # y = x + a.cumsum(-1) and y + y.sum(1, keepdim=True) beside
            # x.sum(0), decide_inplace_update() would reuse the cumsum:
            #     tmp1 = in_out0[tile_y, tile_x, :]
            #     tmp2 = tmp0 + tmp1
            #     tmp3 = torch.sum(tmp2, -1)
            #     ...
            #     in_out0[tile_y, tile_x, :] = tmp5
            # The replay could read tmp5 in place of tmp1 (BackendUnsupported).
            # Keep inputs of full-tile pointwise stores apart from their
            # outputs. Reduced epilogues outside the loop may still reuse.
            protected = V.graph.never_reuse_buffers
            added = (
                OrderedSet(
                    read.name
                    for node in EnableReduction.filter(node_schedule)
                    if not node.is_reduction()
                    for read in node.read_writes.reads
                    if node.can_inplace(read)
                )
                - protected
            )
            protected.update(added)
            try:
                self._codegen_segments(node_schedule, helion_kernel)
            finally:
                protected.difference_update(added)
            return
        self._codegen_segments(node_schedule, helion_kernel)

    def _codegen_segments(self, node_schedule: list[Any], kernel: HelionKernel) -> None:
        if kernel.axis_segments is None:
            super()._codegen_node_schedule_body(node_schedule, kernel)
            return
        _, segments = kernel.axis_segments
        store_cache = dict(kernel.cse.store_cache)
        for index, (start, end) in enumerate(segments):
            kernel.cse.store_cache.clear()
            kernel.cse.store_cache.update(store_cache)
            with kernel.pointwise_segment(start, end):
                if index == 0:
                    super()._codegen_node_schedule_body(node_schedule, kernel)
                else:
                    if kernel.mix_order_reduction:
                        # Both loops write ws[0, tile_y, :], not ws[0, ...]
                        # and ws[1, ...]. The wrapper slices the same partials.
                        kernel.saved_partial_accumulate.clear()
                    # The emitting pass of _codegen_node_schedule_body(), whose
                    # indexing pass the first segment ran.
                    with contextlib.ExitStack() as stack:
                        for node in node_schedule:
                            if node is DisableReduction:
                                stack.enter_context(kernel.disable_reduction())
                            elif node is EnableReduction:
                                stack.close()
                            else:
                                node.codegen(
                                    kernel.split_and_set_ranges(node.get_ranges())
                                )
                if kernel.segment_loops:
                    # Its own top-level loop (HelionKernel.codegen_segment_loops()).
                    kernel.end_segment_loop(start, end)

    def create_kernel_choices(  # pyrefly: ignore [bad-override]
        self,
        kernel_features: SIMDKernelFeatures,
        kernel_args: list[Any],
        kernel_kwargs: dict[str, Any],
    ) -> Sequence[SIMDKernel[Any]]:
        (tiling,) = kernel_args
        if not HelionKernel.supports_tiling(tiling):
            raise Unsupported(f"tiling {tiling}")
        # In Inductor's native matmul row epilogue the indexing
        # schedule includes the reduction, the outer schedule does not.
        if (
            _HAS_MATMUL_ROW_EPILOGUE
            and kernel_features.indexing_node_schedule
            is not kernel_features.node_schedule
        ):
            nodes = list(kernel_features.indexing_scheduler_nodes())
            split = self._native_matmul_row_split(nodes)
            if split is not None and split[2] < len(nodes):
                kernel_kwargs = {
                    **kernel_kwargs,
                    "matmul_reduction": self.describe_matmul_reduction(nodes),
                }
        kernel = HelionKernel(*kernel_args, **kernel_kwargs)
        if kernel.unrolls_runs and kernel.persistent_reduction:
            # A Welford's runs that unroll_runs() declines would stay a tile of
            # the outer loop, which the CuTe backend refuses at every config
            # ("threads sharing a tile axis race on a tensor in a body a later
            # pass rewrites (_helion_lane_reduce)"): such a kernel reads its
            # rdim flat, as it did before it read runs.
            self.probe(kernel_features, kernel)
            if not kernel.runs_unroll():
                kernel_kwargs = {**kernel_kwargs, "no_runs": True}
            kernel = HelionKernel(*kernel_args, **kernel_kwargs)
        elif (
            kernel.runs is not None
            and kernel.persistent_reduction
            and helion_config.backend == "cute"
            and helion_config.autotune_effort == "none"
            and "y" in tiling
            and len(kernel_features.reduction_nodes()) > 1
        ):
            # For a.sum((1, 3)) and a.square().sum((1, 3)),
            #     t = a[tile_y, tile_x, tile_q, :]
            #     s = torch.sum(torch.sum(t, -1), -1)
            #     ss = torch.sum(torch.sum(t * t, -1), -1)
            # the default CuTe lane split cannot prove a complete restore
            # of both results over y and x. With t = a[tile_x, tile_q, :]
            # broadcast over y only at the store, the same grid needs no
            # such restore. Check the actual partials before flattening r.
            self.probe(kernel_features, kernel)
            if kernel.batched_run_reductions > 1:
                kernel_kwargs = {**kernel_kwargs, "no_runs": True}
            kernel = HelionKernel(*kernel_args, **kernel_kwargs)
        if kernel.mix_order_reduction:
            return [kernel]
        # A comparison of an index with an integer cuts an axis into segments
        # (HelionKernel.note_axis_cut(), pointwise_segments()) or the rdim of a
        # persistent reduction, for the reductions too (reduction_segments())
        # or for what trails them alone (rdim_segments()): a cat's or pad's
        # ops.masked() compares so, and so may any member (a where over an
        # iota). The probe that finds the cuts runs for a kernel with a
        # masked part, and for a pointwise kernel of three tile axes, which it
        # probes for axis_splits() anyway.
        masked = masked_parts(kernel_features.node_schedule)
        if not kernel.persistent_reduction:
            # A pointwise kernel of three tile axes, all natural_tiling() tiles,
            # may have joined two dims into one that an index no view reads
            # divides again (HelionKernel.axis_splits()); the probe tells.
            pointwise = not kernel_features.is_reduction()
            wide = pointwise and len(kernel.outer_axes) >= 3
            if not (masked or wide):
                return [kernel]
            self.probe(kernel_features, kernel)
            final = self.with_pointwise_segments(kernel, kernel_args, kernel_kwargs)
            if pointwise and (splits := kernel.axis_splits()):
                final.split_axes(splits)
            return [final]
        # One block holds one run where the runs are a tile (HelionKernel.runs).
        long_rdim = "override_persistent_reduction" not in kernel_kwargs and (
            V.graph.sizevars.statically_known_gt(
                kernel.extents["r0_"], UNROLLED_RDIM_MAX
            )
        )
        # An rdim of under 16 that is no power of two, which no factory names
        # (factory_names_rdim()): a kernel that names it needs an input's full
        # rdim to (HelionKernel.codegen_rdim()), ConvBert's softmax over
        # rdims of 9,
        #     rdim = in0[tile_x, :].size(1)
        #     tmp1 = in1[((hl.arange(rdim) + 9*tile_x.index.reshape([tile_x, 1])) % 54)]
        # and loops over tile_r without one.
        short_rdim = (
            "override_persistent_reduction" not in kernel_kwargs
            and kernel.runs is None
            and not factory_names_rdim(int(kernel.extents["r0_"]))
        )
        group, earlier = self.trailing_nodes(kernel_features.node_schedule)
        cuttable = any(node._body.subblocks for node in group)
        if not long_rdim and not short_rdim and not masked:
            return [kernel]
        self.probe(kernel_features, kernel)
        if (
            kernel.uses_rdim
            and kernel.rdim_anchor is None
            and (
                short_rdim
                or (
                    long_rdim
                    and not self.rolls_factory_rdim(
                        kernel,
                        masked,
                        lambda: self.late_read_runs(
                            group, earlier, kernel, kernel_features
                        ),
                    )
                )
            )
        ):
            # A short rdim that the kernel names (rdim) but no input's full
            # rdim does (HelionKernel.rdim_anchor) has no name at all (no
            # factory's dim names it, factory_names_rdim()), and loops. An rdim
            # past UNROLLED_RDIM_MAX that the kernel names but no input's full
            # rdim does has a factory's dim, which Helion cannot roll where it
            # is a power of two:
            # x.flip(-1).sum(-1) over rdims of 131072 would read each rdim as
            # one block of 131072 lanes. Such a kernel loops over the rdim, as
            # Triton's rule has it, unless rolls_factory_rdim() says one block
            # holds it. A gather's rdim, in1[tmp1, :], needs no rdim name and
            # stays one block. The loop probes for the segments of a pointwise
            # axis as any loop does (HelionKernel.pointwise_segments()).
            looped_kwargs = {**kernel_kwargs, "override_persistent_reduction": False}
            looped = HelionKernel(*kernel_args, **looped_kwargs)
            if not masked:
                return [looped]
            self.probe(kernel_features, looped)
            return [self.with_pointwise_segments(looped, kernel_args, looped_kwargs)]
        if masked and (parts := self.reduction_segments(kernel)) is not None:

            def segmented() -> HelionKernel:
                final = HelionKernel(*kernel_args, **kernel_kwargs)
                final.segment_nodes, final.segments = parts
                final.reduce_segments = True
                final.masked_dtypes = kernel.masked_dtypes
                return final

            # What the segments read and store shows only in their emission.
            trial = segmented()
            self.probe(kernel_features, trial)
            if self.keeps_segments(trial):
                return [segmented()]
        # An rdim past UNROLLED_RDIM_MAX keeps its tail in one emission over the
        # whole rdim, which Helion can roll: a segment's dim is a literal
        # (HelionKernel.rdim_code()), which it cannot.
        segmented = (
            self.rdim_segments(group, earlier, kernel)
            if cuttable and not long_rdim
            else None
        )
        if segmented is None and not long_rdim:
            return [self.with_pointwise_segments(kernel, kernel_args, kernel_kwargs)]
        kernel = HelionKernel(*kernel_args, **kernel_kwargs)
        if segmented is not None:
            kernel.segment_nodes, kernel.segments = segmented
        return [kernel]

    @staticmethod
    def rolls_factory_rdim(
        kernel: HelionKernel, masked: bool, late: Callable[[], tuple[int, int]]
    ) -> bool:
        """Whether the persistent `kernel`, whose rdim past UNROLLED_RDIM_MAX
        no input names, stays one block: it loads a tensor along the rdim
        (HelionKernel.rdim_reads), stock Inductor compiles the kernel
        persistent as well (HelionKernel.stock_persistent(): its multi_kernel
        bound, inner rdims of up to 16384), and the backend runs that block
        faster than the loop (Backend.prefers_persistent_padded_reduction(),
        given whether the kernel has `masked` parts, how many tensors it reads
        along the rdim only after its reductions and the length of the rdim's
        contiguous runs, which `late` computes (late_read_runs()) once the
        cheaper tests pass: CuTe measured its own bound, with masked parts
        too, but keeps the default for a kernel with a late read over a power
        of two, whatever its runs, or in runs of an even or an unknown length;
        the default, which the other backends keep, is a padded block of at
        most 2048 and a loop for masked parts and for a power of two). A factory's
        dim of no power of two is a reduction dim of its own
        (CompileEnvironment.padded_extent_dim()) that Config.reduction_loops
        rolls; a power of two is its own dim, one block whatever the config,
        as stock's persistent kernel is: DenseNet's BatchNorm over a cat of 16 +
        160 bf16 channels of 128 images of 8 x 8 (rdim 8192, read through
        r // 64 and r % 64), the form cdmk's persistent kernel takes, ran 4.29
        us as one block against 6.91 us looped (GB300, cold full searches).
        Such a block holds every config's rdim, also one that leaves a thread
        hundreds of lanes, which the CuTe backend sums in one chain where
        stock's Triton kernel sums in a tree (KNOWN_GAPS.md's
        cute-persistent-lane-sums-chain). So a power of two is one block only
        where the tensors read along it sum exactly within a binade in any
        order (HelionKernel.rdim_reads_sum_exactly(): bf16 and fp16 inputs);
        a float32 input keeps the loop, whose block sums and merges are at
        least as accurate as stock's. The float32 BatchNorm over a cat of the
        same shape, one block, summed a constant channel 13 float32 spacings
        off at the default config (32 threads, 256 lanes each), where stock's
        is exact.
        The BatchNorm in training of an NCHW bf16 [32, 1152, 7, 7], whose rdim
        of 32 runs of 49 the kernel reads through r // 49 and r % 49:
            for tile_x in hl.tile(1152):
                rdim = hl.zeros([tile_x, 1568]).size(1)
                tmp0 = in0[49*tile_x.index.reshape([tile_x, 1]) + 56448*(hl.arange(rdim) // 49) + ((hl.arange(rdim) % 49))].to(torch.float32)
        keeps its values in registers for the normalize pass, which a loop
        reads again; the CuTe backend holds such a padded block on whole warps
        in predicated packets and its seeds reach that layout (the seed family
        cute_unrolled_masked_rows). Over [16, 64, 28, 28], an rdim of 12544
        that CuTe would hold only on 512-thread CTAs, each pass keeps its loop:
            for tile_r in hl.tile(12544):
        The searches behind both are in the message of the commit that added
        this rule."""
        # A HelionKernel's extents are constants (supports_tiling()).
        extent = int(kernel.extents["r0_"])
        if kernel.parts_kept_whole():
            # A BatchNorm over a cat that HelionChoices.parts_stay_persistent()
            # kept as one kernel while lowering, judging the block from stock's
            # bound for the split's hint, the cat's dtype and no late read: its
            # rdim stays that one block. Asked again here with this kernel's
            # tiling scores, stock's bound may differ, and the kernel would
            # then loop over every part behind its mask, 25.4 us where the
            # block took 4.27 and the layout split it replaced 7.12. Its sums
            # still add only the cat's 16-bit values (rdim_sums_exact): a
            # reduction of other values fused beside it keeps the loop.
            return bool(kernel.rdim_reads) and kernel.rdim_sums_exact
        if not (
            # x.expand(64, 3000).sum(-1) keeps its tile_r loop. This
            # preference for one block was measured only on kernels that
            # load along the rdim, not on repeated copies of x[tile_x].
            bool(kernel.rdim_reads)
            and (extent & (extent - 1) != 0 or kernel.rdim_reads_sum_exactly())
            and kernel.stock_persistent()
        ):
            return False
        late_reads, run = late()
        return get_backend(helion_config.backend).prefers_persistent_padded_reduction(
            extent, masked=masked, late_reads=late_reads, run=run
        )

    @classmethod
    def late_read_runs(
        cls,
        group: list[SchedulerNode],
        earlier: list[BaseSchedulerNode],
        kernel: HelionKernel,
        features: SIMDKernelFeatures,
    ) -> tuple[int, int]:
        """How many buffers `kernel` reads along its rdim only after its
        reductions (late_reads()), and, where it reads one, the length of the
        contiguous runs it reads the rdim in: natural_tiling()'s innermost
        reduction dim, the HW of an NCHW BatchNorm's runs over N (49 for a
        [96, 160, 7, 7] input). 0 for no late read, an rdim read strided (an
        outer reduction, HelionKernel.reads_strided_rdim()) or of sizes that
        are not constants."""
        late = cls.late_reads(group, earlier, kernel)
        if not late or HelionKernel.reads_strided_rdim(features):
            return late, 0
        dims = natural_tiling(
            features.node_schedule,
            features.numel,
            features.reduction_numel,
            max_reduction_dims=2,
        )
        return late, 0 if dims is None else int(dims[1][-1])

    @staticmethod
    def late_reads(
        group: list[SchedulerNode],
        earlier: list[BaseSchedulerNode],
        kernel: HelionKernel,
    ) -> int:
        """How many buffers the probed persistent `kernel` reads along its rdim
        only after its reductions: those the trailing nodes after the last
        reduction (trailing_nodes(): `group`, after `earlier`) load with an
        index that moves with r (HelionKernel.rdim_reads), that no node before
        them reads and that the kernel does not write. The residual of a
        residual BatchNorm in training, which only the normalize pass adds:
            tmp33 = in5[64*tile_x.index.reshape([tile_x, 1]) + 16384*(hl.arange(rdim) // 64) + ((hl.arange(rdim) % 64))].to(torch.float32)
            ...
            tmp34 = tmp32 + tmp33
        A per-x weight or bias (in3[tile_x]) moves with x alone, and the
        input the reductions read is read before them."""
        written = OrderedSet(
            name
            for node in (*earlier, *group)
            for buffer in node.get_outputs()
            for name in (buffer.get_name(), *buffer.get_mutations())
        )
        read_before = OrderedSet(
            dep.name for node in earlier for dep in node.read_writes.reads
        )
        late = OrderedSet(
            name
            for node in group
            for name in kernel.rdim_reads.get(node.get_name(), ())
            if name not in read_before and name not in written
        )
        return len(late)

    def probe(self, kernel_features: SIMDKernelFeatures, kernel: HelionKernel) -> None:
        """Emit the body into `kernel`, which tells what the kernel needs of its
        rdim and axes (rdim_anchor, rdim_cuts, axis_cuts)."""
        self.codegen_node_schedule_with_kernel(kernel_features.node_schedule, kernel)
        # The kernel emitted to tell is not the one returned: take back the
        # count its Kernel.__init__ added to metrics.generated_kernel_count,
        # which tests compare with the kernels a graph launches.
        metrics.generated_kernel_count -= 1

    @staticmethod
    def with_pointwise_segments(
        probe: HelionKernel, kernel_args: list[Any], kernel_kwargs: dict[str, Any]
    ) -> HelionKernel:
        """A fresh kernel, emitted over the segments of the pointwise axis
        whose cuts the `probe` saw (HelionKernel.pointwise_segments()), if it
        saw such cuts."""
        kernel = HelionKernel(*kernel_args, **kernel_kwargs)
        if (segments := probe.pointwise_segments()) is not None:
            kernel.segment_axis(*segments)
        return kernel

    @staticmethod
    def trailing_nodes(
        node_schedule: list[Any],
    ) -> tuple[list[SchedulerNode], list[BaseSchedulerNode]]:
        """The nodes over the rdim after a persistent reduction's last
        reduction, which HelionScheduling.rdim_segments() may emit over
        segments of the rdim, and the nodes before them."""
        group: list[SchedulerNode] = []
        earlier: list[BaseSchedulerNode] = []
        inside = True
        for node in node_schedule:
            if node is DisableReduction:
                inside = False
            elif node is EnableReduction:
                inside = True
            elif isinstance(node, BaseSchedulerNode):
                if (
                    isinstance(node, SchedulerNode)
                    and inside
                    and not node.is_reduction()
                ):
                    group.append(node)
                else:
                    earlier.extend(group)
                    group = []
                    earlier.append(node)
        return group, earlier

    @staticmethod
    def reduction_segments(
        kernel: HelionKernel,
    ) -> tuple[list[str], list[tuple[int, int]]] | None:
        """A persistent reduction whose masked inputs split r into equal parts.
        Emit e.g. sum(a + b, -1) for cat([a, b], -1).sum(-1), then write each
        segment with that sum. Parts of unequal lengths cannot be added
        element by element, and their stores have no common placement.
        """
        if (
            not kernel.rdim_cuts
            or kernel.runs is not None
            or kernel.fold is not None
            or kernel.epilogue is not None
            or kernel.scaled_welford
            or kernel.uses_rand
            or kernel.args.inplace_buffers
            or kernel.axis_cuts
            or not all(
                isinstance(n, (int, sympy.Integer)) for n in kernel.extents.values()
            )
        ):
            return None
        reductions = kernel.features.reduction_nodes()
        if not reductions or any(
            not isinstance(node, SchedulerNode)
            or not isinstance(node.node, ComputedBuffer)
            or node.node.get_reduction_type() not in SEGMENT_REDUCTIONS
            or node._body.op_counts["reduction"] != 1
            or node._body.op_counts["store_reduction"] != 1
            or not node._body.subblocks
            or node.get_name() not in kernel.rdim_cuts
            for node in reductions
        ):
            return None
        segments = kernel.rdim_cut_segments(
            (node.get_name() for node in reductions), reduce=True
        )
        if segments is None:
            return None
        inside = True
        tail: list[str] = []
        written: OrderedSet[str] = OrderedSet()
        after_tail = False
        for node in kernel.features.node_schedule:
            if node is DisableReduction:
                inside = False
                after_tail |= bool(tail)
            elif node is EnableReduction:
                inside = True
            elif (
                not isinstance(node, SchedulerNode)
                or node._body.indirect_vars
                or any(b.get_mutations() for b in node.get_outputs())
            ):
                return None
            elif node.is_reduction():
                if tail:
                    return None
            elif inside:
                # Replaying the tail as one group cannot move a read across
                # an intervening x-only producer (DisableReduction).
                if after_tail:
                    return None
                tail.append(node.get_name())
                written.update(node.get_buffer_names())
            elif any(dep.name in written for dep in node.read_writes.reads):
                return None
        return tail, segments

    @staticmethod
    def keeps_segments(kernel: HelionKernel) -> bool:
        """Whether `kernel`, a reduction emitted over the segments of its rdim
        (reduction_segments()), is one that the backend runs as well as the
        whole rdim's. The whole kernel's probe does not tell:
        - Its reductions still have an input along the rdim. For
          r = hl.arange(32) and a cat t of two parts of 16,
              torch.where(r < 16, x, torch.where(r >= 16, x + 1, t))
          is x[tile_x] in one segment and x[tile_x] + 1 in the other, whose
          reduction over a broadcast rdim is KNOWN_GAPS.md's
          reduction-over-a-broadcast-rdim.
        - An input names the segments of a long rdim, so that Helion can roll
          them. With w of 2**22 elements, w[:] names the whole rdim of
              (w * torch.cat((a.flip(-1), b.flip(-1)), -1)).sum(-1)
          but the segments read w[0:2097152] and the flipped parts flat:
              rdim = hl.zeros([tile_x, 2097152]).size(1)
          is one block of 2**21 lanes, more than Triton compiles.
        - A Metal kernel has a buffer slot for each part of an output, which
          _fits_fusion_resources() counted once."""
        return (
            not kernel.reduces_broadcast
            and (
                int(kernel.extents["r0_"]) <= UNROLLED_RDIM_MAX
                or not kernel.uses_rdim
                or kernel.rdim_anchor is not None
            )
            and (
                helion_config.backend != "metal"
                or len(kernel.kernel_params()) <= MAX_DIRECT_BUFFER_SLOTS
            )
        )

    @staticmethod
    def rdim_segments(
        group: list[SchedulerNode],
        earlier: list[BaseSchedulerNode],
        kernel: HelionKernel,
    ) -> tuple[list[str], list[tuple[int, int]]] | None:
        """The nodes of a persistent reduction to emit over segments of the
        rdim (HelionKernel.rdim_segment()), and the segments: the trailing
        nodes (trailing_nodes()), when their comparisons of the rdim index cut
        the rdim (rdim_cut_segments()) and none reads an rdim that a node before
        them writes, whose value is the whole rdim's."""
        segments = kernel.rdim_cut_segments(node.get_name() for node in group)
        if segments is None:
            return None
        # extents: the tile of the runs, where the rdim is one run (rdim_runs()).
        numel = sympy.Mul(
            kernel.extents["r0_"], *(kernel.extents[axis] for axis in kernel.outer_axes)
        )
        earlier_full = OrderedSet(
            name
            for node in earlier
            for name in node.get_buffer_names()
            if V.graph.sizevars.statically_known_equals(
                V.graph.get_buffer(name).get_numel(), numel
            )
        )
        if any(
            dep.name in earlier_full for node in group for dep in node.read_writes.reads
        ):
            return None
        return [node.get_name() for node in group], segments

    def define_kernel(
        self,
        src_code: str,
        node_schedule: list[Any],
        kernel: SIMDKernel[Any],
        *,
        mix_part: int = 0,
    ) -> str:
        wrapper = V.graph.wrapper_code
        if src_code in wrapper.src_to_kernel:
            return wrapper.src_to_kernel[src_code]
        fused_name = (
            get_fused_kernel_name(node_schedule, config.triton.descriptive_names)
            if config.triton.descriptive_names
            else ""
        )
        name = "_".join(
            part
            for part in ("helion", fused_name, wrapper.next_kernel_suffix())
            if part
        )
        wrapper.src_to_kernel[src_code] = name
        wrapper.add_import_once("from torch._inductor.codecache import PyCodeCache")
        if helion_config.tune_in_sequence:
            wrapper.add_import_once(
                "from helion.inductor.kernel_sequence import "
                "in_sequence as helion_in_sequence"
            )
        after = after_key = None
        if helion_config.tune_in_sequence and not any(
            # A workspace the call zeroes first is a memset launched between
            # the two calls (generate_workspace_allocation writes it before
            # the call): the kernel is tuned alone.
            workspace.zero_mode != WorkspaceZeroMode.UNINITIALIZED
            for workspace in kernel.args.workspace_args
        ):
            after = predecessor(wrapper)
        if after is not None:
            (after_source,) = (
                source
                for source, kernel_name in wrapper.src_to_kernel.items()
                if kernel_name == after
            )
            after_key = module_key(
                wrapper,
                name,
                after,
                after_source,
                cast("HelionKernel", kernel).call_args(mix_part),
            )
        # gpu=False keeps it out of the compile-time autotune block, which has
        # no PyCodeCache import.
        wrapper.define_kernel(
            name,
            self.format_kernel_definition(name, src_code, after, after_key or ""),
            gpu=False,
            standalone=True,
        )
        if helion_config.tune_in_sequence and wrapper.lines:
            note_definition(
                wrapper,
                name,
                wrapper.lines[-1],
                self.format_kernel_definition(
                    name, src_code, after, after_key or "", followed=True
                ),
            )
        return name

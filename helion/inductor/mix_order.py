"""Pointwise values shared by the two sides of a mix-order reduction."""

from __future__ import annotations

import contextlib
from contextvars import ContextVar
import copy
from typing import TYPE_CHECKING
from typing import cast

import sympy
import torch
from torch._inductor import config
from torch._inductor.dependencies import MemoryDep
from torch._inductor.dependencies import ReadWrites
from torch._inductor.ir import ComputedBuffer
from torch._inductor.ir import Pointwise
from torch._inductor.ir import Reduction
from torch._inductor.scheduler import BaseSchedulerNode
from torch._inductor.scheduler import FusedMixOrderReductions
from torch._inductor.scheduler import FusedSchedulerNode
from torch._inductor.scheduler import MixOrderReduction
from torch._inductor.scheduler import OutputNode
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.utils import GPU_ALIGN_BYTES
from torch._inductor.utils import sympy_product
from torch._inductor.virtualized import V

from . import config as helion_config
from .choices import HelionChoices
from .choices import PointwiseLoops
from .choices import mix_input_probe
from .choices import orders_partials
from .choices import supports_mix_order_tail
from .choices import whole_mix_order_splits
from .codegen.kernel import one_trip_runs
from .fusion_traffic import fusion_savings
from .support import GROUPED_MIX_ORDER
from .support import MIX_ORDER_REDUCTION
from .support import STAGED_MIX_OPS
from .support import default_config_facts
from .support import indexes_with_int32

if TYPE_CHECKING:
    from collections.abc import Generator
    from collections.abc import Iterable

    from .codegen.scheduling import HelionScheduling


# Set while _takes() asks whether an ordinary kernel can take another.
_ordinary_probe: ContextVar[bool] = ContextVar("ordinary_probe", default=False)


def _backend(node: BaseSchedulerNode) -> HelionScheduling:
    return cast("HelionScheduling", node.scheduler.get_backend(node.get_device()))


def grouped_pair(node1: BaseSchedulerNode, node2: BaseSchedulerNode) -> int:
    """The number of independent groups, or 0 for an ordinary candidate.

    For g[y,x,r] and a[x,y,r], a sum of g[y,x,r]*a[x,y,r] over x
    can share its reads with an inner sum over r and its epilogue.
    The former must still produce y*r results, not r. Require the inner
    tile first, so a candidate never pulls an unfinished sum over x into
    that tile. This extends the older planner only: a PyTorch with the
    mix-order backend feature owns its own plan and fold protocol.
    """
    if (
        not GROUPED_MIX_ORDER
        or not config.triton.mix_order_reduction
        or not isinstance(node1, SchedulerNode)
        or type(node2) is not FusedSchedulerNode
        or not node2.is_reduction()
        or not _tile_op(node1)
        or not node1.is_reduction()
        or split_sum(node1)
        or node2.get_operation_names() & node1.ancestors
        or node1.get_operation_names() & node2.ancestors
    ):
        return 0
    sizes, rsizes = node1.get_ranges()
    if (
        len(sizes) != 2
        or len(rsizes) != 1
        or not all(isinstance(s, sympy.Integer) for s in (*sizes, *rsizes))
    ):
        return 0
    h, r = map(int, sizes)
    (m,) = map(int, rsizes)
    # Keep MixOrderReduction.can_fuse's size checks. In particular
    #   rdim = hl.zeros([tile_y, 1048577]).size(1)
    #   part0 = hl.zeros([tile_y, rdim], dtype=torch.float32)
    # cannot roll the rdim and exceeds Triton's tensor limit even at
    # tile_y=1. Also require whole splits (mix_order_split): a short
    # final split cannot use the same linear map for all groups.
    if h <= 1 or m % 16 or h * m < 4096 or h * m * r < 5 * 2**20 or r > 16 * 1024:
        return 0
    # The wrapper views a contiguous [groups, r] fold as the original
    # result. A permuted store, e.g. out[r, y], needs a different view.
    if len(node1.read_writes.writes) != 1:
        return 0
    (store,) = node1.read_writes.writes
    if not isinstance(store, MemoryDep) or tuple(store.size) != (h, r):
        return 0
    y, k = store.var_names
    if store.index != sympy.Add(sympy.Mul(r, y), k):
        return 0
    if MixOrderReduction.get_numel_rnumel(node2) != (m * h, r):
        return 0
    inner = node2.get_nodes()
    if not all(
        isinstance(sn, SchedulerNode)
        and _tile_op(sn)
        and not sn._body.subblocks
        and not sn._body.indirect_vars
        and (
            sn is node1
            or tuple(d for dims in sn.get_ranges() for d in dims) == (m, h, r)
        )
        for sn in [node1, *inner]
    ):
        return 0
    # A scalar in a different candidate group has no innermost loop.
    # Check the ranges before is_contiguous_load asks for stride_vars[-1].
    if not MixOrderReduction.is_contiguous_node(node2):
        return 0
    if not HelionChoices.takes_mix_order_pair(node2, node1):
        return 0
    if not _fits_load_limit(
        {dep.name for node in (node1, node2) for dep in node.read_writes.reads}
    ):
        return 0
    # Compare the actual read indices, not just buffer names and counts.
    # E.g. the grouped term reads x at r*y + k + r*groups*i in [y,k,i]
    # order; the inner sum must read it there in [i,y,k] order as well.
    seen = set()
    for sn in inner:
        for dep in sn.read_writes.reads:
            if isinstance(dep, MemoryDep) and tuple(dep.size) == (m, h, r):
                seen.add((dep.name, dep.index))
    for dep in node1.read_writes.reads:
        if not isinstance(dep, MemoryDep) or tuple(dep.size) != (h, r, m):
            continue
        y, k, i = dep.var_names
        idx = dep.index.xreplace({y: k, k: i, i: y})
        if (dep.name, idx) in seen and len(idx.free_symbols) == 3:
            return int(h)
    return 0


def plain_pair(node1: BaseSchedulerNode, node2: BaseSchedulerNode) -> bool:
    """A pair HelionMix can build, including its own grouped plan but not
    the native grouped plan on PyTorch versions that offer one."""
    if MIX_ORDER_REDUCTION is None:
        return HelionChoices.mix_order_reductions(node1, node2)
    # On builds with the feature, the planner itself calls the backend's
    # can_fuse_mix_order() after all its other checks. It chooses one group
    # for opposite reduction orders, never the separate grouped schedule.
    return (
        node1.is_reduction()
        and node2.is_reduction()
        and MixOrderReduction.has_mix_reduction_orders(node1, node2)
        and MixOrderReduction.can_fuse(node1, node2)
    )


def split_sum(node: BaseSchedulerNode) -> bool:
    return (
        isinstance(node, SchedulerNode)
        and isinstance(node.node, ComputedBuffer)
        and node.is_reduction()
        and node.node._split_size is not None
        and node.node.get_reduction_type() == "sum"
    )


def _tile_op(sn: BaseSchedulerNode) -> bool:
    return (
        isinstance(sn, SchedulerNode)
        and isinstance(sn.node, ComputedBuffer)
        and isinstance(sn.node.data, (Pointwise, Reduction))
        and sn.node.get_dtype() in (torch.bfloat16, torch.float16, torch.float32)
        and (not sn.is_reduction() or sn.node.get_reduction_type() == "sum")
        and not sn.has_aliasing_or_mutation()
        and not sn.has_strict_reduction()
    )


def _tile_loops(sn: SchedulerNode, x: sympy.Expr, r: sympy.Expr) -> bool:
    sizes, rsizes = sn.get_ranges()
    body = sn._body
    if body.subblocks:
        return False
    if body.indirect_vars:
        # A loaded offset may select a whole rdim, as in
        #     tmp0 = in0[tile_y, tile_x]
        #     tmp1 = in1[tmp0, :]
        # The same address expression r + rdim * tmp0 with a tmp0 read
        # at [tile_y, tile_x, :] selects a *different* input at each r.
        # The resident loop can't stage that as one contiguous load.
        if len(body.indirect_vars) != 1 or tuple(sizes) != (x, r) or rsizes:
            return False
        ix, ir = body.iter_vars
        (offset,) = body.indirect_vars
        if any(
            isinstance(expr, sympy.Expr)
            and offset in expr.free_symbols
            and expr != sympy.Add(ir, sympy.Mul(r, offset))
            for expr in body.get_read_exprs()
        ):
            return False
        for node in body.root_block.graph.nodes:
            if node.target == f"set_{offset}":
                load = node.args[0]
                if not isinstance(load, torch.fx.Node) or load.target != "load":
                    return False
                index = load.args[2]
                return (
                    isinstance(index, torch.fx.Node)
                    and index.target == "get_index"
                    and isinstance(name := index.args[0], str)
                    and body.indexing_exprs[name] == ix
                )
        return False
    if rsizes:
        return sympy_product(sizes) == x and sympy_product(rsizes) == r
    # A view of [x, 8, 80] with contiguous last dimensions still emits
    # in0[tile_y, tile_x, :] for r = 640. So does an input of shape
    # [8, 1000, r] for x = 8000, as Inductor merges the loops only after
    # fusion. normalize() below checks uses of the flattened x and r.
    return tuple(sizes) == (sympy_product((x, r)),) or any(
        sympy_product(sizes[:i]) == x and sympy_product(sizes[i:]) == r
        for i in range(1, len(sizes))
    )


def _fits_load_limit(loads: set[str]) -> bool:
    limit = config.triton.mix_order_reduction_max_reads
    return limit <= 0 or len(loads) <= limit


def preserve_mix_input(prefix: BaseSchedulerNode, tile: BaseSchedulerNode) -> bool:
    """A cheap boundary when growing a tile would cost it a split sum.

    For a returned bf16 v and h = sigmoid(v.float() * weight), the
    split can read v and h together. Pulling the whole prefix into h
    may leave the split outside and force a separate fp32 store of h:
        out0[tile_x] = tmp0.to(torch.bfloat16)
        out1[tile_x] = torch.sigmoid(tmp1)
    Keep v outside instead. The store of v is required either way,
    and reading it again is cheaper than writing and reading h.
    """
    if not config.triton.mix_order_reduction:
        return False
    pending = {dep.name for dep in tile.unmet_dependencies}
    if len(pending) != 1:
        return False
    (name,) = pending
    if name not in prefix.get_buffer_names():
        return False
    size = V.graph.get_numel(name)
    if not isinstance(size, sympy.Integer):
        return False
    scheduler = prefix.scheduler
    buf = scheduler.name_to_buf[name]

    def pointwise(name: str) -> bool:
        node = scheduler.name_to_buf[name].defining_op
        return (
            isinstance(node, SchedulerNode)
            and isinstance(node.node, ComputedBuffer)
            and isinstance(node.node.data, Pointwise)
        )

    if not pointwise(name) or not any(
        isinstance(u.node, OutputNode) for u in buf.users
    ):
        return False
    # Both orders must still be users of v. A split already in a mix
    # cannot take this earlier producer: cutting here would just add a
    # reload of v. Check the original sums even if one has joined tile.
    # A sum that broadcasts v is no such user.
    sums = {
        u.node: group
        for u in buf.users
        if isinstance(u.node, SchedulerNode)
        and u.node.is_reduction()
        and _tile_op(u.node)
        and MixOrderReduction.get_numel(u.node) == size
        and not isinstance(
            group := scheduler.get_fused_node(u.node), FusedMixOrderReductions
        )
        and not group.get_buffer_names() & V.graph.no_fuse_buffer_names
    }
    if len(sums) < 2 or tile.get_buffer_names() & V.graph.no_fuse_buffer_names:
        return False
    # With w[2 * r] the tile cannot mix. A cut would only add a reload
    # of v to the separate kernel that still has to produce h. Nor can
    # v.sum() * s: s has no loop, and is_contiguous_node needs one.
    if not (
        all(
            isinstance(sn, SchedulerNode) and any(sn.get_ranges())
            for sn in tile.get_nodes()
        )
        and MixOrderReduction.is_contiguous_node(tile)
    ):
        return False
    # Opposite orders alone don't imply a mix. For example, if the
    # tensor fits in cache, Inductor keeps separate sums. In that case
    #     tmp0 = in0[tile_x, :].to(torch.float32)
    # would just reload v in the kernel computing h.
    orders: dict[tuple[sympy.Expr, sympy.Expr], SchedulerNode] = {}
    for sn in sums:
        if split_sum(sn):
            continue
        x, r = MixOrderReduction.get_numel_rnumel(sn)
        if isinstance(x, sympy.Integer) and isinstance(r, sympy.Integer):
            orders[r, x] = sn
    splits = set()
    for sn, group in sums.items():
        if not split_sum(sn):
            continue
        inner = orders.get(MixOrderReduction.get_numel_rnumel(sn))
        if inner is None or not supports_mix_order_tail(
            inner, tile, group, sums[inner]
        ):
            continue
        # Check the pair before choosing where to put its producer.
        token = mix_input_probe.set((inner, sn))
        try:
            if plain_pair(inner, sn):
                splits.add(sn)
        finally:
            mix_input_probe.reset(token)
    if not splits:
        return False
    # Compare just the edge each order keeps. The split's read of v
    # is shared with tile in either order if the entire prefix fits.
    take_prefix = fusion_savings(prefix, tile, size, by_name=True, forward={name})
    private = {
        out.get_name()
        for out in tile.get_outputs()
        if not any(isinstance(u.node, OutputNode) for u in out.users)
    }
    if not any(
        fusion_savings(tile, split, size, by_name=True, common=(), forward=private)
        > take_prefix
        for split in splits
    ):
        return False

    def loads(group: BaseSchedulerNode) -> set[str]:
        return {
            d.name for d in group.read_writes.reads if isinstance(d, MemoryDep)
        } - set(group.get_buffer_names())

    inputs = loads(tile)
    if not _fits_load_limit(inputs):
        return False
    # A pointwise statistic of x alone (such as rsqrt of the variance)
    # would fail _tile_loops. It can still be waiting to join the prefix.
    return not _fits_load_limit((inputs | loads(prefix)) - {name}) or any(
        V.graph.get_numel(n) != size and pointwise(n)
        for n in {
            *prefix.get_buffer_names(),
            *(d.name for d in prefix.unmet_dependencies),
        }
    )


def can_share_tile(pw: SchedulerNode, inner: SchedulerNode) -> bool:
    # Do not rank the producer first when its tile would then refuse the
    # split: for loops that don't end in r, e.g. of a value that is stored
    # as [r, x], with a strided weight w[2 * r], or if CuTe's default does
    # not stage the tile.
    x, r = MixOrderReduction.get_numel_rnumel(inner)
    if not (
        all(_tile_op(sn) and _tile_loops(sn, x, r) for sn in (pw, inner))
        and MixOrderReduction.is_contiguous_node(pw)
        and (not _untuned_cute() or _staged_op(pw, False))
    ):
        return False
    # What needs the values of either usually joins them. The loads of the
    # whole tile must fit, or the split could not join any more.
    tile = {pw, inner, *_tile_users(pw, x, r), *_tile_users(inner, x, r)}
    writes = {name for sn in tile for name in sn.get_buffer_names()}
    return _fits_load_limit(
        {
            dep.name
            for sn in tile
            for dep in sn.read_writes.reads
            if isinstance(dep, MemoryDep) and dep.name not in writes
        }
    )


def _term(sn: SchedulerNode) -> SchedulerNode:
    # Check the loops that SIMDScheduling._codegen_mix_order_reduction
    # will emit. The split's own read, e.g. y[128 * z + i, r], is not
    # the read y[x, r] of that kernel. Leave the split untouched: this
    # candidate can still lose to another fusion or fail the cycle check.
    # Every pair with this split asks again, so keep the term as long as
    # the split has these loops.
    terms = _backend(sn).mix_terms
    body, term = terms.get(sn, (None, None))
    if term is None or body is not sn._body:
        term = copy.copy(sn)
        term.node = copy.copy(sn.node)
        term.cancel_reduction_split()
        term.extract_pw_from_reduction()
        term.swap_pw_red_dimension()
        terms[sn] = sn._body, term
    return term


def _ops(group: BaseSchedulerNode) -> list[BaseSchedulerNode]:
    """The ops of a group as the mixed loop runs them."""
    return [
        _term(sn) if isinstance(sn, SchedulerNode) and split_sum(sn) else sn
        for sn in group.get_nodes()
    ]


def _over_tile(node: BaseSchedulerNode, x: sympy.Expr, r: sympy.Expr) -> bool:
    """Is this pointwise over [x, r], or a sum over r? With x == r, an
    unsplit sum over x looks like the latter."""
    total = sympy_product((x, r))
    return node.group[1] == (total, 1) or (x != r and node.group[1] == (x, r))


def _tile_readers(
    inner: BaseSchedulerNode,
) -> tuple[list[BaseSchedulerNode], set[str]]:
    """What else reads a full-size value of the tile of a sum over r: the
    kernels over that tile, pointwise or with a sum over r of their own, and
    the names of the split sums over x."""
    x, r = MixOrderReduction.get_numel_rnumel(inner)
    total = sympy_product((x, r))
    names = {
        dep.name
        for dep in (*inner.read_writes.reads, *inner.read_writes.writes)
        if isinstance(dep, MemoryDep) and V.graph.get_numel(dep.name) == total
    }
    kernels: dict[BaseSchedulerNode, None] = {}
    splits = set()
    for node in _backend(inner).readers_of(names):
        kernel = inner.scheduler.name_to_fused_node.get(node.get_name())
        if isinstance(node.node, ComputedBuffer) and node.node._split_size is not None:
            if MixOrderReduction.get_numel_rnumel(node) == (r, x):
                splits.add(node.get_name())
        elif (
            kernel is not None
            and kernel is not inner
            and not isinstance(kernel, FusedMixOrderReductions)
            and _over_tile(kernel, x, r)
        ):
            kernels[kernel] = None
    return list(kernels), splits


def _tile_users(
    kernel: BaseSchedulerNode, x: sympy.Expr, r: sympy.Expr
) -> Iterable[SchedulerNode]:
    """The ops over the tile that need a value of a kernel over it."""
    users: dict[SchedulerNode, None] = {}
    names = list(kernel.get_buffer_names())
    while names:
        for node in _backend(kernel).readers_of([names.pop()]):
            if node not in users and _over_tile(node, x, r):
                users[node] = None
                names.extend(node.get_buffer_names())
    return users


@contextlib.contextmanager
def _undone(kernel: BaseSchedulerNode) -> Generator[None, None, None]:
    """Ask the scheduler about a fusion without a trace.

    A successful can_fuse may leave the kernel reindexed, e.g.
        out0[tile_x] = ...
    becomes a store with separate [x, r] loops. A later candidate must see
    the original loops and the pending update of the memory timeline.
    """
    loops = PointwiseLoops(kernel)
    # Older Inductor versions have no fusion memory timeline.
    state = getattr(kernel.scheduler, "_fusion_memory_state", None)
    pending = state.pending_update if state is not None else None
    try:
        yield
    finally:
        if state is not None:
            state.pending_update = pending
        loops.install()


def _takes(sums: BaseSchedulerNode, kernel: BaseSchedulerNode) -> bool:
    """Can an ordinary kernel of sums take another kernel?

    Not as a mix: with m == r, a sum of g[m, h, r] over m has the sizes of a
    sum over r. Whether these two mix can depend on what the mix leaves out,
    and so on this very question (_strands_kernel()).
    """
    # A copy would count as a nested fusion and bypass the scheduler's
    # peak-memory check. Use the actual groups.
    scheduler = sums.scheduler
    pair = (sums, kernel)
    if kernel.min_order < sums.min_order:
        pair = (kernel, sums)
    if scheduler.will_fusion_create_cycle(*pair):
        return False
    token = _ordinary_probe.set(True)
    try:
        with _undone(kernel):
            return scheduler.can_fuse(
                *pair,
                can_reorder=not kernel.get_operation_names() & sums.ancestors,
                allow_mix_order_reduction=False,
            )
    finally:
        _ordinary_probe.reset(token)


def lost_partners(inner: SchedulerNode, splits: Iterable[str]) -> set[str]:
    """The splits that cannot mix with a sum over r after all, as it takes
    another sum over r first that waits for them.

    For m = v.mean(0), v.sum(1) and ((v - m) * a).sum(1) share a kernel, which
    then waits for m and cannot sum v over x for it.
    """
    x, r = MixOrderReduction.get_numel_rnumel(inner)
    names = [
        dep.name
        for dep in inner.read_writes.reads
        if isinstance(dep, MemoryDep)
        and V.graph.get_numel(dep.name) == sympy_product((x, r))
    ]
    lost = set()
    for node in _backend(inner).readers_of(names):
        if node is not inner and node.is_reduction() and node.group[1] == (x, r):
            waits = {name for name in splits if name in node.ancestors}
            if waits and _takes(inner, inner.scheduler.get_fused_node(node)):
                lost |= waits
    return lost


def blocks_tile_user(pw: SchedulerNode, inner: SchedulerNode) -> bool:
    """Would an op over the tile wait for the kernel of a sum over r once this
    producer is in it, although another sum could compute the producer?

    With s = v.sum((1, 2)) for v of [batch, tokens, r], the sum over r can take
        y = v - s[:, None, None]
    only if v is computed elsewhere. The kernel of s can do that. A sum over
    the batch cannot, and v would need one more kernel.
    """
    x, r = MixOrderReduction.get_numel_rnumel(inner)
    # A sum that reads v along its memory and has the sizes of inner, or is
    # inner, runs over the same rows, also if x == r.
    others = {
        node.get_name()
        for node in _backend(pw).readers_of(pw.get_buffer_names())
        if node.is_reduction()
        and node.group[1] != (x, r)
        and inner.get_name() not in node.ancestors
        and MixOrderReduction.is_contiguous_node(node)
        and _takes(pw.scheduler.get_fused_node(node), pw)
    }
    return bool(others) and any(
        others & user.ancestors for user in _tile_users(pw, x, r) if user is not inner
    )


def _stores_rows(kernel: BaseSchedulerNode) -> bool:
    """Does a kernel over the tile store each of its rows in one piece?

    A channels-last copy would leave the mixed loop one element at a time:
        out1[C * hl.arange(rdim) + offset] = tmp.to(torch.bfloat16)
    The ordinary sum over r writes out2[tile_y, tile_x, :] through a view.
    """
    return all(
        write.stride1_for_last_dim(False)
        for write in kernel.read_writes.writes
        if isinstance(write, MemoryDep) and write.get_numel() == kernel.group[1][0]
    )


def _mix_takes(pair: HelionMix, kernel: BaseSchedulerNode) -> bool:
    """Can the mixed loop take a kernel, and store its rows in one piece?"""
    with _undone(kernel):
        return pair.can_fuse_with(kernel) and _stores_rows(kernel)


def _strands_kernel(
    inner: BaseSchedulerNode, split: BaseSchedulerNode, grouped: bool
) -> bool:
    """Would a mix leave out a kernel that one of its two sums could take?

    For m = a.mean(0), returning a.mean(1) and a - m leaves
        out0[tile_y, tile_x] = in0[tile_y, tile_x] - in1[tile_x]
    as the mixed loop has only a partial of m. This kernel reads all of a
    again, the read that the mix has saved, and needs one more launch.
    """
    x, r = MixOrderReduction.get_numel_rnumel(inner)
    kernels, splits = _tile_readers(inner)
    kernels = [kernel for kernel in kernels if kernel is not split]
    if kernels and not grouped:  # a grouped mix takes no other kernel
        pair = HelionMix.create(inner, split)
        # Show the scheduler the graph with this pair fused. The other sums
        # over x can join it later, so what needs one of them stays outside.
        groups = inner.scheduler.name_to_fused_node
        apart = {name: groups[name] for name in pair.get_operation_names()}
        groups.update(dict.fromkeys(apart, pair))
        try:
            kernels = [
                kernel
                for kernel in kernels
                if kernel.ancestors & splits
                or not _mix_takes(pair, kernel)
                # With a short last split, CuTe can take c = a - 1, but not
                # c.amax(-1). The two would stay together and read a again.
                or not pair.loops_over(_tile_users(kernel, x, r))
            ]
        finally:
            groups.update(apart)
    # (Another sum over r would only make a second mix with the split.)
    if not any(
        _takes(inner, kernel) or (not kernel.is_reduction() and _takes(split, kernel))
        for kernel in kernels
    ):
        return False
    # Nothing has to wait in the sum over r for this mix any more. With
    # y = a * a.sum(-1, True), the split of y.sum(0) can take y itself:
    #     out1[tile_y, tile_r, tile_x] = tmp6
    #     acc1 = acc1 + torch.sum(tmp6, -2)
    for sn, partners in _backend(inner).mix_siblings.items():
        if sn.get_name() in inner.get_operation_names():
            partners -= split.get_operation_names()
    return True


def short_mix_pays(inner: BaseSchedulerNode, split: BaseSchedulerNode) -> bool:
    """Do two sums pay for their mix, compared with what else can join them?

    Independent sums over whole splits do. A short last split spends the
    launch that the mix saves, and a flipped term, for instance, still needs
    both reads in the mixed loop:
        tmp0 = in0[tile_y, tile_x, :]
        tmp1 = in1[rdim - 1 - hl.arange(rdim) + offset]
    Compare the actual contributions before pricing a common operand. If a
    competing pointwise fusion saves as much, it also saves a launch.
    """
    if _ordinary_probe.get():
        return False
    x, r = MixOrderReduction.get_numel_rnumel(inner)
    whole = whole_mix_order_splits(inner)
    scheduler = inner.scheduler
    inner = scheduler.get_fused_node(inner)
    split = scheduler.get_fused_node(split)
    terms = [sn for sn in split.get_nodes() if sn.is_reduction()]
    grouped = MixOrderReduction.get_numel_rnumel(split) != (r, x)
    if whole and not grouped and not _needs_sum(split, inner):
        return True
    # Inductor limits the loads only when it adds a kernel to a mix. Don't
    # let one join the sum over r first to get around that.
    loads = {
        dep.name
        for dep in (*inner.read_writes.reads, *split.read_writes.reads)
        if isinstance(dep, MemoryDep)
    }
    if not _fits_load_limit(loads - set(inner.get_buffer_names())):
        return False
    if not all(map(split_sum, terms)):
        return not _strands_kernel(inner, split, grouped)
    # Compare the union of the accesses in the [x, r] loops. Two sums
    # reading x and y may share two loads with (x * y).sum(-1), but
    # two sums reading x must not both earn the same load.
    total = sympy_product((x, r))
    joint = copy.copy(split)
    joint.read_writes = ReadWrites.merge_list(
        [_term(sn).read_writes for sn in terms if isinstance(sn, SchedulerNode)]
    )
    saved = fusion_savings(inner, joint, total)
    # Count producer launches, not terms. For example (names shortened):
    #     main(..., ws[:, :2048, :]); tail(..., ws[:, 2048:, :])
    # still takes two launches before the folds. Two sums may finish
    # together in fold(ws0, ws1, out0, out1), or separately in two
    # torch.sum calls. Give a tie in bytes to the pointwise fusion: it
    # can save an entire producer launch.
    if not saved:
        return False
    if inner.get_buffer_names() & V.graph.no_fuse_buffer_names:
        return True

    reads = split.read_writes.buffer_names()
    for dep in inner.unmet_dependencies:
        if V.graph.get_numel(dep.name) != total:
            continue
        producer = scheduler.name_to_buf[dep.name].defining_op
        if not isinstance(producer, SchedulerNode):
            continue
        group = scheduler.get_fused_node(producer)
        if (
            group.is_reduction()
            or group.get_buffer_names() & V.graph.no_fuse_buffer_names
        ):
            continue
        # Don't attach the shared input s of y = s * w to the split
        # while waiting for y. Taking y first can leave the split and
        # s together, costing a store of s. This credit disappears when
        # the graph has to return s in any case.
        if (dep.name in reads and not group.unmet_dependencies) or any(
            d.name in reads
            and not any(
                isinstance(u.node, OutputNode)
                for u in scheduler.name_to_buf[d.name].users
            )
            for d in group.unmet_dependencies
        ):
            continue
        # Don't wait for y = s * w when it cannot join (x * y).sum(-1).
        # For instance, the two sums may fit max_fusion_size even when
        # adding the group producing both s and y would exceed it.
        if fusion_savings(group, inner, total) >= saved and _takes(inner, group):
            return False
    return not _strands_kernel(inner, split, grouped)


def _untuned_cute() -> bool:
    return helion_config.backend == "cute" and helion_config.autotune_effort == "none"


def mixed_epilogue_pays(inner: BaseSchedulerNode, other: BaseSchedulerNode) -> bool:
    # A flat trial can hide a transpose in its index. Require the store
    # to flatten too: out[Y * hl.arange(rdim) + offset] would scatter a
    # tile that was contiguous in the mixed loop.
    if not (
        isinstance(other, SchedulerNode)
        and isinstance(other.node, ComputedBuffer)
        and isinstance(other.node.data, Pointwise)
        and not other.has_aliasing_or_mutation()
        and all(
            isinstance(d, MemoryDep) and d.normalize().is_contiguous()
            for d in other.read_writes.writes
        )
    ):
        return False
    if not _untuned_cute():
        return True
    # A whole split of independent sums can already use a scalar loop.
    # Without staging, running out0[tile_y, tile_x, :] = tmp0 * tmp1
    # for every step of the carry can cost more than a separate kernel.
    ops = [*_ops(inner.scheduler.get_fused_node(inner)), other]
    return _has_staged_input(inner) and all(_staged_op(op, False) for op in ops)


def _spills_sum(group: BaseSchedulerNode) -> bool:
    # For y = x * x.sum(-1, True), mixing y.sum(0) before the pointwise
    # user of y.sum(-1, True) joins can split the latter's epilogue:
    #     tmp5 = torch.sum(tmp4, -1)
    #     out0[tile_y, tile_x] = tmp5.to(torch.float16)
    #     ...
    #     tmp2 = in1[tile_y].to(torch.float32)
    #     tmp4 = tmp0 * tmp2.reshape([tile_y, 1])
    # A sum of 82944 overflows before multiplication by 3/8. Let that
    # consumer join first and multiply in fp32. A returned sum alone
    # needs the store either way.
    names = group.get_operation_names()
    return any(
        isinstance(user.node, SchedulerNode)
        and not user.node.is_reduction()
        and user.node.get_name() not in names
        for sn in group.get_nodes()
        if isinstance(sn, SchedulerNode)
        and sn.is_reduction()
        and isinstance(sn.node, ComputedBuffer)
        and sn.node.get_dtype() == torch.float16
        for output in sn.get_outputs()
        for user in output.users
    )


def _needs_sum(split: BaseSchedulerNode, inner: BaseSchedulerNode) -> bool:
    """Does a sum over x need a finished sum over r of this group? Sharing
    its pointwise nodes is not enough."""
    return any(
        sn.is_reduction() and sn.get_name() in split.ancestors
        for sn in inner.get_nodes()
    )


def _needs_staging(inner: BaseSchedulerNode, *splits: BaseSchedulerNode) -> bool:
    # For x = f(a), y = x * x.sum(-1, True), returning y.sum(0)
    # and y.sum(-1) can give
    #     tmp2 = torch.sum(tmp1, -1)
    #     tmp3 = tmp1 * tmp2.reshape([tile_y, tile_x, 1])
    #     part0 = part0 + torch.sum(tmp3, 1)
    # The carry needs the complete tmp2. If CuTe can't stage f, its
    # scalar interchange rejects the partial sum crossing the loop.
    # Keep the original split in that case. An independent x.sum(0)
    # carries tmp1, not tmp3, so scalar interchange still works.
    #
    # Without a search, a short last split of independent sums needs the
    # staged loop to be fast (default_mix_pays).
    return helion_config.backend == "cute" and (
        any(_needs_sum(split, inner) for split in splits)
        or (_untuned_cute() and not whole_mix_order_splits(inner))
    )


def _has_staged_input(inner: BaseSchedulerNode, *terms: BaseSchedulerNode) -> bool:
    # At most one r per thread of a warp: no loop of lanes to stage
    # (cute_resident_reductions._balanced_entries). Otherwise require
    # a floating load of the tile. A mask and a broadcast weight alone
    #     tmp0 = in0[tile_y, tile_x, :]
    #     tmp1 = in1[:]
    #     tmp2 = torch.where(tmp0, tmp1, 0.0)
    # don't provide one: at rdim 256 every pipelined seed is refused.
    x, r = MixOrderReduction.get_numel_rnumel(inner)
    total = sympy_product((x, r))
    writes = inner.get_buffer_names()
    return int(r) > 32 and any(
        isinstance(read, MemoryDep)
        and read.name not in writes
        and V.graph.get_dtype(read.name)
        in (torch.float16, torch.bfloat16, torch.float32)
        and not read.is_indirect()
        and read.get_numel() == total
        and read.stride1_for_last_dim(False)
        for group in (inner, *terms)
        for read in group.read_writes.reads
    )


def _staged_default(sn: SchedulerNode) -> bool:
    """Can CuTe's default stage the tiles of an op without a search?

    A staged default is a seed of the autotuner's heuristics, and it copies
    tiles with Int32 offsets, while a tensor of 2**31 elements takes Int64.
    The scalar default would refuse a dependent sum:
        interchanged lane reduction would hand a lane's partial reduction
        on through the serial loop
    A search can still find a scalar config that finishes each row first.
    """
    heuristics, index_dtype = default_config_facts(_backend(sn).settings)
    if not heuristics:
        return False
    if index_dtype is not None:
        return index_dtype == torch.int32
    layouts = [
        V.graph.get_buffer(dep.name).get_layout()
        for dep in sn.read_writes.reads_and_writes()
    ]
    return all(indexes_with_int32(layout.size, layout.stride) for layout in layouts)


def _staged_op(sn: BaseSchedulerNode, dependent: bool = True) -> bool:
    # A dependent sum must have the staged loop, so take only the ops that
    # test_dependent_mix_default covers. Independent sums are right without
    # it. They only get slower, and every other op so far keeps it as well.
    # A max over r beside them does not:
    #     tmp2 = torch.amax(tmp1, -1)
    #     part0 = part0 + torch.sum(tmp1, 1)
    if (
        not isinstance(sn, SchedulerNode)
        or (sn.is_reduction() and not _tile_op(sn))
        or (dependent and not sn._body.op_counts.keys() <= STAGED_MIX_OPS)
        or (_untuned_cute() and not _staged_default(sn))
    ):
        return False
    # A cast after an integer or fp64 load doesn't make it a staged load:
    #     tmp0 = in0[tile_y, tile_x, :].to(torch.float32)
    # At rdim 256 this can leave no usable seed. A predicate for where
    # and an offset selecting a whole rdim are not the values being summed.
    for read in sn.read_writes.reads:
        if not isinstance(read, MemoryDep) or read.name in V.graph.unaligned_buffers:
            return False
        dtype = V.graph.get_dtype(read.name)
        if dtype not in (torch.float16, torch.bfloat16, torch.float32) and not (
            (dtype == torch.bool and "where" in sn._body.op_counts)
            or (dtype in (torch.int32, torch.int64) and sn._body.indirect_vars)
        ):
            return False
        # A slice like a[:, 1:-2] can also start at an unaligned address
        # inside an aligned argument. _tile_loops checks indirect offsets.
        if not read.is_indirect() and not V.graph.sizevars.statically_known_multiple_of(
            read.get_offset(), GPU_ALIGN_BYTES // dtype.itemsize
        ):
            return False
    return True


def default_mix_pays(inner: BaseSchedulerNode, split: BaseSchedulerNode) -> bool:
    # Without tuning, the scalar fallback for independent sums can serialize
    # a whole split, e.g. 128 steps of part0 += torch.sum(tmp0, 1) at
    # rdim 32. Keep the two ordinary reductions unless CuTe can stage the
    # mixed loop. Check the current group: plain_pair can be asked about
    # a single reduction whose epilogue has already joined.
    if not _untuned_cute():
        return True
    inner = inner.scheduler.get_fused_node(inner)
    # Keep the ordinary whole-split schedule for independent sums:
    #     tmp1 = torch.sum(tmp0, -1)
    #     part0 = part0 + torch.sum(tmp0, 1)
    # Sharing a pointwise producer is fine. Carrying tmp1 into part0
    # instead still needs staging, even with whole splits.
    dependent = _needs_sum(split, inner)
    if whole_mix_order_splits(inner) and not dependent:
        return True
    if _spills_sum(inner) or not all(
        _staged_op(sn, dependent) for sn in inner.get_nodes()
    ):
        return False
    x, r = MixOrderReduction.get_numel_rnumel(inner)
    total = sympy_product((x, r))
    # For a shared pointwise input such as y = (a + b).float() * w,
    # taking y.sum(0) first can leave a separate full-size producer:
    #     out0[tile_y, tile_x] = tmp0 + tmp1
    #     ...  # mixed loop reads the result back for every term
    # Keep the ordinary reduction free to take a multi-input chain of
    # full-size values or a producer the staged loop cannot take (a cat).
    # A cast of one input strands no other load. A term that also needs
    # a statistic is not such a chain.
    writes = inner.get_buffer_names()
    reads = inner.read_writes.buffer_names() | writes
    for dep in split.unmet_dependencies:
        if dep.name not in reads or V.graph.get_numel(dep.name) != total:
            continue
        producer = inner.scheduler.name_to_buf[dep.name].defining_op
        if not isinstance(producer, SchedulerNode) or producer.is_reduction():
            continue
        deps = producer.unmet_dependencies
        if not _staged_op(producer):
            return False
        if (
            deps
            and len(producer.read_writes.reads) > 1
            and all(V.graph.get_numel(d.name) == total for d in deps)
        ):
            # Inside the tile there is no separate launch. Keep the chain
            # if its packets fit alongside the carries. At rdim 8192,
            #     tmp3 = torch.addcmul(tmp0, tmp1, tmp2)
            # with fp32 inputs already needs 96 KiB before the partials.
            if dep.name not in writes or not one_trip_runs([producer], int(x), int(r)):
                return False
    terms = _ops(split)
    return _has_staged_input(inner, *terms) and all(
        _staged_op(sn, dependent) for sn in terms
    )


def can_take_terms(first: BaseSchedulerNode, other: BaseSchedulerNode) -> bool:
    """Can a sum over x use a value produced in the [x, r] loop?

    For t = x.sigmoid(), y = (t + t.sum(-1, True)).bfloat16(), the
    sums of t and y over x only need their *terms* in this loop:
        tmp1 = torch.sigmoid(tmp0)
        tmp2 = torch.sum(tmp1, -1)
        tmp3 = tmp2.reshape([tile_y, tile_x, 1])
        tmp4 = tmp1 + tmp3
        tmp5 = tmp4.to(torch.bfloat16)
        tmp6 = tmp5.to(torch.float32)
        out0[tile_y, tile_x, :] = tmp6.to(torch.bfloat16)
        part0 = part0 + torch.sum(tmp1, 1)
        part1 = part1 + torch.sum(tmp6, 1)
    The sums over x finish in the wrapper. Neither can supply a value
    to another operation here. In particular, no pointwise producer
    goes on the side whose pointwise nodes run *after* the folds.
    """
    inner = first.node1 if isinstance(first, HelionMix) else first
    if isinstance(first, HelionMix) and first.fold_groups > 1:
        x, r = MixOrderReduction.get_numel_rnumel(inner)
        if (
            not split_sum(other)
            or not _tile_op(other)
            or MixOrderReduction.get_numel_rnumel(other) != (r, x)
            or len(first.node2.get_nodes()) != 1
            or not inner.get_operation_names() & other.ancestors
            # No candidate splits for a later epilogue: can_fuse_with
            # only admits more terms once the fold has several groups.
            or _spills_sum(inner)
        ):
            return False
        # Fold a dependent sum over all x only when the existing split
        # has exactly one fold user and the tile supplies every term.
        # For y.flip(-1).sum(0), a matching buffer name alone would
        # silently replace y[x, R-1-r] by the value cached at y[x, r].
        assert isinstance(other, SchedulerNode)
        (output,) = other.get_outputs()
        if len(output.users) != 1 or not isinstance(
            output.users[0].node, SchedulerNode
        ):
            return False
        if (
            first.get_buffer_names() | other.get_buffer_names()
        ) & V.graph.no_fuse_buffer_names:
            return False
        term = _term(other)
        if _needs_staging(inner, other) and (
            not _has_staged_input(inner, first.node2, term)
            or not all(map(_staged_op, [*first.get_nodes(), term]))
        ):
            return False
        writes = {
            w.normalize()
            for sn in inner.get_nodes()
            for w in sn.read_writes.writes
            if isinstance(w, MemoryDep)
        }
        return _tile_loops(term, x, r) and all(
            isinstance(dep, MemoryDep) and dep.normalize() in writes
            for dep in term.read_writes.reads
        )
    if not (
        type(inner) is FusedSchedulerNode
        and inner.is_reduction()
        and other.is_reduction()
        and not isinstance(other, FusedMixOrderReductions)
        and (device := first.get_device()) is not None
        and device == other.get_device()
        and device.type == "cuda"
        and inner.get_operation_names() & other.ancestors
        and not first.ancestors & other.get_operation_names()
    ):
        return False
    x, r = MixOrderReduction.get_numel_rnumel(inner)
    if not isinstance(x, sympy.Integer) or not isinstance(r, sympy.Integer):
        return False
    terms = list(other.get_nodes())
    if isinstance(first, HelionMix):
        terms.extend(first.node2.get_nodes())
    # The wrapper renames every first split to the output of its fold,
    # or none of them. A split of a different original domain, even one
    # with the same number of partials, cannot use this [x, r] tile.
    if not all(
        split_sum(sn) and MixOrderReduction.get_numel_rnumel(sn) == (r, x)
        for sn in terms
    ) or not orders_partials(other):
        return False
    nodes = [*inner.get_nodes(), *terms]
    # What no sum over x needs only has to run in the loop, as in any mix: a
    # mask t > 0, t.amax(-1), or an index_add of the rows of t.
    names = {name for sn in terms for name in (sn.get_name(), *sn.ancestors)}
    needed = [sn for sn in nodes if sn.get_name() in names]
    dependent = any(_needs_sum(sn, inner) for sn in terms)
    writes = first.get_buffer_names() | other.get_buffer_names()
    # For m = v.mean(0), the sum of v * m over x needs v and m, and m needs
    # v too. In one kernel with v, that sum would wait for its own fold.
    scheduler = first.scheduler
    if any(
        dep.name not in writes
        and (producer := scheduler.name_to_buf[dep.name].defining_op) is not None
        and scheduler.get_fused_node(producer).ancestors & first.get_operation_names()
        for dep in other.unmet_dependencies
    ):
        return False
    if (
        writes & V.graph.no_fuse_buffer_names
        or not all(map(_tile_op, needed))
        or _spills_sum(inner)
        or first.scheduler._any_atomic_add(needed)
        # Independent sums over whole splits mix without their producer, too.
        or not (
            (whole_mix_order_splits(inner) and not dependent)
            or all(map(_stores_rows, inner.get_nodes()))
        )
        or not MixOrderReduction.is_contiguous_node(inner)
        or not supports_mix_order_tail(inner, first, other)
        or not HelionChoices.can_fuse(first.scheduler, first, other, int(x * r))
    ):
        return False
    # A shared producer can already be in inner. The reductions themselves
    # must still form a legal sibling pair without that producer.
    if not isinstance(first, HelionMix) and not any(
        sn.is_reduction() and plain_pair(sn, other) for sn in inner.get_nodes()
    ):
        return False

    # The CSE store cache is keyed by name alone. Check every use, not
    # just the one that gave the pair a positive score: y.flip(1).sum(0)
    # needs y[x, rdim - 1 - r], not the cached y[x, r]. normalize() merges
    # adjacent loops but does not permute them. Record a sum over r only
    # after its computation; never record a sum over x.
    available: dict[str, MemoryDep] = {}
    loads: set[str] = set()
    staged = _needs_staging(inner, *terms)
    converted: list[SchedulerNode] = []
    for i, sn in enumerate(nodes):
        assert isinstance(sn, SchedulerNode)
        is_term = i >= len(nodes) - len(terms)
        # An uneven split's mask belongs to the original split, not the
        # mixed loop. Check the converted term that will actually run.
        body = _term(sn) if is_term else sn
        if staged and not _staged_op(body, dependent):
            return False
        # A pointwise result for each x, e.g. of (v * v).sum(-1).sqrt(), is
        # no part of the tile, but fits its loop.
        if sn in needed and not (
            _tile_loops(body, x, r)
            or (not is_term and sympy_product(body.get_ranges()[0]) == x)
        ):
            return False
        for dep in body.read_writes.reads:
            if not isinstance(dep, MemoryDep):
                if sn in needed:
                    return False
            elif dep.name not in writes:
                loads.add(dep.name)
            elif dep.normalize() != available.get(dep.name):
                return False
        if is_term:
            converted.append(body)
            continue
        for dep in sn.read_writes.writes:
            if isinstance(dep, MemoryDep) and not dep.is_indirect():
                available[dep.name] = dep.normalize()
            elif sn in needed:
                return False
    # If y only reads broadcasts, the term of (y * a).sum(0) can still
    # load a[tile_y, tile_x, :] in this same loop.
    if staged and not _has_staged_input(inner, *converted):
        return False
    # Only the external reads above generate loads in the split loop.
    return _fits_load_limit(loads)


class HelionMix(FusedMixOrderReductions):
    """An Inductor pair that can also carry sums of tile-local results."""

    @classmethod
    def create(cls, inner: BaseSchedulerNode, terms: BaseSchedulerNode) -> HelionMix:
        # With MixOrderReduction.plan (pytorch/pytorch#208218) the caller
        # orders the sides and supplies the group count. plain_pair accepts
        # only opposite orders, for which the plan always has one group.
        if hasattr(MixOrderReduction, "plan"):
            if not MixOrderReduction.is_contiguous_node(inner):
                inner, terms = terms, inner
            # pyrefly: ignore [unexpected-keyword]
            pair = cls(inner, terms, row_groups=1)
        else:
            # pyrefly: ignore [missing-argument]
            pair = cls(inner, terms)
        # Inductor offers a mix only the kernels behind it. With
        #     g = a - b
        #     return g.bfloat16(), g.sum(0), g.sum(1)
        # the store of g comes first, but nothing depends on it. Go ahead
        # of it, so that the mixed loop can take it:
        #     out1[tile_y, tile_x, :] = tmp2.to(torch.bfloat16)
        for kernel in _tile_readers(pair.node1)[0]:
            if (
                kernel.min_order < pair.min_order
                and not kernel.get_operation_names() & pair.ancestors
                and not pair.scheduler.are_long_distant_nodes(pair.node1, kernel)
            ):
                pair.min_order = kernel.min_order - 1
        return pair

    fold_groups: int = 1

    def uses_tile_values(self) -> bool:
        return bool(self.node1.get_operation_names() & self.node2.ancestors)

    def loops_over(self, ops: Iterable[BaseSchedulerNode]) -> bool:
        """Can these ops run in the mixed loop, once it has their inputs?"""
        ops = list(ops)
        if not supports_mix_order_tail(self.node1, *ops):
            return False
        dependent = _needs_sum(self.node2, self.node1)
        return not _needs_staging(self.node1, self.node2) or all(
            _staged_op(op, dependent) for op in ops
        )

    def sub_node_can_fuse(
        self,
        node1: BaseSchedulerNode,
        node2: BaseSchedulerNode,
        other_nodes: tuple[BaseSchedulerNode, ...],
    ) -> bool:
        # The epilogue of a sum over x runs after the fold, not in the loop.
        loop = [op for op in _ops(node2) if node1 is self.node1 or op.is_reduction()]
        if not self.loops_over(loop):
            return False
        if self.uses_tile_values():
            # The existing one-way edges were checked by can_take_terms.
            # A further extension on the contiguous side must neither
            # supply nor consume any sum over x, e.g. it can't read
            # ws[0] as though the wrapper had already reduced it.
            if (
                node1 is not self.node1
                or other_nodes != (self.node2,)
                or node2.ancestors & self.node2.get_operation_names()
                or node2.get_operation_names() & self.node2.ancestors
                or not all(map(_tile_op, node2.get_nodes()))
                or _spills_sum(node2)
            ):
                return False
            other_nodes = ()
        return super().sub_node_can_fuse(node1, node2, other_nodes)

    def can_fuse_with(self, other: BaseSchedulerNode) -> bool:
        return can_take_terms(self, other) or (
            self.fold_groups == 1 and super().can_fuse_with(other)
        )

    def fuse_with(self, other: BaseSchedulerNode) -> FusedMixOrderReductions:
        if can_take_terms(self, other):
            pair = self.create(self.node1, FusedSchedulerNode.fuse(self.node2, other))
            pair.fold_groups = self.fold_groups
            return pair
        pair = super().fuse_with(other)
        return self.create(pair.node1, pair.node2)

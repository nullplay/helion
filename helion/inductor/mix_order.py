"""Pointwise values shared by the two sides of a mix-order reduction."""

from __future__ import annotations

import copy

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
from .choices import supports_mix_order_tail
from .choices import whole_mix_order_splits
from .codegen.kernel import one_trip_runs
from .fusion_traffic import fusion_savings
from .support import GROUPED_MIX_ORDER
from .support import MIX_ORDER_REDUCTION
from .support import STAGED_MIX_OPS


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
        or V.graph.cpp_wrapper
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
        return (*sizes, *rsizes) == (x, r)
    # A view of [x, 8, 80] with contiguous last dimensions still emits
    # in0[tile_y, tile_x, :] for r = 640. The x result has index d0
    # throughout, and normalize() below checks uses of the flattened r.
    return tuple(sizes) == (sympy_product((x, r)),) or (
        len(sizes) > 1 and sizes[0] == x and sympy_product(sizes[1:]) == r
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
    sums = {
        u.node: group
        for u in buf.users
        if isinstance(u.node, SchedulerNode)
        and u.node.is_reduction()
        and _tile_op(u.node)
        and not isinstance(
            group := scheduler.get_fused_node(u.node), FusedMixOrderReductions
        )
        and not group.get_buffer_names() & V.graph.no_fuse_buffer_names
    }
    if len(sums) < 2 or tile.get_buffer_names() & V.graph.no_fuse_buffer_names:
        return False
    # With w[2 * r] the tile cannot mix. A cut would only add a reload
    # of v to the separate kernel that still has to produce h.
    if not MixOrderReduction.is_contiguous_node(tile):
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
    size = V.graph.get_numel(name)
    if not isinstance(size, sympy.Integer):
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
    # split. For channels-last [n, r, h, w] the sum over r can still share
    # the load in the original pair, but the producer has loops [n, h, w, r],
    # not the [x, r] or [x * r] loops checked by can_take_terms().
    x, r = MixOrderReduction.get_numel_rnumel(inner)
    if not all(_tile_op(sn) and _tile_loops(sn, x, r) for sn in (pw, inner)):
        return False
    writes = pw.get_buffer_names() | inner.get_buffer_names()
    return _fits_load_limit(
        {
            dep.name
            for sn in (pw, inner)
            for dep in sn.read_writes.reads
            if dep.name not in writes
        }
    )


def _term(sn: SchedulerNode) -> SchedulerNode:
    # Check the loops that SIMDScheduling._codegen_mix_order_reduction
    # will emit. The split's own read, e.g. y[128 * z + i, r], is not
    # the read y[x, r] of that kernel. Leave the split untouched: this
    # candidate can still lose to another fusion or fail the cycle check.
    term = copy.copy(sn)
    term.node = copy.copy(sn.node)
    term.cancel_reduction_split()
    term.extract_pw_from_reduction()
    term.swap_pw_red_dimension()
    return term


def _strands_side_store(
    inner: BaseSchedulerNode, split: BaseSchedulerNode, numel: sympy.Expr
) -> bool:
    """Would taking a split leave a pointwise user of the same statistic?

    For y = a * a.sum(-1, True), return both sums of y and y.T.contiguous().
    The mixed loop cannot reorder a later store's [r, x] loops. It leaves
        tmp0 = in0[tile_y, tile_x]
        tmp1 = in1[tile_x]
        out0[tile_y, tile_x] = tmp0 * tmp1
    The ordinary reduction can reorder the store and keep the statistic:
        tmp1 = torch.sum(tmp0, -1)
        out0[tile_x, :] = tmp0 * tmp1.reshape([tile_x, 1])
    Prefer that when it shares every full load the split would save. The
    mixed partials would then buy no traffic reduction. Moving a strided
    store into the mixed kernel instead can prevent a resident schedule.
    """
    if not config.loop_ordering_after_fusion:
        return False
    reads = {dep.name for dep in split.read_writes.reads}
    names = inner.get_buffer_names()
    if any(V.graph.get_numel(name) == numel for name in names & reads):
        return False
    shared = {
        dep
        for dep in inner.read_writes.reads
        if isinstance(dep, MemoryDep)
        and dep.name in reads
        and V.graph.get_numel(dep.name) == numel
    }
    if not shared:
        return False
    inputs = {dep.name for dep in shared}
    scheduler = inner.scheduler
    for out in inner.get_outputs():
        if out.get_name() not in reads:
            continue
        for user in out.users:
            pw = user.node
            if (
                not isinstance(pw, SchedulerNode)
                or pw.is_reduction()
                or not _tile_op(pw)
                or pw.group[1][0] != numel
                or any(d.name not in names for d in pw.unmet_dependencies)
                or not inputs.issubset(pw.used_buffer_names())
            ):
                continue
            # The scheduler may try the split again after reordering the
            # store or even after joining it to inner. Check the resulting
            # store in all three cases. An unchosen trial must not reorder
            # the real node: call can_fuse only on the copy.
            group = scheduler.get_fused_node(pw)
            if group is not inner:
                if group is not pw:
                    continue
                pw = copy.copy(pw)
                if not scheduler.can_fuse(
                    inner, pw, can_reorder=True, allow_mix_order_reduction=False
                ):
                    continue
            if shared.issubset(pw.read_writes.reads) and any(
                isinstance(d, MemoryDep) and not d.stride1_for_last_dim()
                for d in pw.read_writes.writes
            ):
                return True
    return False


def short_mix_pays(inner: BaseSchedulerNode, split: BaseSchedulerNode) -> bool:
    """A short last split spends the launch saved by joining the two sums.

    A flipped term, for instance, still needs both reads in the mixed loop:
        tmp0 = in0[tile_y, tile_x, :]
        tmp1 = in1[rdim - 1 - hl.arange(rdim) + offset]
    Compare the actual contributions before pricing a common operand. If a
    competing pointwise fusion saves as much, it also saves a launch.
    """
    x, r = MixOrderReduction.get_numel_rnumel(inner)
    device = inner.get_device()
    assert device is not None
    if whole_mix_order_splits(inner):
        return True
    from .codegen.scheduling import HelionScheduling

    total = sympy_product((x, r))
    scheduler = inner.scheduler
    inner = scheduler.get_fused_node(inner)
    split = scheduler.get_fused_node(split)
    terms = [sn for sn in split.get_nodes() if sn.is_reduction()]
    if not all(split_sum(sn) for sn in terms):
        return True
    # Compare the union of the accesses in the [x, r] loops. Two sums
    # reading x and y may share two loads with (x * y).sum(-1), but
    # two sums reading x must not both earn the same load.
    joint = copy.copy(split)
    joint.read_writes = ReadWrites.merge_list(
        [_term(sn).read_writes for sn in terms if isinstance(sn, SchedulerNode)]
    )
    saved = fusion_savings(inner, joint, total)
    # Count producer launches, not terms. For example (names shortened):
    #     main(..., ws[:, :2048, :]); tail(..., ws[:, 2048:, :])
    # still takes two launches before the folds. Two sums may finish
    # together in fold(ws0, ws1, out0, out1), or separately in two
    # torch.sum calls without tuning. Give a tie in bytes to the
    # pointwise fusion: it can save an entire producer launch.
    if not saved:
        return False
    if inner.get_buffer_names() & V.graph.no_fuse_buffer_names:
        return True

    def can_compete(pw: BaseSchedulerNode, *, producer: bool) -> bool:
        # A copy would count as a nested fusion and bypass the scheduler's
        # peak-memory check. Use the actual groups, then undo the trial:
        # a successful can_fuse may leave the pointwise reindexed, e.g.
        #     out0[tile_x] = ...
        # becomes a store with separate [x, r] loops. A later candidate
        # must see the original loops and pending memory update.
        first, second = (pw, inner) if producer else (inner, pw)
        if scheduler.will_fusion_create_cycle(first, second):
            return False
        loops = PointwiseLoops(pw)
        # Older Inductor versions have no fusion memory timeline.
        state = getattr(scheduler, "_fusion_memory_state", None)
        pending = state.pending_update if state is not None else None
        try:
            return scheduler.can_fuse(
                first,
                second,
                can_reorder=not producer,
                allow_mix_order_reduction=False,
            )
        finally:
            if state is not None:
                state.pending_update = pending
            loops.install()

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
        if fusion_savings(group, inner, total) >= saved and can_compete(
            group, producer=True
        ):
            return False
    # A second split can take a full-size tile result too. The pointwise
    # alternative alone can't remove that read. For example, joining
    # y.T below instead would leave separate loads of x and y for
    # x.sum(0) and y.sum(0), rather than just the load of y for y.T.
    if any(
        isinstance(user.node, SchedulerNode)
        and split_sum(user.node)
        and MixOrderReduction.get_numel_rnumel(user.node) == (r, x)
        and user.node.get_name() not in split.get_operation_names()
        for output in inner.get_outputs()
        for user in output.users
    ):
        return True

    def read_names(group: BaseSchedulerNode) -> set[str]:
        # FusedMixOrderReductions.can_fuse_with counts even a temporary
        # forwarded inside one side of the pair, not just external loads.
        return {
            read.name
            for sn in group.get_nodes()
            for read in sn.read_writes.reads
            if isinstance(read, MemoryDep)
        }

    # With a read limit of three, mixing the sums of x*w can strand
    # x * (x*w).sum(-1, True) - w + b: x, w, the sum and b need four.
    #     out0[tile_y, tile_x] = torch.sum(tmp2, -1)
    # The separate epilogue reloads x and w. Taking it first can save
    # the same loads as mixing, plus a launch.
    epilogues = dict.fromkeys(
        scheduler.get_fused_node(user.node)
        for out in inner.get_outputs()
        for user in out.users
        if isinstance(user.node, SchedulerNode) and not user.node.is_reduction()
    )
    if epilogues:
        loads = read_names(inner) | read_names(split)
        writes = inner.get_buffer_names() | split.get_buffer_names()
        for epilogue in epilogues:
            if epilogue.is_reduction() or epilogue.group[1][0] != total:
                continue
            # A cast can already be fused with an index_add. Checking the
            # cast alone in _spills_sum leaves a separate kernel reloading
            # the input for hl.atomic_add(out1, [ids, tile_x], tmp3).
            # Prefer the ordinary sum if it can keep both stores:
            #     out0[tile_x, :] = tmp3.to(torch.bfloat16)
            #     hl.atomic_add(out1, [ids, slice(None)], tmp3.to(torch.bfloat16))
            # At max_fusion_size=2 the three nodes cannot join either way.
            if (
                _untuned_cute()
                and scheduler._any_atomic_add(epilogue.get_nodes())
                and can_compete(epilogue, producer=False)
            ):
                return False
            together = loads | read_names(epilogue)
            # The pair can form again after the epilogue joins. The
            # forwarded sum then costs no load, but b still does. At a
            # limit of two keep b out of the split loop. Inductor does
            # not cap an initial pair: if it is already over, allow the
            # epilogue only when it adds no external loads.
            external = together - set(writes | epilogue.get_buffer_names())
            if (
                not _fits_load_limit(together)
                and (external <= loads or _fits_load_limit(external))
                and fusion_savings(inner, epilogue, total) >= saved
                and can_compete(epilogue, producer=False)
            ):
                return False

    # With return y.sum(-1), x.sum(0), y, y.T.contiguous(), a mixed
    # pair leaves a transpose reading y back. A separate sum over r
    # can write y in both orders. Check for a change of stride between
    # the load and the store, even when a trial already flattened them.
    backend = scheduler.get_backend(device)
    assert isinstance(backend, HelionScheduling)
    if backend.pointwise_readers is None:
        readers: dict[str, list[SchedulerNode]] = {}
        for node in scheduler.name_to_node.values():
            if (
                isinstance(node, SchedulerNode)
                and not node.is_reduction()
                and _tile_op(node)
            ):
                for read in node.read_writes.reads:
                    readers.setdefault(read.name, []).append(node)
        backend.pointwise_readers = readers
    for dep in (*inner.read_writes.reads, *inner.read_writes.writes):
        if not isinstance(dep, MemoryDep) or V.graph.get_numel(dep.name) != total:
            continue
        for other in backend.pointwise_readers.get(dep.name, ()):
            # A reader can write y contiguously while a cast already
            # fused with it writes y in channels-last order. Missing the
            # second store can give the mixed pair a scalar scatter:
            #     out1[C * hl.arange(rdim) + offset] = tmp.to(torch.bfloat16)
            # The ordinary reduction keeps the strides on a tensor view:
            #     out2[tile_y, tile_x, :] = tmp.to(torch.bfloat16)
            peer = scheduler.name_to_fused_node.get(other.get_name())
            if (
                peer is not None
                and not peer.is_reduction()
                and peer.group[1][0] == total
                and any(
                    isinstance(read, MemoryDep)
                    and scheduler.deps_match_normalized(dep, read)
                    and any(
                        isinstance(write, MemoryDep)
                        and write.get_numel() == total
                        and write.stride1_for_last_dim(False)
                        != read.stride1_for_last_dim(False)
                        for write in peer.read_writes.writes
                    )
                    for read in other.read_writes.reads
                )
                and fusion_savings(inner, peer, total, by_name=True) >= saved
                and can_compete(peer, producer=False)
            ):
                return False
    return True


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
        and inner.get_operation_names() & other.ancestors
        and not other.has_aliasing_or_mutation()
        and all(
            isinstance(d, MemoryDep) and d.normalize().is_contiguous()
            for d in other.read_writes.writes
        )
    ):
        return False
    # A whole split of independent sums can already use a scalar loop.
    # Without staging, running out0[tile_y, tile_x, :] = tmp0 * tmp1
    # for every step of the carry can cost more than a separate kernel.
    return not _untuned_cute() or (_has_staged_input(inner) and _staged_op(other))


def _spills_sum(group: BaseSchedulerNode, *splits: BaseSchedulerNode) -> bool:
    # For y = x * x.sum(-1, True), mixing y.sum(0) before the pointwise
    # user of y.sum(-1, True) joins can split the latter's epilogue:
    #     tmp5 = torch.sum(tmp4, -1)
    #     out0[tile_y, tile_x] = tmp5.to(torch.float16)
    #     ...
    #     tmp2 = in1[tile_y].to(torch.float32)
    #     tmp4 = tmp0 * tmp2.reshape([tile_y, 1])
    # A sum of 82944 overflows before multiplication by 3/8. Let that
    # consumer join first and multiply in fp32. A returned sum alone
    # needs the store either way. Without tuning, even a lossless store
    # can leave a separate pointwise or atomic kernel reloading the entire
    # input. Let the epilogue join the sum before mixing in that case too.
    untuned = _untuned_cute()
    for sn in group.get_nodes():
        if not (
            isinstance(sn, SchedulerNode)
            and sn.is_reduction()
            and isinstance(sn.node, ComputedBuffer)
        ):
            continue
        half = sn.node.get_dtype() == torch.float16
        if not (half or untuned):
            continue
        for output in sn.get_outputs():
            # For t = a.sum(-1, True), a tile already storing a*t need
            # not give up the mix for another use of t in a different
            # layout. A separate fp16 or atomic user still takes priority.
            has_epilogue = untuned and any(
                isinstance(u.node, SchedulerNode)
                and not u.node.is_reduction()
                and u.node.get_name() in group.get_operation_names()
                for u in output.users
            )
            for user in output.users:
                pw = user.node
                if (
                    not isinstance(pw, SchedulerNode)
                    or pw.is_reduction()
                    or pw.get_name() in group.get_operation_names()
                ):
                    continue
                if half or group.scheduler._any_atomic_add([pw]):
                    return True
                # For a[z, y, r] sharing a[x, r], the nested check
                # scores a flat store, out0[tile_y, tile_x, :], but
                # not a permutation inside r. Keep the ordinary sum free
                # to reorder a user that cannot join the mixed loop.
                if has_epilogue or not group.read_writes.reads.isdisjoint(
                    pw.read_writes.reads
                ):
                    continue
                total = sympy_product(MixOrderReduction.get_numel_rnumel(sn))
                if pw.group[1][0] != total or not fusion_savings(group, pw, total):
                    continue
                # Mirror sub_node_can_fuse. Even a flat store such as
                # a * a.sum(-1, True) + a.sum(0) needs the fold of ws[0].
                # It cannot run in the loop writing the partials.
                if not (
                    splits
                    and mixed_epilogue_pays(group, group.scheduler.get_fused_node(pw))
                    and all(
                        pw.ancestors.isdisjoint(split.get_operation_names())
                        and pw.get_name() not in split.ancestors
                        for split in splits
                    )
                    and MixOrderReduction.is_contiguous_node(pw)
                    and group.scheduler.can_fuse_vertical(group, pw)
                ):
                    return True
    return False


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
    if helion_config.backend != "cute":
        return False
    if helion_config.autotune_effort == "none":
        return True
    reductions = {sn.get_name() for sn in inner.get_nodes() if sn.is_reduction()}
    return any(not reductions.isdisjoint(split.ancestors) for split in splits)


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


def _staged_op(sn: BaseSchedulerNode) -> bool:
    if (
        not isinstance(sn, SchedulerNode)
        or not sn._body.op_counts.keys() <= STAGED_MIX_OPS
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
    if whole_mix_order_splits(inner) and not any(
        sn.is_reduction() and sn.get_name() in split.ancestors
        for sn in inner.get_nodes()
    ):
        return True
    if _spills_sum(inner, split) or not all(map(_staged_op, inner.get_nodes())):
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
    terms = [
        _term(sn) if isinstance(sn, SchedulerNode) and split_sum(sn) else sn
        for sn in split.get_nodes()
    ]
    return _has_staged_input(inner, *terms) and all(map(_staged_op, terms))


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
    ):
        return False
    nodes = [*inner.get_nodes(), *terms]
    writes = first.get_buffer_names() | other.get_buffer_names()
    if (
        writes & V.graph.no_fuse_buffer_names
        or not all(map(_tile_op, nodes))
        or _spills_sum(inner, *terms)
        or first.scheduler._any_atomic_add(nodes)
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
        if (staged and not _staged_op(body)) or not _tile_loops(body, x, r):
            return False
        for dep in body.read_writes.reads:
            if not isinstance(dep, MemoryDep):
                return False
            if dep.name not in writes:
                loads.add(dep.name)
            elif dep.normalize() != available.get(dep.name):
                return False
        if is_term:
            converted.append(body)
        else:
            for dep in sn.read_writes.writes:
                if not isinstance(dep, MemoryDep) or dep.is_indirect():
                    return False
                available[dep.name] = dep.normalize()
    # If y only reads broadcasts, the term of (y * a).sum(0) can still
    # load a[tile_y, tile_x, :] in this same loop.
    if staged and not _has_staged_input(inner, *converted):
        return False
    # Only the external reads above generate loads in the split loop.
    return _fits_load_limit(loads) and (
        isinstance(first, HelionMix) or not _strands_side_store(inner, other, x * r)
    )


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
            return cls(inner, terms, row_groups=1)
        # pyrefly: ignore [missing-argument]
        return cls(inner, terms)

    fold_groups: int = 1

    def uses_tile_values(self) -> bool:
        return bool(self.node1.get_operation_names() & self.node2.ancestors)

    def sub_node_can_fuse(
        self,
        node1: BaseSchedulerNode,
        node2: BaseSchedulerNode,
        other_nodes: tuple[BaseSchedulerNode, ...],
    ) -> bool:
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
                or _spills_sum(node2, self.node2)
                or (
                    _needs_staging(self.node1, self.node2)
                    and not all(map(_staged_op, node2.get_nodes()))
                )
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

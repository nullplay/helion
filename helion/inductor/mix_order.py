"""Pointwise values shared by the two sides of a mix-order reduction."""

from __future__ import annotations

import copy

import sympy
import torch
from torch._inductor import config
from torch._inductor.dependencies import MemoryDep
from torch._inductor.ir import ComputedBuffer
from torch._inductor.ir import Pointwise
from torch._inductor.ir import Reduction
from torch._inductor.scheduler import BaseSchedulerNode
from torch._inductor.scheduler import FusedMixOrderReductions
from torch._inductor.scheduler import FusedSchedulerNode
from torch._inductor.scheduler import MixOrderReduction
from torch._inductor.scheduler import OutputNode
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.utils import sympy_product
from torch._inductor.virtualized import V

from .choices import HelionChoices
from .choices import supports_mix_order_tail
from .support import MIX_ORDER_REDUCTION


def plain_pair(node1: BaseSchedulerNode, node2: BaseSchedulerNode) -> bool:
    """Inductor's ordinary [x, r] pair, not a grouped reduction."""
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
    # A split already in a mix cannot take this earlier producer.
    # Leaving a boundary for it would just add a reload of v.
    splits = {
        u.node
        for u in buf.users
        if isinstance(u.node, SchedulerNode)
        and split_sum(u.node)
        and not isinstance(scheduler.get_fused_node(u.node), FusedMixOrderReductions)
    }
    if not splits:
        return False
    size = V.graph.get_numel(name)
    width = V.graph.get_dtype(name).itemsize
    if not any(
        V.graph.get_numel(out.get_name()) == size
        and V.graph.get_dtype(out.get_name()).itemsize > width
        and not any(isinstance(u.node, OutputNode) for u in out.users)
        and any(u.node in splits for u in out.users)
        for out in tile.get_outputs()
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
    for i, sn in enumerate(nodes):
        assert isinstance(sn, SchedulerNode)
        is_term = i >= len(nodes) - len(terms)
        body = _term(sn) if is_term else sn
        if not _tile_loops(body, x, r):
            return False
        for dep in body.read_writes.reads:
            if not isinstance(dep, MemoryDep):
                return False
            if dep.name not in writes:
                loads.add(dep.name)
            elif dep.normalize() != available.get(dep.name):
                return False
        if not is_term:
            for dep in sn.read_writes.writes:
                if not isinstance(dep, MemoryDep) or dep.is_indirect():
                    return False
                available[dep.name] = dep.normalize()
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
            return cls(inner, terms, row_groups=1)
        # pyrefly: ignore [missing-argument]
        return cls(inner, terms)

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
            ):
                return False
            other_nodes = ()
        return super().sub_node_can_fuse(node1, node2, other_nodes)

    def can_fuse_with(self, other: BaseSchedulerNode) -> bool:
        return can_take_terms(self, other) or super().can_fuse_with(other)

    def fuse_with(self, other: BaseSchedulerNode) -> FusedMixOrderReductions:
        if can_take_terms(self, other):
            return self.create(self.node1, FusedSchedulerNode.fuse(self.node2, other))
        pair = super().fuse_with(other)
        return self.create(pair.node1, pair.node2)

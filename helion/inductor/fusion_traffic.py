from __future__ import annotations

from typing import TYPE_CHECKING

from torch._inductor.dependencies import MemoryDep
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Container
    from collections.abc import Iterable

    import sympy
    from torch._inductor.scheduler import BaseSchedulerNode
    from torch._inductor.scheduler import SchedulerNode


def fusion_savings(
    left: BaseSchedulerNode,
    right: BaseSchedulerNode,
    numel: sympy.Expr,
    *,
    by_name: bool = False,
    extra_users: Iterable[str] = (),
    common: Container[str] | None = None,
    forward: Container[str] | None = None,
    private_only: bool = False,
) -> int:
    """Full-size bytes saved by joining two groups.

    With y = x * w and (x * y).sum(0), the split can read x just once:
        tmp0 = in0[tile_y, tile_r, tile_x]
        tmp1 = tmp0 * in1[tile_x]
        acc = acc + torch.sum(tmp0 * tmp1, -2)
    Count one common load of x and the forwarded read of y. Count its
    store too if all users are local. A broadcast of w does not decide
    the placement of y.

    Normally count identical accesses in the candidate layout. A mixed
    pair can instead supply its own alignment proof (by_name): x[i, j]
    and x[split * k + t, j] read the same tensor in different loop nests.
    A caller considering a subsequent epilogue can count its operations
    as extra users covered by the fusion, not its inputs. Limit forwarding
    to the outputs this plan can carry (forward), or to values which can
    disappear entirely (private_only).
    """

    def accesses(
        group: BaseSchedulerNode, *, writes: bool = False
    ) -> set[MemoryDep | str]:
        deps = group.read_writes.writes if writes else group.read_writes.reads
        return {
            dep.name if by_name else dep.normalize()
            for dep in deps
            if isinstance(dep, MemoryDep)
            and (V.graph.get_numel(dep.name) if by_name else dep.get_numel()) == numel
        }

    def name(key: MemoryDep | str) -> str:
        return key if isinstance(key, str) else key.name

    reads = accesses(right)
    # If a third group produces one of the shared inputs, taking it
    # first can avoid the same load. Don't credit that load twice.
    saved = sum(
        V.graph.get_dtype(name(dep)).itemsize
        for dep in accesses(left) & reads
        if common is None or name(dep) in common
    )
    users = left.get_operation_names() | right.get_operation_names()
    users.update(extra_users)
    for dep in accesses(left, writes=True) & reads:
        buf = name(dep)
        if forward is not None and buf not in forward:
            continue
        local = left.scheduler.can_buffer_be_removed_through_fusion(buf, users)
        if local or not private_only:
            saved += (2 if local else 1) * V.graph.get_dtype(buf).itemsize
    return saved * int(numel)


def kernel_traffic(nodes: Collection[SchedulerNode], numel: int) -> int:
    """Full-size bytes that one kernel of these nodes loads and stores. An
    array that it computes and loads is forwarded, and stored only if some
    node outside needs it."""
    names = OrderedSet(node.get_name() for node in nodes)
    written = {name for node in nodes for name in node.get_buffer_names()}
    loads = {
        dep.name
        for node in nodes
        for dep in node.read_writes.reads
        if isinstance(dep, MemoryDep) and dep.get_numel() == numel
    }
    stores = {
        dep.name
        for node in nodes
        for dep in node.read_writes.writes
        if isinstance(dep, MemoryDep)
        and dep.get_numel() == numel
        and not node.scheduler.can_buffer_be_removed_through_fusion(dep.name, names)
    }
    return numel * sum(
        V.graph.get_dtype(name).itemsize for name in [*(loads - written), *stores]
    )

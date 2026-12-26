from __future__ import annotations

from typing import TYPE_CHECKING

from torch._inductor.dependencies import MemoryDep
from torch._inductor.ir import ComputedBuffer
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Container
    from collections.abc import Iterable
    from collections.abc import Sequence

    import sympy
    from torch._inductor.dependencies import Dep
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


def is_split(node: SchedulerNode) -> bool:
    """Whether this is the first kernel of a split reduction, whose sums are
    not complete yet."""
    return (
        isinstance(node.node, ComputedBuffer)
        and node.node._split_size is not None
        and node.is_reduction()
    )


def full_reads(deps: Iterable[Dep], numel: int) -> set[MemoryDep]:
    return {
        dep for dep in deps if isinstance(dep, MemoryDep) and dep.get_numel() == numel
    }


def sharing_reads(
    nodes: Iterable[SchedulerNode], numel: int, seed: Iterable[Dep] = ()
) -> list[set[SchedulerNode]]:
    """The groups of these reductions that read an array at the same place in
    the same loops, which is what fuses them. The first group reads `seed` too.

    Equal sizes are not enough. x.sum(0) of [24576, 128] in 192 chunks and
    y.sum(0) of [1536, 2048] in 12 both sum 24576 times 128 values:
        for tile_y, tile_x in hl.tile([192, 128]):
            for tile_r in hl.tile(128):
        for tile_y, tile_x in hl.tile([12, 2048]):
            for tile_r in hl.tile(128):
    """
    groups: list[tuple[set[SchedulerNode], set[MemoryDep]]] = [
        (set(), full_reads(seed, numel))
    ]
    for node in nodes:
        found, reads = {node}, full_reads(node.read_writes.reads, numel)
        apart = []
        for group in groups[1:]:
            if reads.isdisjoint(group[1]):
                apart.append(group)
            else:
                found |= group[0]
                reads |= group[1]
        if reads.isdisjoint(groups[0][1]):
            groups = [groups[0], *apart, (found, reads)]
        else:
            groups = [(groups[0][0] | found, groups[0][1] | reads), *apart]
    return [found for found, _ in groups]


def needs(nodes: Iterable[SchedulerNode], others: Iterable[SchedulerNode]) -> bool:
    """Whether some node waits, directly or not, for one of the others."""
    names = {other.get_name() for other in others}
    return any(not names.isdisjoint(node.ancestors) for node in nodes)


def lay_out(
    kernels: Sequence[Collection[SchedulerNode]],
    values: Sequence[SchedulerNode],
    closed: Collection[int],
    numel: int,
) -> tuple[int, int]:
    """Full-size bytes and launches of these kernels after every value has
    joined one of them or a kernel of values. A value goes where it adds the
    least:
        tmp0 = in0[tile_x, :]
        out0[tile_x] = torch.sum(tmp0, -1)
        out1[tile_x, :] = tmp0 * tmp1  # reads in0 as well: no more loads
    It cannot share a kernel with a split whose result it needs, nor close a
    cycle between two kernels. `closed` kernels take none. One value can lead
    others away from each other, so compare with values among themselves."""

    def place(first: int) -> tuple[int, int]:
        layout = [set(kernel) for kernel in kernels]

        def added(index: int, value: SchedulerNode) -> int | None:
            kernel = layout[index]
            sums = [sn for sn in kernel if sn.is_reduction()]
            if (
                index in closed
                or needs([value], filter(is_split, sums))
                or (value.is_reduction() and sums and sums[0].group != value.group)
                or any(
                    needs(other, kernel)
                    and needs([value], other)
                    or needs(kernel, other)
                    and needs(other, [value])
                    for other in layout
                    if other is not kernel
                )
            ):
                return None
            joined = kernel_traffic({*kernel, value}, numel)
            return joined - kernel_traffic(kernel, numel)

        for value in values:
            costs = {
                index: cost
                for index in range(first, len(layout))
                if (cost := added(index, value)) is not None
            }
            best = min(costs, key=lambda index: costs[index], default=None)
            if best is None or costs[best] >= kernel_traffic([value], numel):
                layout.append({value})
            else:
                layout[best].add(value)
        layout = [kernel for kernel in layout if kernel]
        return sum(kernel_traffic(kernel, numel) for kernel in layout), len(layout)

    return min(place(0), place(len(kernels)))

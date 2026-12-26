from __future__ import annotations

from typing import TYPE_CHECKING
from typing import NamedTuple

import sympy
from torch._inductor.dependencies import MemoryDep
from torch._inductor.ir import ComputedBuffer
from torch._inductor.scheduler import MixOrderReduction
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Container
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from torch._inductor.dependencies import Dep
    from torch._inductor.scheduler import BaseSchedulerNode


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


class Access(NamedTuple):
    """Where a kernel reads an array."""

    name: str
    where: tuple[object, ...]


def split_reads(deps: Iterable[Dep], outer: int) -> set[Access]:
    """What a split, or a node in its loops, reads. The first `outer` loops are
    over [y, x], the others over r. Merge those that continue each other:
        for tile_y, tile_x in hl.tile([16, 40]):
            for tile_r in hl.tile(51200):
                tmp0 = in0[tile_y, tile_x, tile_r]
    reads in0 as [640, 51200] does."""
    names = [f"d{i}" for i in range(outer)]
    reads = set()
    for dep in deps:
        if not isinstance(dep, MemoryDep):
            continue
        strides = V.graph.sizevars.stride_vars(dep.index, dep.var_names)
        offset = dep.get_offset()
        index = sympy.Add(
            offset, *map(sympy.Mul, dep.var_names, strides), -sympy.sympify(dep.index)
        )
        if sympy.expand(index) != 0:
            reads.add(Access(dep.name, (dep.index, *dep.size)))
            continue
        loops: list[tuple[bool, sympy.Expr, sympy.Expr]] = []
        for v, size, stride in zip(dep.var_names, dep.size, strides, strict=True):
            over_r = str(v) not in names
            step = sympy.Mul(size, stride)
            if loops and loops[-1][0] == over_r and loops[-1][2] == step:
                size = sympy.Mul(size, loops.pop()[1])
            loops.append((over_r, size, stride))
        reads.add(Access(dep.name, (offset, *loops)))
    return reads


def own_reads(split: SchedulerNode) -> set[Access]:
    return split_reads(split.read_writes.reads, len(split._sizes[0]))


def sharing_reads(
    nodes: Iterable[SchedulerNode], seed: Iterable[Access] = ()
) -> list[set[SchedulerNode]]:
    """The groups of these splits that the scheduler can fuse: they read
    something at the same place in the same loops. The first group reads
    `seed` too.

    Equal sizes are not enough. x.sum(0) of [24576, 128] in 192 chunks and
    y.sum(0) of [1536, 2048] in 12 both sum 24576 times 128 values:
        for tile_y, tile_x in hl.tile([192, 128]):
            for tile_r in hl.tile(128):
        for tile_y, tile_x in hl.tile([12, 2048]):
            for tile_r in hl.tile(128):
    """
    groups: list[tuple[set[SchedulerNode], set[Access]]] = [(set(), set(seed))]
    # In the order of the graph: that of a set changes from run to run.
    for node in in_order(nodes):
        found, reads = {node}, own_reads(node)
        first, *others = groups
        apart = []
        for group in others:
            if reads.isdisjoint(group[1]):
                apart.append(group)
            else:
                found |= group[0]
                reads |= group[1]
        if reads.isdisjoint(first[1]):
            groups = [first, *apart, (found, reads)]
        else:
            groups = [(first[0] | found, first[1] | reads), *apart]
    return [found for found, _ in groups]


def in_order(nodes: Iterable[SchedulerNode]) -> list[SchedulerNode]:
    return sorted(nodes, key=lambda node: node.min_order)


def needs(nodes: Iterable[SchedulerNode], others: Iterable[SchedulerNode]) -> bool:
    """Whether some node waits, directly or not, for one of the others."""
    names = {other.get_name() for other in others}
    return any(not names.isdisjoint(node.ancestors) for node in nodes)


def lay_out(
    kernels: Sequence[Collection[SchedulerNode]],
    values: Sequence[SchedulerNode],
    numel: int,
) -> tuple[int, int]:
    """Full-size bytes and launches of these kernels after every value has
    joined one of them or a kernel of values. A value goes where it adds the
    least:
        tmp0 = in0[tile_x, :]
        out0[tile_x] = torch.sum(tmp0, -1)
        out1[tile_x, :] = tmp0 * tmp1  # reads in0 as well: no more loads
    It cannot share a kernel with a split whose result it needs, nor close a
    cycle between two kernels. A kernel that reads tmp0 = in0[tile_y, tile_r,
    tile_x] takes only what it sums. One value can lead others away from each
    other, so compare with values among themselves."""

    def stays(node: SchedulerNode, written: Container[str]) -> bool:
        """Whether this pointwise node keeps its loops: another kernel computes
        what it reads, and a sum that is not split reads its result."""
        return any(
            dep.name not in written
            and V.graph.get_numel(dep.name) == numel
            and (producer := node.scheduler.name_to_buf[dep.name].defining_op)
            is not None
            and not producer.is_reduction()
            for dep in node.unmet_dependencies
        ) and any(
            isinstance(user.node, SchedulerNode)
            and user.node.is_reduction()
            and not is_split(user.node)
            for output in node.get_outputs()
            for user in output.users
        )

    def fits(value: SchedulerNode, kernel: set[SchedulerNode]) -> bool:
        sums = [sn for sn in kernel if sn.is_reduction()]
        chunks = [sn for sn in sums if is_split(sn)]
        if needs([value], chunks):
            return False
        if (
            value.is_reduction()
            and sums
            and all(sn.group != value.group for sn in sums)
        ):
            return False
        if is_split(value):
            sums.append(value)
            chunks.append(value)
        elif value.is_reduction():
            return True
        if not chunks or len(chunks) < len(sums):
            return True
        # All sums are splits.
        nodes = {*kernel, value}
        written = {name for sn in nodes for name in sn.get_buffer_names()}
        if is_split(value) and len(chunks) > 1:
            reads = own_reads(value)
            if not any(read.name in written for read in reads) and all(
                reads.isdisjoint(own_reads(sn)) for sn in chunks[:-1]
            ):
                return False
        strided = not all(MixOrderReduction.is_contiguous_node(sn) for sn in chunks)
        return not any(
            strided and not needs(chunks, [sn]) or stays(sn, written)
            for sn in nodes
            if not sn.is_reduction()
        )

    # x.sum(-1), y = x - x.sum(-1, True) and (y * w).sum(-1) make one kernel
    # only if y is in it.
    bases = [set(kernels[0])]
    for kernel in kernels[1:]:
        before = {sn for sn in kernel if needs(bases[0], [sn])}
        after = set(kernel) - before
        bases += [before, after] if needs(after, bases[0]) else [set(kernel)]

    def place(first: int) -> tuple[int, int]:
        layout = [set(kernel) for kernel in bases]

        def added(index: int, value: SchedulerNode) -> int | None:
            kernel = layout[index]
            if not fits(value, kernel) or any(
                needs(other, kernel)
                and needs([value], other)
                or needs(kernel, other)
                and needs(other, [value])
                for other in layout
                if other is not kernel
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

    return min(place(0), place(len(bases)))


def neighbors(
    stores: Sequence[SchedulerNode],
    readers: Mapping[str, Sequence[SchedulerNode]],
    numel: int,
) -> set[SchedulerNode]:
    """The nodes whose kernels can depend on where the stores go: those that
    read a stored array or an input of the stores in full, the readers of the
    pointwise ones among them, and the sums that one of them waits for."""

    def sharing(nodes: Iterable[SchedulerNode]) -> Iterator[SchedulerNode]:
        for node in nodes:
            for dep in node.read_writes.reads:
                if isinstance(dep, MemoryDep) and dep.get_numel() == numel:
                    yield from readers.get(dep.name, ())

    def reading(nodes: Iterable[SchedulerNode]) -> Iterator[SchedulerNode]:
        for node in nodes:
            for name in node.get_buffer_names():
                yield from readers.get(name, ())

    near = {*reading(stores), *sharing(stores)}
    near |= set(reading(node for node in near if not node.is_reduction()))
    near |= {
        node
        for node in set(sharing(near))
        if node.is_reduction() and needs(near, [node])
    }
    return near


def compare_layouts(
    stores: Sequence[SchedulerNode],
    splits: set[SchedulerNode],
    near: set[SchedulerNode],
    late: set[SchedulerNode],
    followers: set[SchedulerNode],
    mixes: set[SchedulerNode],
    numel: int,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Bytes and launches with the stores in the kernel of `splits`, and the
    least without: with other sums that read them, on their own, or in one
    kernel with the splits and one of the sums over r in `mixes`. `late` are
    the neighbors that wait for one of the splits, `followers` those that can
    go into the split with the stores."""
    pending = [node for node in near if not node.is_reduction()]
    values = {
        node
        for node in near
        if not node.is_reduction() or node in late or needs([node], pending)
    }
    rows: dict[object, set[SchedulerNode]] = {}
    for node in in_order(near - values):
        if not is_split(node):
            rows.setdefault(node.group, set()).add(node)
    sums = [
        *rows.values(),
        *sharing_reads(node for node in near - values if is_split(node))[1:],
    ]
    # After y.sum(-1), (y * y.sum(-1, True)).sum(0) cannot share the kernel
    # that stores y without that sum.
    second = {
        node
        for node in splits
        if any(
            needs([node], [other]) and needs([other], stores)
            for other in near - followers
        )
    }
    plan = lay_out(
        [{*stores, *splits} - second, *sharing_reads(second)[1:], *sums],
        in_order(values),
        numel,
    )
    # Without y, the splits of y.sum(0) and x.sum(0) have nothing in common,
    # and that of (y * w).sum(0) goes where y * w does.
    bound = {node for node in splits if needs([node], pending)}
    others = [
        lay_out(
            [
                {*stores, *home},
                *sharing_reads(splits - bound)[1:],
                *(group for group in sums if group is not home),
            ],
            in_order(values | bound),
            numel,
        )
        for home in (*sums, set())
    ] + [
        lay_out(
            [
                {*stores, *home, *splits},
                *(group for group in sums if group is not home),
            ],
            in_order(values),
            numel,
        )
        for home in sums
        if not mixes.isdisjoint(home)
    ]
    return plan, min(others)

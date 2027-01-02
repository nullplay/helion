"""Free ``hl.arange`` (iota) analysis: which arange dims are lanes, indices or free.

Role: analysis.  A free ``hl.arange`` that only indexes loads / stores
(``cute_iota_is_free_memory_index``) or feeds atomic tensor indices needs no
thread axis of its own; ``cute_free_arange_lanes`` builds the kernel's
``FreeArangeLanes`` (the positional lane classes of the arange dims of every
value) once per device function, and the memory emitters
(``memory_ops``, ``emitters/memory_access``) and ``aten_lowering`` read it.
Pure graph reading; nothing is rewritten.
"""

from __future__ import annotations

import dataclasses
import math
import operator
from typing import TYPE_CHECKING
from typing import cast

import sympy
import torch
from torch.fx.node import Node
from torch.utils._sympy.functions import FloorDiv

from ... import exc
from ..._utils import next_power_of_2
from ...language import _gelu_tanh_approx
from ...language import _rounded_ops
from ...language import _tracing_ops
from ...language import creation_ops
from ...language import matmul_ops
from ...language import memory_ops
from ...language import view_ops
from ...language.atomic_ops import ATOMIC_OPS
from ...language.atomic_ops import atomic_extra_mask
from ...language.inline_asm_ops import inline_asm_elementwise
from ...language.reduce_ops import _reduce
from ...language.scan_ops import _associative_scan
from ..compile_environment import CompileEnvironment
from ..compile_environment import _symint_expr
from ..fx_side_effects import is_impure_node
from ..host_function import HostFunction
from ..indexing_strategy import LANE_PRESERVING_OPS
from ..indexing_strategy import SubscriptIndexing
from ..indexing_strategy import index_axes
from ..indexing_strategy import load_index_axes
from ..literal_dims import CONTROL_FLOW_TARGETS
from ..matmul_utils import matmul_operand_indices
from ..node_masking import METADATA_TARGETS
from ..rebound_dims import VIEW_TARGETS
from ..variable_origin import BlockSizeOrigin
from .state import CUTE_MEMBER_MASK_COLUMN
from .state import cute_codegen_state

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ..device_ir import GraphInfo
    from ..generate_ast import GenerateAST

    _Slot = tuple[Node, int]


def _view_axes(
    node: Node, source_value: torch.Tensor, value: torch.Tensor
) -> list[tuple[int, int]] | None:
    """Map preserved axes from the source tensor to a view."""
    target = node.target
    pairs: list[tuple[int, int]] = []
    if target is view_ops.subscript:
        entries = node.args[1]
        if not isinstance(entries, (list, tuple)):
            return None
        source_dim = output_dim = 0
        for entry in entries:
            if entry is None:
                output_dim += 1
            elif isinstance(entry, slice) and entry == slice(None):
                pairs.append((source_dim, output_dim))
                source_dim += 1
                output_dim += 1
            else:
                return None
        pairs.extend(
            (source_dim + i, output_dim + i)
            for i in range(source_value.ndim - source_dim)
        )
    elif target is torch.ops.aten.permute.default:
        dims = node.args[1]
        assert isinstance(dims, (list, tuple))
        pairs = []
        for output_dim, dim in enumerate(dims):
            assert isinstance(dim, int)
            pairs.append((dim % source_value.ndim, output_dim))
    elif target is torch.ops.aten.unsqueeze.default:
        new_dim = node.args[1]
        assert isinstance(new_dim, int)
        new_dim %= value.ndim
        pairs = [
            (source_dim, source_dim + (source_dim >= new_dim))
            for source_dim in range(source_value.ndim)
        ]
    elif target is torch.ops.aten.expand.default:
        offset = value.ndim - source_value.ndim
        pairs = [
            (source_dim, source_dim + offset) for source_dim in range(source_value.ndim)
        ]
    else:
        return None
    return pairs


_SORTS = (torch.ops.aten.sort.default, torch.ops.aten.sort.stable)

# What computes each element from the operands' elements at that place, beside the
# operations that PyTorch tags as pointwise (``_is_elementwise``).
_POINTWISE_CALLS = frozenset(
    {
        _gelu_tanh_approx._gelu_erf,
        _gelu_tanh_approx._gelu_tanh_approx,
        _rounded_ops._div_rn,
        _rounded_ops._mul_rn,
        _tracing_ops._mask_select,
        inline_asm_elementwise,
        torch.ops.aten.alias.default,
        # (CuTe refuses one that changes the width.)
        torch.ops.aten.view.dtype,
    }
)


def _combined(user: Node) -> list[tuple[Node, int | None]]:
    """What ``user`` combines on its lanes, aligned from the right: the operands of a
    pointwise operation, or those of a product, each with the dim that it is summed
    over.  In ``torch.addmm(c, a, b)`` the rows of ``a`` and the columns of ``b`` meet
    the dims of ``c``."""
    if _is_elementwise(user.target) or user.target in _POINTWISE_CALLS:
        return [(operand, None) for operand in user.all_input_nodes]
    operands = matmul_operand_indices().get(user.target)
    if operands is None:
        return []
    from_right = dict(zip(operands, (1, 2), strict=True))
    arguments = [*enumerate(user.args), *user.kwargs.items()]
    if user.target is matmul_ops.dot_scaled:
        # Its lowering loads the two scales itself, where the operands are: the lanes of
        # ``scale[t, hl.arange(4)]`` don't matter to it.
        arguments = [(at, arg) for at, arg in arguments if at not in (1, 4)]
    serial = _summed_serially(user)
    return [
        (arg, arg.meta["val"].ndim - from_right[at] if at in from_right else None)
        for at, arg in arguments
        if isinstance(arg, Node) and not (serial and at in from_right)
    ]


def _product_block(product: Node) -> int | None:
    """The block on whose threads a product is summed, that of the left operand's
    columns, if it is none of the product's rows or columns
    (``cute_resolve_active_matmul_k_block_id``)."""
    env = CompileEnvironment.current()
    (rows, left), (right, columns) = (
        map(env.resolve_block_id, cast("Node", product.args[at]).meta["val"].shape[-2:])
        for at in matmul_operand_indices()[product.target]
    )
    if left is None or right is None:
        return None
    free = {env.canonical_block_id(b) for b in (rows, columns) if b is not None}
    return None if env.canonical_block_id(left) in free else left


def _summed_serially(product: Node) -> bool:
    """Whether a serial loop sums a product, as in ``a[t, :] @ b[:, r]`` with 8 columns
    in ``a`` and in ``b``, where one block has both dims.  The loop reads the operands
    itself, at the coordinates of the blocks that the product's dims have by their
    sizes: the lanes of ``r`` don't matter to it."""
    left = cast("Node", product.args[matmul_operand_indices()[product.target][0]])
    summed = left.meta["val"].shape[-1]
    # (One element needs no loop: each thread multiplies what it has loaded.)
    return (
        _product_block(product) is None
        and CompileEnvironment.current().size_hint(summed) != 1
    )


def _is_pointwise_part(value: Node, user: Node) -> bool:
    """Whether ``user`` is a pointwise buffer of a lowering that made
    several (``_inductor_lowering_extra``: a mean divides the sum of its
    extra node, a variance squares deviations on one), reading ``value``
    element for element."""
    from ..inductor_lowering import PointwiseLowering

    extra = _tracing_ops._inductor_lowering_extra
    return isinstance(user.meta.get("lowering"), PointwiseLowering) and (
        user.target is extra or value.target is extra
    )


def _range_axes(value: Node, dim: int, user: Node, out: object = None) -> Iterator[int]:
    """The axes of user that carry the given range dimension of value;
    ``out`` is one result of a user that returns several."""
    src = value.meta.get("val")
    if out is None:
        out = user.meta.get("val")
    if not isinstance(src, torch.Tensor) or not isinstance(out, torch.Tensor):
        return
    # A pointwise operand or a load mask broadcasts from the right.
    aligned = out.ndim - src.ndim + dim
    if user.target is memory_ops.load:
        held = user.meta.get(CUTE_MEMBER_MASK_COLUMN)
        # (``(columns, dim)``: a thread holds the flags of all columns of a pointer table,
        # which it copies in a loop.)
        if value is user.args[2] and (held is None or held[1] != dim):
            yield aligned
        indices = user.args[1]
        axes = load_index_axes(user)
        if axes is not None and isinstance(indices, (list, tuple)):
            for pos, idx in enumerate(indices):
                if idx is value and pos in axes and dim < len(axes[pos]):
                    axis = axes[pos][dim]
                    if axis is not None:
                        yield axis
    elif (
        user.target in (_tracing_ops._phi, _tracing_ops._mask_to)
        or user.target in _LANE_PASSTHROUGH_TARGETS
        or _is_pointwise_part(value, user)
        or any(
            value is operand and dim != summed for operand, summed in _combined(user)
        )
    ):
        yield aligned
    elif user.target is torch.ops.aten.gather.default:
        # The result has the dims of the index, and those of the source but for the one
        # that the index counts along.
        if value is user.args[2] or dim != cast("int", user.args[1]) % src.ndim:
            yield dim
    elif user.target is _associative_scan or user.target in _SORTS:
        # The results of a scan and of a sort have the shapes of the inputs.
        yield dim
    elif user.target in VIEW_TARGETS or user.target in (
        torch.ops.aten.squeeze.dim,
        torch.ops.aten.squeeze.default,
    ):
        # A reshape preserves a dimension if both its size and the
        # number of elements to its right stay the same.
        env = CompileEnvironment.current()
        for i, size in enumerate(out.shape):
            if env.known_equal(size, src.size(dim)) and env.known_equal(
                math.prod(out.shape[i + 1 :]), math.prod(src.shape[dim + 1 :])
            ):
                yield i
    else:
        for old, new in _view_axes(user, src, out) or ():
            if old == dim:
                yield new


ATOMIC_RANGE_COPIES = frozenset(
    {
        _tracing_ops._new_var,
        torch.ops.aten.clone.default,
        torch.ops.aten.detach.default,
        torch.ops.prims.convert_element_type.default,
    }
)


def _literal_bounds(
    length: object, start: object, step: object
) -> tuple[int, int] | None:
    """The least and the greatest index of a range, where both are literal."""
    if not (
        isinstance(length, int) and isinstance(start, int) and isinstance(step, int)
    ):
        return None
    first, last = sorted((start, start + step * (length - 1)))
    return first, last


def range_passes_int32(length: object, start: object, step: object) -> bool:
    """Whether an index of the range is past Int32, the type of the backend's
    coordinates. A range without literal bounds is taken to stay in Int32."""
    bounds = _literal_bounds(length, start, step)
    limits = torch.iinfo(torch.int32)
    return bounds is not None and not (
        limits.min <= bounds[0] and bounds[1] <= limits.max
    )


def range_is_exact_in(source: Node, dtype: torch.dtype) -> bool:
    """Whether Int32 and ``dtype`` both hold every index of ``source``.

    An atomic's loop counts over the range itself in Int32 and would lose a
    cast that wraps or rounds an index.
    """
    length = source.args[0]
    start = source.kwargs.get("start", 0)
    step = source.kwargs.get("step", 1)
    if range_passes_int32(length, start, step):
        return False
    if (bounds := _literal_bounds(length, start, step)) is None:
        return dtype in (torch.int32, torch.int64)
    first, last = bounds
    if dtype is torch.bool:
        return first >= 0 and last <= 1
    if dtype.is_floating_point or dtype.is_complex:
        # The integers up to this magnitude have no gaps.
        limit = 2 / torch.finfo(dtype).eps
        return -limit <= first and last <= limit
    limits = torch.iinfo(dtype)
    return limits.min <= first and last <= limits.max


def _branch_results(cg: GenerateAST, call: Node, value: Node) -> Iterator[Node]:
    """Results assigned in either arm or passed through from the outer scope."""
    from ..device_ir import IfGraphInfo

    true_id = call.args[1]
    if not isinstance(true_id, int):
        return
    info = cg.get_graph(true_id)
    if not isinstance(info, IfGraphInfo) or not info.branches_outputs:
        return
    taken = cg.device_function.constexpr_taken_graph_id(call)
    for use in call.users:
        if use.target is not operator.getitem or not isinstance(use.args[1], int):
            continue
        # (the results of the if side, then those of the else side)
        side = use.args[1] // len(info.branches_outputs)
        if taken is not None and call.args[1 + side] != taken:
            continue
        source = info.result_source(call, use.args[1])
        if source is value:
            yield use
        elif isinstance(source, tuple):
            graph_id, slot = source
            branch = cg.get_graph(graph_id).graph
            items = branch.find_nodes(op="output")[0].args[0]
            if isinstance(items, (list, tuple)) and items[slot] is value:
                yield use


def _captured_range_users(cg: GenerateAST, call: Node, value: Node) -> Iterator[Node]:
    """Uses of a captured value across a for loop or conditional, without
    the side of a conditional that the config's code leaves out
    (``DeviceFunction.constexpr_taken_graph_id``)."""
    children: tuple[tuple[int, int], ...]
    if call.target is _tracing_ops._if:
        yield from _branch_results(cg, call, value)
        taken = cg.device_function.constexpr_taken_graph_id(call)
        children = tuple(
            (key, position)
            for key, position in ((1, 3), (2, 4))
            if taken is None or call.args[key] == taken
        )
    elif _tracing_ops.is_for_loop_target(call.target):
        children = ((0, 3),)
    elif call.target is _tracing_ops._while_loop:
        children = ((0, 2), (1, 2))
    else:
        return
    for key, position in children:
        graph_id, args = call.args[key], call.args[position]
        if isinstance(graph_id, int) and isinstance(args, (tuple, list)):
            inputs = cg.get_graph(graph_id).graph.find_nodes(op="placeholder")
            for arg, param in zip(args, inputs, strict=False):
                if arg is value:
                    yield param


def _range_uses(
    cg: GenerateAST,
    source: Node,
    length: int | torch.SymInt,
    unfollowed: list[Node] | None = None,
    *,
    dim: int = 0,
    handed_on: Mapping[Node, Sequence[Node]] | None = None,
) -> Iterator[tuple[Node, int, Node]]:
    """Each ``(value, dim, user)`` where a user reads the range's axis.

    A loop can compute a whole vector before the reduction sweep. Follow
    its capture and result slots, including both arms of a branch that the
    config's code holds. A scalar subscript adds no axis, and a mask can
    carry the same lanes as an index. Each dim has to be known to have
    ``length`` elements.

    With ``handed_on`` (``_values_handed_on``) the walk also goes into while
    loops and into the next pass of a loop. And it follows dims of other sizes
    than ``length``, but none that names another block: in ``x[t, :] - r`` an
    exchange can bring the row to the lanes of the range.

    The walk fails open: an operation that ``_range_axes`` has no rule for
    ends it, and what reads the range's axis behind that operation is not
    seen. ``unfollowed`` collects the users at which it ends with a tensor
    that something reads (an atomic's previous values among them) and the
    while loops, which are not entered, for a caller that fails closed
    (``cute_range_tile``, in a kernel that folds a custom combine).
    """
    from ..device_ir import WhileLoopGraphInfo
    from ..device_ir import control_flow_parent_entries

    env = CompileEnvironment.current()
    graphs = cg.codegen_graphs
    by_graph = {g.graph: g for g in graphs}
    parents = control_flow_parent_entries(graphs)

    def returned(value: Node, output: Node) -> Iterator[Node]:
        parent = parents.get(by_graph[value.graph].graph_id)
        items = output.args[0]
        if parent is None or not isinstance(items, (tuple, list)):
            return
        call, _ = parent
        if call.target is _tracing_ops._if:
            yield from _branch_results(cg, call, value)
        elif _tracing_ops.is_for_loop_target(call.target):
            for use in call.users:
                if (
                    use.target is operator.getitem
                    and isinstance(use.args[1], int)
                    and items[use.args[1]] is value
                ):
                    yield use

    seen: set[_Slot] = set()
    pending = [(source, dim)]
    while pending:
        value, dim = pending.pop()
        if (value, dim) in seen:
            continue
        seen.add((value, dim))
        if handed_on is not None:
            pending.extend((same, dim) for same in handed_on.get(value, ()))
        for user in value.users:
            if handed_on is not None and (
                user.op == "output" or user.target in CONTROL_FLOW_TARGETS
            ):
                continue
            if user.op == "output":
                pending.extend((use, dim) for use in returned(value, user))
                if unfollowed is not None and isinstance(
                    by_graph[value.graph], WhileLoopGraphInfo
                ):
                    # A value that the body of a while loop returns: the
                    # parents above hold no while loop.
                    unfollowed.append(user)
                continue
            if (
                _tracing_ops.is_for_loop_target(user.target)
                or user.target is _tracing_ops._if
            ):
                pending.extend(
                    (use, dim) for use in _captured_range_users(cg, user, value)
                )
                continue
            yield value, dim, user
            if _reduced_block(value, dim, user) is not None:
                continue
            # An operation of several results (a tuple ``hl.reduce`` or scan,
            # ``var_mean``) hands them on by ``getitem``.
            results = (
                [user]
                if isinstance(user.meta.get("val"), torch.Tensor)
                else [use for use in user.users if use.target is operator.getitem]
            )
            if (axis := _axis_behind_reduction(value, dim, user)) is not None:
                pending.extend((result, axis) for result in results)
                continue
            followed = False
            for result in results:
                out = result.meta.get("val")
                if not isinstance(out, torch.Tensor):
                    continue
                for axis in _range_axes(value, dim, user, out):
                    if 0 <= axis < out.ndim and (
                        _has_length(out.size(axis), length)
                        or (
                            handed_on is not None
                            and env.get_block_id(out.size(axis)) is None
                        )
                    ):
                        pending.append((result, axis))
                        followed = True
            if (
                not followed
                and unfollowed is not None
                # A result that nothing reads, or that is no tensor, such as
                # a size, hands no axis on.  A while loop is not entered.
                and (
                    user.target is _tracing_ops._while_loop
                    or any(
                        isinstance(result.meta.get("val"), torch.Tensor)
                        and result.users
                        for result in results
                    )
                )
            ):
                unfollowed.append(user)


def _reduced_block(value: Node, dim: int, user: Node) -> int | None:
    """The block of the reduction that ``user`` runs over ``dim``, if any."""
    from ..inductor_lowering import ReductionLowering

    if user.target in matmul_operand_indices():
        summed = (value, dim) in _combined(user)
        return _product_block(user) if summed else None
    lowering = user.meta.get("lowering")
    tensor = value.meta.get("val")
    if (
        isinstance(lowering, ReductionLowering)
        and isinstance(tensor, torch.Tensor)
        # (the user's operation: a mean sums on an extra node)
        and dim in lowering._get_reduction_dims(user.meta["orig_node"], tensor)
    ):
        return lowering.block_index
    if user.target is _reduce and isinstance(tensor, torch.Tensor):
        # An ``hl.reduce`` that stays an API op (a combine function of the
        # user's own, an arg-reduction) has no ``ReductionLowering``.  Its
        # dim's block is the one its lowering reduces
        # (``reduce_ops._dim_reduction_strategy``).
        reduced = user.args[2] if len(user.args) > 2 else user.kwargs.get("dim")
        if reduced is None or cast("int", reduced) % tensor.ndim == dim:
            return CompileEnvironment.current().resolve_block_id(tensor.shape[dim])
    return None


def _has_length(size: int | torch.SymInt, length: int | torch.SymInt) -> bool:
    """Whether a dim of ``size`` holds the range's ``length`` elements: the
    sizes are equal, or ``size`` is the symbol of the reduction block that a
    dim of that length resolves to (a row gathered by the range beside a
    reduction of the same extent)."""
    env = CompileEnvironment.current()
    if env.known_equal(size, length):
        return True
    block_id = env.get_block_id(size)
    return (
        block_id is not None
        and env.block_sizes[block_id].reduction
        and env.resolve_block_id(length) == block_id
    )


def _axis_behind_reduction(value: Node, dim: int, user: Node) -> int | None:
    """The axis that ``dim`` of ``value`` has in the results of ``user``, a
    reduction over other dims; None for any other ``user``."""
    from ..inductor_lowering import ReductionLowering

    lowering = user.meta.get("lowering")
    tensor = value.meta.get("val")
    if not isinstance(tensor, torch.Tensor):
        return None
    if isinstance(lowering, ReductionLowering):
        reduced = lowering._get_reduction_dims(user.meta["orig_node"], tensor)
        out = user.meta.get("val")
        kept = isinstance(out, torch.Tensor) and out.ndim == tensor.ndim
    elif user.target is _reduce and len(user.args) > 3 and user.args[2] is not None:
        reduced = [cast("int", user.args[2]) % tensor.ndim]
        kept = bool(user.args[3])
    else:
        return None
    if dim in reduced:
        return None
    return dim if kept else dim - sum(r < dim for r in reduced)


def cute_range_reaches_rolled_reduction(
    cg: GenerateAST, source: Node, block_id: int, length: int
) -> bool:
    """Does this range feed the rolled axis, rather than a same-sized row?"""
    from ..device_ir import ReductionLoopGraphInfo

    rolled = {
        info.graph
        for info in cg.codegen_graphs
        if isinstance(info, ReductionLoopGraphInfo)
    }
    return any(
        user.graph in rolled and _reduced_block(value, dim, user) == block_id
        for value, dim, user in _range_uses(cg, source, length)
    )


def cute_range_tile(cg: GenerateAST, source: Node, length: int) -> int | None:
    """The tile that this range runs along, element by element, in an access.

    A trace does not hold the literal length of a mask or of a stored value
    against the tile's block size, so a range matched by its length alone can
    take a reduction of the same length for the tile. ``None`` where the
    range meets no tile.
    """
    env = CompileEnvironment.current()
    blocks: set[int | None] = set()
    unfollowed: list[Node] = []
    for value, dim, user in _range_uses(cg, source, length, unfollowed):
        if (reduced := _reduced_block(value, dim, user)) is not None:
            blocks.add(reduced)
        else:
            blocks.update(_accessed_blocks(value, dim, user))
    if unfollowed and _folds_custom_combine(cg):
        # A reduction of the range's axis, or an access of a tile, behind an
        # operation that the walk does not follow would not be seen.  A
        # kernel that folds a custom combine compiles only since that fold,
        # so none that worked is refused here.
        end = unfollowed[0]
        loop = end.op == "output" or end.target is _tracing_ops._while_loop
        raise exc.BackendUnsupported(
            "cute",
            "one hl.arange() through "
            f"{'a while loop' if loop else getattr(end.target, '__name__', end.target)}, "
            "where its axis is not followed, "
            "in a kernel that folds a custom hl.reduce combine",
        )
    tiles = {b for b in blocks if b is not None and not env.block_sizes[b].reduction}
    if not tiles:
        return None
    if len(blocks) > 1:
        raise exc.BackendUnsupported(
            "cute", "one hl.arange() along a tile and along another dimension"
        )
    return tiles.pop()


_RANGE_TARGETS = (torch.ops.prims.iota.default, torch.ops.aten.arange.default)


@dataclasses.dataclass(eq=False)
class RangeLanes:
    """What needs one lane: ranges that meet, as ``r`` and ``q`` in ``out[t, r] = x[t, q]``,
    with the rows that they meet, as in ``x[t, :] + r``."""

    ranges: list[Node]
    # The dims, of values and of what a store or an atomic accesses, that they run along.
    places: set[tuple[Node, str, int]]
    # The blocks of a tile or a row along them, as in ``hl.store(out, [t], a[t],
    # extra_mask=hl.arange(8) < 5)``, and of a slice, as in ``out[t, :] = x[t, r]``.
    tied: set[int]
    slices: set[int]
    # The blocks beside them in these values and accesses.
    beside: set[int]
    # The dims of other values that they meet, with their blocks: in ``tied``, too, if
    # no range of these runs along them (``_range_lanes``).
    met: dict[tuple[Node, str, int], int]
    # The reductions in whose loops some of their dims stand.
    loops: set[int]
    # Whether an effect of the config's code reads them (``_nodes_read``).
    read: bool = True
    # The block whose lane they have, or the coordinate on a thread axis of their own.
    held: int | str | None = None
    # The lanes that have each element: two of a tile of 32 for a range of 16.
    copies: int = 1

    def crosses(self, other: RangeLanes) -> bool:
        """Whether they run along two dims of one value or store, as ``r`` and ``q`` in
        ``m[r, q]``."""
        nodes = {(node, kind) for node, kind, _ in self.places}
        if other is self:
            return len(nodes) < len(self.places)
        return any((node, kind) in nodes for node, kind, _ in other.places)

    def borrowed_tile(self) -> int | None:
        """The tile whose lanes they have, if its mask isn't theirs: that of ``u`` for
        ``hl.store(out, [t, j[r]], a[t][:, None] * v[r])``, and that of ``t`` for
        ``hl.arange(t.block_size // 2)``.  On the lanes of ``t``,
        ``hl.arange(t.block_size)`` keeps the mask that a load of these rows has:
        without it, a partial last tile would store the zeros of its masked lanes."""
        env = CompileEnvironment.current()
        if not isinstance(self.held, int) or not env.block_sizes[self.held].is_tile:
            return None
        lengths = (node.meta["val"].shape[0] for node in self.ranges)
        along = {*map(env.get_block_id, lengths)} | self.tied | self.slices
        return None if self.held in along else self.held

    def block(self) -> int | None:
        """The block along them: a tile, whose lanes are given, a row, or else a slice,
        which can also have a loop of its own (``_store_slice_loops``)."""
        sizes = CompileEnvironment.current().block_sizes
        tiles = {block for block in self.tied if sizes[block].is_tile}
        block = min(tiles or self.tied or self.slices, default=None)
        if block is not None and block in self.beside:
            kind = "tile" if sizes[block].is_tile else "slice"
            raise exc.BackendUnsupported(
                "cute", f"one hl.arange() along a {kind} and beside it"
            )
        return block


def cute_block_along(size: int | torch.SymInt) -> int | None:
    """The block whose lanes a dim of this size runs on: that of ``t``, too, for
    ``t.block_size // 2``."""
    env = CompileEnvironment.current()
    if (block_id := env.get_block_id(size)) is not None:
        return block_id
    expr = _symint_expr(size) if isinstance(size, torch.SymInt) else None
    return env.get_block_id(expr.args[0]) if isinstance(expr, FloorDiv) else None


def cute_range_lanes(cg: GenerateAST) -> list[RangeLanes]:
    """What needs one lane each in a kernel with ranges, and the blocks along it and beside
    it in the values that carry it and in what these index, store or mask.

    For ``out[t, :] = (a[t][:, None] + hl.arange(128)) * s[:, None]`` that is the slice along
    the range and ``t`` beside it.  On the lanes of ``t``, also where ``t`` has 128 rows, the
    range would give each row one of its 128 values."""
    state = cute_codegen_state(cg)
    if state.range_lanes is None:
        state.range_lanes = _range_lanes(cg)
    return state.range_lanes


def _range_lanes(cg: GenerateAST) -> list[RangeLanes]:
    from .loop_lengths import elements_deciding_on

    nodes = [node for info in cg.codegen_graphs for node in info.graph.nodes]
    # (One element is the same on all threads, and needs no lane.)
    ranges = [
        node
        for node in nodes
        if node.target in _RANGE_TARGETS
        and not (isinstance(node.args[0], int) and node.args[0] == 1)
    ]
    if not ranges:
        return []
    env = CompileEnvironment.current()
    handed_on = _values_handed_on(cg)
    read = _nodes_read(cg, handed_on)
    found = [_lanes_along(cg, node, 0, handed_on, read) for node in ranges]
    for node in nodes:
        if node.target is not memory_ops.load or node not in read:
            continue
        # The rows and tiles that something reads, whose size the trace has as a number.
        shape = node.meta["val"].shape
        slots, _ = access_dims(node)
        for axis, (size, index) in slots.items():
            block = env.get_block_id(size) if not index else None
            if (
                block is not None
                and len(slots) == len(shape)
                and env.get_block_id(shape[axis]) is None
            ):
                row = _lanes_along(cg, node, axis, handed_on, read)
                row.tied.add(block)
                row.held = block
                found.append(row)
    groups: list[RangeLanes] = []
    for new in found:
        met = [old for old in groups if not new.places.isdisjoint(old.places)]
        for old in met:
            new.ranges[:0] = old.ranges
            new.places |= old.places
            new.tied |= old.tied
            new.slices |= old.slices
            new.beside |= old.beside
            new.met |= old.met
            new.loops |= old.loops
        if new.ranges:
            # The range gets a lane where it is lowered, and is compared there with the row,
            # whose block is in ``tied``.
            new.held = None
        groups = [*(old for old in groups if old not in met), new]
    for group in groups:
        # ``x[hl.arange(t.block_size)]`` stored at ``hl.arange(t.block_size)`` has dims
        # with the block of ``t`` and doesn't run along it.  (A table loaded at
        # ``hl.arange(6)`` has 8 lanes, those of a reduction of 8 if the kernel has
        # one.)
        group.tied |= {
            block
            for place, block in group.met.items()
            if place not in group.places or env.block_sizes[block].reduction
        }
        for node, kind, _ in group.places:
            # Tiles whose elements each store the whole range, and not ``u`` in
            # ``hl.store(out, [t, r], x[t, u] - r[None, :])``.
            if kind == "access" and (tiles := elements_deciding_on(cg, node)):
                behind = _nodes_behind([node], handed_on)
                group.beside |= tiles - {
                    env.canonical_block_id(block)
                    for (value, _, _), block in group.met.items()
                    if value in behind
                }
    return groups


def cute_lanes_along(cg: GenerateAST, value: object, dim: int) -> RangeLanes | None:
    """What the dim of this value runs along, if it is a range or meets one."""
    return next(
        (q for q in cute_range_lanes(cg) if (value, "value", dim) in q.places), None
    )


def cute_block_held_along(cg: GenerateAST, value: object, dim: int) -> int | None:
    """The block whose lane this dim has by a range."""
    lanes = cute_lanes_along(cg, value, dim)
    return lanes.held if lanes is not None and isinstance(lanes.held, int) else None


def _values_handed_on(cg: GenerateAST) -> dict[Node, list[Node]]:
    """Where loops and branches put a value of one graph in another: the placeholder of a
    capture, the ``getitem`` of a result, and the placeholder that holds in the next pass what
    this one leaves, as that of ``row`` for ``v[hl.arange(8)]`` in::

        for _ in hl.grid(2):
            hl.store(out, [t, hl.arange(8)], row[None, :] + x[t, 0:1])
            row = v[hl.arange(8)]
    """
    from ..device_ir import control_flow_calls
    from ..device_ir import control_flow_child_graph_ids

    found: dict[Node, list[Node]] = {}
    for call in (
        c for info in cg.codegen_graphs for c in control_flow_calls(info.graph)
    ):
        values = [*call.all_input_nodes]
        items: object = None
        for graph_id in control_flow_child_graph_ids(call):
            (output,) = cg.get_graph(graph_id).graph.find_nodes(op="output")
            values += output.all_input_nodes
            items = output.args[0]
        for value in dict.fromkeys(values):
            found.setdefault(value, []).extend(_captured_range_users(cg, call, value))
        if call.target is _tracing_ops._if or not isinstance(items, (list, tuple)):
            continue
        # (The body of a loop is its last graph.)
        for use in call.users:
            if use.target is not operator.getitem:
                continue
            value = items[cast("int", use.args[1])]
            if isinstance(value, Node):
                found.setdefault(value, []).append(use)
                for merge in use.users:
                    if merge.target is _tracing_ops._phi and merge.args[1] is use:
                        found[value].extend(
                            _captured_range_users(cg, call, cast("Node", merge.args[0]))
                        )
    return found


def _nodes_read(cg: GenerateAST, handed_on: Mapping[Node, Sequence[Node]]) -> set[Node]:
    """The values whose elements reach an effect in the config's code, and what reads them on
    the way.  At a block of 32 rows ``row`` is not one of them in::

        row = x[t, hl.arange(32)]
        if t.block_size != 32:
            out[t] = row.sum(-1)
    """
    from ..device_ir import WhileConditionGraphInfo

    pending: list[Node] = []
    for info in cg.codegen_graphs:
        for node in info.graph.nodes:
            if node.op == "output":
                if isinstance(info, WhileConditionGraphInfo):
                    pending += node.all_input_nodes
            elif node.op == "placeholder" or node.target in (
                _tracing_ops._phi,
                _tracing_ops._while_loop,
            ):
                continue
            elif node.target in CONTROL_FLOW_TARGETS:
                # The bounds of a loop, the condition of a branch.
                torch.fx.map_arg(node.args[:3], pending.append)
            elif is_impure_node(node):
                pending.append(node)
    return _nodes_behind(pending, handed_on)


def _nodes_behind(
    nodes: Iterable[Node], handed_on: Mapping[Node, Sequence[Node]]
) -> set[Node]:
    """These nodes and the values whose elements reach them."""
    givers: dict[Node, list[Node]] = {}
    for value, places in handed_on.items():
        for node in places:
            givers.setdefault(node, []).append(value)
    pending = [*nodes]
    read: set[Node] = set()
    while pending:
        node = pending.pop()
        if node not in read:
            read.add(node)
            pending += givers.get(node, ())
            if node.target in matmul_operand_indices():
                pending += [operand for operand, _ in _combined(node)]
            elif node.target not in (*CONTROL_FLOW_TARGETS, *METADATA_TARGETS):
                pending += node.all_input_nodes
    return read


def _lanes_along(
    cg: GenerateAST,
    source: Node,
    dim: int,
    handed_on: Mapping[Node, Sequence[Node]],
    read: set[Node],
) -> RangeLanes:
    from ..device_ir import ReductionLoopGraphInfo

    env = CompileEnvironment.current()
    length = source.meta["val"].shape[dim]
    uses = [
        use
        for use in _range_uses(cg, source, length, dim=dim, handed_on=handed_on)
        if read.issuperset((use[0], use[2]))
    ]
    carried = {(source, dim), *((value, axis) for value, axis, _ in uses)}
    places = {(value, "value", axis) for value, axis in carried}
    tied: set[int | None] = set()
    slices: set[int] = set()
    beside: set[int | None] = set()
    met: dict[tuple[Node, str, int], int] = {}

    def meets(own: int | None, other: Node, axis: int) -> None:
        """A dim with the block ``own``, if any, meets that of another value. Where both
        have a block, an exchange reads the elements of one from the lanes of its block
        (``codegen_cute_rebound_exchange``). Else they need one lane."""
        size = other.meta["val"].shape[axis]
        named = own is not None and env.get_block_id(size) is not None
        block = own if named else cute_block_along(size)
        if block is not None:
            met[other, "value", axis] = block

    for value, dim, user in uses:
        tied.add(_reduced_block(value, dim, user))
        size = value.meta["val"].shape[dim]
        own = env.get_block_id(size)
        if not env.known_equal(size, length):
            # The block that this value names.  (That of the range's own length is none:
            # ``hl.arange(t.block_size)`` can run along another dim than ``t``.)
            tied.add(own)
        results = (
            (result, [*_range_axes(value, dim, user, result.meta["val"])])
            for result in (user, *user.users)
            if (result is user or result.target is operator.getitem)
            and isinstance(result.meta.get("val"), torch.Tensor)
        )
        for node, along in ((value, [dim]), *results):
            for axis, other in enumerate(node.meta["val"].shape):
                if axis in along:
                    if (block := env.get_block_id(other)) not in (None, own):
                        tied.add(block if own is None else own)
                elif along and (node, axis) not in carried:
                    beside.add(cute_block_along(other))
        operands = _combined(user)
        if any(operand is value and summed != dim for operand, summed in operands):
            # What the range meets there, the row in ``x[t, :] - r[None, :]``, whatever
            # size the result has.
            right = dim - value.meta["val"].ndim
            for operand, summed in operands:
                other = operand.meta.get("val")
                axis = other.ndim + right if isinstance(other, torch.Tensor) else -1
                if axis >= 0 and axis != summed and (operand, axis) not in carried:
                    meets(own, operand, axis)
    for user in dict.fromkeys(user for _, _, user in uses):
        # What meets in a load meets in its result, but for the mask of a pointer table
        # (``_range_axes``).
        if user.target is memory_ops.load:
            continue
        slots, operands = access_dims(user)
        on_index = {
            axis for axis, (_, index) in slots.items() if not carried.isdisjoint(index)
        }
        on_lane = {*on_index}
        for axis in on_index:
            # Index tensors that broadcast together run along one dim.
            for entry, dim in slots[axis][1]:
                if (entry, dim) not in carried:
                    meets(None, entry, dim)
        for axis, size, operand in operands:
            along, index = slots[axis]
            ranged = axis in on_index
            # (An index as long as a reduction has its block.)
            named = env.get_block_id(along)
            if named is None and index:
                named = env.resolve_block_id(along)
            if operand not in carried:
                if ranged:
                    meets(named, *operand)
                continue
            block = cute_block_along(along) if named is None else named
            own = env.get_block_id(size)
            if None not in (own, named) and own != named and not ranged:
                # An exchange brings the value to the lanes of the slot.
                tied.add(own)
                continue
            on_lane.add(axis)
            if block is None or ranged:
                continue
            if index:
                met.update(((entry, "value", dim), block) for entry, dim in index)
            elif env.block_sizes[block].is_tile:
                tied.add(block)
            else:
                slices.add(block)
        if on_lane:
            places |= {(user, "access", axis) for axis in on_lane}
            for axis, (size, index) in slots.items():
                block = cute_block_along(size)
                # (A slice that has the lanes of the range gets a loop:
                # ``_store_slice_loops``.)
                if (
                    axis not in on_lane
                    and block is not None
                    and (index or env.block_sizes[block].is_tile)
                ):
                    beside.add(block)
    return RangeLanes(
        [source] if source.target in _RANGE_TARGETS else [],
        places,
        {block for block in tied if block is not None},
        slices,
        {block for block in beside if block is not None},
        met,
        {
            block
            for info in cg.codegen_graphs
            if isinstance(info, ReductionLoopGraphInfo)
            and info.graph is not source.graph
            and any(node.graph is info.graph for node, _, _ in places)
            for block in info.block_ids
        },
        source in read,
    )


def _folds_custom_combine(cg: GenerateAST) -> bool:
    """Whether the config's code folds an ``hl.reduce`` under a combine
    function of the user's own (``reduce_ops.has_custom_combine``)."""
    from .reduce_ops import has_custom_combine

    live = CompileEnvironment.current().backend.constexpr_live_graph_ids(
        cg.device_function
    )
    return any(
        node.target is _reduce
        and has_custom_combine(node, cg.get_graph(cast("int", node.args[0])))
        for info in cg.codegen_graphs
        if live is None or info.graph_id in live
        for node in info.graph.nodes
    )


def access_dims(
    user: Node,
) -> tuple[
    dict[int, tuple[int | torch.SymInt, list[_Slot]]],
    list[tuple[int, int | torch.SymInt, _Slot]],
]:
    """What runs along each axis of what a load, a store or an atomic accesses: the size
    and the dims of the index tensors (none: a tile or a slice, several: tensors that
    broadcast together), and each dim of a value or a mask, with its axis and its size,
    that isn't constant.

    ``hl.store(out, [t, r], a[t][:, None])`` has ``t`` along axis 0, where dim 0 of the value
    meets it, and the range ``r`` along axis 1."""
    from .memory_ops import _cute_constant_along

    env = CompileEnvironment.current()
    values: Sequence[object] = ()
    if user.target is memory_ops.store:
        values = user.args[2:4]
    elif user.target is memory_ops.load:
        values = user.args[2:3]
    elif user.target in ATOMIC_OPS:
        # (target, index, *values, sem, extra_mask), as
        # ``_prepare_mem_args`` lays an atomic's arguments out.
        values = (*user.args[2:-2], atomic_extra_mask(user.args))
    else:
        return {}, []
    # A stack of tensors has the dims of its pointers ahead of theirs.
    target = user.args[0]
    tensor, *stack = cast(
        "tuple[Node, ...]", target if isinstance(target, tuple) else (target,)
    )
    slots: dict[int, tuple[int | torch.SymInt, list[_Slot]]] = {}
    for table in stack:
        for dim, size in enumerate(table.meta["val"].shape):
            slots[len(slots)] = (size, [(table, dim)])
    lead = len(slots)
    entries = cast("list[object]", user.args[1])
    # (The bounds of a slice can be nodes.)
    index = torch.fx.map_arg(user.args[1], lambda arg: arg.meta["val"])
    shape = SubscriptIndexing.compute_shape(
        tensor.meta["val"], cast("list[object]", index)
    )
    slots.update((lead + axis, (size, [])) for axis, size in enumerate(shape))
    _, axes = index_axes(entries)
    for position, own in axes.items():
        entry = cast("Node", entries[position])
        for dim, axis in enumerate(own):
            if axis is not None:
                size, met = slots[lead + axis]
                # (Of ``order[t]`` and ``hl.arange(8)``, which broadcast together, the
                # first names a block.)
                if not met or env.get_block_id(size) is None:
                    size = entry.meta["val"].shape[dim]
                slots[lead + axis] = (size, [*met, (entry, dim)])
    operands: list[tuple[int, int | torch.SymInt, _Slot]] = []
    for operand in values:
        # These broadcast from the right.
        value = operand.meta.get("val") if isinstance(operand, Node) else None
        if isinstance(value, torch.Tensor):
            for dim, size in enumerate(value.shape):
                axis = len(slots) - value.ndim + dim
                if axis >= 0 and not _cute_constant_along(operand, dim):
                    operands.append((axis, size, (cast("Node", operand), dim)))
    return slots, operands


def _accessed_blocks(value: Node, dim: int, user: Node) -> Iterator[int | None]:
    """The block of each dim that ``value``'s ``dim`` meets in a load's mask or
    in the index, the value or the mask of a store or an atomic (None: a dim
    that no block sizes)."""
    env = CompileEnvironment.current()
    region: Sequence[int | torch.SymInt]
    operands: Sequence[object]
    if user.target is memory_ops.load:
        operands, region = user.args[2:3], user.meta["val"].shape
    elif (user.target is memory_ops.store or user.target in ATOMIC_OPS) and isinstance(
        user.args[0], Node
    ):
        if user.target is memory_ops.store:
            operands = user.args[2:4]
        else:
            # (target, index, *values, sem, extra_mask), as
            # ``_prepare_mem_args`` lays an atomic's arguments out.
            operands = (*user.args[2:-2], atomic_extra_mask(user.args))
        entries = cast("list[object]", user.args[1])
        # A tensor index sizes its dims of the stored region itself.
        if any(entry is value for entry in entries):
            yield None
        index = torch.fx.map_arg(user.args[1], lambda arg: arg.meta["val"])
        region = SubscriptIndexing.compute_shape(
            user.args[0].meta["val"], cast("list[object]", index)
        )
    else:
        return
    if value in operands:
        axis = len(region) - value.meta["val"].ndim + dim
        yield None if axis < 0 else env.get_block_id(region[axis])


def _is_atomic_tensor_index_iota_user(source_node: Node, user: Node) -> bool:
    if user.op != "call_function" or not callable(user.target):
        return False
    target_name = getattr(user.target, "__name__", "")
    if not target_name.startswith("atomic_") or len(user.args) < 2:
        return False
    index_arg = user.args[1]
    return (
        isinstance(index_arg, (list, tuple))
        and len(index_arg) == 1
        and index_arg[0] is source_node
        and all(arg is not source_node for arg in user.args[2:])
    )


def cute_iota_has_atomic_tensor_index_only_users(
    source_node: Node, cg: GenerateAST
) -> bool:
    """The atomics enumerate the bare range themselves, even across captures."""
    seen: set[Node] = set()
    pending = [source_node]
    found = False
    while pending:
        value = pending.pop()
        if value in seen:
            continue
        seen.add(value)
        if not range_is_exact_in(source_node, value.meta["val"].dtype):
            return False
        for user in value.users:
            if _is_atomic_tensor_index_iota_user(value, user):
                found = True
            elif user.target in ATOMIC_RANGE_COPIES:
                pending.append(user)
            elif captures := list(_captured_range_users(cg, user, value)):
                pending.extend(captures)
            else:
                return False
    return found


# Per-thread pointwise / reshape ops that keep each thread's scalar element in
# place. A free ``hl.arange`` feeding such an op (e.g. ``start + arange`` or
# ``arange < end`` for the bounds mask) still describes a per-lane coordinate,
# so we look *through* these to confirm the arange ultimately lands in a
# load/store index (or its mask).
def _iota_index_passthrough_target(target: object) -> bool:
    import torch

    name = getattr(target, "__name__", "")
    if name == "getitem":
        return True
    target_str = str(target)
    return any(
        op in target_str
        for op in (
            "add.",
            "sub.",
            "mul.",
            "div.",
            "lt.",
            "le.",
            "gt.",
            "ge.",
            "eq.",
            "ne.",
            "remainder.",
            "bitwise_and.",
            "bitwise_or.",
            "__and__",
            "__or__",
            "expand.",
            "unsqueeze.",
            "view.",
            "reshape.",
            "_unsafe_view.",
            "convert_element_type.",
            "_to_copy.",
        )
    ) or target in (
        torch.ops.aten.expand.default,
        torch.ops.aten.unsqueeze.default,
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
    )


def _is_memory_op_index_user(source_node: Node, user: Node) -> bool:
    """True when ``source_node`` appears in a load/store's index list."""
    from ...language import memory_ops

    if user.op != "call_function" or user.target not in (
        memory_ops.load,
        memory_ops.store,
    ):
        return False
    if len(user.args) < 2:
        return False
    index_arg = user.args[1]
    if not isinstance(index_arg, (list, tuple)):
        return False
    return any(entry is source_node for entry in index_arg)


def cute_iota_is_free_memory_index(
    source_node: Node,
    cg: GenerateAST,
    *,
    _visited: set[Node] | None = None,
) -> bool:
    """True when a free ``hl.arange`` iota ultimately indexes a load/store.

    Recognizes the unbound-arange-index pattern: an iota whose value flows
    (possibly through per-lane pointwise/reshape ops, mask comparisons, or a
    for-loop placeholder) into a ``memory_ops.load``/``memory_ops.store`` index
    list. This is the gate for mapping the arange onto a synthetic thread axis.
    """

    visited = set() if _visited is None else _visited
    if source_node in visited:
        return False
    visited.add(source_node)

    for user in source_node.users:
        if _is_memory_op_index_user(source_node, user):
            return True
        if user.op != "call_function":
            continue
        if _is_for_loop_placeholder_index_user(source_node, user, cg, visited):
            return True
        if _iota_index_passthrough_target(
            user.target
        ) and cute_iota_is_free_memory_index(user, cg, _visited=visited):
            return True
    return False


def _is_for_loop_placeholder_index_user(
    source_node: Node,
    user: Node,
    cg: GenerateAST,
    visited: set[Node],
) -> bool:
    from ..device_ir import ForLoopGraphInfo

    if (
        not _tracing_ops.is_for_loop_target(user.target)
        or not user.args
        or not isinstance(user.args[0], int)
    ):
        return False
    graph_info = cg.get_graph(user.args[0])
    if not isinstance(graph_info, ForLoopGraphInfo):
        return False
    matched_placeholders = [
        placeholder
        for placeholder, outer_node in zip(
            graph_info.graph.find_nodes(op="placeholder"),
            graph_info.node_args,
            strict=True,
        )
        if outer_node is source_node
    ]
    return any(
        cute_iota_is_free_memory_index(placeholder, cg, _visited=visited)
        for placeholder in matched_placeholders
    )


def cute_free_arange_indexed_dim_key(
    source_node: Node,
    cg: GenerateAST,
    *,
    _visited: set[Node] | None = None,
) -> object | None:
    """Return a stable key for the tensor dim a free ``hl.arange`` indexes.

    The key is the (stringified) size of the tensor dimension the arange lands
    in. Two arange dims that address the *same* logical dimension (e.g. the load
    and store ``hl.arange(k)`` over a K-sized axis) yield the same key and
    therefore share one synthetic thread axis, while a cartesian ``row``/``col``
    pair addressing differently-sized dims gets distinct keys (distinct axes).
    Returns ``None`` when no load/store index consumer is found.
    """
    visited = set() if _visited is None else _visited
    if source_node in visited:
        return None
    visited.add(source_node)

    for user in source_node.users:
        key = _memory_op_indexed_dim_key(source_node, user)
        if key is not None:
            return key
        if user.op != "call_function":
            continue
        placeholder_key = _for_loop_placeholder_dim_key(source_node, user, cg, visited)
        if placeholder_key is not None:
            return placeholder_key
        if _iota_index_passthrough_target(user.target):
            downstream = cute_free_arange_indexed_dim_key(user, cg, _visited=visited)
            if downstream is not None:
                return downstream
    return None


def cute_free_arange_memory_index_positions(
    source_node: Node,
    *,
    _visited: set[Node] | None = None,
) -> list[tuple[Node, int]]:
    """Every ``(load/store node, index position)`` a free arange addresses."""
    visited = set() if _visited is None else _visited
    if source_node in visited:
        return []
    visited.add(source_node)
    positions: list[tuple[Node, int]] = []
    for user in source_node.users:
        if _is_memory_op_index_user(source_node, user):
            index_arg = user.args[1]
            assert isinstance(index_arg, (list, tuple))
            positions.extend(
                (user, position)
                for position, entry in enumerate(index_arg)
                if entry is source_node
            )
        elif user.op == "call_function" and _iota_index_passthrough_target(user.target):
            positions.extend(
                cute_free_arange_memory_index_positions(user, _visited=visited)
            )
    return positions


def _memory_op_indexed_dim_key(source_node: Node, user: Node) -> object | None:
    import torch
    from torch.fx.node import Node as FxNode

    from ...language import memory_ops

    if user.op != "call_function" or user.target not in (
        memory_ops.load,
        memory_ops.store,
    ):
        return None
    if len(user.args) < 2:
        return None
    index_arg = user.args[1]
    if not isinstance(index_arg, (list, tuple)):
        return None
    tensor_node = user.args[0]
    if not isinstance(tensor_node, FxNode):
        return None
    tensor_val = tensor_node.meta.get("val")
    if not isinstance(tensor_val, torch.Tensor):
        return None
    tensor_dim = 0
    for entry in index_arg:
        if entry is None:
            # ``None`` introduces a new broadcast dim; it does not consume a
            # tensor dimension.
            continue
        if entry is source_node:
            if tensor_dim >= tensor_val.ndim:
                return None
            # Key on (index position, dim size). The position disambiguates two
            # distinct free arange nodes that co-occur as different entries of a
            # load/store index list but address equal-sized dims (e.g. a square
            # cartesian ``out[arange(N), arange(N)]``): without the position they
            # would share one synthetic thread axis and only the diagonal would
            # be written. A single arange node reused across a load and a store
            # still resolves to one key (one axis), preserving the roundtrip.
            return (tensor_dim, str(tensor_val.shape[tensor_dim]))
        tensor_dim += 1
    return None


def _for_loop_placeholder_dim_key(
    source_node: Node,
    user: Node,
    cg: GenerateAST,
    visited: set[Node],
) -> object | None:
    from ..device_ir import ForLoopGraphInfo

    if (
        not _tracing_ops.is_for_loop_target(user.target)
        or not user.args
        or not isinstance(user.args[0], int)
    ):
        return None
    graph_info = cg.get_graph(user.args[0])
    if not isinstance(graph_info, ForLoopGraphInfo):
        return None
    for placeholder, outer_node in zip(
        graph_info.graph.find_nodes(op="placeholder"),
        graph_info.node_args,
        strict=True,
    ):
        if outer_node is source_node:
            key = cute_free_arange_indexed_dim_key(placeholder, cg, _visited=visited)
            if key is not None:
                return key
    return None


def cute_free_arange_compacted_tile_begin_factor(
    source_node: Node,
    cg: GenerateAST,
) -> tuple[int, int] | None:
    """Detect ``out[tile.begin + hl.arange(block // F)] = compacted_tile``.

    Returns ``(block_id, factor)`` when ``source_node`` is a free ``hl.arange``
    whose only consumer is an ``add(arange, tile.begin)`` that feeds a load/store
    index list, and whose length is the tile's block size divided by a constexpr
    factor ``F`` (i.e. the arange addresses a *compacted* sub-block tile). The
    arange must then resolve to the tile-LOCAL lane ``lane // F`` rather than the
    global ``index_var // F``: the global form already folds the tile's offset in,
    so adding ``tile.begin`` again double-counts it.

    Returns ``None`` (a strict no-op) unless the whole pattern matches, so every
    already-supported arange keeps its existing resolution.
    """
    import torch

    factor = _arange_block_split_factor(source_node)
    if factor is None:
        return None
    block_id, _ = factor

    users = list(source_node.users)
    if len(users) != 1:
        return None
    (add_node,) = users
    if (
        add_node.op != "call_function"
        or add_node.target is not torch.ops.aten.add.Tensor
    ):
        return None

    other = _add_sibling(add_node, source_node)
    if other is None or not _is_tile_begin_node(other, block_id):
        return None
    if not _add_feeds_memory_index(add_node):
        return None
    return factor


def _arange_block_split_factor(source_node: Node) -> tuple[int, int] | None:
    """Return ``(block_id, factor)`` when the arange length is ``block // F``."""
    import sympy
    import torch

    from ..compile_environment import CompileEnvironment

    fake_val = source_node.meta.get("val")
    if not isinstance(fake_val, torch.Tensor) or fake_val.ndim != 1:
        return None
    length = fake_val.shape[0]
    if not isinstance(length, torch.SymInt):
        return None
    expr = length._sympy_()
    if not isinstance(expr, FloorDiv) or len(expr.args) != 2:
        return None
    base, divisor = expr.args
    if not isinstance(base, sympy.Symbol) or not isinstance(divisor, sympy.Integer):
        return None
    factor = int(divisor)
    if factor < 2:
        return None
    block_id = CompileEnvironment.current().get_block_id(base)
    if block_id is None:
        return None
    return block_id, factor


def _add_sibling(add_node: Node, source_node: Node) -> Node | None:
    from torch.fx.node import Node as FxNode

    siblings = [
        arg
        for arg in add_node.args
        if isinstance(arg, FxNode) and arg is not source_node
    ]
    if len(siblings) != 1:
        return None
    return siblings[0]


def _is_tile_begin_node(node: Node, block_id: int) -> bool:
    """True when ``node`` is (a scalar arithmetic derivative of) ``tile.begin``.

    The store base may pre-scale the begin to match a compacted output, e.g.
    ``out[tile.begin // F + arange]``. We unwrap integer ``floordiv``/``mul``/
    ``add`` chains whose tensor operand is the tile's ``tile_begin`` for the same
    block id so both ``tile.begin + arange`` and ``tile.begin // F + arange``
    qualify.
    """
    import operator

    import torch
    from torch.fx.node import Node as FxNode

    from ...language.tile_ops import tile_begin
    from ..compile_environment import CompileEnvironment

    if node.op != "call_function" or not node.args:
        return False

    if node.target is tile_begin:
        tile_arg = node.args[0]
        if not isinstance(tile_arg, FxNode):
            return False
        tile_val = tile_arg.meta.get("val")
        if not isinstance(tile_val, torch.SymInt):
            return False
        return CompileEnvironment.current().get_block_id(tile_val) == block_id

    scalar_arith = {
        torch.ops.aten.floor_divide.default,
        torch.ops.aten.mul.Tensor,
        torch.ops.aten.add.Tensor,
        torch.ops.aten.sub.Tensor,
        operator.floordiv,
        operator.mul,
        operator.add,
        operator.sub,
    }
    if node.target in scalar_arith:
        return any(
            isinstance(arg, FxNode) and _is_tile_begin_node(arg, block_id)
            for arg in node.args
        )
    return False


def _add_feeds_memory_index(add_node: Node) -> bool:
    from ...language import memory_ops

    for user in add_node.users:
        if (
            user.op == "call_function"
            and user.target in (memory_ops.load, memory_ops.store)
            and len(user.args) >= 2
            and isinstance(user.args[1], (list, tuple))
            and any(entry is add_node for entry in user.args[1])
        ):
            return True
    return False


# Index-shape dims that are not an arange lane: a size-one dim, or any other
# axis (a tile, a slice, a gather).
_ONE = "one"
_AXIS = "axis"

_LANE_PASSTHROUGH_TARGETS = frozenset(
    {
        _tracing_ops._new_var,
        torch.ops.aten._to_copy.default,
        torch.ops.aten.clone.default,
        torch.ops.aten.detach.default,
    }
)

_FILL_TARGETS = frozenset({creation_ops.full, torch.ops.aten.full.default})


def _is_fill_off_every_tile(node: Node, dim: int) -> bool:
    """Whether ``node`` is a fill (``hl.zeros``, ``hl.full``) whose dim
    ``dim`` runs along no tile: its size there holds no tile's block size.
    A fill sized by a tile (``hl.zeros([tile])``) stands on that tile's
    thread axis as any value of the tile does.
    """
    if node.target not in _FILL_TARGETS:
        return False
    size = node.meta["val"].shape[dim]
    if not isinstance(size, torch.SymInt):
        return True
    expr = _symint_expr(size)
    env = CompileEnvironment.current()
    return expr is not None and not any(
        env.get_block_id(symbol) is not None for symbol in expr.free_symbols
    )


def _is_elementwise(target: object) -> bool:
    """The ops PyTorch tags as pointwise, but for the seeded random ones and
    those that write into an operand: each element of the result is computed
    from the operands' elements at that place."""
    return (
        isinstance(target, torch._ops.OpOverload)
        and torch.Tag.pointwise in target.tags
        and torch.Tag.nondeterministic_seeded not in target.tags
        and not target._schema.is_mutable
    )


def _is_made_of_fills_off_every_tile(operand: Node, dim: int) -> bool:
    """Whether ``operand`` is made of fills off every tile along its dim
    ``dim`` (counted from the right): such a fill itself, or a pointwise op
    whose tensor operands with elements of their own along the dim are all
    made of them (``hl.zeros([3]) + hl.full([3], 2.0)``).

    Such a value holds one element along the dim on every thread and brings
    no coordinate of its own, so an arange dim that meets it in a pointwise
    op keeps its lane.  A variable is not followed to the value it was made
    of: a loop may have assigned it another.  The walk looks at each node
    once.
    """
    env = CompileEnvironment.current()
    pending = [operand]
    seen: set[Node] = set()
    while pending:
        node = pending.pop()
        if node in seen or _is_fill_off_every_tile(node, dim):
            continue
        seen.add(node)
        if not _is_elementwise(node.target):
            return False
        pending.extend(
            arg
            for arg in node.all_input_nodes
            if isinstance(arg.meta.get("val"), torch.Tensor)
            and arg.meta["val"].ndim >= -dim
            and not env.known_equal(arg.meta["val"].shape[dim], 1)
        )
    return True


class FreeArangeLanes:
    """Positional lane classes of the ``hl.arange`` dims of a kernel's values.

    Helion values are positional: a store writes element ``j`` of its value at
    the ``j``-th coordinate of its index, a load's value dims follow its index
    dims, and pointwise operands meet at equal positions counted from the
    right.  A free arange (bound to no tile axis) gets a synthetic thread
    axis, so every arange dim that meets another (a load's index dim carried
    to a store's index, two loaded values added, a permute in between) must
    take the same axis whatever its start and step, and two dims of one value
    distinct axes.  This unions the dims that meet through the ops it models
    (pointwise ops, ``[:, None]``-style subscripts, permute, unsqueeze, expand,
    loads and stores with one-dimensional arange indexes).  A fill that an
    arange dim meets in a pointwise op (``hl.zeros([3]) + src[hl.arange(3)]``),
    or a value computed from fills, is no dim of its own unless a tile sizes
    it.  An arange-derived value
    reaching any other op, or meeting any other value's dim, leaves the kernel
    unmodeled: ``root`` is then ``None`` and callers keep their size-based
    keys.
    """

    def __init__(self, graphs: Iterable[GraphInfo]) -> None:
        self._parent: dict[_Slot, _Slot] = {}
        self._derived: set[Node] = set()
        self._store_lanes: list[list[_Slot]] = []
        self.complete = all(self._visit_graph(info.graph) for info in graphs)
        # Two dims of one value or one access in a single class need two lane
        # coordinates of one axis: ``r1``/``r2`` merged by ``a[r1] + a[r2]``
        # and then indexing as a cartesian pair (``x[p[r1], q[r2]]``), or one
        # arange gathering two dims (``x[p[r], q[r]]``).  The classes cannot
        # lower it, and the size-based keys get the merged statement wrong.
        self.shares_lane = self.complete and any(
            len({self._find(slot) for slot in slots}) != len(slots)
            for slots in self._lane_groups()
        )

    def root(self, node: Node) -> _Slot | None:
        """The class of the last dim of ``node`` (an iota or a value of one)."""
        slot = (node, -1)
        if not self.complete or slot not in self._parent:
            return None
        if self.shares_lane:
            raise exc.BackendUnsupported(
                "cute",
                "two dims of one value or load/store share a free hl.arange "
                "lane; the SIMT lowering addresses one lane coordinate per "
                "thread axis",
            )
        return self._find(slot)

    def _lane_groups(self) -> Iterator[list[_Slot]]:
        """The arange lanes of each derived value and of each store's index."""
        for node in self._derived:
            value = node.meta.get("val")
            if isinstance(value, torch.Tensor):
                yield [
                    (node, -i)
                    for i in range(1, value.ndim + 1)
                    if self._is_lane((node, -i))
                ]
        yield from self._store_lanes

    def _find(self, slot: _Slot) -> _Slot:
        parent = self._parent.setdefault(slot, slot)
        while parent != slot:
            grandparent = self._parent[parent]
            self._parent[slot] = grandparent
            slot, parent = parent, grandparent
        return slot

    def _union(self, a: _Slot, b: _Slot) -> None:
        self._parent[self._find(a)] = self._find(b)

    def _is_lane(self, slot: _Slot) -> bool:
        return slot in self._parent

    def _visit_graph(self, graph: torch.fx.Graph) -> bool:
        for node in graph.nodes:
            if node.op == "output":
                if any(arg in self._derived for arg in node.all_input_nodes):
                    return False
                continue
            if node.op != "call_function":
                continue
            if node.target is torch.ops.prims.iota.default:
                self._find((node, -1))
                self._derived.add(node)
                continue
            if not any(arg in self._derived for arg in node.all_input_nodes):
                continue
            if not self._visit(node):
                return False
        return True

    def _visit(self, node: Node) -> bool:
        target = node.target
        if target is memory_ops.load:
            return self._visit_load(node)
        if target is memory_ops.store:
            return self._visit_store(node)
        value = node.meta.get("val")
        if not isinstance(value, torch.Tensor):
            return False
        self._derived.add(node)
        if target in _LANE_PASSTHROUGH_TARGETS or (
            isinstance(target, torch._ops.OpOverload)
            and torch.Tag.pointwise in target.tags
        ):
            return self._visit_pointwise(node, value)
        source = node.args[0]
        if not isinstance(source, Node):
            return False
        source_value = source.meta.get("val")
        if not isinstance(source_value, torch.Tensor):
            return False
        pairs = _view_axes(node, source_value, value)
        if pairs is None:
            return False
        for source_dim, output_dim in pairs:
            source_slot = (source, source_dim - source_value.ndim)
            if self._is_lane(source_slot):
                self._union((node, output_dim - value.ndim), source_slot)
        return True

    def _visit_pointwise(self, node: Node, value: torch.Tensor) -> bool:
        env = CompileEnvironment.current()
        operands = [
            arg
            for arg in node.all_input_nodes
            if isinstance(arg.meta.get("val"), torch.Tensor)
        ]
        for i in range(1, value.ndim + 1):
            # The operands with elements of their own along the dim: not one
            # of size one, and not one made of fills off every tile, which a
            # lane meets as it meets a number.
            slots = [
                (operand, -i)
                for operand in operands
                if operand.meta["val"].ndim >= i
                and not env.known_equal(operand.meta["val"].shape[-i], 1)
                and not _is_made_of_fills_off_every_tile(operand, -i)
            ]
            lanes = [slot for slot in slots if self._is_lane(slot)]
            if not lanes:
                continue
            if len(lanes) != len(slots):
                # An arange dim meeting a tile axis: not a synthetic lane.
                return False
            for slot in lanes:
                self._union((node, -i), slot)
        return True

    def _index_dims(self, index: object) -> list[_Slot | str] | None:
        """The dims of the shape a load at ``index`` produces, as ``compute_shape``.

        An arange-derived index entry contributes its lane; ``None`` when an
        arange-derived entry is not one-dimensional, or when tensor indexers of
        more dims broadcast together (one-dimensional ones form a cartesian
        product, one dim each in order, as without broadcasting).
        """
        if not isinstance(index, (list, tuple)):
            return None
        env = CompileEnvironment.current()
        values = [
            entry.meta.get("val") if isinstance(entry, Node) else entry
            for entry in index
        ]
        if (
            any(isinstance(entry, Node) and entry in self._derived for entry in index)
            and env.should_broadcast_tensor_indexers(values)
            and any(
                isinstance(value, torch.Tensor) and value.ndim != 1 for value in values
            )
        ):
            return None
        dims: list[_Slot | str] = []
        for entry, value in zip(index, values, strict=True):
            if value is None:
                dims.append(_ONE)
            elif isinstance(value, torch.SymInt):
                symbol = _symint_expr(value)
                origin = (
                    HostFunction.current().expr_to_origin.get(symbol)
                    if isinstance(symbol, sympy.Symbol)
                    else None
                )
                if origin is not None and isinstance(origin.origin, BlockSizeOrigin):
                    dims.append(_AXIS)
            elif isinstance(value, slice):
                dims.append(_AXIS)
            elif isinstance(value, torch.Tensor):
                if not (isinstance(entry, Node) and entry in self._derived):
                    dims.extend([_AXIS] * len(env.tensor_indexer_dims(value)))
                elif value.ndim == 1 and self._is_lane((entry, -1)):
                    dims.append((entry, -1))
                else:
                    return None
            elif not isinstance(value, int):
                return None
        return dims

    def _align(self, operand: object, dims: list[_Slot | str]) -> bool:
        """Union the dims of ``operand`` with ``dims``, aligned from the right."""
        if not isinstance(operand, Node):
            return True
        value = operand.meta.get("val")
        if not isinstance(value, torch.Tensor):
            return True
        if value.ndim > len(dims):
            return False
        env = CompileEnvironment.current()
        for i in range(1, value.ndim + 1):
            if env.known_equal(value.shape[-i], 1):
                continue
            slot = (operand, -i)
            dim = dims[-i]
            if isinstance(dim, tuple) and self._is_lane(slot):
                self._union(slot, dim)
            elif isinstance(dim, tuple) or self._is_lane(slot):
                return False
        return True

    def _visit_load(self, node: Node) -> bool:
        if not isinstance(node.args[0], Node):
            return False
        dims = self._index_dims(node.args[1])
        value = node.meta.get("val")
        if dims is None or not isinstance(value, torch.Tensor):
            return False
        if len(dims) != value.ndim:
            return False
        for output_dim, dim in enumerate(dims):
            if isinstance(dim, tuple):
                self._union((node, output_dim - value.ndim), dim)
        self._derived.add(node)
        return len(node.args) < 3 or self._align(node.args[2], dims)

    def _visit_store(self, node: Node) -> bool:
        if not isinstance(node.args[0], Node):
            return False
        dims = self._index_dims(node.args[1])
        if dims is None:
            return False
        self._store_lanes.append([dim for dim in dims if isinstance(dim, tuple)])
        return all(self._align(operand, dims) for operand in node.args[2:4])


def cute_free_arange_lanes(cg: GenerateAST) -> FreeArangeLanes:
    """The kernel's :class:`FreeArangeLanes`, built on first use."""
    state = cute_codegen_state(cg)
    if state.free_arange_lanes is None:
        state.free_arange_lanes = FreeArangeLanes(cg.codegen_graphs)
    return state.free_arange_lanes


def cute_arange_index_source(
    node: object, memo: dict[Node, Node | None] | None = None
) -> Node | None:
    """The ``hl.arange`` iota that index ``node`` is computed lane-wise from.

    Pointwise ops on a range (``cols * 2 + 1``) keep its lanes, and so does a
    view of it in its own shape (``LANE_PRESERVING_OPS``), as
    ``_padded_iota_dims`` follows them for Triton and the roller.  ``memo``
    holds the sources of the nodes one walk has met, which it would otherwise
    walk once per path (``_arange_index_source_once``).
    """
    if not isinstance(node, Node):
        return None
    if node.target is torch.ops.prims.iota.default:
        return node
    if memo is None:
        memo = {}
    value = node.meta.get("val")
    if (
        not isinstance(value, torch.Tensor)
        or value.ndim != 1
        or not isinstance(node.target, torch._ops.OpOverload)
        or (
            torch.Tag.pointwise not in node.target.tags
            and node.target not in LANE_PRESERVING_OPS
        )
    ):
        return None
    sources = {
        _arange_index_source_once(arg, memo)
        for arg in node.all_input_nodes
        if isinstance(arg_value := arg.meta.get("val"), torch.Tensor) and arg_value.ndim
    }
    if len(sources) != 1 or (source := sources.pop()) is None:
        return None
    source_value = source.meta.get("val")
    if not isinstance(
        source_value, torch.Tensor
    ) or not CompileEnvironment.current().known_equal(
        source_value.size(0), value.size(0)
    ):
        return None
    return source


def _arange_index_source_once(node: Node, memo: dict[Node, Node | None]) -> Node | None:
    """``cute_arange_index_source`` of a node one walk reaches, computed once:
    a value read along several paths (``row + row * 0.5``) would otherwise be
    walked once per path."""
    if node not in memo:
        memo[node] = cute_arange_index_source(node, memo)
    return memo[node]


# Memory ops whose ``args[1]`` subscript ``_cute_combined_mask`` bounds.
_INDEXED_MEMORY_OPS = frozenset({memory_ops.load, memory_ops.store, *ATOMIC_OPS})


def _padded_range_uses(node: Node, length: int) -> tuple[bool, bool, bool]:
    """``(escapes, reduced, untraced)`` for the padded range ``node`` of
    ``length``.

    The walk follows the values that carry the range's lanes (a dim of the
    range's length or of its padded size) from the range: ``escapes`` when one
    reaches a loop or branch body, which reads it through a placeholder past
    which neither the masks of ``padded_range_blocks`` nor
    ``cute_padded_range_length`` trace it back to the range, or the graph's
    output; ``reduced`` when one feeds a value without those lanes, a
    reduction over them.  The walk stops there: a reduced scalar needs no mask
    wherever it goes (a loop-carried accumulator, an inner loop's operand).
    ``untraced`` when a load, store or atomic indexes by one that
    ``cute_arange_index_source`` does not trace back to the range, so its
    address mask would lack the range's length.
    """
    padded = next_power_of_2(length)
    env = CompileEnvironment.current()

    def carries_lanes(value: torch.Tensor) -> bool:
        return any(
            env.known_equal(size, length) or env.known_equal(size, padded)
            for size in value.size()
        )

    escapes = reduced = False
    seen: set[Node] = set()
    stack = list(node.users)
    while stack:
        user = stack.pop()
        if user in seen:
            continue
        seen.add(user)
        if (
            user.op == "output"
            or _tracing_ops.is_for_loop_target(user.target)
            or user.target
            in (_tracing_ops._if, _tracing_ops._while_loop, _tracing_ops._phi)
        ):
            escapes = True
            continue
        value = user.meta.get("val")
        tensors = [
            item
            for item in (value if isinstance(value, (list, tuple)) else (value,))
            if isinstance(item, torch.Tensor)
        ]
        if tensors and not any(carries_lanes(tensor) for tensor in tensors):
            reduced = True
            continue
        stack.extend(user.users)
    sources: dict[Node, Node | None] = {}
    untraced = any(
        isinstance(index := user.args[1], (list, tuple))
        and any(
            isinstance(item, Node)
            and (item is node or item in seen)
            and cute_arange_index_source(item, sources) is not node
            for item in index
        )
        for user in seen
        if user.target in _INDEXED_MEMORY_OPS
    )
    return escapes, reduced, untraced


def cute_padded_range_reduction_block(
    cg: GenerateAST, source_node: Node, length: int | None
) -> int | None:
    """The persistent reduction dim whose lanes the range ``source_node`` of
    ``length`` takes.

    ``hl.arange(200)`` of a static extent that is not a power of two runs over
    256 lanes, and a load over it, ``hl.load(x, [i, hl.arange(200)])`` in a
    grid kernel, has the padded size 256, so a reduction over the load runs on
    the lanes of a reduction dim of 256 that the range does not name.  The
    range takes that dim's lanes, as Triton's ``tl.arange(0, 256)`` shares the
    reduction's: a synthetic lane loop of its own would wrap the reduction,
    which would then reduce 256 copies of one element each iteration.  The
    loads and stores over the range mask the lanes past its length
    (``CuteCodegenState.padded_range_blocks``), and so do the reductions of
    values computed from them (``cute_padded_range_length``).  The roller
    keeps such a dim persistent (``ReductionRoller.reads_padded_range``); a
    rolled one has no lanes outside its loop for a range that only meets it in
    a store.  A range whose lanes reach a loop or branch body
    (``_padded_range_uses``) is refused, as is a reduction of its lanes over a
    rolled dim: the lowering without the reduction's lanes would run the range
    on a lane loop of its own around the reduction.  So is one that a load or
    store indexes by in a form the masks cannot trace back to it, which keeps
    the lowering without the reduction's lanes when nothing reduces it.
    """
    if not isinstance(length, int) or length <= 1 or length == next_power_of_2(length):
        return None
    # A static extent resolves to the reduction dim of that size, if any.
    block_id = CompileEnvironment.current().resolve_block_id(next_power_of_2(length))
    if block_id is None:
        return None
    from ..reduction_strategy import PersistentReductionStrategy

    strategy = cg.device_function.tile_strategy.block_id_to_strategy.get((block_id,))
    if strategy is None:
        # No reduction over the dim is lowered in this function (it is the
        # dim of another root's reduction of that size): nothing here runs on
        # its lanes.
        return None
    escapes, reduced, untraced = _padded_range_uses(source_node, length)
    if (
        not escapes
        and not untraced
        and isinstance(strategy, PersistentReductionStrategy)
    ):
        return block_id
    # The lowering without the reduction's lanes runs the range on a synthetic
    # lane loop around the whole body, and a reduction over its padded size
    # inside that loop reduces one element per lane pass: whether the lanes
    # that reach a loop or branch body (or come out of one) feed it cannot be
    # traced past the placeholder.
    if escapes:
        cause = "its padded lanes reach a loop or branch body"
    elif reduced and untraced:
        cause = (
            "a load or store indexes by it in a form the length mask cannot "
            "trace back to it (an offset of a loaded index could leave the row)"
        )
    elif reduced:
        cause = "its lanes are reduced over a rolled dim of its padded size"
    else:
        return None
    raise exc.BackendUnsupported(
        "cute",
        f"an hl.arange of {length} in a kernel that reduces over its padded "
        f"size {next_power_of_2(length)}: {cause}",
    )


def _pads_to(iota: Node, size: object) -> bool:
    """Whether the range ``iota`` has a static length ``size`` pads."""
    length = iota.meta["val"].size(0)
    return (
        isinstance(length, int)
        and isinstance(size, int)
        and length != size
        and next_power_of_2(length) == size
    )


def cute_padded_range_length(
    cg: GenerateAST,
    reduction: Node,
    block_id: int,
    inputs: list[Node] | None = None,
) -> int | None:
    """The length of the padded range on the lanes of ``block_id``
    (``cute_padded_range_reduction_block``) whose values ``reduction`` reads
    (only through ``inputs``, when given), or None.

    The reduction runs over all of the dim's lanes, and an op between the
    masked load and the reduction can make the lanes past the range's length
    nonzero (``(v * 2 + 1).sum()``, an ``amax`` of negative values), so
    ``CutePersistentReductionEmitter`` masks them.  The walk follows the
    values on the dim's lanes back from the reduction to a load or store over
    the range: a range reduced away before (``hl.arange(200).sum()`` scaling
    a row) does not reach the lanes, nor does one indexing a load along
    another dim (``x[tile, rows, :].amax(-1)``, ``load_index_axes``).  A range
    of the dim's padded size that runs on other lanes, those of a reduction
    dim of its own length (``cols.sum()`` beside
    ``hl.load(x, [i, cols]).sum(-1)``) or a synthetic axis, is refused: the
    dim's lanes would reduce copies of one element.
    """
    bound = cute_codegen_state(cg).padded_range_blocks
    env = CompileEnvironment.current()
    size = env.block_sizes[block_id].size

    def on_lanes(value: Node) -> bool:
        val = value.meta.get("val")
        return isinstance(val, torch.Tensor) and any(
            env.resolve_block_id(size) == block_id for size in val.size()
        )

    def indexes_lanes(load: Node, axes: dict[int, list[int | None]], arg: Node) -> bool:
        # Whether ``arg`` indexes ``load`` along a dim on the lanes.
        val = load.meta["val"]
        index = load.args[1]
        assert isinstance(index, (list, tuple))
        return any(
            axis is not None and env.resolve_block_id(val.size(axis)) == block_id
            for position, item in enumerate(index)
            if item is arg
            for axis in axes.get(position, [None])
        )

    lengths: set[int] = set()
    seen: set[Node] = set()
    sources: dict[Node, Node | None] = {}
    stack = [
        arg
        for arg in (reduction.all_input_nodes if inputs is None else inputs)
        if on_lanes(arg)
    ]
    while stack:
        value = stack.pop()
        if value in seen:
            continue
        seen.add(value)
        axes = load_index_axes(value) if value.target is memory_ops.load else None
        for arg in value.all_input_nodes:
            iota = _arange_index_source_once(arg, sources)
            if (
                iota is not None
                and axes is not None
                and not indexes_lanes(value, axes, arg)
            ):
                continue
            if iota is not None and bound.get(iota) == block_id:
                lengths.add(iota.meta["val"].size(0))
            elif iota is not None and _pads_to(iota, size):
                raise exc.BackendUnsupported(
                    "cute",
                    "a reduction over the padded lanes of an hl.arange that does "
                    "not run on the reduction's lanes",
                )
            elif on_lanes(arg):
                stack.append(arg)
    if len(lengths) > 1:
        raise exc.BackendUnsupported(
            "cute", "a reduction of the lanes of padded ranges of different lengths"
        )
    return lengths.pop() if lengths else None

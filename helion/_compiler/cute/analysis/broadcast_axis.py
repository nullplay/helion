"""Prove replication along a reduction axis without assigning data ownership."""

from __future__ import annotations

import operator

import torch
from torch.fx import Node
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.fx.experimental.symbolic_shapes import sym_eq

from ....language._tracing_ops import _mask_to
from ....language._tracing_ops import _phi
from ....language.creation_ops import full
from ....language.view_ops import subscript
from ...indexing_strategy import _captured_value
from ...indexing_strategy import _is_control
from ...indexing_strategy import _merged_source
from ...utils import is_full_slice


def explicitly_replicated_axis(node: Node, dim: int) -> bool:
    """Whether ``dim`` comes from a singleton expansion or a scalar fill.

    Copies, permutations, slices, pointwise operations and singleton-only
    views can preserve the proof. Follow captures and control-flow results
    to their sources: both sides of a merge must agree, including the
    initial value and the update for a loop carry. A reshape of distributed
    source axes is not a replication proof, nor is an unrelated reduction of
    the same size.
    """

    # Every dependency must hold. Check each once, including both the
    # initial value and update of a loop carry. Revisiting the carry from
    # its update uses the induction hypothesis; a single varying operand
    # anywhere in the cycle still disproves replication.
    seen: set[tuple[Node, int]] = set()
    worklist = [(node, dim)]
    while worklist:
        key = worklist.pop()
        if key in seen:
            continue
        seen.add(key)
        result = _replicated_axis(*key)
        if result is False:
            return False
        if result is not True:
            worklist.extend(result)
    return True


def _replicated_axis(node: Node, dim: int) -> bool | tuple[tuple[Node, int], ...]:
    """A terminal proof result or the predecessor proofs it requires."""
    value = node.meta.get("val")
    if not isinstance(value, torch.Tensor) or value.ndim == 0:
        return False
    dim %= value.ndim
    if (capture := _captured_value(node)) is not None:
        initial, update = capture
        if update is None:
            return ((initial, dim),)
        if not isinstance(update, Node):
            return False
        return ((initial, dim), (update, dim))
    if node.op != "call_function":
        return False
    if node.target is _phi:
        left, right = node.args
        if not isinstance(left, Node) or not isinstance(right, Node):
            return False
        return ((left, dim), (right, dim))
    if node.target is operator.getitem and _is_control(node.args[0]):
        result = _merged_source(node)
        return ((result, dim),) if isinstance(result, Node) else False
    if node.target in (torch.ops.aten.full.default, full):
        # full([i, 8], x[0]) emits one scalar load, just as a literal fill
        # emits one constant. Neither indexes the eight copies.
        return True
    if not node.args or not isinstance(node.args[0], Node):
        return False
    source = node.args[0]
    source_value = source.meta.get("val")
    if not isinstance(source_value, torch.Tensor):
        return False
    if node.target in (
        _mask_to,
        torch.ops.aten.alias.default,
        # Copies of one value are the same in another order, and in part.
        torch.ops.prims.rev.default,
        torch.ops.aten.slice.Tensor,
    ):
        return ((source, dim),)
    # No check of a shape below may guard on the size a tile was traced with.
    # ``==`` on [64] and [tile, 64] can specialize the tile to 64. The next
    # render can then emit rows of 64 for a launch that strides 128.
    if node.target is torch.ops.aten.view.dtype:
        if not statically_known_true(sym_eq(value.shape, source_value.shape)):
            return False
        return ((source, dim),)
    if node.target is torch.ops.aten.select.int:
        selected = node.args[1]
        if not isinstance(selected, int):
            return False
        return ((source, dim + (dim >= selected % source_value.ndim)),)
    # A permutation moves the broadcast dim, not the scalar it holds.
    # expand(m, 8).permute(1, 0).sum(0) still needs eight lanes per m.
    if node.target is torch.ops.aten.permute.default:
        order = node.args[1]
        if not isinstance(order, (list, tuple)):
            return False
        axis = order[dim]
        if not isinstance(axis, int):
            return False
        return ((source, axis % value.ndim),)
    if node.target is torch.ops.aten.transpose.int:
        left, right = node.args[1:]
        if not isinstance(left, int) or not isinstance(right, int):
            return False
        left, right = left % value.ndim, right % value.ndim
        return ((source, {left: right, right: left}.get(dim, dim)),)
    if node.target is torch.ops.aten.t.default:
        return ((source, value.ndim - 1 - dim),)
    if node.target is subscript:
        indices = node.args[1]
        if not isinstance(indices, (list, tuple)) or not all(
            index is None or is_full_slice(index) for index in indices
        ):
            return False
        source_dim = 0
        for output_dim, index in enumerate(indices):
            if output_dim == dim:
                return ((source, source_dim),) if index is not None else False
            source_dim += index is not None
        return False
    if node.target is torch.ops.aten.expand.default:
        source_dim = dim - (value.ndim - source_value.ndim)
        if source_dim < 0 or statically_known_true(source_value.shape[source_dim] == 1):
            return True
        if not statically_known_true(
            source_value.shape[source_dim] == value.shape[dim]
        ):
            return False
        return ((source, source_dim),)
    if node.target in (
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten._unsafe_view.default,
        torch.ops.aten.unsqueeze.default,
        torch.ops.aten.squeeze.default,
        torch.ops.aten.squeeze.dim,
        torch.ops.aten.squeeze.dims,
    ):
        source_axes = [
            i
            for i, size in enumerate(source_value.shape)
            if not statically_known_true(size == 1)
        ]
        output_axes = [
            i
            for i, size in enumerate(value.shape)
            if not statically_known_true(size == 1)
        ]
        if dim not in output_axes or not statically_known_true(
            sym_eq(
                [source_value.shape[i] for i in source_axes],
                [value.shape[i] for i in output_axes],
            )
        ):
            return False
        return ((source, source_axes[output_axes.index(dim)]),)
    if not isinstance(node.target, torch._ops.OpOverload) or (
        torch.Tag.pointwise not in node.target.tags
    ):
        return False
    # In x[:, None].expand(m, 8) + y[:, None], the add broadcasts y
    # implicitly. Neither load indexes the eight lanes, but the generated
    # warp_reduction_sum(..., threads_in_group=8) still consumes all eight.
    inputs: list[tuple[Node, int]] = []
    for arg in node.all_input_nodes:
        tensor = arg.meta.get("val")
        if not isinstance(tensor, torch.Tensor):
            continue
        axis = dim - (value.ndim - tensor.ndim)
        if axis < 0 or statically_known_true(tensor.shape[axis] == 1):
            continue
        if not statically_known_true(tensor.shape[axis] == value.shape[dim]):
            return False
        inputs.append((arg, axis))
    return tuple(inputs) if inputs else False

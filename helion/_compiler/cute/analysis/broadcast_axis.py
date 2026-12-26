"""Prove replication along a reduction axis without assigning data ownership."""

from __future__ import annotations

import torch
from torch.fx import Node

from ....language._tracing_ops import _mask_to
from ....language._tracing_ops import _new_var
from ....language.creation_ops import full
from ....language.view_ops import subscript
from ...utils import is_full_slice


def explicitly_replicated_axis(node: Node, dim: int) -> bool:
    """Whether ``dim`` comes from a singleton expansion or a scalar fill.

    Copies, permutations, pointwise operations and singleton-only views can
    preserve the proof. A reshape of distributed source axes is not a
    replication proof, nor is an unrelated reduction with the same size.
    """

    # Postorder over the FX DAG keeps both work and Python stack depth bounded.
    # Shared predecessors are proved once per axis.
    root = (node, dim)
    proofs: dict[tuple[Node, int], bool] = {}
    dependencies: dict[tuple[Node, int], tuple[tuple[Node, int], ...]] = {}
    worklist = [(root, False)]
    while worklist:
        key, finish = worklist.pop()
        if key in proofs:
            continue
        if finish:
            proofs[key] = all(proofs[source] for source in dependencies.pop(key))
            continue
        result = _replicated_axis(*key)
        if isinstance(result, bool):
            proofs[key] = result
            continue
        dependencies[key] = result
        worklist.append((key, True))
        worklist.extend((source, False) for source in result if source not in proofs)
    return proofs[root]


def _replicated_axis(node: Node, dim: int) -> bool | tuple[tuple[Node, int], ...]:
    """A terminal proof result or the predecessor proofs it requires."""
    value = node.meta.get("val")
    if (
        not isinstance(value, torch.Tensor)
        or value.ndim == 0
        or node.op != "call_function"
    ):
        return False
    dim %= value.ndim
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
    if node.target in (_mask_to, _new_var):
        return ((source, dim),)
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
        if source_dim < 0 or source_value.shape[source_dim] == 1:
            return True
        if source_value.shape[source_dim] != value.shape[dim]:
            return False
        return ((source, source_dim),)
    if node.target in (
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten.unsqueeze.default,
        torch.ops.aten.squeeze.dim,
    ):
        source_axes = [i for i, size in enumerate(source_value.shape) if size != 1]
        output_axes = [i for i, size in enumerate(value.shape) if size != 1]
        if dim not in output_axes or [source_value.shape[i] for i in source_axes] != [
            value.shape[i] for i in output_axes
        ]:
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
        if axis < 0 or tensor.shape[axis] == 1:
            continue
        if tensor.shape[axis] != value.shape[dim]:
            return False
        inputs.append((arg, axis))
    return tuple(inputs) if inputs else False

"""Collect consecutive, single-use select_scatter writes before fusion.

A stack built one slice at a time lowers to a chain of pointwise selects.
GraphLowering realizes prefixes to limit the number of reads per expression;
a long enough stack exceeds max_fusion_size even with no other consumer:

    for z, y, x in hl.tile([n, h, w]):
        scratch[z, y, x] = torch.where(z.index == k, a[y, x], ...)
    for z, y, x in hl.tile([n, h, w]):
        out[z, y, x] = torch.where(z.index == k+1, b[y, x], scratch[z,y,x])

Keep the ordinary prefix lowerings. At the end of a complete private stack,
lower its pointwise expression iteratively, so it cannot overflow the Python
stack, and leave the old prefixes dead. The scheduler sees a single producer
for any pointwise epilogue without changing fusion limits.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING
from typing import Any
import weakref

import sympy
import torch
from torch._inductor import config
from torch._inductor import ir
from torch._inductor.virtualized import V
from torch._inductor.virtualized import ops

from ..support import joins_loops
from .transposed_pads import _writes_between
from .transposed_pads import _written

if TYPE_CHECKING:
    from collections.abc import Callable

SELECT_SCATTER = torch.ops.aten.select_scatter.default


@dataclasses.dataclass
class _Stack:
    start: torch.fx.Node
    axis: int
    writers: dict[int, ir.TensorBox] = dataclasses.field(default_factory=dict)


_PENDING: weakref.WeakKeyDictionary[object, dict[torch.fx.Node, _Stack]] = (
    weakref.WeakKeyDictionary()
)


def _collect(x: ir.TensorBox, src: ir.TensorBox, dim: int, index: int) -> object:
    node = V.graph.current_node
    device = x.get_device()
    if (
        config.cuda_backend != "helion"
        or not joins_loops()
        or device is None
        or device.type != "cuda"
        or not isinstance(node, torch.fx.Node)
        or node.target != SELECT_SCATTER
        or type(dim) is not int
        or type(index) is not int
        or x.get_dtype() != src.get_dtype()
    ):
        return None
    sizes = list(x.get_size())
    if not -len(sizes) <= dim < len(sizes) or not all(
        isinstance(s, (sympy.Integer, int)) and s > 0 for s in sizes
    ):
        return None
    dim %= len(sizes)
    count = int(sizes[dim])
    if (
        count <= max(config.max_pointwise_cat_inputs, config.max_fusion_size)
        or len(sizes) < 2
        or count > 2**31
        or not -count <= index < count
        or list(src.get_size()) != sizes[:dim] + sizes[dim + 1 :]
    ):
        return None
    pending = _PENDING.setdefault(V.graph, {})
    group = pending.pop(node, None)
    if group is None:
        base = node.args[0]
        if (
            not isinstance(base, torch.fx.Node)
            or base.target != torch.ops.aten.full.default
        ):
            return None
        group = _Stack(node, dim)
    index %= count
    if dim != group.axis or index in group.writers:
        return None
    group.writers[index] = src
    if len(group.writers) < count:
        if len(node.users) == 1:
            user = next(iter(node.users))
            if user.target == SELECT_SCATTER and user.args[0] is node:
                pending[user] = group
        return None
    if _writes_between(group.start, node) or _written(
        name for value in group.writers.values() for name in value.get_read_names()
    ):
        return None
    loaders = [group.writers[i].make_loader() for i in range(count)]
    dtype = x.get_dtype()

    def inner_fn(idx: list[sympy.Expr]) -> object:
        other = [*idx[:dim], *idx[dim + 1 :]]
        which = ops.index_expr(idx[dim], torch.int32)
        acc = ops.constant(0, dtype)
        for i, load in enumerate(loaders):
            acc = ops.where(
                ops.eq(which, ops.index_expr(sympy.Integer(i), torch.int32)),
                load(other),
                acc,
            )
        return acc

    return ir.Pointwise.create(
        device=device, dtype=dtype, ranges=sizes, inner_fn=inner_fn
    )


def lowering_of_select_scatter(
    replaced: Callable[..., Any] | None,
) -> Callable[..., Any]:
    def lowering(x: ir.TensorBox, src: ir.TensorBox, dim: int, index: int) -> object:
        out = replaced(x, src, dim, index) if replaced is not None else None
        return _collect(x, src, dim, index) if out is None else out

    return lowering

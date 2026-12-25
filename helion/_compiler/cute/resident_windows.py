"""The window of a tensor that the features of a resident row read.

A row of a resident reduction (``resident_reductions``) is staged as one
contiguous copy when its features are contiguous.  A load at another function
of the feature reads no contiguous row, but often the most part of one: the 62
leading elements of each run of 64 (a padded buffer that a view flattens,
``x[64 * (r // 62) + r % 62 + pitch * row]``), or a row reversed or permuted.
``feature_window`` splits such an offset into a part of the row and
a part of the feature, and evaluates the second for every feature: the stage
then holds the window from its least to its greatest value, and each load
reads its element there.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import operator
from typing import TYPE_CHECKING

from ._ast_pass_utils import call_path_str
from .affine_vector_io import _PYTHON_MOD
from .persistent_branch_vec import _pointer_integer_affine_form

if TYPE_CHECKING:
    from collections.abc import Mapping

# A window is staged when the features read at least this share of it, one
# in ``_WINDOW_SPARSITY`` elements.
_WINDOW_SPARSITY = 2
# The elements of a 16-byte copy of the narrowest dtype staged, which a
# window's start and length are whole multiples of.
_WINDOW_GRAIN = 8


@dataclasses.dataclass(frozen=True)
class FeatureWindow:
    """Elements ``base + first`` to ``base + first + count`` of a tensor, of
    which feature ``r`` reads the one at ``position``."""

    base: str
    first: int
    count: int
    # An expression of the feature index, relative to the window's start.
    position: str


def feature_window(
    offset: ast.expr,
    index_name: str,
    features: int,
    tensor_strides: Mapping[tuple[str, int], int],
) -> FeatureWindow | None:
    """The window of a load at ``offset``, or ``None`` where the features'
    part of it depends on the row, is no known integer function, or reads
    too little of its window."""
    base: list[str] = []
    feature: list[str] = []

    def constant(node: ast.expr) -> int | None:
        form = _pointer_integer_affine_form(node, index_name, tensor_strides, set(), "")
        return form[2] if form is not None and form[:2] == (0, {}) else None

    def names(node: ast.expr) -> set[str]:
        return {child.id for child in ast.walk(node) if isinstance(child, ast.Name)}

    def scaled(node: ast.expr, scale: int) -> str:
        term = f"({ast.unparse(node)})"
        return term if scale == 1 else f"{scale} * {term}"

    def split(node: ast.expr, scale: int) -> bool:
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            sign = 1 if isinstance(node.op, ast.Add) else -1
            return split(node.left, scale) and split(node.right, sign * scale)
        if (
            isinstance(node, ast.Call)
            and call_path_str(node.func) == "cutlass.Int32"
            and len(node.args) == 1
            and index_name in names(node)
        ):
            return split(node.args[0], scale)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            for factor, other in ((node.left, node.right), (node.right, node.left)):
                value = constant(factor)
                if value is not None and index_name in names(other):
                    return split(other, scale * value)
        value = constant(node)
        if value is not None:
            feature.append(str(scale * value))
            return True
        if index_name not in names(node):
            base.append(scaled(node, scale))
            return True
        if names(node) - {index_name, "cutlass", _PYTHON_MOD}:
            return False
        feature.append(scaled(node, scale))
        return True

    if not split(offset, 1) or index_name not in names(offset):
        return None
    position = " + ".join(feature)
    bounds = _bounds(position, index_name, features)
    if bounds is None:
        return None
    first = bounds[0] // _WINDOW_GRAIN * _WINDOW_GRAIN
    count = -(-(bounds[1] + 1 - first) // _WINDOW_GRAIN) * _WINDOW_GRAIN
    if first < 0 or count > _WINDOW_SPARSITY * max(features, _WINDOW_GRAIN):
        return None
    return FeatureWindow(
        base=" + ".join(base) or "0",
        first=first,
        count=count,
        position=f"{position} - {first}" if first else position,
    )


@functools.lru_cache(maxsize=256)
def _bounds(position: str, index_name: str, features: int) -> tuple[int, int] | None:
    """The least and greatest value of ``position`` over the features."""
    values = _values(ast.parse(position, mode="eval").body, index_name, features)
    return (min(values), max(values)) if values else None


def _values(node: ast.expr, index_name: str, features: int) -> list[int] | None:
    """The value of ``node`` for each feature, or ``None`` where the device
    may compute another one than this does: anything but sums, products,
    floor divisions and moduli by a positive literal, or a value on the way
    that wraps in Int32."""
    result: list[int] | None = None
    match node:
        case ast.Constant(value=int(value)) if type(value) is int:
            result = [value] * features
        case ast.Name(id=name) if name == index_name:
            result = [*range(features)]
        case ast.UnaryOp(op=ast.USub(), operand=operand):
            if values := _values(operand, index_name, features):
                result = [-value for value in values]
        case ast.BinOp(left=left, op=ast.Add() | ast.Sub() | ast.Mult() as op):
            sides = [_values(side, index_name, features) for side in (left, node.right)]
            if sides[0] and sides[1]:
                compute = _ARITHMETIC[type(op)]
                result = [*map(compute, sides[0], sides[1])]
        case ast.BinOp(left=left, op=ast.FloorDiv(), right=right):
            divisor = _positive_literal(right)
            values = _values(left, index_name, features)
            # (a negative dividend: floored here, truncated or not there)
            if divisor and values and min(values) >= 0:
                result = [value // divisor for value in values]
        case ast.Call(args=[operand, *rest], keywords=[]):
            name = call_path_str(node.func)
            if name == "cutlass.Int32" and not rest:
                result = _values(operand, index_name, features)
            elif name == _PYTHON_MOD and len(rest) == 1:
                divisor = _positive_literal(rest[0])
                values = _values(operand, index_name, features)
                if divisor and values:
                    result = [value % divisor for value in values]
    if result and min(result) >= -(2**31) and max(result) < 2**31:
        return result
    return None


_ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}


def _positive_literal(node: ast.expr) -> int | None:
    """The value of an integer literal that is positive as an Int32."""
    while (
        isinstance(node, ast.Call)
        and call_path_str(node.func) == "cutlass.Int32"
        and len(node.args) == 1
    ):
        node = node.args[0]
    value = node.value if isinstance(node, ast.Constant) else None
    return value if type(value) is int and 0 < value < 2**31 else None

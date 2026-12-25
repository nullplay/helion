"""The window of a tensor that the features of a resident row read.

A row of a resident reduction (``resident_reductions``) is staged as one
contiguous copy when its features are contiguous.  A load at another function
of the feature reads no contiguous row, but often the most part of one: the
137 leading elements of each run of 140 (a padded embedding flattened to a
row, ``x[140 * (r // 137) + r % 137 + 8960 * row]``), or a row reversed or
permuted.  ``feature_window`` splits such an offset into a part of the row and
a part of the feature, and evaluates the second for every feature: the stage
then holds the window from its least to its greatest value, and each load
reads its element there.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import operator
from types import SimpleNamespace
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
        if index_name not in names(node):
            (base if constant(node) is None else feature).append(scaled(node, scale))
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
    known = {
        "cutlass": SimpleNamespace(Int32=int),
        _PYTHON_MOD: operator.mod,
        "range": range,
        "__builtins__": {},
    }
    if not _integer_expression(ast.parse(position, mode="eval").body):
        return None
    source = f"[{position} for {index_name} in range({features})]"
    values = eval(compile(source, "<feature window>", "eval"), known)
    low, high = min(values), max(values)
    # Past Int32 the generated arithmetic wraps where this one does not.
    return (low, high) if low >= -(2**31) and high < 2**31 else None


def _integer_expression(node: ast.expr) -> bool:
    """Whether the device computes ``node`` as Python does: sums, products,
    floor divisions and moduli by a positive literal, of integers."""
    if isinstance(node, ast.Constant):
        return type(node.value) is int
    if isinstance(node, ast.Name):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return _integer_expression(node.operand)
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, (ast.FloorDiv, ast.Mod)) and not _positive_literal(
            node.right
        ):
            return False
        return (
            isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv))
            and _integer_expression(node.left)
            and _integer_expression(node.right)
        )
    if isinstance(node, ast.Call) and not node.keywords:
        name = call_path_str(node.func)
        if name == "cutlass.Int32":
            return len(node.args) == 1 and _integer_expression(node.args[0])
        return (
            name == _PYTHON_MOD
            and len(node.args) == 2
            and _integer_expression(node.args[0])
            and _positive_literal(node.args[1])
        )
    return False


def _positive_literal(node: ast.expr) -> bool:
    while (
        isinstance(node, ast.Call)
        and call_path_str(node.func) == "cutlass.Int32"
        and len(node.args) == 1
    ):
        node = node.args[0]
    return isinstance(node, ast.Constant) and type(node.value) is int and node.value > 0

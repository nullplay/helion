"""Take a quotient that a loop counts in 64 bits if it can be below zero.

The DSL's compiler divides a number that a loop raises by one only once, and counts on from
there. Over the elements of a thread, ``(-60 + t.index) // 8`` is ::

    for lane_0 in range(16):
        indices_0 = base + lane_0
        v_1 = indices_0 + v_0  # v_0 = -60
        v_3 = v_1 // v_2  # v_2 = 8

Each step adds one to the remainder, and behind a remainder of 7 that starts again at zero
and the quotient grows by one. This holds from zero on. Below, the remainder of the first
step is C's, -4 for -60, and the quotient grows four steps late: for the index 5 it is -8,
not -7. Behind a divisor below zero it is wrong from zero on, too. C's remainder,
``v_1 % v_2``, goes wrong with the quotient, and any loop does this: ``(j - 60) // 8`` is
wrong for the ``j`` of ``hl.grid(64)``.

Numbers of 64 bits are divided one by one::

        v_3 = _cute_in_int64(operator.floordiv, v_1, v_2)

Python's remainder, ``_cute_python_mod(v_1, v_2)``, is right for a divisor above zero: it
adds the divisor to a remainder of C below zero, which makes up for the late start.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from typing import TYPE_CHECKING
from typing import NamedTuple

from ..ast_extension import expr_from_string
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import flatten_addition
from ._ast_pass_utils import same_expr

if TYPE_CHECKING:
    from collections.abc import Mapping

_PYTHON_MOD = "_cute_python_mod"
_RANGES = ("range", "cutlass.range", "cutlass.range_constexpr")
# ``cute.arch.thread_idx()[0]`` and ``x.layout.stride[0]`` are from zero on.
_COUNTS = ("thread_idx", "block_idx", "block_dim", "grid_dim", "shape", "stride")


class _Integer(NamedTuple):
    """What the text of a kernel tells of an integer."""

    # The text has the number itself, such as 8 or a block size.
    known: bool = False
    # It comes from the counter of a loop.
    counted: bool = False
    from_zero_on: bool = False


class _CountedQuotients(ast.NodeTransformer):
    def __init__(self, kernel: ast.FunctionDef, constants: Mapping[str, int]) -> None:
        values: dict[ast.AST, ast.expr] = {}
        for node in ast.walk(kernel):
            if isinstance(node, ast.Assign):
                values.update(dict.fromkeys(node.targets, node.value))
            elif isinstance(node, ast.For):
                values[node.target] = node.iter
        # All that a name is bound to, None for what has no expression of its own.
        self.bound: dict[str, list[ast.expr | None]] = defaultdict(list)
        for node in ast.walk(kernel):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                self.bound[node.id].append(values.get(node))
        self.names = {
            name: _Integer(known=True, from_zero_on=value >= 0)
            for name, value in constants.items()
        }
        # (Ahead of the first change, which hides what a quotient comes from.)
        for name in [*self.bound]:
            self._name(name)

    def _name(self, name: str) -> _Integer:
        if name not in self.names:
            # ``t = t + 1`` stays from zero on if it starts there.
            self.names[name] = _Integer(from_zero_on=True)
            facts = [self._integer(value) for value in self.bound[name] or [None]]
            self.names[name] = _Integer(
                all(fact.known for fact in facts),
                any(fact.counted for fact in facts),
                all(fact.from_zero_on for fact in facts),
            )
        return self.names[name]

    def _integer(self, node: ast.expr | None) -> _Integer:
        if isinstance(node, ast.Name):
            return self._name(node.id)
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return _Integer(known=True, from_zero_on=node.value >= 0)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return self._integer(node.operand)._replace(from_zero_on=False)
        if isinstance(node, ast.Subscript):
            source = node.value.func if isinstance(node.value, ast.Call) else node.value
            return _Integer(
                from_zero_on=isinstance(source, ast.Attribute)
                and source.attr in _COUNTS
            )
        if isinstance(node, ast.BinOp):
            left, right = self._integer(node.left), self._integer(node.right)
            if isinstance(node.op, ast.Sub):
                keeps_sign = self._starts_at(node.left, node.right)
            else:
                # (C's remainder has the sign of the dividend.)
                keeps_sign = right.from_zero_on or isinstance(node.op, ast.Mod)
            return _Integer(
                left.known and right.known,
                left.counted or right.counted,
                left.from_zero_on and keeps_sign,
            )
        if not isinstance(node, ast.Call):
            return _Integer()
        called = call_path_str(node.func)
        if called in _RANGES:
            bounds = [self._integer(bound) for bound in node.args]
            return _Integer(
                counted=True,
                from_zero_on=len(bounds) == 1
                or all(bound.from_zero_on for bound in (bounds[0], *bounds[2:])),
            )
        if called in ("cutlass.Int32", "cutlass.Int64"):
            return self._integer(node.args[0])
        if called in ("cutlass.Uint32", "cutlass.Uint64"):
            return self._integer(node.args[0])._replace(from_zero_on=True)
        if called == _PYTHON_MOD:
            dividend, divisor = map(self._integer, node.args)
            return _Integer(False, dividend.counted, divisor.from_zero_on)
        return _Integer()

    def _starts_at(self, index: ast.expr, start: ast.expr) -> bool:
        """Whether ``index - start`` is from zero on if ``index`` is: ``indices_0 - 0``, and
        ``indices_0 - base`` behind ``indices_0 = base + lane_0``."""
        return ast.unparse(start) == "0" or (
            isinstance(index, ast.Name)
            and all(
                any(same_expr(term, start) for term in flatten_addition(value))
                for value in self.bound[index.id]
                if value is not None
            )
        )

    def visit(self, node: ast.AST) -> ast.AST:
        wrong = False
        if (division := _division(node)) is not None:
            dividend, divisor = map(self._integer, division[1:])
            wrong = (
                dividend.counted
                and divisor.known
                and not (
                    divisor.from_zero_on
                    and (dividend.from_zero_on or division[0] == _PYTHON_MOD)
                )
            )
        self.generic_visit(node)
        if not wrong or (division := _division(node)) is None:
            return node
        operation, a, b = division
        return expr_from_string(f"_cute_in_int64({operation}, {{a}}, {{b}})", a=a, b=b)


def _division(node: ast.AST) -> tuple[str, ast.expr, ast.expr] | None:
    """A quotient or a remainder: the function for it, the dividend and the divisor."""
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.FloorDiv):
            return "operator.floordiv", node.left, node.right
        if isinstance(node.op, ast.Mod):
            return "operator.mod", node.left, node.right
    if isinstance(node, ast.Call) and call_path_str(node.func) == _PYTHON_MOD:
        return _PYTHON_MOD, node.args[0], node.args[1]
    return None


def widen_counted_quotients(
    kernel: ast.FunctionDef, constants: Mapping[str, int]
) -> None:
    """``constants`` are the kernel's names of plain numbers, such as its block sizes."""
    _CountedQuotients(kernel, constants).visit(kernel)

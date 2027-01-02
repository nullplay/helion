"""Keep a masked lane's 64-bit zero out of the sums of integers.

Role: one of the last AST passes over the kernel.  ``torch.sum`` adds integers as
int64.  In

    for r in hl.tile(x.size(1)):  # x: int16, 98 columns, tiles of 32
        v = x[b, r].to(torch.int32)
        s = s + (v * 2).sum(1)

the lanes of the last tile that lie behind the row load nothing, and each adds the zero
that stands for its element::

    load = (x.iterator + ...).load() if mask_1 else cutlass.Int16(0)
    v_1 = cutlass.Int32(load) * 2
    v_2 = cutlass.Int64(v_1)
    acc = acc + v_2

LLVM moves the product and the cast into the branch of the load, where it knows that the
product fits 32 bits: of 8- and 16-bit integers, and of any others behind a ``clamp``.
There ptxas makes one instruction of them under the predicate, and zeroes the register
pair ahead of it::

    CS2R R6, SRZ                        # R6, R7 = 0
    @!P2 IMAD.WIDE R6, R12, 0x2, RZ     # unless the lane is masked
    IADD3 R9, P4, PT, R6, R29, RZ       # acc

An H100, a B200 and a GB300 need six cycles from the first of the three to the last.
ptxas 13.4.59 can leave five of them: it counts from the second one, which does not run
in a masked lane.  Then the sum takes what R6 held before, so that an element counts
twice.

This pass puts a register move that no compiler looks through ahead of the cast::

    v_2 = cutlass.Int64(_cute_own_register(v_1))

The product stays in the branch, and its 32 bits are widened behind it.  Only what a sum
adds gets the move: the casts of addresses stay as they are.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

from ._ast_pass_utils import call_path_str
from .reduce_call import GROUPED_REDUCE_HELPERS

if TYPE_CHECKING:
    from collections.abc import Iterator

HELPER = "_cute_own_register"
HELPER_IMPORTS = {
    HELPER: f"from helion._compiler.cute.own_register import own_register as {HELPER}"
}
_WIDE = "cutlass.Int64"


def _bound(node: ast.AST) -> tuple[list[ast.expr], ast.expr] | None:
    """What a statement fills and with what: ``name = value``, ``lanes[i] = value``,
    ``name += value`` or ``lanes.append(value)``."""
    if isinstance(node, ast.Assign):
        return node.targets, node.value
    if isinstance(node, ast.AugAssign):
        return [node.target], node.value
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "append"
        and len(node.args) == 1
    ):
        return [node.func.value], node.args[0]
    return None


def _computed(value: ast.expr) -> Iterator[ast.AST]:
    """The nodes of ``value``, without the addresses of its loads."""
    nodes: list[ast.AST] = [value]
    while nodes:
        node = nodes.pop()
        yield node
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "load"
        ):
            nodes += ast.iter_child_nodes(node)


def _names(nodes: Iterator[ast.AST]) -> set[str]:
    return {node.id for node in nodes if isinstance(node, ast.Name)}


def _is_cast(node: ast.AST, path: str) -> bool:
    return (
        isinstance(node, ast.Call)
        and call_path_str(node.func) == path
        and len(node.args) == 1
    )


def _is_wide(value: ast.expr, wide: set[str]) -> bool:
    """Whether ``value`` is an int64 by its cast, or computed from one.  ``wide``: the
    names of others."""
    if isinstance(value, ast.BinOp):
        return _is_wide(value.left, wide) or _is_wide(value.right, wide)
    return _is_cast(value, _WIDE) or (isinstance(value, ast.Name) and value.id in wide)


def _is_zero_of_a_mask(node: ast.AST) -> bool:
    """``... if mask_1 else cutlass.Int16(0)``, for any type."""
    return (
        isinstance(node, ast.IfExp)
        and isinstance(node.orelse, ast.Call)
        and len(node.orelse.args) == 1
        and isinstance(node.orelse.args[0], ast.Constant)
        and node.orelse.args[0].value == 0
    )


def _added_to_a_wide_sum(node: ast.AST) -> ast.expr | None:
    """What ``node`` adds to a sum of int64: ``name = name + value``, or what a reduction
    over threads takes."""
    if isinstance(node, ast.Assign) and isinstance(node.value, ast.BinOp):
        (target, *_), value = node.targets, node.value
        if (
            isinstance(target, ast.Name)
            and isinstance(value.op, ast.Add)
            and isinstance(value.left, ast.Name)
            and value.left.id == target.id
        ):
            return value.right
    if isinstance(node, ast.Call) and node.args:
        function = call_path_str(node.func)
        if function == "cute.arch.warp_reduction_sum" or (
            function in GROUPED_REDUCE_HELPERS
            and len(node.args) > 2
            and _is_cast(node.args[2], _WIDE)
        ):
            return node.args[0]
    return None


def keep_wide_sums_apart(body: list[ast.stmt]) -> None:
    """Move what the sums of ``body`` add in 64 bits, and a masked lane has as a zero of
    fewer, to registers of their own."""
    nodes = [node for statement in body for node in ast.walk(statement)]
    if not any(_is_cast(node, _WIDE) for node in nodes):
        return
    filled: dict[str, list[ast.expr]] = {}
    for node in nodes:
        if (bound := _bound(node)) is not None:
            for name in _names(n for target in bound[0] for n in ast.walk(target)):
                filled.setdefault(name, []).append(bound[1])
    reads = {
        name: set().union(*(_names(_computed(value)) for value in values))
        for name, values in filled.items()
    }
    # The names that hold the zero of a masked lane, or what comes of it.
    masked = {
        name
        for name, values in filled.items()
        if any(map(_is_zero_of_a_mask, (n for v in values for n in _computed(v))))
    }
    while more := {name for name in reads if reads[name] & masked} - masked:
        masked |= more
    # The values that the sums add, and those they are computed from.
    added = [
        value for node in nodes if (value := _added_to_a_wide_sum(node)) is not None
    ]
    names, behind = set(), set().union(*(_names(_computed(value)) for value in added))
    while behind:
        names |= behind
        behind = set().union(*(reads.get(name, set()) for name in behind)) - names
    wide: set[str] = set()
    for name, values in filled.items():
        if all(_is_wide(value, wide) for value in values):
            wide.add(name)
    for value in [*added, *(v for name in names for v in filled.get(name, ()))]:
        for cast in _computed(value):
            if _is_cast(cast, _WIDE) and isinstance(cast, ast.Call):
                (operand,) = cast.args
                if isinstance(operand, ast.Name) and operand.id in masked - wide:
                    moved = ast.Call(ast.Name(HELPER, ast.Load()), [operand], [])
                    cast.args[0] = ast.copy_location(moved, operand)
                    ast.fix_missing_locations(moved)

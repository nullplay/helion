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

LLVM moves the product and the cast into the branch of the load.  There ptxas makes one
instruction of them under the predicate, and zeroes the register pair ahead of it::

    CS2R R6, SRZ                        # R6, R7 = 0
    @!P2 IMAD.WIDE R6, R12, 0x2, RZ     # unless the lane is masked
    IADD3 R9, P4, PT, R6, R29, RZ       # acc

An H100, a B200 and a GB300 need six cycles from the first of the three to the last.
ptxas 13.4.59 can leave five of them: it counts from the second one, which does not run
in a masked lane.  Then the sum takes what R6 held before, so that an element counts
twice.  The instruction takes factors of 32 bits.  So it stands for the product of an int32
that is cast ahead of it, too, and in int32 for one that is known to fit: of 8- and 16-bit
integers, and of others behind a ``clamp``.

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


def _filled(node: ast.AST) -> tuple[set[str], ast.expr] | None:
    """The names that a statement fills and with what: ``name = value``, ``name += value``,
    ``lanes[i] = value`` or ``lanes.append(value)``."""
    if isinstance(node, ast.Assign):
        targets, value = node.targets, node.value
    elif isinstance(node, ast.AugAssign):
        targets, value = [node.target], node.value
    elif (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "append"
        and len(node.args) == 1
    ):
        targets, value = [node.func.value], node.args[0]
    else:
        return None
    names = set()
    for target in targets:
        root = target.value if isinstance(target, ast.Subscript) else target
        names |= {n.id for n in ast.walk(root) if isinstance(n, ast.Name)}
    return names, value


def _integers(value: ast.expr) -> Iterator[ast.AST]:
    """``value`` and what it is computed from as an integer: not the address of a load, a
    condition, or what becomes a float."""
    nodes: list[ast.AST] = [value]
    while nodes:
        node = nodes.pop()
        yield node
        if isinstance(node, ast.IfExp):
            nodes += node.body, node.orelse
        elif isinstance(node, ast.Subscript):
            nodes.append(node.value)
        elif isinstance(node, ast.Call):
            path = call_path_str(node.func)
            if path and not path.startswith(("cutlass.Float", "cutlass.BFloat")):
                nodes += node.args
        elif not isinstance(node, ast.Compare):
            nodes += ast.iter_child_nodes(node)


def _names(value: ast.expr) -> set[str]:
    return {node.id for node in _integers(value) if isinstance(node, ast.Name)}


def _is_wide(value: ast.expr, wide: set[str]) -> bool:
    """Whether ``value`` has 64 bits: by its cast, or as what it is computed from does.
    ``wide``: the names of such values."""
    if isinstance(value, ast.Name):
        return value.id in wide
    if isinstance(value, ast.Subscript):
        return _is_wide(value.value, wide)
    if isinstance(value, ast.BinOp):
        return _is_wide(value.left, wide) or _is_wide(value.right, wide)
    if isinstance(value, ast.IfExp):
        return _is_wide(value.orelse, wide)
    if not isinstance(value, ast.Call) or (path := call_path_str(value.func)) is None:
        return False
    return path in (_WIDE, "cutlass.Uint64") or (
        (
            path in GROUPED_REDUCE_HELPERS
            or path.startswith(("cute.math.", "cute.arch.warp_reduction"))
        )
        and any(_is_wide(argument, wide) for argument in value.args)
    )


def _has_zero(value: ast.expr) -> bool:
    """Whether ``value`` holds ``... if mask_1 else cutlass.Int16(0)``, for any type."""
    return any(
        isinstance(node, ast.IfExp)
        and isinstance(node.orelse, ast.Call)
        and len(node.orelse.args) == 1
        and isinstance(node.orelse.args[0], ast.Constant)
        and node.orelse.args[0].value == 0
        for node in _integers(value)
    )


def _summand(node: ast.AST) -> ast.expr | None:
    """What ``node`` adds: ``name = name + value``, or a sum over threads."""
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
        path = call_path_str(node.func)
        if path == "cute.arch.warp_reduction_sum" or path in GROUPED_REDUCE_HELPERS:
            return node.args[0]
    return None


def keep_wide_sums_apart(body: list[ast.stmt]) -> None:
    """Move what the sums of ``body`` add in 64 bits, and a masked lane has as a zero of
    fewer, to registers of their own."""
    nodes = [node for statement in body for node in ast.walk(statement)]
    if not any(
        isinstance(node, ast.Call) and call_path_str(node.func) == _WIDE
        for node in nodes
    ):
        return
    values: dict[str, list[ast.expr]] = {}
    for node in nodes:
        if (filled := _filled(node)) is not None:
            names, value = filled
            # (``lanes = []`` ahead of its entries.)
            if not isinstance(value, ast.List) or value.elts:
                for name in names:
                    values.setdefault(name, []).append(value)
    reads = {
        name: set().union(*(_names(value) for value in all_of))
        for name, all_of in values.items()
    }
    # The names that hold the zero of a masked lane, or what comes of it.
    masked = {name for name, all_of in values.items() if any(map(_has_zero, all_of))}
    while more := {name for name in reads if reads[name] & masked} - masked:
        masked |= more
    wide = set(values)
    while narrow := {
        name for name in wide if not all(_is_wide(v, wide) for v in values[name])
    }:
        wide -= narrow
    # What the sums add, and what that is computed from.
    summands = [value for node in nodes if (value := _summand(node)) is not None]
    added, behind = set(), set().union(*(_names(value) for value in summands))
    while behind:
        added |= behind
        behind = set().union(*(reads.get(name, set()) for name in behind)) - added
    casts = {
        id(node): node
        for value in [*summands, *(v for name in added for v in values.get(name, ()))]
        for node in _integers(value)
        if isinstance(node, ast.Call)
        and call_path_str(node.func) == _WIDE
        and len(node.args) == 1
    }
    for cast in casts.values():
        (value,) = cast.args
        if not _is_wide(value, wide) and (_names(value) & masked or _has_zero(value)):
            moved = ast.Call(ast.Name(HELPER, ast.Load()), [value], [])
            cast.args[0] = ast.copy_location(moved, value)
            ast.fix_missing_locations(moved)

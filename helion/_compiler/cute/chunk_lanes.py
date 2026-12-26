"""Integer index forms over the lanes of one V-aligned chunk.

A vector lane loop walks chunks of V consecutive indices, each from a
multiple of V: a tile's V-loop, a rolled reduction's, the packets of a
persistent row.  A load is one packet where its index steps by one over the
lanes from a multiple of V::

    64 * (r // 32) + r % 32 + 1024 * idx[y]  # V = 8

``r // 32`` is one value for a chunk and ``r % 32`` steps by one (no chunk of
8 crosses a multiple of 32), ``1024 * idx[y]`` is a multiple of 8 whatever
the integer ``idx[y]`` is, so the first lane's index is the packet's.  A
comparison of such an index with a multiple of V holds for every lane exactly
when it holds for the first.

``lane_form`` proves this for tile lanes, rolled rows and persistent rows
alike.  A value is ``u + step * e`` over the lanes ``e``, with ``u`` one
value for the chunk and ``u % modulus == residue``.  The modulus divides V: V
where the residue is known, 1 for an integer of which nothing is known, and
0 for a value that may be no integer: ``8 * s`` is no multiple of 8 for ``s =
0.5``, nor is the integer ``cutlass.Int32(8 * s)``.

A form holds modulo ``2**32``, as an address does.  Where a value itself
counts, in a comparison, a quotient or a remainder, no 32-bit wrap may fall
between two lanes of the chunk (``wraps_between_lanes``).
"""

from __future__ import annotations

import ast
import dataclasses
import math
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

from ..ast_read_writes import ReadWrites
from ._ast_pass_utils import call_path_str

if TYPE_CHECKING:
    from collections.abc import Mapping

# Deeper definition chains are not followed.
_MAX_DEPTH = 64
_INT32_MAX = (1 << 31) - 1
_INT32_MIN = -(1 << 31)
INTEGER_CASTS = frozenset({"cutlass.Int32", "cutlass.Int64"})
BINARY_CALLS: dict[str, type[ast.operator]] = {
    "operator.add": ast.Add,
    "operator.sub": ast.Sub,
    "operator.mul": ast.Mult,
    "operator.floordiv": ast.FloorDiv,
    "operator.mod": ast.Mod,
}
_PYTHON_MOD = "_cute_python_mod"


@dataclasses.dataclass(frozen=True)
class LaneChunk:
    """A chunk of ``width`` lanes from a multiple of ``width``.

    ``index`` names a lane's index, ``b + e``.  Other names are read through
    ``definitions``; one without a definition is one value for the chunk, a
    multiple of the width if in ``aligned``, an integer if in ``integers``.
    ``integer_tensors`` names the tensors whose elements are integers.  The
    index lies in ``[low, high]``, by default anywhere in 64 bits (a kernel's
    ``index_dtype``).  ``nonnegative`` is a claim about the loop,
    not the range: its coordinates come from one flat index, so CuTe's ``%`` of
    them is the floor remainder.  ``indexed`` is the config's
    ``cute_indexed_packets``, under which an index may choose between two
    values (``n + 16 if n < 0 else n``) and a mask compare two values that no
    lane changes."""

    index: str
    width: int
    definitions: Mapping[str, ast.expr] = dataclasses.field(default_factory=dict)
    aligned: frozenset[str] = frozenset()
    integers: frozenset[str] = frozenset()
    integer_tensors: frozenset[str] = frozenset()
    nonnegative: bool = False
    indexed: bool = False
    low: int = -(1 << 63)
    high: int = (1 << 63) - 1


class LaneForm(NamedTuple):
    step: int
    residue: int
    modulus: int


def lane_form(node: ast.AST, chunk: LaneChunk, depth: int = 0) -> LaneForm | None:
    """The form of ``node`` over ``chunk``'s lanes; None when it has none."""
    # A cycle of definitions (``a = b + i``, ``b = a``) is cut off.
    if depth > _MAX_DEPTH:
        return None
    form = _form(node, chunk, depth)
    if form is None and not reads_name(node, chunk.index, chunk.definitions, depth):
        # Beyond these rules, but one value for the chunk.
        return LaneForm(0, 0, 0)
    return form


def _form(node: ast.AST, chunk: LaneChunk, depth: int) -> LaneForm | None:
    width = chunk.width
    if isinstance(node, ast.Name):
        if node.id == chunk.index:
            return LaneForm(1, 0, width)
        if node.id in chunk.aligned:
            return LaneForm(0, 0, width)
        definition = chunk.definitions.get(node.id)
        known = int(node.id in chunk.integers)
        if definition is None:
            return LaneForm(0, 0, known)
        form = lane_form(definition, chunk, depth + 1)
        return LaneForm(0, 0, known) if form == (0, 0, 0) else form
    if isinstance(node, ast.Constant):
        if type(node.value) is not int:
            return None
        return LaneForm(0, node.value % width, width)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        form = lane_form(node.operand, chunk, depth + 1)
        return form if isinstance(node.op, ast.UAdd) else _scaled(form, -1, width)
    if isinstance(node, ast.IfExp) and chunk.indexed:
        # ``n + 19 if n < 0 else n``: one arm for the whole chunk.
        body = lane_form(node.body, chunk, depth + 1)
        orelse = lane_form(node.orelse, chunk, depth + 1)
        if (
            body is None
            or orelse is None
            or body.step != orelse.step
            or reads_name(node.test, chunk.index, chunk.definitions, depth + 1)
        ):
            return None
        # The arms agree modulo what divides both moduli and their residues'
        # difference.
        modulus = (
            math.gcd(body.modulus, orelse.modulus, body.residue - orelse.residue)
            if body.modulus and orelse.modulus
            else 0
        )
        return LaneForm(body.step, body.residue % modulus if modulus else 0, modulus)
    if isinstance(node, ast.Call) and not node.keywords:
        return _call_form(node, chunk, depth)
    if isinstance(node, ast.BinOp):
        return _binary_form(node.op, node.left, node.right, chunk, depth)
    return None


def _call_form(node: ast.Call, chunk: LaneChunk, depth: int) -> LaneForm | None:
    name = call_path_str(node.func)
    if name in INTEGER_CASTS and len(node.args) == 1:
        form = lane_form(node.args[0], chunk, depth + 1)
        if form is None:
            return None
        if form.step == 0:
            # A cast of a float is some integer.
            return form if form.modulus else LaneForm(0, 0, 1)
        # A cast wraps modulo a power of two, a multiple of V: an ascending
        # chunk from a multiple of V never straddles it.  One from another
        # residue may (``cutlass.Int32(i + 2147483641)`` after 7 lanes), and a
        # descending one after its first lane.
        return form if form == (1, 0, chunk.width) else None
    if name == "operator.neg" and len(node.args) == 1:
        return _scaled(lane_form(node.args[0], chunk, depth + 1), -1, chunk.width)
    if len(node.args) == 2 and (name in BINARY_CALLS or name == _PYTHON_MOD):
        left, right = node.args
        if name in BINARY_CALLS:
            return _binary_form(BINARY_CALLS[name](), left, right, chunk, depth)
        return _remainder_form(left, right, chunk, depth)
    if (
        isinstance(node.func, ast.Attribute)
        and node.func.attr == "load"
        and not node.args
        and not reads_name(node, chunk.index, chunk.definitions, depth + 1)
        and any(
            isinstance(child, ast.Attribute)
            and child.attr == "iterator"
            and isinstance(child.value, ast.Name)
            and child.value.id in chunk.integer_tensors
            for child in _address_terms(node.func.value)
        )
    ):
        # An element of an integer tensor: ``idx[y]``.
        return LaneForm(0, 0, 1)
    # Any other call (``abs(i)``) is no form.
    return None


def _address_terms(node: ast.expr) -> list[ast.expr]:
    """The terms of the sum ``node``."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return [*_address_terms(node.left), *_address_terms(node.right)]
    return [node]


def _binary_form(
    op: ast.operator, left: ast.expr, right: ast.expr, chunk: LaneChunk, depth: int
) -> LaneForm | None:
    width = chunk.width
    if isinstance(op, ast.Mod):
        # CuTe's ``%`` takes the dividend's sign: the floor remainder only
        # where the dividend is never negative.
        if not chunk.nonnegative or not _nonnegative_shift(left, chunk, depth):
            form = lane_form(left, chunk, depth + 1)
            if form is None or form.step:
                return None
        return _remainder_form(left, right, chunk, depth)
    a = lane_form(left, chunk, depth + 1)
    b = lane_form(right, chunk, depth + 1)
    if a is None or b is None:
        return None
    if isinstance(op, (ast.Add, ast.Sub)):
        sign = 1 if isinstance(op, ast.Add) else -1
        modulus = math.gcd(a.modulus, b.modulus) if a.modulus and b.modulus else 0
        return LaneForm(
            a.step + sign * b.step,
            (a.residue + sign * b.residue) % modulus if modulus else 0,
            modulus,
        )
    if isinstance(op, ast.Mult):
        if a.step or b.step:
            # The other factor must be a constant (``i * 8``): of two
            # lane-dependent factors (``i * i``) or an unknown one (``i *
            # n``) the product is no form.
            scale = chunk_constant(right if a.step else left, chunk.definitions, depth)
            return None if scale is None else _scaled(a if a.step else b, scale, width)
        if not (a.modulus and b.modulus):
            return LaneForm(0, 0, 0)
        # ``4 * n * 2`` is a multiple of 8 for an integer ``n``.
        modulus = math.gcd(
            a.modulus * b.modulus, a.modulus * b.residue, a.residue * b.modulus, width
        )
        return LaneForm(0, a.residue * b.residue % modulus, modulus)
    if isinstance(op, ast.FloorDiv):
        divisor = _divisor(right, chunk, depth)
        # ``i // 16`` is one value per chunk of 8 lanes; ``i // 12`` and
        # ``(2 * i) // 16`` vary within one.  A quotient takes its operands'
        # values: ``n // (i + 2147483641 + q - i)`` has the divisor ``q -
        # 2147483655`` in the lanes whose first sum wraps.
        if wraps_between_lanes(left, chunk, depth + 1, a) or wraps_between_lanes(
            right, chunk, depth + 1, b
        ):
            return None
        if a.step == 0 and b.step == 0:
            return LaneForm(0, 0, int(bool(a.modulus and b.modulus)))
        if divisor is not None and divisor % width == 0 and a == (1, 0, width):
            return LaneForm(0, 0, 1)
    return None


def _scaled(form: LaneForm | None, scale: int, width: int) -> LaneForm | None:
    if form is None:
        return None
    if not form.modulus:
        return LaneForm(form.step * scale, 0, 0)
    modulus = math.gcd(form.modulus * scale, width)
    return LaneForm(form.step * scale, form.residue * scale % modulus, modulus)


def _divisor(node: ast.expr, chunk: LaneChunk, depth: int) -> int | None:
    """A literal positive divisor.  One above ``2**31 - 1`` is refused: a
    32-bit cast wraps it (``cutlass.Int32(4294967280)`` divides by -16)."""
    divisor = chunk_constant(node, chunk.definitions, depth)
    return divisor if divisor is not None and 0 < divisor <= _INT32_MAX else None


def _remainder_form(
    dividend: ast.expr, divisor_node: ast.expr, chunk: LaneChunk, depth: int
) -> LaneForm | None:
    """The form of the floor remainder ``dividend % divisor``."""
    divisor = _divisor(divisor_node, chunk, depth)
    form = lane_form(dividend, chunk, depth + 1)
    if form is None or divisor is None:
        return None
    if wraps_between_lanes(dividend, chunk, depth + 1, form):
        return None
    if form.step == 0:
        # It keeps the residue modulo what divides the divisor too.
        if not form.modulus:
            return form
        modulus = math.gcd(form.modulus, divisor)
        return LaneForm(0, form.residue % modulus, modulus)
    if form == (1, 0, chunk.width) and divisor % chunk.width == 0:
        return form
    return None


def _nonnegative_shift(node: ast.expr, chunk: LaneChunk, depth: int) -> bool:
    """Whether ``node = index + k`` for a literal ``k >= 0``, and is never
    negative: a sum that wraps is."""
    form = literal_form(node, chunk.index)
    if form is None or form[0] != 1 or form[1] < 0:
        return False
    values = _values(node, chunk, depth)
    return values is not None and values[0] >= 0


def _values(node: ast.expr, chunk: LaneChunk, depth: int) -> tuple[int, int] | None:
    """The least and greatest value of ``node``, a sum or product of the index
    and literals, where neither it nor a part of it leaves 32 bits."""
    if depth > _MAX_DEPTH:
        return None
    if isinstance(node, ast.Name):
        if node.id == chunk.index:
            return chunk.low, chunk.high
        definition = chunk.definitions.get(node.id)
        return None if definition is None else _values(definition, chunk, depth + 1)
    if isinstance(node, ast.Constant) and type(node.value) is int:
        ends = [node.value]
    elif (parts := _arithmetic(node)) is None:
        return None
    else:
        op, operands = parts
        ranges = [_values(operand, chunk, depth + 1) for operand in operands]
        if None in ranges:
            return None
        first, *rest = cast("list[tuple[int, int]]", ranges)
        if not rest:
            ends = [-end for end in first] if op is ast.USub else list(first)
        elif op is ast.Mult:
            ends = [a * b for a in first for b in rest[0]]
        else:
            sign = -1 if op is ast.Sub else 1
            ends = [a + sign * b for a in first for b in rest[0]]
    low, high = min(ends), max(ends)
    return (low, high) if low >= _INT32_MIN and high <= _INT32_MAX else None


def _arithmetic(node: ast.AST) -> tuple[type[ast.AST], list[ast.expr]] | None:
    """The operator and operands of a sum, difference, product, negation or
    integer cast (``ast.UAdd``: the value as it is), however it is spelled."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return type(node.op), [node.operand]
    op: type[ast.operator] | None = None
    operands: list[ast.expr] = []
    if isinstance(node, ast.BinOp):
        op, operands = type(node.op), [node.left, node.right]
    elif isinstance(node, ast.Call) and not node.keywords:
        name = call_path_str(node.func)
        if len(node.args) == 1 and name in INTEGER_CASTS:
            return ast.UAdd, node.args
        if len(node.args) == 1 and name == "operator.neg":
            return ast.USub, node.args
        if len(node.args) == 2 and name in BINARY_CALLS:
            op, operands = BINARY_CALLS[name], node.args
    return (op, operands) if op in (ast.Add, ast.Sub, ast.Mult) else None


def wraps_between_lanes(
    node: ast.expr, chunk: LaneChunk, depth: int = 0, form: LaneForm | None = None
) -> bool:
    """Whether a 32-bit wrap may fall between two lanes of a chunk, in
    ``node``, whose lane form is ``form``, or in a value that it is computed
    from.

    A tile's index is a 32-bit integer by default, and so is its sum with a
    literal, in PyTorch as in CuTe::

        keep = tile.index + 2147483645 < tile.index  # V = 4

    is false in the first three lanes and true in the fourth, whose sum is
    ``-2**31``.  The wrap falls at a multiple of V, so a value that steps by
    one from a multiple of V wraps for a whole chunk or not at all.  Any other
    one must stay in 32 bits, which ``chunk``'s range of the index decides:
    ``tile.index + 3 < 67`` is one value for a chunk of a short tile."""
    if depth > _MAX_DEPTH:
        return True
    if not reads_name(node, chunk.index, chunk.definitions, depth):
        return False
    if _values(node, chunk, depth) is not None:
        return False
    if isinstance(node, ast.Name):
        definition = chunk.definitions.get(node.id)
        return definition is not None and wraps_between_lanes(
            definition, chunk, depth + 1
        )
    if form is None:
        form = lane_form(node, chunk, depth)
    if form is None:
        return True
    whole = form == (1, 0, chunk.width)
    if whole and isinstance(node, ast.Call):
        # A 32-bit cast wraps the whole chunk again, whatever its argument did.
        if call_path_str(node.func) == "cutlass.Int32":
            return False
    if (parts := _arithmetic(node)) is not None:
        op, operands = parts
        # ``i - i`` is one value, ``i + n`` steps from anywhere.
        return not (whole or form.step == 0 or op is ast.UAdd) or any(
            wraps_between_lanes(operand, chunk, depth + 1) for operand in operands
        )
    if isinstance(node, ast.IfExp):
        return any(
            wraps_between_lanes(arm, chunk, depth + 1)
            for arm in (node.body, node.orelse)
        )
    # A quotient or a remainder: it has a form where its operands do not.
    return False


def literal_form(node: ast.expr, index: str) -> tuple[int, int] | None:
    """``(coefficient, offset)`` of ``coefficient * index + offset`` with a
    literal offset and a coefficient of 0 or 1, else None.  Of the integers,
    not of their 32 bits: a comparison asks ``wraps_between_lanes`` too."""

    def combine(
        left: tuple[int, int] | None, right: tuple[int, int] | None, sign: int
    ) -> tuple[int, int] | None:
        if left is None or right is None:
            return None
        coefficient = left[0] + sign * right[0]
        if coefficient not in (0, 1):
            return None
        return coefficient, left[1] + sign * right[1]

    if isinstance(node, ast.Name):
        return (1, 0) if node.id == index else None
    if isinstance(node, ast.Constant):
        return (0, node.value) if type(node.value) is int else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        sign = 1 if isinstance(node.op, ast.UAdd) else -1
        return combine((0, 0), literal_form(node.operand, index), sign)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        sign = 1 if isinstance(node.op, ast.Add) else -1
        left, right = literal_form(node.left, index), literal_form(node.right, index)
        return combine(left, right, sign)
    if isinstance(node, ast.Call) and not node.keywords:
        name = call_path_str(node.func)
        if name in INTEGER_CASTS and len(node.args) == 1:
            return literal_form(node.args[0], index)
        if name in ("operator.add", "operator.sub") and len(node.args) == 2:
            sign = 1 if name == "operator.add" else -1
            left, right = (literal_form(arg, index) for arg in node.args)
            return combine(left, right, sign)
        if name == "operator.neg" and len(node.args) == 1:
            return combine((0, 0), literal_form(node.args[0], index), -1)
    return None


def contiguous_lanes(node: ast.AST, chunk: LaneChunk) -> bool:
    """Whether the lanes take consecutive values from a multiple of V."""
    return lane_form(node, chunk) == (1, 0, chunk.width)


def chunk_constant(
    node: ast.AST, definitions: Mapping[str, ast.expr], depth: int = 0
) -> int | None:
    """The integer constant ``node`` spells, through integer casts and
    ``definitions``."""
    while depth <= _MAX_DEPTH:
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.Name) and node.id in definitions:
            node = definitions[node.id]
        elif (
            isinstance(node, ast.Call)
            and not node.keywords
            and len(node.args) == 1
            and call_path_str(node.func) in INTEGER_CASTS
        ):
            node = node.args[0]
        else:
            return None
        depth += 1
    return None


def reads_name(
    node: ast.AST, name: str, definitions: Mapping[str, ast.expr], depth: int = 0
) -> bool:
    """Whether ``node`` reads ``name``, through ``definitions``."""
    # Through a cycle of definitions the name may be read: the safe answer.
    if depth > _MAX_DEPTH:
        return True
    for read in ReadWrites.from_ast(node).reads:
        if read == name or (
            read in definitions
            and reads_name(definitions[read], name, definitions, depth + 1)
        ):
            return True
    return False


def chunk_uniform_compare(node: ast.Compare, chunk: LaneChunk) -> bool:
    """Whether the comparison ``node`` holds for every lane of a chunk exactly
    when it holds at its first lane: of two values that no lane changes
    (``i // 256 < 16``), or ``x < bound`` or ``x >= bound`` (either way
    round) where ``x`` steps by one over the chunk from a multiple of the
    width and ``bound`` is one value for the chunk, a multiple of the width:
    no lane reaches the next multiple.  Neither side may wrap between two lanes
    (``wraps_between_lanes``)."""
    # A chained compare (``i < 16 < 32``) is no one bound.
    if len(node.ops) != 1 or len(node.comparators) != 1:
        return False
    op, sides = node.ops[0], (node.left, node.comparators[0])
    left, right = (lane_form(side, chunk) for side in sides)
    if left is None or right is None:
        return False
    if any(wraps_between_lanes(side, chunk) for side in sides):
        return False
    if chunk.indexed and left.step == right.step == 0:
        return True
    # ``x < bound`` / ``x >= bound`` with the index on the left, or
    # ``bound > x`` / ``bound <= x`` with it on the right.
    if isinstance(op, (ast.Lt, ast.GtE)):
        varying, bound = left, right
    elif isinstance(op, (ast.Gt, ast.LtE)):
        varying, bound = right, left
    else:
        # ``i == 16`` holds in one lane of the chunk at most.
        return False
    return varying == (1, 0, chunk.width) and bound == (0, 0, chunk.width)

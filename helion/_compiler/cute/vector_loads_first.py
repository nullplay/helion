"""Issue the scalar loads of every lane of a V-loop before its stores.

A constexpr V-loop is one straight line of code once it is traced.  Its
packets are loaded above it, but a tensor that is not contiguous along the
vector axis is loaded an element at a time in the body, beside the stores::

    for vec_lane_1 in cutlass.range_constexpr(4):
        indices_1 = lane_base_1 + cutlass.Int32(vec_lane_1)
        x_1 = (x.iterator + ... + indices_1 * x.layout.stride[1]).load()
        v_0 = x_1 * w_1
        (out.iterator + ... + indices_1 * out.layout.stride[1]).store(v_0)

ptxas cannot tell ``x`` from ``out``, so lane 1's load stays behind lane 0's
store, which waits for lane 0's load: the thread has one load in flight and
pays a round trip to memory per lane.  Where the stored tensors are proven
disjoint from the loaded ones, this pass issues the loads first::

    _lane_loads = []
    for vec_lane_1 in cutlass.range_constexpr(4):
        indices_1 = lane_base_1 + cutlass.Int32(vec_lane_1)
        x_1 = (x.iterator + ... + indices_1 * x.layout.stride[1]).load()
        _lane_loads.append(x_1)
    for vec_lane_1 in cutlass.range_constexpr(4):
        indices_1 = lane_base_1 + cutlass.Int32(vec_lane_1)
        x_1 = _lane_loads[vec_lane_1]
        v_0 = x_1 * w_1
        (out.iterator + ... + indices_1 * out.layout.stride[1]).store(v_0)

``cute_lane_unroll`` does the same for a thread's lane loops
(``unroll_lane_loads``), which stay loops without it.

A load moves with the index arithmetic it reads, which the second loop
recomputes (the DSL drops what is unused).  The loop keeps its order where a
load reads a value the loop updates, where a statement has an effect this
module does not know (an atomic, a barrier, a helper call), or where the
values would take more than ``_MAX_HELD_VALUES`` registers.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

from ..ast_extension import statement_from_string
from ._ast_pass_utils import _is_proven_relocatable_assignment
from ._ast_pass_utils import deep_clone
from ._ast_pass_utils import loop_extent
from ._ast_pass_utils import name_assignment
from ._ast_pass_utils import names_read
from ._ast_pass_utils import tensor_roots_may_alias
from .hoist_lane_invariant_loads import _address_roots
from .hoist_transposed_vector_loads import _collect_write_roots
from .packet_access import match_packet_access

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection

# The registers a thread holds for the loaded values, each in one of its own:
# four tensors over the widest V-loop.
_MAX_HELD_VALUES = 64


def _definition_counts(body: list[ast.stmt]) -> dict[str, int]:
    """How often ``body`` binds each name, a nested body and an update of an
    element (``acc[vec_lane_1] = ...``, ``values.append(...)``) included."""
    counts: dict[str, int] = {}
    for stmt in body:
        for node in ast.walk(stmt):
            name = None
            if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
                name = node.id
            elif (
                isinstance(node, ast.Subscript)
                and not isinstance(node.ctx, ast.Load)
                and isinstance(node.value, ast.Name)
            ):
                name = node.value.id
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "append"
                and isinstance(node.func.value, ast.Name)
            ):
                name = node.func.value.id
            if name is not None:
                counts[name] = counts.get(name, 0) + 1
    return counts


def _scalar_load_roots(
    value: ast.expr, tensor_names: set[str]
) -> frozenset[str] | None:
    """The tensors the element loads of ``value`` read; empty for none of
    them, None for a load of another form or an unknown address."""
    roots: set[str] = set()
    for node in ast.walk(value):
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id in tensor_names
        ):
            # A gather's bare ``idx[i]``.
            return None
        access = match_packet_access(node)
        if access is None:
            continue
        found = _address_roots(access.pointer, tensor_names)
        if access.kind != "load" or not found:
            return None
        roots |= found
    return frozenset(roots)


def _split(
    loop: ast.For,
    width: int,
    tensor_names: set[str],
    disjoint: Collection[frozenset[str]],
    new_var: Callable[[str], str],
) -> list[ast.stmt] | None:
    body = loop.body
    written, unknown = _collect_write_roots(body, tensor_names)
    if unknown or not written:
        return None
    counts = _definition_counts(body)
    # The statements that can move: a single definition over values of the
    # loop that can move as well, or that nothing in the loop binds.
    movable: dict[str, ast.stmt] = {}
    loads: list[str] = []
    for stmt in body:
        assigned = name_assignment(stmt)
        if (
            assigned is None
            or counts[assigned[0]] != 1
            or not _is_proven_relocatable_assignment(stmt, allow_load=True)
            or any(name in counts and name not in movable for name in names_read(stmt))
        ):
            continue
        name, value = assigned
        roots = _scalar_load_roots(value, tensor_names)
        if roots is None or tensor_roots_may_alias(roots, frozenset(written), disjoint):
            continue
        movable[name] = stmt
        if roots:
            loads.append(name)
    if not loads or len(loads) * width > _MAX_HELD_VALUES:
        return None
    needed: set[str] = set()
    pending = list(loads)
    while pending:
        name = pending.pop()
        if name not in needed:
            needed.add(name)
            pending += names_read(movable[name]) & set(movable)
    assert isinstance(loop.target, ast.Name)
    lists = {name: new_var("_lane_loads") for name in loads}
    first = deep_clone(loop)
    first.body = []
    second = []
    for stmt in body:
        assigned = name_assignment(stmt)
        name = None if assigned is None else assigned[0]
        if name is not None and movable.get(name) is stmt and name in needed:
            first.body.append(deep_clone(stmt))
            if name in lists:
                first.body.append(
                    statement_from_string(f"{lists[name]}.append({name})")
                )
                stmt = statement_from_string(
                    f"{name} = {lists[name]}[{loop.target.id}]"
                )
        second.append(stmt)
    loop.body = second
    opened = [statement_from_string(f"{name} = []") for name in lists.values()]
    return [*opened, first, loop]


def issue_vector_loads_first(
    body: list[ast.stmt],
    *,
    tensor_names: set[str],
    proven_disjoint_tensor_pairs: Collection[frozenset[str]],
    new_var: Callable[[str], str],
) -> list[ast.stmt]:
    """Issue every lane's scalar loads ahead of the stores of its V-loop."""
    result: list[ast.stmt] = []
    for stmt in body:
        # Lanes 0 to V - 1 in order, which the lists are indexed by: a reverse
        # scan's ``range_constexpr(V - 1, -1, -1)`` is no such loop.
        width = loop_extent(stmt, kinds=("constexpr",))
        if width is not None and not any(
            isinstance(node, ast.For) for node in ast.walk(stmt) if node is not stmt
        ):
            assert isinstance(stmt, ast.For)
            split = _split(
                stmt, width, tensor_names, proven_disjoint_tensor_pairs, new_var
            )
            if split is not None:
                result.extend(split)
                continue
        for field in ("body", "orelse"):
            inner = getattr(stmt, field, None)
            if isinstance(inner, list) and inner:
                setattr(
                    stmt,
                    field,
                    issue_vector_loads_first(
                        inner,
                        tensor_names=tensor_names,
                        proven_disjoint_tensor_pairs=proven_disjoint_tensor_pairs,
                        new_var=new_var,
                    ),
                )
        result.append(stmt)
    return result

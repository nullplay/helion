"""Sink transposed outer-axis stores out of nested constexpr V-loops.

The store half of ``hoist_transposed_vector_loads``.  A thread that holds a
2-D register tile (two axes with ``cute_vector_widths`` above 1) packs the
accesses along the inner V-loop's axis; an output contiguous along the outer
one is stored an element at a time.  A tile written both ways,

    out[tile_z, tile_y, tile_x] = v       # contiguous along x
    out_t[tile_z, tile_y, tile_x] = v     # a view contiguous along y

with 8 lanes of ``y`` and 16 of ``x`` per thread::

    for vec_lane_1 in cutlass.range_constexpr(8):
        indices_1 = lane_base_1 + cutlass.Int32(vec_lane_1)
        for lane_2 in range(1):
            lane_base_2 = ...
            _tile_unroll_vec_2_0 = cute.arch.load(<x + lane_base_2>, <16 lanes>)
            _tile_store_vals_2_0 = []
            for vec_lane_2 in cutlass.range_constexpr(16):
                indices_2 = lane_base_2 + cutlass.Int32(vec_lane_2)
                v = cutlass.Uint16(_tile_unroll_vec_2_0[vec_lane_2]).bitcast(...)
                (out_t.iterator + ... + indices_1 * out_t.layout.stride[1]
                    + indices_2 * out_t.layout.stride[2]).store(v)
                _tile_store_vals_2_0.append(v.bitcast(cutlass.Uint16))
            _cute_store_u16_vec(<out + lane_base_2>, _tile_store_vals_2_0)

issues 128 two-byte stores into ``out_t``.  This pass collects the tile's
values and flushes them in packets behind the outer loop::

    _reg2d_store_0 = []
    for vec_lane_1 in cutlass.range_constexpr(8):
        ...
            for vec_lane_2 in cutlass.range_constexpr(16):
                ...
                _reg2d_store_0.append(v.bitcast(cutlass.Uint16))
            _cute_store_u16_vec(<out + lane_base_2>, _tile_store_vals_2_0)
    for vec_lane_2 in cutlass.range_constexpr(8):
        indices_2 = lane_base_2 + cutlass.Int32(vec_lane_2 * 2)
        _cute_store_u16_vec(
            out_t.iterator + ... + lane_base_1 * out_t.layout.stride[1]
            + indices_2 * out_t.layout.stride[2],
            _reg2d_store_0[vec_lane_2 * 2 :: 16]
            + _reg2d_store_0[vec_lane_2 * 2 + 1 :: 16],
        )

A packet holds one inner lane's ``V_A`` values, or, where the inner axis
steps by exactly ``V_A`` elements (``out_t``'s dims of 8 and 128 are one run
of memory), several lanes' up to the target's widest packet: here 32 bytes,
two ``x`` of 8 ``y``.  Memory is written in 32-byte sectors on SM100, and
16-byte packets of a tile stored both ways ran 1.2 times as long on a B200.

A store is taken where the packets write exactly its elements: its address
steps by one along the outer axis, every other term is a multiple of the
packet with ``lane_base_A`` aligned, no two elements share an address, the
tensor's base is aligned, and its mask, if any, is one value for all lanes of
a packet.  It moves behind the rest of the nest, so its tensor must be proven
disjoint from every other tensor the nest names, and the nest may hold no call
of unknown effect.  Any other store stays where it is.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..ast_extension import statement_from_string
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import is_constexpr_range
from ._ast_pass_utils import loop_extent
from ._ast_pass_utils import loop_target_names
from ._ast_pass_utils import name_assignment
from ._ast_pass_utils import names_read
from ._ast_pass_utils import names_stored_or_deleted
from ._ast_pass_utils import parse_expr
from ._ast_pass_utils import tensor_roots_may_alias
from .emitters.lane_packets import _CUTE_VECTOR_UNROLL_CARRIER
from .hoist_transposed_vector_loads import _collect_write_roots
from .hoist_transposed_vector_loads import _count_name_stores
from .hoist_transposed_vector_loads import _expand_local_names
from .hoist_transposed_vector_loads import _expr_divisible_by
from .hoist_transposed_vector_loads import _is_range_one_loop
from .hoist_transposed_vector_loads import _match_affine_step1
from .hoist_transposed_vector_loads import _match_iterator_ptr
from .hoist_transposed_vector_loads import _match_tensor_stride
from .hoist_transposed_vector_loads import _replace_name
from .hoist_transposed_vector_loads import _replace_name_with_const
from .hoist_transposed_vector_loads import _rewrite_mask_for_base
from .hoist_transposed_vector_loads import _stmt_is_pure_expr_assign
from .hoist_transposed_vector_loads import _unwrap_cast
from .packet_access import match_packet_access

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Mapping

    import torch

    from .packet_access import PacketAccess

# The bytes a thread collects for its stores: two tiles of the hoisted loads'
# budget (a tile written both ways keeps one set of values for the two).
_MAX_SUNK_BYTES = 512
# The narrowest packet worth its registers: an 8-byte store moves four bf16.
_MIN_PACKET_BYTES = 8
_FLUSH_BY_CARRIER = {
    "cutlass.Uint16": "_cute_store_u16_vec",
    "cutlass.Uint32": "_cute_store_u32_vec",
}


@dataclass(frozen=True)
class _Axis:
    """A V-loop's axis: ``index = base + lane`` over ``width`` lanes."""

    lane: str
    index: str
    base: str
    width: int


@dataclass(frozen=True)
class _Nest:
    """An outer V-loop around an inner one, through single-trip lane loops."""

    outer: _Axis
    inner: _Axis
    inner_loop: ast.For
    # The single-trip lane loops between the two.
    lane_loops: list[ast.For]
    # The inner axis's setup (``lane_base_2 = ...``) of a single-trip lane
    # loop, which the flushes read behind it: each statement with the body it
    # leaves and its form above the nest.
    setup: list[tuple[list[ast.stmt], ast.stmt, ast.stmt]]
    # The definitions the setup and the statements above the nest give.
    defs: dict[str, ast.expr]
    # Pure definitions of the two loop bodies, for the masks they build.
    local_defs: dict[str, ast.expr]


@dataclass(frozen=True)
class _Store:
    """A store of the nest whose packets are written behind it: a scalar store
    of the inner loop's body, contiguous along the outer axis, or the packet
    flush behind the inner loop, whose neighbors along the outer axis join."""

    body: list[ast.stmt]
    stmt: ast.stmt
    pointer: ast.expr
    # What the nest appends to the collected values, and the plain flush.
    value: str
    helper: str
    mask: ast.expr | None
    # The axis a packet runs along, whose lanes it holds all of, and the
    # other one, of which it holds ``lanes``.
    along: _Axis
    across: _Axis
    lanes: int


def _indexed_axis(loop: ast.For) -> _Axis | None:
    """The axis of a constexpr V-loop, from its one ``index = base + lane``."""
    width = loop_extent(loop)
    if width is None or width < 2 or not is_constexpr_range(loop):
        return None
    assert isinstance(loop.target, ast.Name)
    steps = [
        step
        for stmt in loop.body
        if (step := _match_affine_step1(stmt, loop.target.id)) is not None
    ]
    if len(steps) != 1 or _count_name_stores(loop.body, steps[0][0]) != 1:
        return None
    return _Axis(loop.target.id, *steps[0], width)


def _match_nest(loop: ast.For, outer_defs: Mapping[str, ast.expr]) -> _Nest | None:
    outer = _indexed_axis(loop)
    if outer is None:
        return None
    stored = names_stored_or_deleted(loop) | {n.id for n in loop_target_names(loop)}
    if outer.base in stored or outer.base not in outer_defs:
        return None
    defs = dict(outer_defs)
    local_defs: dict[str, ast.expr] = {}
    setup: list[tuple[list[ast.stmt], ast.stmt, ast.stmt]] = []
    lane_loops: list[ast.For] = []
    body = loop.body
    while True:
        loops = [stmt for stmt in body if isinstance(stmt, ast.For)]
        if len(loops) != 1:
            return None
        single_trip = _is_range_one_loop(loops[0])
        for stmt in body[: body.index(loops[0])]:
            assigned = name_assignment(stmt)
            if assigned is None:
                return None
            if _stmt_is_pure_expr_assign(stmt) and assigned[0] != outer.index:
                local_defs[assigned[0]] = assigned[1]
        if single_trip is None:
            break
        for stmt in loops[0].body:
            assigned = name_assignment(stmt)
            if (
                assigned is None
                or isinstance(assigned[1], ast.List)
                or not _stmt_is_pure_expr_assign(stmt)
                or names_read(assigned[1]) & (stored - {single_trip})
                or assigned[0] in defs
                or _count_name_stores(loop.body, assigned[0]) != 1
            ):
                continue
            above = _replace_name_with_const(stmt, single_trip, 0)
            assert isinstance(above, ast.Assign)
            setup.append((loops[0].body, stmt, above))
            defs[assigned[0]] = above.value
            stored.discard(assigned[0])
        lane_loops.append(loops[0])
        body = loops[0].body
    inner = _indexed_axis(loops[0])
    if inner is None or inner.base not in defs:
        return None
    for stmt in loops[0].body:
        assigned = name_assignment(stmt)
        if (
            assigned is not None
            and assigned[0] != inner.index
            and _stmt_is_pure_expr_assign(stmt)
            and _count_name_stores(loop.body, assigned[0]) == 1
        ):
            local_defs[assigned[0]] = assigned[1]
    return _Nest(outer, inner, loops[0], lane_loops, setup, defs, local_defs)


def _guarded(stmt: ast.stmt) -> tuple[ast.stmt, ast.expr | None]:
    """The one statement under ``if MASK: ... else: pass`` and ``MASK``."""
    if (
        isinstance(stmt, ast.If)
        and len(stmt.body) == 1
        and all(isinstance(other, ast.Pass) for other in stmt.orelse)
    ):
        return stmt.body[0], stmt.test
    return stmt, None


def _access_of(stmt: ast.stmt) -> tuple[PacketAccess, ast.expr | None] | None:
    """The scalar store or packet flush ``stmt`` is, and its mask."""
    inner, mask = _guarded(stmt)
    access = match_packet_access(inner.value) if isinstance(inner, ast.Expr) else None
    if access is None or access.kind not in ("store", "flush"):
        return None
    return access, mask


class _Sinker:
    def __init__(
        self,
        *,
        tensors: Mapping[str, torch.Tensor],
        base_aligned: Callable[[torch.Tensor, int], bool],
        proven_disjoint_tensor_pairs: Collection[frozenset[str]],
        proven_tensor_stride_values: Mapping[tuple[str, int], int],
        constexpr_values: Mapping[str, int],
        max_packet_bytes: int,
        flush_names: Mapping[str, str],
        new_var: Callable[[str], str],
    ) -> None:
        self.tensors = tensors
        self.base_aligned = base_aligned
        self.disjoint = proven_disjoint_tensor_pairs
        self.strides = proven_tensor_stride_values
        self.constexpr_values = constexpr_values
        self.max_packet_bytes = max_packet_bytes
        self.flush_names = flush_names
        self.new_var = new_var

    def divisible(self, expr: ast.expr, by: int, defs: Mapping[str, ast.expr]) -> bool:
        return _expr_divisible_by(expr, by, defs, self.constexpr_values)

    def stride_of(
        self, term: ast.expr, index: str, tensor_name: str
    ) -> tuple[int | None, int | None]:
        """The stride of ``index * T.layout.stride[d]`` and ``d``; 1 and None
        for a bare index."""
        term = _unwrap_cast(term)
        if isinstance(term, ast.Name) and term.id == index:
            return 1, None
        if not isinstance(term, ast.BinOp) or not isinstance(term.op, ast.Mult):
            return None, None
        for operand, factor in ((term.left, term.right), (term.right, term.left)):
            operand = _unwrap_cast(operand)
            if isinstance(operand, ast.Name) and operand.id == index:
                return _match_tensor_stride(
                    factor, tensor_name, self.strides, self.constexpr_values
                )
        return None, None

    def packet_lanes(
        self,
        nest: _Nest,
        along: _Axis,
        across: _Axis,
        first: str,
        tensor_name: str,
        terms: list[ast.expr],
        available: set[str],
    ) -> int | None:
        """How many lanes of ``across`` a packet of the store holds beside all
        of ``along``, whose stride-1 term of the address reads ``first`` (the
        lane's index, or ``lane_base`` in a flush); None for no packet."""
        tensor = self.tensors[tensor_name]
        stride = dim = None
        rest = []
        firsts = 0
        for term in terms:
            reads = names_read(term)
            if first in reads:
                unit, dim = self.stride_of(term, first, tensor_name)
                if unit != 1:
                    return None
                firsts += 1
            elif across.index in reads:
                if stride is not None:
                    return None
                stride, _ = self.stride_of(term, across.index, tensor_name)
                if stride is None:
                    return None
            elif not reads <= available | {tensor_name}:
                return None
            else:
                rest.append(term)
        # With a stride of 0 the lanes of ``across`` store one address.
        if firsts != 1 or not stride:
            return None
        # Lanes of ``across`` join a packet where ``along`` is one tile of the
        # whole dim, which ``across`` steps over: ``lane_base`` is then 0.
        joined = (
            stride == along.width
            and dim is not None
            and tensor.size(dim) == along.width
        )
        lanes = across.width if joined else 1
        while lanes:
            width = lanes * along.width
            nbytes = width * tensor.dtype.itemsize
            if (
                _MIN_PACKET_BYTES <= nbytes <= self.max_packet_bytes
                and nbytes & (nbytes - 1) == 0
                and stride * lanes % width == 0
                and self.divisible(nest.defs[across.base], lanes, nest.defs)
                and self.divisible(nest.defs[along.base], along.width, nest.defs)
                and all(self.multiple(term, width, tensor_name, nest) for term in rest)
                and self.base_aligned(tensor, nbytes)
            ):
                return lanes
            lanes //= 2
        return None

    def multiple(
        self, term: ast.expr, width: int, tensor_name: str, nest: _Nest
    ) -> bool:
        if self.divisible(term, width, nest.defs):
            return True
        if not isinstance(term, ast.BinOp) or not isinstance(term.op, ast.Mult):
            return False
        return any(
            (
                stride := _match_tensor_stride(
                    factor, tensor_name, self.strides, self.constexpr_values
                )[0]
            )
            is not None
            and stride % width == 0
            for factor in (term.left, term.right)
        )

    def packet_mask(
        self,
        mask: ast.expr,
        nest: _Nest,
        along: _Axis,
        across: _Axis,
        lanes: int,
        available: set[str],
    ) -> ast.expr | None:
        """``mask`` over a packet's elements, in terms of ``along``'s base and
        the packet's first ``across`` index; None where they may differ."""
        expr = _rewrite_mask_for_base(
            _expand_local_names(mask, nest.local_defs),
            along.index,
            along.base,
            along.width,
            nest.defs,
            self.constexpr_values,
        )
        if expr is not None and lanes > 1:
            index = across.index
            expr = _rewrite_mask_for_base(
                expr, index, index, lanes, nest.defs, self.constexpr_values
            )
        if expr is None or not names_read(expr) <= available | {across.index}:
            return None
        return expr

    def collector_is_whole(self, loop: ast.For, nest: _Nest, name: str) -> bool:
        """Whether ``name`` is the list of one element per inner lane: opened
        beside the inner loop, appended to once in its body, flushed once."""
        body = nest.lane_loops[-1].body if nest.lane_loops else loop.body
        opened = [
            stmt
            for stmt in body[: body.index(nest.inner_loop)]
            if (assigned := name_assignment(stmt)) is not None
            and assigned[0] == name
            and isinstance(assigned[1], ast.List)
            and not assigned[1].elts
        ]
        appended = [
            stmt
            for stmt in nest.inner_loop.body
            if isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and call_path_str(stmt.value.func) == f"{name}.append"
        ]
        uses = sum(
            isinstance(node, ast.Name) and node.id == name for node in ast.walk(loop)
        )
        return len(opened) == len(appended) == 1 and uses == 3

    def find(self, loop: ast.For, nest: _Nest) -> list[_Store]:
        """The stores to sink, one per tensor the nest names nowhere else."""
        names = set(self.tensors)
        _, unknown = _collect_write_roots(loop.body, names)
        if unknown:
            return []
        stored = names_stored_or_deleted(loop) | {n.id for n in loop_target_names(loop)}
        for _, stmt, _ in nest.setup:
            stored -= names_stored_or_deleted(stmt)
        available = set(nest.defs) - stored
        available |= {"cutlass", "cute", *self.constexpr_values}
        uses = [
            node.id
            for node in ast.walk(loop)
            if isinstance(node, ast.Name) and node.id in names
        ]
        flushes = nest.lane_loops[-1].body if nest.lane_loops else loop.body
        flushes = flushes[flushes.index(nest.inner_loop) + 1 :]
        candidates = [(nest.inner_loop.body, stmt) for stmt in nest.inner_loop.body]
        candidates += [
            (nest.lane_loops[-1].body if nest.lane_loops else loop.body, stmt)
            for stmt in flushes
        ]
        stores = []
        budget = _MAX_SUNK_BYTES
        for body, stmt in candidates:
            found = _access_of(stmt)
            pointer = None if found is None else _match_iterator_ptr(found[0].pointer)
            if found is None or pointer is None:
                continue
            access, mask = found
            name, terms = pointer
            tensor = self.tensors.get(name)
            carrier = (
                None
                if tensor is None
                else _CUTE_VECTOR_UNROLL_CARRIER.get(tensor.dtype)
            )
            helper = _FLUSH_BY_CARRIER.get(carrier or "")
            if tensor is None or helper is None:
                continue
            own = sum(
                isinstance(node, ast.Name) and node.id == name
                for node in ast.walk(stmt)
            )
            nbytes = nest.outer.width * nest.inner.width * tensor.dtype.itemsize
            if (
                nbytes > budget
                or uses.count(name) != own
                or tensor_roots_may_alias(
                    frozenset({name}), frozenset(uses) - {name}, self.disjoint
                )
            ):
                continue
            if access.kind == "store":
                along, across, first = nest.outer, nest.inner, nest.outer.index
                value = f"({ast.unparse(access.call.args[0])}).bitcast({carrier})"
            else:
                along, across, first = nest.inner, nest.outer, nest.inner.base
                values = access.flushed_values()
                if (
                    access.helper != helper
                    or values is None
                    or values[1] is not None
                    or not self.collector_is_whole(loop, nest, values[0])
                ):
                    continue
                value = values[0]
            lanes = self.packet_lanes(
                nest, along, across, first, name, terms, available
            )
            if lanes is None or (lanes == 1 and access.kind == "flush"):
                continue
            if mask is not None:
                mask = self.packet_mask(mask, nest, along, across, lanes, available)
                if mask is None:
                    continue
            budget -= nbytes
            address = _replace_name(access.pointer, along.index, along.base)
            stores.append(
                _Store(body, stmt, address, value, helper, mask, along, across, lanes)
            )
        return stores

    def flush(self, nest: _Nest, store: _Store, values: str) -> ast.stmt:
        across, lanes = store.across, store.lanes
        first = across.lane if lanes == 1 else f"{across.lane} * {lanes}"
        packet = " + ".join(
            # The scalar store's values are in the nest's order, all inner
            # lanes of an outer one after another; a flush's are its lists.
            f"{values}[{first}{f' + {k}' if k else ''}"
            f"{f' :: {across.width}' if across is nest.inner else ''}]"
            for k in range(lanes)
        )
        helper = self.flush_names.get(store.helper, store.helper)
        call = f"{helper}({ast.unparse(store.pointer)}, {packet})"
        if store.mask is not None:
            call = f"if {ast.unparse(store.mask)}:\n        {call}\n    else:\n        pass"
        return statement_from_string(
            f"for {across.lane} in cutlass.range_constexpr({across.width // lanes}):\n"
            f"    {across.index} = {across.base} + cutlass.Int32({first})\n"
            f"    {call}"
        )

    def sink(
        self, loop: ast.For, defs: Mapping[str, ast.expr]
    ) -> list[ast.stmt] | None:
        nest = _match_nest(loop, defs)
        if nest is None:
            return None
        stores = self.find(loop, nest)
        if not stores:
            return None
        above = []
        for body, stmt, constant in nest.setup:
            body.remove(stmt)
            above.append(constant)
        for lane_loop in nest.lane_loops:
            # A device loop cannot grow a trace-time list it did not open
            # (TYPE_UNSTABLE_JOIN); its one trip unrolls as well.
            lane_loop.iter = parse_expr("cutlass.range_constexpr(1)")
        behind = []
        for store in stores:
            values = self.new_var("_reg2d_store")
            above.append(statement_from_string(f"{values} = []"))
            store.body[store.body.index(store.stmt)] = statement_from_string(
                f"{values}.append({store.value})"
            )
            behind.append(self.flush(nest, store, values))
        return [*above, loop, *behind]

    def block(
        self, stmts: list[ast.stmt], outer_defs: Mapping[str, ast.expr]
    ) -> list[ast.stmt]:
        defs = dict(outer_defs)
        result: list[ast.stmt] = []
        for stmt in stmts:
            sunk = self.sink(stmt, defs) if isinstance(stmt, ast.For) else None
            if sunk is not None:
                result.extend(sunk)
            else:
                result.append(stmt)
                if isinstance(stmt, ast.For):
                    child = dict(defs)
                    written = names_stored_or_deleted(stmt)
                    written |= {name.id for name in loop_target_names(stmt)}
                    single_trip = _is_range_one_loop(stmt)
                    if single_trip is None:
                        child = {k: v for k, v in child.items() if k not in written}
                    else:
                        child[single_trip] = ast.Constant(value=0)
                    stmt.body = self.block(stmt.body, child)
                elif isinstance(stmt, ast.If):
                    stmt.body = self.block(stmt.body, defs)
                    stmt.orelse = self.block(stmt.orelse, defs)
            assigned = name_assignment(stmt)
            if assigned is not None:
                defs[assigned[0]] = assigned[1]
                continue
            for name in names_stored_or_deleted(stmt) | {
                target.id for target in loop_target_names(stmt)
            }:
                defs.pop(name, None)
        return result


def sink_transposed_vector_stores(
    body: list[ast.stmt],
    *,
    tensors: Mapping[str, torch.Tensor],
    base_aligned: Callable[[torch.Tensor, int], bool],
    proven_disjoint_tensor_pairs: Collection[frozenset[str]],
    proven_tensor_stride_values: Mapping[tuple[str, int], int],
    constexpr_values: Mapping[str, int],
    max_packet_bytes: int,
    flush_names: Mapping[str, str],
    new_var: Callable[[str], str],
) -> list[ast.stmt]:
    """Sink transposed outer-axis stores out of nested constexpr V-loops.

    ``flush_names`` names the cache-policy form of each packet flush
    (``packet_flush_names.PACKET_FLUSH_BY_POLICY``)."""
    return _Sinker(
        tensors=tensors,
        base_aligned=base_aligned,
        proven_disjoint_tensor_pairs=proven_disjoint_tensor_pairs,
        proven_tensor_stride_values=proven_tensor_stride_values,
        constexpr_values=constexpr_values,
        max_packet_bytes=max_packet_bytes,
        flush_names=flush_names,
        new_var=new_var,
    ).block(body, {})

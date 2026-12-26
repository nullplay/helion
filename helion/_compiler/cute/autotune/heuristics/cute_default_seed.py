"""What lets a seed be the config of a kernel that runs without a search.

A search measures the seeds, and a user who asks for one gets the config that it finds.
Nobody asked for another config of an untuned kernel.  So a rule that gives it one
(``cute_column_sum_default``, ``CuteResidentReductionHeuristic.promote_for_column_carry``)
asks here whether the kernel computes the same in other tiles, and whether its packets
stay aligned.
"""

from __future__ import annotations

import ast
import collections
import contextlib
import itertools
import math
import operator
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import sympy
import torch

from .....language import _rounded_ops
from .....language import _tracing_ops
from .....language.creation_ops import full as language_full
from .....language.memory_ops import load as language_load
from .....language.memory_ops import store as language_store
from .....language.tile_ops import tile_begin
from .....language.tile_ops import tile_end
from .....language.tile_ops import tile_id
from .....language.tile_ops import tile_index
from .....language.view_ops import subscript
from ....ast_extension import ExtendedAST
from ....ast_extension import LoopType
from ....compile_environment import _symint_expr
from ....inductor_lowering import ReductionLowering
from ....inductor_lowering import SympyExprLowering
from ....node_masking import METADATA_TARGETS
from ....node_masking import loop_carries
from ...memory_ops import _CUTE_RESHAPES
from ...memory_ops import _cute_pointwise
from .cute_nest_storage import host_tensor_accesses
from .cute_nest_storage import proven_apart

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

    from .....runtime.kernel import BoundKernel
    from ....host_function import HostFunction
    from ....node_masking import LoopCarry
    from ....type_info import TypeInfo

# How a loop takes the rows of its tile into the value that it carries, and the
# reduction of the rows that goes with it.
_FOLDS: dict[object, str] = {
    torch.ops.aten.add.Tensor: "sum",
    torch.ops.aten.mul.Tensor: "prod",
    torch.ops.aten.maximum.default: "max",
    torch.ops.aten.minimum.default: "min",
}
# The value that each of them starts at, as if it had folded nothing.
_NOTHING = {"sum": 0, "prod": 1, "max": -math.inf, "min": math.inf}
# The host code's allocations that hold nothing.
_NO_VALUES = (torch.empty, torch.empty_like, torch.zeros, torch.zeros_like)
# What computes the same in any tile beside pointwise values: the memory, the index of
# an element, constants, what the tracer writes for a loop, the division of a mean,
# whose sum is a node of its own, and the products and quotients that Helion rounds.
_IN_ANY_TILE = frozenset(
    {
        language_full,
        language_load,
        language_store,
        operator.getitem,
        torch.ops.aten.expand.default,
        torch.ops.aten.full.default,
        torch.ops.aten.mean.dim,
        torch.ops.aten.scalar_tensor.default,
        torch.ops.prims.iota.default,
        _rounded_ops._div_rn,
        _rounded_ops._mul_rn,
        _tracing_ops._for_loop,
        _tracing_ops._host_tensor,
        _tracing_ops._mask_to,
        _tracing_ops._new_var,
        _tracing_ops._phi,
    }
)


@contextlib.contextmanager
def _inside(bound: BoundKernel[Any]) -> Iterator[None]:
    """The environment and the host function of ``bound``, for what reads the current
    ones."""
    assert bound.host_function is not None
    environment = contextlib.nullcontext() if bound.env.has_current() else bound.env
    with environment, bound.host_function:
        yield


def _grid(node: ast.AST) -> ast.For | None:
    """``node`` if it is a loop over the blocks of the grid, whose body is the kernel."""
    if (
        isinstance(node, ast.For)
        and isinstance(node, ExtendedAST)
        and node._loop_type is LoopType.GRID
    ):
        return node
    return None


def _args(node: torch.fx.Node) -> Any:  # noqa: ANN401
    """The arguments of ``node``, without the union of what an FX graph can hold."""
    return node.args


def _sizes(value: object) -> list[object]:
    """The sizes of the tensor ``value``, or the size ``value`` alone, those of a tile as
    sympy expressions."""
    shape = value.shape if isinstance(value, torch.Tensor) else (value,)
    symbolic = (torch.SymInt, torch.SymFloat)
    return [
        _symint_expr(cast("torch.SymInt", n)) if isinstance(n, symbolic) else n
        for n in shape
    ]


def _values_read(node: torch.fx.Node) -> list[torch.fx.Node]:
    """The numbers that ``node`` takes for values: ``x * tile_y.block_size``,
    ``x[tile_y.block_size // 2]``.  Those in a list are a shape, and a size alone in a
    subscript names its tile."""
    args = _args(node)
    operands = [*args, *node.kwargs.values()]
    if node.target in (language_load, language_store):
        for entry in args[1]:
            if isinstance(entry, slice):
                operands += [entry.start, entry.stop, entry.step]
            elif isinstance(entry, torch.fx.Node) and not isinstance(
                _sizes(entry.meta.get("val"))[0], sympy.Symbol
            ):
                operands.append(entry)
    elif node.target is _tracing_ops._for_loop:
        operands += [*args[1], *args[2], *args[3]]
    return [
        operand
        for operand in operands
        if isinstance(operand, torch.fx.Node)
        and not isinstance(operand.meta.get("val"), torch.Tensor)
    ]


def _runs_a_tile(loop: torch.fx.Node) -> torch.fx.Node | None:
    """The tile ``rows`` of ``hl.tile(rows.begin, rows.end)``, a loop over its rows
    whatever they are."""
    _graph, first, last, *_ = _args(loop)
    if (
        len(first) == 1
        and isinstance(first[0], torch.fx.Node)
        and isinstance(last[0], torch.fx.Node)
        and (first[0].target, last[0].target) == (tile_begin, tile_end)
        and first[0].args == last[0].args
    ):
        return _args(first[0])[0]
    return None


def _read_once(node: torch.fx.Node) -> bool:
    """Whether one node reads the elements of ``node``, and not only its sizes."""
    return sum(user.target not in METADATA_TARGETS for user in node.users) == 1


def _folded_rows(carry: LoopCarry) -> set[torch.fx.Node] | None:
    """The reductions that a loop folds into ``carry``: both sums of ``acc = acc +
    a.sum(0) + b.sum(0)``.  None where it does more than that."""
    update = carry.update
    kind = _FOLDS.get(update.target) if isinstance(update, torch.fx.Node) else None
    rows: set[torch.fx.Node] = set()
    before = 0
    pending: list[object] = [update]
    while pending:
        node = pending.pop()
        if (
            kind is None
            or not isinstance(node, torch.fx.Node)
            or not _read_once(node)
            or node.kwargs
        ):
            return None
        lowering = node.meta.get("lowering")
        if _FOLDS.get(node.target) == kind:
            pending += _args(node)
        elif isinstance(lowering, ReductionLowering):
            if lowering.reduction_type != kind:
                return None
            rows.add(node)
        elif node.target is _tracing_ops._new_var:
            if node.args[0] is not carry.placeholder:
                return None
            before += 1
        else:
            return None
    return rows if before == 1 and _read_once(carry.placeholder) else None


def _rounds(value: object) -> bool:
    """Whether a sum that is kept in ``value`` loses bits: bf16 has 8 of the 24 of fp32."""
    return (
        isinstance(value, torch.Tensor)
        and value.dtype.is_floating_point
        and value.dtype.itemsize < torch.float32.itemsize
    )


def _rounds_its_sums(carry: LoopCarry, rows: set[torch.fx.Node]) -> bool:
    """Whether a loop rounds the sum of each tile, or what it has so far."""
    assert isinstance(carry.update, torch.fx.Node)
    return _FOLDS[carry.update.target] in ("sum", "prod") and any(
        _rounds(node.meta["val"]) for node in (*rows, carry.phi)
    )


def _starts_at_nothing(carry: LoopCarry) -> bool:
    """Whether the start of a fold adds nothing to it.  A part that starts at 1.0 adds
    a 1.0 for every tile."""
    assert isinstance(carry.update, torch.fx.Node)
    return (
        carry.init.target in (language_full, torch.ops.aten.full.default)
        and _args(carry.init)[1] == _NOTHING[_FOLDS[carry.update.target]]
    )


def _place(access: torch.fx.Node) -> tuple[object, ...]:
    """The index of a load or a store, with the symbol of a tile for a tile, so that it
    is the same in two graphs."""
    return tuple(
        ("slice", entry.start, entry.stop, entry.step)
        if isinstance(entry, slice)
        else _sizes(entry.meta["val"])[0]
        if isinstance(entry, torch.fx.Node)
        and not isinstance(entry.meta["val"], torch.Tensor)
        else entry
        for entry in _args(access)[1]
    )


def _tiles_share_no_memory(bound: BoundKernel[Any]) -> bool:
    """Whether a grid touches what it stores only at the place where it stores it.

    ``x[tile_y, tile_x] = v`` beside ``v = x[tile_y, tile_x] * 0.5`` does.  But ::

        for tile_y in hl.tile(1024):
            y[tile_y, tile_x] = x[tile_y, tile_x]
            acc = acc + y[1023 - tile_y.index, tile_x].sum(0)

    reads rows in the first tiles of 32 that no tile has written yet, and none in a
    tile of all rows.  The same goes for two tensors that overlap, one row apart.

    Two grids may touch the same tensor, or two halves of one, as ``out[0]`` and
    ``out[1]`` for two sums: they run at the same time in any tile, or the second waits
    for all of the first."""
    from ...row_reduction_carry import phase_region

    assert bound.host_function is not None
    device_ir = bound.host_function.device_ir
    accesses = host_tensor_accesses(device_ir)
    if accesses is None:
        return False
    if not accesses.stores:
        return True
    apart = proven_apart(bound.env, device_ir, accesses.tensors)
    if apart is None:
        return False
    for root in device_ir.root_ids:
        places: dict[str, set[tuple[object, ...]]] = collections.defaultdict(set)
        stored: set[str] = set()
        for info in phase_region(device_ir.graphs, root):
            for node in info.graph.nodes:
                if node.target not in (language_load, language_store):
                    continue
                tensor = _args(node)[0]
                if tensor.target is _tracing_ops._host_tensor:
                    places[_args(tensor)[0]].add(_place(node))
                    if node.target is language_store:
                        stored.add(_args(tensor)[0])
        for name in stored:
            if any(
                other != name and frozenset((other, name)) not in apart
                for other in places
            ) or not all(
                # ``parts[0, :] = a`` and ``parts[1, :] = b``
                any(
                    isinstance(a, int) and isinstance(b, int) and a != b
                    for a, b in zip(one, other, strict=False)
                )
                for one, other in itertools.combinations(places[name], 2)
            ):
                return False
    return True


def _host_only_adds_parts(
    host: HostFunction, tiles_of: Callable[[object], set[sympy.Basic]]
) -> bool:
    """Whether the code around the grids takes the size of a tile only for
    ``block_size=`` and for a tensor with a row for each tile, and takes such a tensor,
    or slices that keep all of its rows, only for sums::

        parts = x.new_empty([(n + block - 1) // block, m])
        for rows in hl.tile(n, block_size=block):
            ...
        return parts.sum(0)

    ``return parts``, ``parts.mean(0)``, ``(parts * parts).sum(0)`` and ``out + block``
    are other results in other tiles.  So is a sum of ``x.new_ones([block])``: the
    rows have to start as zeros, or as nothing."""
    from ....type_info import CallableType
    from ....type_info import CollectionType
    from ....type_info import NumericType
    from ....type_info import TensorAttributeType
    from ....type_info import TensorType

    def info(node: ast.AST) -> TypeInfo | None:
        return node._type_info if isinstance(node, ExtendedAST) else None

    def tiles_in(node: ast.AST) -> set[sympy.Basic]:
        kind = info(node)
        if not isinstance(kind, (CollectionType, NumericType, TensorType)):
            return set()
        values, pending = [], [kind.proxy()]
        while pending:
            value = pending.pop()
            if isinstance(value, (list, tuple)):
                pending += value
            else:
                values.append(value)
        return {tile for value in values for tile in tiles_of(value)}

    def rows_for_tiles(node: ast.AST) -> list[object]:
        """The sizes of the tensor ``node`` that come from a tile."""
        kind = info(node)
        sizes = _sizes(kind.proxy()) if isinstance(kind, TensorType) else []
        return [size for size in sizes if tiles_of(size)]

    def allocates(call: ast.AST) -> bool:
        callee = info(call.func) if isinstance(call, ast.Call) else None
        return (
            isinstance(callee, TensorAttributeType)
            and callee.attr() in ("new_empty", "new_zeros")
        ) or (
            isinstance(callee, CallableType)
            and any(callee.value is factory for factory in _NO_VALUES)
        )

    parents: dict[ast.AST, ast.AST] = {}
    pending: list[ast.AST] = [*host.body]
    while pending:
        node = pending.pop()
        # ``for part in range(4): total = total + parts[part]`` is host code.
        grid = _grid(node)
        for child in ast.iter_child_nodes(node) if grid is None else [grid.iter]:
            parents[child] = node
            pending.append(child)

    def is_right_in_any_tile(node: ast.AST) -> bool:
        parent = parents[node]
        is_tensor = isinstance(info(node), TensorType)
        if isinstance(parent, (ast.List, ast.Tuple)):
            return True
        if isinstance(parent, (ast.Assign, ast.AnnAssign)):
            # ``out[0] = block`` puts it into a tensor.
            targets = (
                parent.targets if isinstance(parent, ast.Assign) else [parent.target]
            )
            names = (ast.Name, ast.Tuple, ast.List, ast.expr_context)
            return all(isinstance(n, names) for t in targets for n in ast.walk(t))
        if isinstance(parent, (ast.BinOp, ast.UnaryOp)):
            return isinstance(info(parent), NumericType)
        if isinstance(parent, ast.keyword):
            return parent.arg == "block_size" or allocates(parents[parent])
        if isinstance(parent, ast.Call):
            return allocates(parent)
        if isinstance(parent, ast.Attribute):
            return parent.attr == "sum" or not isinstance(
                info(parent), TensorAttributeType
            )
        return (
            isinstance(parent, ast.Subscript)
            and isinstance(parent.ctx, ast.Load)
            and parent.value is node
            and is_tensor
            and rows_for_tiles(parent) == rows_for_tiles(node)
        )

    return all(is_right_in_any_tile(node) for node in parents if tiles_in(node))


def same_in_any_tile(bound: BoundKernel[Any], *, rows_in_order: bool = False) -> bool:
    """Whether another tile changes no more of a kernel than the order of its sums.

    ``acc = acc + x[tile_y, tile_x].sum(0)`` adds every row once in any tile.  But
    ``acc = acc + x[tile_y, tile_x].sum(0) + 1.0`` adds a 1.0 for every tile: 489 for
    15625 rows in tiles of 32, and one in a tile of all of them.  So a loop may only
    fold the rows of its tile into what it carries.  And no value may show the tile:
    not ``tile_y.block_size``, not a mean of the tile's rows, not its first row.  Nor
    may memory count the tiles, as ``hl.atomic_add(count, [0], 1)`` does, or a store in
    the loop over ``tile_y`` that has no ``tile_y`` in its index, or carry a value from
    one tile to the next (``_tiles_share_no_memory``).

    Two things are open within a tile, and ``rows_in_order`` says that the seed takes the
    rows one after another, as an even smaller tile would.  ``y[tile_y.index // 48,
    tile_x] = v`` stores 48 rows over each other: one of all rows stays in a tile of all
    rows, and one of the last 32 in tiles of 32.  And ``acc = acc + x[tile_y,
    tile_x].sum(0)`` of bf16 values rounds the sum of each tile to 8 bits: many small
    ones in tiles of 32 rows, and the whole sum in a tile of all of them.

    What ``hl.tile(rows.begin, rows.end)`` sums is a part, and has to go to a row for
    each tile, ``parts[rows.id, :] = acc``, of a tensor that the host code sizes by the
    tile and only adds up (``_host_only_adds_parts``).

    Pointwise values are the same in any tile.  Any other op than those that are known
    to be is taken to show it, an ``if`` too: a fold of its rows in a warp is right in a
    branch, and one across warps would wait for threads that skip it.

    Ask inside ``storage_facts``: without them two arguments could overlap, and a
    kernel that stores to one and loads another is refused.
    """
    from ....device_ir import ForLoopGraphInfo
    from ....device_ir import ReductionLoopGraphInfo

    assert bound.host_function is not None
    graphs = bound.host_function.device_ir.graphs
    blocks = bound.env.block_sizes
    tiled = bound.config_spec.block_sizes.valid_block_ids()
    tiles = {blocks[block].symbol() for block in tiled}

    def tiles_of(value: object) -> set[sympy.Basic]:
        """The tiles that the sizes of ``value``, or the size ``value``, come from."""
        sizes = [size for size in _sizes(value) if isinstance(size, sympy.Expr)]
        return {symbol for size in sizes for symbol in size.free_symbols & tiles}

    def tiles_reduced(node: torch.fx.Node) -> set[sympy.Basic]:
        sources = [tiles_of(source.meta.get("val")) for source in node.all_input_nodes]
        return {tile for source in sources for tile in source} - tiles_of(
            node.meta.get("val")
        )

    def tile_named(node: torch.fx.Node) -> set[sympy.Basic]:
        """The tile of ``rows.id`` or ``rows.begin``, if a config can change it."""
        return tiles_of(_args(node)[0].meta["val"])

    def tiles_stored(store: torch.fx.Node) -> set[object]:
        """The tiles whose elements ``store`` puts at places of their own, or, one after
        another, at places that depend on them."""
        if not rows_in_order:
            return set(_place(store))
        entries = [e for e in _args(store)[1] if isinstance(e, torch.fx.Node)]
        return {tile for entry in entries for tile in tiles_of(entry.meta["val"])}

    def is_a_row_for_each_tile(store: torch.fx.Node, index: torch.fx.Node) -> bool:
        """Whether ``index``, a tile's number, only selects its own row."""
        if store.target is not language_store:
            return False
        tensor, entries, *_ = _args(store)
        sizes = tensor.meta["val"].shape
        return len(sizes) == len(entries) and all(
            entry is not index or tile_named(index) <= tiles_of(size)
            for entry, size in zip(entries, sizes, strict=True)
        )

    def fills_rows_of_other_tiles(store: torch.fx.Node) -> bool:
        """``parts[:, 0] = 1.0``, which writes a 1.0 for every tile."""
        tensor, entries, *_ = _args(store)
        return any(
            tiles_of(size)
            and not (isinstance(entry, torch.fx.Node) and entry.target is tile_id)
            for entry, size in zip(entries, tensor.meta["val"].shape, strict=False)
        )

    def shows_a_tile(node: torch.fx.Node) -> bool:
        target, lowering = node.target, node.meta.get("lowering")
        if target in (tile_begin, tile_end):
            return bool(tile_named(node)) and not all(
                user.target is _tracing_ops._for_loop
                and _runs_a_tile(user)
                and node not in _args(user)[3]
                for user in node.users
            )
        if target is tile_id:
            return bool(tile_named(node)) and not all(
                is_a_row_for_each_tile(user, node) for user in node.users
            )
        if target is language_store and fills_rows_of_other_tiles(node):
            return True
        if isinstance(lowering, ReductionLowering):
            # The sum of a whole row is the same.
            return node not in folded and bool(tiles_reduced(node))
        if target is subscript or target in _CUTE_RESHAPES:
            # The same elements, with a dim of one more or less.
            before, after = (
                [size for size in _sizes(value.meta["val"]) if size != 1]
                for value in (_args(node)[0], node)
            )
            return before != after
        if (
            target in (tile_index, _tracing_ops._get_symnode, *METADATA_TARGETS)
            # Arithmetic of sizes, whose result's uses decide.
            or isinstance(lowering, SympyExprLowering)
        ):
            return False
        return not (target in _IN_ANY_TILE or _cute_pointwise(target)) or any(
            tiles_of(value.meta.get("val")) for value in _values_read(node)
        )

    # The loop of a reduction over a whole row repeats the nodes of the graph it is in.
    calls = [
        node
        for info in graphs
        if not isinstance(info, ReductionLoopGraphInfo)
        for node in info.graph.nodes
        if node.op == "call_function"
    ]
    folded: set[torch.fx.Node] = set()
    with _inside(bound):
        for loop in calls:
            if loop.target is not _tracing_ops._for_loop:
                continue
            body = graphs[_args(loop)[0]]
            carries = loop_carries(loop, body.graph)
            if (
                not isinstance(body, ForLoopGraphInfo)
                or isinstance(body, ReductionLoopGraphInfo)
                or len(carries) != len(_args(body.graph.output_node())[0])
            ):
                return False
            tile = {blocks[block].symbol() for block in body.block_ids}
            stores = body.graph.find_nodes(op="call_function", target=language_store)
            if not all(tile & tiles <= tiles_stored(store) for store in stores):
                return False
            part = _runs_a_tile(loop)
            for carry in carries:
                rows = _folded_rows(carry)
                if (
                    rows is None
                    or any(tiles_reduced(row) != tile for row in rows)
                    or (not rows_in_order and _rounds_its_sums(carry, rows))
                    or (
                        part is not None
                        and tiles_of(part.meta["val"])
                        and not (
                            _starts_at_nothing(carry)
                            and all(
                                user.target is language_store
                                and not _rounds(_args(user)[0].meta["val"])
                                and any(
                                    isinstance(entry, torch.fx.Node)
                                    and entry.target is tile_id
                                    and entry.args == (part,)
                                    for entry in _args(user)[1]
                                )
                                for user in carry.phi.users
                            )
                        )
                    )
                ):
                    return False
                folded |= rows
        return (
            not any(map(shows_a_tile, calls))
            and _tiles_share_no_memory(bound)
            and _host_only_adds_parts(bound.host_function, tiles_of)
        )


def packets_keep_their_base(bound: BoundKernel[Any]) -> bool:
    """Whether a packet that is proven aligned at bind is aligned at launch.

    The proof takes the start of a tensor from stand-ins at storage offset 0.  The
    code before a grid can start one elsewhere (KNOWN_GAPS.md,
    ``cute-packet-base-proof-places-views-on-the-stand-in`` and
    ``cute-packet-base-proof-reads-a-wrapper-offset-at-the-trace``)::

        v = x.as_strided((n,), (1,), 5)
        x.as_strided_(x.shape, x.stride(), x.storage_offset() // 4)

    v starts 5 elements into the storage of x, not into x.  For x[3:] in fp32 the
    proof of ``load_vec(v + 4 * lane)`` counts 8 elements, 32 bytes, and v is at 20.
    The other line moves x from element 4 to 1, and the stand-in stays at 0.

    So that code may only allocate, read sizes and take views that start where
    their tensor does or a known number of elements after it, in calls known to do
    no more.
    """
    from ....type_info import CallableType
    from ....type_info import TensorAttributeType
    from ...promote_output_axis import _READ_ONLY_HOST_CALLS
    from ...promote_output_axis import _READ_ONLY_TENSOR_METHODS
    from ...promote_output_axis import _read_only_host_dsl

    def keeps(node: ast.AST) -> bool:
        if isinstance(node, (ast.Attribute, ast.Subscript)):
            return isinstance(node.ctx, ast.Load)
        if not isinstance(node, ast.Call):
            return not isinstance(node, (ast.NamedExpr, ast.Lambda))
        if any(keyword.arg in (None, "out") for keyword in node.keywords):
            return False
        callee = node.func._type_info if isinstance(node.func, ExtendedAST) else None
        if isinstance(callee, TensorAttributeType):
            return callee.attr() in _READ_ONLY_TENSOR_METHODS - {"as_strided"}
        return isinstance(callee, CallableType) and (
            any(
                callee.value is function
                for function in _READ_ONLY_HOST_CALLS - {torch.as_strided}
            )
            or _read_only_host_dsl(node, callee)
        )

    assert bound.host_function is not None
    body = bound.host_function.body
    grids = [index for index, statement in enumerate(body) if _grid(statement)]
    with _inside(bound):
        for statement in body[: max(grids, default=-1) + 1]:
            if (loop := _grid(statement)) is not None:
                # ``hl.tile(...)`` itself, whose arguments the host computes.
                nodes = list(ast.walk(loop.iter))[1:]
            elif isinstance(statement, (ast.Assign, ast.AnnAssign, ast.Expr)):
                nodes = list(ast.walk(statement))
            else:
                return False
            if not all(map(keeps, nodes)):
                return False
    return True


@contextlib.contextmanager
def storage_facts(bound: BoundKernel[Any], args: tuple[object, ...]) -> Iterator[None]:
    """What ``args`` show of their storage, for a trial render.

    A cached bind records it after the default is chosen.  Without it no packet or
    async copy of even a contiguous ``x[i, j, :]`` is proven aligned, and in ``x[:,
    tile_x] = v`` beside a sum the two tensors could overlap."""
    env = bound.env
    saved = env.bound_runtime_input_specialization_results
    facts = env.codegen_facts()
    try:
        if not saved:
            env.snapshot_runtime_input_specialization_results(
                dict(zip(bound.kernel.signature.parameters, args, strict=False))
            )
        yield
    finally:
        env.bound_runtime_input_specialization_results = saved
        env.restore_codegen_facts(facts)

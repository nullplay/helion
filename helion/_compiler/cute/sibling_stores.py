"""One writer on a SIMT grid's unused sibling thread axes."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING
from typing import cast

from ..compile_environment import CompileEnvironment
from ..device_function import TensorArg
from ..program_id import ForEachProgramID
from ..tile_strategy import PerThreadNDTileStrategy
from .atomic_ops import _leader_test
from .atomic_ops import _nested_statement_lists
from .backend import _cross_thread_constructs
from .backend import _thread_axes_read_outside_leader_guards
from .lane_loops.statements import _PLAIN_LOAD_HELPERS
from .lane_loops.statements import _PLAIN_STORE_HELPERS
from .lane_loops.statements import _address_base
from .lane_loops.statements import _held_pointer_tensors
from .lane_loops.statements import _store_address
from .lane_loops.statements import _tensor_names
from .thread_budget import referenced_thread_axes

if TYPE_CHECKING:
    from ..generate_ast import GenerateAST
    from ..tile_strategy import DeviceGridState


def guard_sibling_stores(codegen: GenerateAST, grid: DeviceGridState) -> None:
    """Register a finalizer for an ordinary, grid-only SIMT body.

    For x[i] beside y[j, k], block=(16, 16, 1) can give the first grid::

        i = offset + cute.arch.thread_idx()[0]
        v = (x.iterator + i).load() + 1
        cute.arch.sync_threads()
        (x.iterator + i).store(v)

    The barrier orders the loads before the stores; all 16 copies still
    write the same address. Guard only the store by thread_idx()[1] == 0,
    not the branch: all threads must still reach the barrier.
    """
    fn = codegen.device_function
    if not isinstance(fn.pid, ForEachProgramID):
        return
    spec = CompileEnvironment.current().config_spec
    strategy = grid.strategy
    if (
        not isinstance(strategy, PerThreadNDTileStrategy)
        or strategy.mma_mode
        or spec.matmul_facts
        or spec.cute_tile_symbolic_fixed_blocks
        or grid.body_finalizers
        or spec.cute_tile_loop_path_reductions.get((tuple(strategy.block_ids),))
        != frozenset()
    ):
        return
    # Only a grid with no nested tile or reduction has its complete tile
    # ownership in root_axis_sizes. A packet's x coordinate may not exist in
    # the AST yet; conversely, an atomic's `if ty == 0` does not own y.
    lanes = fn.cute_state.lanes
    if lanes.sibling_grid_axes is None:
        lanes.sibling_grid_axes = frozenset(
            axis
            for axis, size in enumerate(fn.tile_strategy.thread_block_dims())
            if size > 1
        )
    missing = lanes.sibling_grid_axes.difference(grid.root_axis_sizes)
    if not missing:
        return

    def finish(body: list[ast.AST]) -> None:
        # A specialized owner can distribute work without a literal thread
        # coordinate: `i = warp_idx(); if lane_idx() == 0: out[i] = v`
        # publishes from every warp. Never narrow such a body. Also exclude
        # coordinates read indirectly through the preamble or synthetic axes.
        statements = [
            *fn.preamble,
            *(grid.hoist_parent_statements or ()),
            *grid.outer_prefix,
            *body,
            *grid.outer_suffix,
        ]
        if set(_cross_thread_constructs(statements)).difference(
            _PLAIN_LOAD_HELPERS, _PLAIN_STORE_HELPERS, {"cute.arch.sync_threads"}
        ):
            return
        axes = missing.difference(
            referenced_thread_axes(fn.preamble),
            _thread_axes_read_outside_leader_guards(statements),
        )
        if axes:
            params = {arg.name for arg in fn.arguments if isinstance(arg, TensorArg)}
            _guard_writes(body, axes, params)

    # After wrapping, the packet flush and the scalar store are both present.
    # Before PID dispatch, the persistent phase loops have not copied the
    # case lists yet, so a top-level store and a nested one get the same guard.
    grid.body_finalizers.append(finish)


def _guard_writes(body: list[ast.AST], axes: frozenset[int], params: set[str]) -> None:
    held = _held_pointer_tensors(body)

    def visit(statements: list[ast.stmt]) -> None:
        for i, stmt in enumerate(statements):
            if (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Call)
                and (address := _store_address(stmt.value)) is not None
                and not params.isdisjoint(
                    held.get(id(stmt.value)) or _tensor_names(_address_base(address))
                )
            ):
                statements[i] = ast.fix_missing_locations(
                    ast.copy_location(
                        ast.If(test=_leader_test(axes), body=[stmt], orelse=[]), stmt
                    )
                )
            else:
                for child in _nested_statement_lists(stmt):
                    visit(child)

    visit(cast("list[ast.stmt]", body))

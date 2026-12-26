"""Compute each value of an unrolled row once, and store it where it dies.

A persistent row of several dependent reductions runs one lane loop (a
sweep) per reduction and a last one with every store, and each sweep
recomputes what it needs from the loads on
(``lane_loops.split._split_dependent_lane_reductions``).  Two chained
RMSNorms, ``a = x * r1; b = a * w + y; c = b * r2``, become

    for lane in cutlass.range_constexpr(4):
        x = <load x>;  s1 = s1 + x * x
    r1 = rsqrt(warp_reduction_sum(s1))
    for lane in cutlass.range_constexpr(4):
        x = <load x>;  a = x * r1;  y = <load y>;  b = a * w + y
        s2 = s2 + b * b
    r2 = rsqrt(warp_reduction_sum(s2))
    for lane in cutlass.range_constexpr(4):
        x = <load x>;  a = x * r1;  y = <load y>;  b = a * w + y
        c = b * r2
        <store a>;  <store c>

The text grows with the square of the reductions, and ``a`` keeps its
registers up to the last sweep for its store alone.  The lanes of these loops
are unrolled while the kernel is traced, so a value crosses from one sweep to
a later one in a Python list, which costs no instruction:

    for lane in cutlass.range_constexpr(4):
        x = <load x>;  s1 = s1 + x * x;  _swept_x.append(x)
    r1 = rsqrt(warp_reduction_sum(s1))
    for lane in cutlass.range_constexpr(4):
        x = _swept_x[lane];  a = x * r1;  y = <load y>;  b = a * w + y
        s2 = s2 + b * b;  _swept_b.append(b);  <store a>
    r2 = rsqrt(warp_reduction_sum(s2))
    for lane in cutlass.range_constexpr(4):
        b = _swept_b[lane];  c = b * r2;  <store c>

Two statements hold one value when they are the same expression of the same
values (``_Numbering``); a load also needs no write that may reach its tensor
in between.  Constants and the arithmetic of addresses and masks are computed
again: they hold no register, and the packet passes read an access's index in
its own loop.

A store moves, with what it computes for itself, to the last sweep that reads
one of its operands anyway: it lengthens no operand's life, and its own value
dies there (``_store_sweeps``).  It passes the loads and stores of the later
sweeps, whose tensors must all be proven disjoint from its own.

A sweep that loads elements a later pass may pack (``_packs_elements``) hands
nothing on, and a store of such elements stays in the last sweep: that pass
mostly tests the packet at run time, and both arms of the test are traced, so
each would fill the lists.  Neither does a sweep that selects between loads,
the parts of a cat (``x = a if k < n else b``): ``fuse_two_pass_loads`` keeps
each load in a register of its own until the last sweep, but with the chosen
value alone kept, ptxas loads several of them into one register in turn, each
waiting for the one before (one row of 3200 fp16 on 256 threads, B200: 2.7
against 3.1 us).

This is the ``register`` reload policy (``cute_reduction_reloads``): under
``gmem`` the later sweeps load again.
"""

from __future__ import annotations

import ast
import re
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

from ..ast_extension import statement_from_string
from ._ast_pass_utils import _is_proven_relocatable_call
from ._ast_pass_utils import assigned_name
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import deep_clone
from ._ast_pass_utils import is_constexpr_range
from ._ast_pass_utils import names_read
from ._ast_pass_utils import statement_lists
from ._ast_pass_utils import tensor_roots_may_alias
from .affine_vector_io import chunked_lane_mapping
from .packet_access import PERSISTENT_BRANCH_VEC_LOAD
from .packet_access import PERSISTENT_BRANCH_VEC_STORE
from .packet_access import SWEEP_LIST_PREFIX
from .packet_access import call_write_roots
from .packet_access import is_store_call
from .packet_access import store_pointer
from .sweep_values import bound_names

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Sequence

_Roots = frozenset[str] | None


def _calls(node: ast.AST) -> list[ast.Call]:
    return [child for child in ast.walk(node) if isinstance(child, ast.Call)]


def _is_load(call: ast.Call) -> bool:
    """(A call that is no known load, store or pure computation may write any
    tensor, for ``call_write_roots``.)"""
    return call_path_str(call.func) == PERSISTENT_BRANCH_VEC_LOAD or (
        _is_proven_relocatable_call(call, allow_load=True)
        and not _is_proven_relocatable_call(call, allow_load=False)
    )


def _is_value(stmt: ast.stmt) -> bool:
    """A name bound to a load or to a pure value."""
    return assigned_name(stmt) is not None and all(
        call_path_str(call.func) == PERSISTENT_BRANCH_VEC_LOAD
        or _is_proven_relocatable_call(call, allow_load=True)
        for call in _calls(stmt)
    )


def _in_chunks(loop: ast.For) -> bool:
    """Whether the lanes of a row lie in chunks (``chunked_lane_mapping``), or
    its padding is masked by chunks: ``mask_1 = base + cutlass.Int32(lane // 4 *
    128) < 96``, which ``reduction_emitter`` writes."""
    lane = cast("ast.Name", loop.target).id
    mask = re.compile(rf"mask_\d+ = .+ \+ cutlass\.Int32\({lane} // \d+ \* \d+\) < .+")
    return chunked_lane_mapping(loop) is not None or any(
        mask.fullmatch(ast.unparse(stmt)) for stmt in loop.body
    )


def _packs_elements(loop: ast.For) -> set[int]:
    """The statements of ``loop``, by id, that load or store elements a later
    pass may pack (``vectorize_affine_tile_lanes``): elements that differ
    between the lanes, outside the packets of ``persistent_branch_vec`` (whose
    markers hold the element access they replace).  The address reads no value
    the loop loads or selects (``i if i < n else 0``).

    None of a row in chunks (``_in_chunks``).  That pass packs each chunk
    behind a test of its own, for the alignment and for the mask, and a row
    gains as much or more from computing each value once: with the packets six
    padded rows took 1.03x to 1.22x the time on a GB200, and 24 rows of both
    kinds a median of 1.01x on a B200 (0.84x to 1.70x)."""
    if _in_chunks(loop):
        return set()
    lane = cast("ast.Name", loop.target).id
    varying = {lane}
    opaque: set[str] = set()

    def packs(node: ast.AST) -> bool:
        if isinstance(node, ast.Call):
            if call_path_str(node.func) in (
                PERSISTENT_BRANCH_VEC_LOAD,
                PERSISTENT_BRANCH_VEC_STORE,
            ):
                return False
            address = store_pointer(node) if is_store_call(node) else node
            if address is not node or _is_load(node):
                reads = names_read(address or node)
                return bool(reads & varying) and not reads & opaque
        return any(map(packs, ast.iter_child_nodes(node)))

    found: set[int] = set()
    for stmt in loop.body:
        if packs(stmt):
            found.add(id(stmt))
        if names_read(stmt) & varying:
            varying |= bound_names(stmt)
        if (
            names_read(stmt) & opaque
            or any(isinstance(node, ast.IfExp) for node in ast.walk(stmt))
            or any(map(_is_load, _calls(stmt)))
        ):
            opaque |= bound_names(stmt)
    return found


def _merges_loads(loop: ast.For) -> bool:
    """Whether ``loop`` selects between values of different loads."""
    loads: dict[str, frozenset[int]] = {}

    def of(node: ast.AST) -> frozenset[int]:
        found = {id(call) for call in _calls(node) if _is_load(call)}
        return frozenset(found).union(*(loads.get(n, ()) for n in names_read(node)))

    for stmt in loop.body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.IfExp):
                chosen, other = of(node.body), of(node.orelse)
                if chosen - other and other - chosen:
                    return True
        if (name := assigned_name(stmt)) is not None:
            loads[name] = of(stmt)
    return False


class _Memory:
    """What statements read and write, and which tensors may be one."""

    def __init__(
        self, tensors: Collection[str], disjoint: Collection[frozenset[str]]
    ) -> None:
        self.tensors = frozenset(tensors)
        self.disjoint = disjoint

    def _roots(self, node: ast.AST) -> _Roots:
        return frozenset(names_read(node) & self.tensors) or None

    def loads(self, stmt: ast.stmt) -> list[_Roots]:
        """The tensors a value (``_is_value``) or a store's operands load,
        None for any (a pointer held in a name)."""
        return [
            self._roots(call)
            for call in _calls(stmt)
            if not is_store_call(call) and _is_load(call)
        ]

    def writes(self, stmt: ast.stmt) -> list[_Roots]:
        """The tensors ``stmt`` writes, None for any."""
        return [
            roots
            for call in _calls(stmt)
            if (roots := call_write_roots(call, self._roots)) != frozenset()
        ]

    def may_alias(self, left: _Roots, right: _Roots) -> bool:
        return tensor_roots_may_alias(left, right, self.disjoint)


class _Numbering:
    """Numbers for the values of names, in statement order: one number, one
    value in the same lane."""

    def __init__(self, memory: _Memory) -> None:
        self.memory = memory
        self.env: dict[str, int] = {}
        self.writes: list[_Roots] = []
        self._numbers: dict[object, int] = {}

    def _number(self, key: object) -> int:
        return self._numbers.setdefault(key, len(self._numbers))

    def forget(self, names: Iterable[str]) -> None:
        for name in names:
            self.env[name] = self._number(object())

    def run(self, stmt: ast.stmt) -> int | None:
        """The number ``stmt`` binds to its name, None where it is no value."""
        writes = self.memory.writes(stmt)
        if writes or not _is_value(stmt):
            self.writes.extend(writes)
            self.forget(bound_names(stmt))
            return None
        assert isinstance(stmt, ast.Assign)
        # A load reads memory as the writes before it left it.
        epochs = tuple(
            sum(self.memory.may_alias(write, load) for write in self.writes)
            for load in self.memory.loads(stmt)
        )
        operands = tuple(
            (name, self.env.get(name, name)) for name in sorted(names_read(stmt.value))
        )
        number = self._number((ast.unparse(stmt.value), operands, epochs))
        self.env[assigned_name(stmt) or ""] = number
        return number


class _Statement(NamedTuple):
    """A sweep's statement, the name it binds and what it reads.  ``value``:
    the name holds one value throughout the sweeps."""

    node: ast.stmt
    name: str | None
    reads: frozenset[str]
    value: bool


class _Store(NamedTuple):
    """A store the last sweep may give up: the statements of that sweep it
    needs, itself last, the names it reads through them, and the first sweep
    that has those."""

    statements: list[_Statement]
    reads: frozenset[str]
    first: int


class _Row:
    """The sweeps ``stmts[i] for i in at`` over one row."""

    def __init__(
        self, stmts: list[ast.stmt], at: Sequence[int], memory: _Memory
    ) -> None:
        self.stmts = stmts
        self.at = at
        self.memory = memory
        self.region = stmts[at[0] : at[-1] + 1]
        self.loops = [stmt for i in at if isinstance(stmt := stmts[i], ast.For)]
        # Where the statements around the sweeps bind each name.
        self.around: dict[str, list[int]] = {}
        self.sweeps = self._sweeps()
        self.bound = {
            name
            for loop in self.loops
            for inner in loop.body
            for name in bound_names(inner)
        }
        self.addresses = self._addresses()
        self.packed = set().union(*map(_packs_elements, self.loops))
        # The sweeps that hand nothing on.
        self.keeps = [
            _merges_loads(loop)
            or any(
                stmt.name is not None and id(stmt.node) in self.packed for stmt in each
            )
            for loop, each in zip(self.loops, self.sweeps, strict=True)
        ]
        # The first sweep that computes each value, of those that hand any on.
        self.homes: dict[str, int] = {}
        self.bodies = [
            [
                stmt
                for stmt in sweep
                if not stmt.value
                or stmt.name in self.addresses
                or (self.keeps[index] and stmt.name not in self.homes)
                or self.homes.setdefault(stmt.name or "", index) == index
            ]
            for index, sweep in enumerate(self.sweeps)
        ]

    def _sweeps(self) -> list[list[_Statement]]:
        numbering = _Numbering(self.memory)
        numbers: dict[str, set[int | None]] = {}
        for position in range(self.at[0], self.at[-1] + 1):
            stmt = self.stmts[position]
            body = [stmt]
            if position in self.at:
                assert isinstance(stmt, ast.For)
                body = stmt.body
                assert isinstance(stmt.target, ast.Name)
                numbering.env[stmt.target.id] = -1
                # ``s = s + x`` reads what the lane before left.
                seen: set[str] = set()
                carried: set[str] = set()
                for inner in body:
                    carried |= names_read(inner) - seen
                    seen |= bound_names(inner)
                numbering.forget(carried & seen)
                for name in carried & seen:
                    numbers.setdefault(name, set()).add(None)
            bound: set[str] = set()
            for inner in body:
                number = numbering.run(inner)
                for name in bound_names(inner):
                    twice = name in bound and position in self.at
                    numbers.setdefault(name, set()).add(None if twice else number)
                    bound.add(name)
                    if position not in self.at:
                        self.around.setdefault(name, []).append(position)
        return [
            [
                _Statement(
                    inner,
                    name := assigned_name(inner),
                    frozenset(names_read(inner)),
                    name is not None
                    and None not in numbers[name]
                    and len(numbers[name]) == 1,
                )
                for inner in loop.body
            ]
            for loop in self.loops
        ]

    def _addresses(self) -> set[str]:
        """The names of constants and of what addresses and masks compute."""
        found: set[str] = set()
        needed: set[str] = set()
        for stmt in reversed([stmt for sweep in self.sweeps for stmt in sweep]):
            if stmt.name is None:
                if isinstance(stmt.node, ast.If):
                    needed |= names_read(stmt.node.test)
                for call in _calls(stmt.node):
                    if is_store_call(call) and (pointer := store_pointer(call)):
                        needed |= names_read(pointer)
                continue
            assert isinstance(stmt.node, ast.Assign)
            if any(map(_is_load, _calls(stmt.node))):
                needed |= stmt.reads
            elif stmt.name in needed or isinstance(stmt.node.value, ast.Constant):
                found.add(stmt.name)
                needed |= stmt.reads
        return found

    def move_stores(self) -> None:
        """Move the last sweep's stores to ``_store_sweeps``.  What a store
        computes for itself moves with it, in the last sweep's order, and a
        statement left behind that reads it too takes it from the list of its
        new sweep, which must hand values on.  An address is computed again
        in the new sweep, after the values it reads:

            i = <load p>;  j = i + base;  <store b at j>
        """
        final = len(self.at) - 1
        stores = self._stores()
        levels = _store_sweeps(stores, self._lives(stores), final)
        levels = [final if self.keeps[level] else level for level in levels]
        sweep = {id(stmt.node): final for stmt in self.bodies[final]}
        copies: dict[int, set[int]] = {}
        for store, level in zip(stores, levels, strict=True):
            for stmt in store.statements:
                if stmt.name not in self.addresses:
                    sweep[id(stmt.node)] = min(sweep[id(stmt.node)], level)
                elif level < final:
                    copies.setdefault(id(stmt.node), set()).add(level)
        last, self.bodies[final] = self.bodies[final], []
        for stmt in last:
            for level in copies.get(id(stmt.node), ()):
                if all(each.name != stmt.name for each in self.bodies[level]):
                    copy = stmt._replace(node=deep_clone(stmt.node))
                    self.bodies[level].append(copy)
            level = sweep[id(stmt.node)]
            self.bodies[level].append(stmt)
            if stmt.name in self.homes:
                self.homes[stmt.name] = min(self.homes[stmt.name], level)

    def _stores(self) -> list[_Store]:
        final = len(self.at) - 1
        body = self.bodies[final]
        if any(
            call_path_str(call.func) == "cute.arch.sync_threads"
            for stmt in self.region
            for call in _calls(stmt)
        ):
            return []
        loads = [roots for stmt in self.region for roots in self.memory.loads(stmt)]
        writes = [roots for stmt in self.region for roots in self.memory.writes(stmt)]
        defined = {stmt.name for stmt in body}
        stores: list[_Store] = []
        for stmt in body:
            written = self.memory.writes(stmt.node)
            if (
                stmt.name is not None
                or len(written) != 1
                or bound_names(stmt.node)
                or id(stmt.node) in self.packed
            ):
                continue
            needs = _closure(body, [stmt])
            statements = [each for each in body if id(each.node) in needs]
            reads = {name for each in statements for name in each.reads} - defined
            if (
                all(
                    each.value
                    and (each.name in self.homes or each.name in self.addresses)
                    for each in statements
                    if each is not stmt
                )
                and not any(self.memory.may_alias(written[0], load) for load in loads)
                # Its own write alone.
                and sum(self.memory.may_alias(written[0], other) for other in writes)
                == 1
                and not any(
                    self.memory.may_alias(load, write)
                    for each in statements
                    for load in self.memory.loads(each.node)
                    for write in writes
                )
                and (first := self._first_sweep(reads)) is not None
            ):
                stores.append(_Store(statements, frozenset(reads), first))
        return stores

    def _first_sweep(self, names: Iterable[str]) -> int | None:
        """The first sweep that may read ``names``; None where a name does
        not hold one value from there to the last sweep."""
        first = 0
        for name in names:
            around = self.around.get(name, [])
            if name in self.homes:
                first = max(first, self.homes[name])
            elif len(around) + (name in self.bound) > 1:
                return None
            elif around:
                first = max(first, sum(each < around[0] for each in self.at))
            elif name in self.bound:
                return None
        return first

    def _lives(self, stores: list[_Store]) -> dict[str, int]:
        """The last sweep in which another statement reads each name."""
        final = len(self.at) - 1
        moving = {id(store.statements[-1].node) for store in stores}
        roots = [
            stmt
            for stmt in self.bodies[final]
            if (stmt.name is None or not stmt.value) and id(stmt.node) not in moving
        ]
        staying = _closure(self.bodies[final], roots)
        return {
            name: index
            for index, body in enumerate(self.bodies)
            for stmt in body
            if index < final or id(stmt.node) in staying
            for name in stmt.reads
        }

    def changed(self) -> bool:
        """Whether a sweep takes a value of another one, or a store moved."""
        return any(
            [stmt.node for stmt in body] != [stmt.node for stmt in sweep]
            for body, sweep in zip(self.bodies, self.sweeps, strict=True)
        )

    def write(self, taken: set[str]) -> None:
        """Write the sweeps back, a list for each value of another sweep."""
        written: set[str | None] = set()
        for index, body in enumerate(self.bodies):
            used = _closure(
                body,
                [
                    stmt
                    for stmt in body
                    if not stmt.value or stmt.name not in self.addresses
                ],
            )
            # Not an address the sweep no longer computes with, whose name an
            # earlier sweep left as this one would.
            self.bodies[index] = [
                stmt
                for stmt in body
                if id(stmt.node) in used or stmt.name not in written
            ]
            written |= {stmt.name for stmt in body} & self.addresses
        lists: dict[str, str] = {}
        fetches: list[list[str]] = []
        for index, body in enumerate(self.bodies):
            reads = {name for stmt in body for name in stmt.reads}
            bound = {stmt.name for stmt in self.sweeps[index]}
            fetches.append(
                [
                    name
                    for name, home in self.homes.items()
                    if name in reads
                    and home < index
                    and (
                        name in bound
                        or min(self.around.get(name, self.at[-1:])) >= self.at[index]
                    )
                ]
            )
            for name in fetches[-1]:
                if name not in lists:
                    fresh = f"{SWEEP_LIST_PREFIX}{name}"
                    while fresh in taken:
                        fresh += "_"
                    taken.add(fresh)
                    lists[name] = fresh
        starts: list[list[ast.stmt]] = []
        for index, (loop, body) in enumerate(zip(self.loops, self.bodies, strict=True)):
            assert isinstance(loop.target, ast.Name)
            loop.body = [
                statement_from_string(f"{name} = {lists[name]}[{loop.target.id}]")
                for name in fetches[index]
            ]
            starts.append([])
            for stmt in body:
                loop.body.append(stmt.node)
                if stmt.name in lists and self.homes[stmt.name] == index:
                    name = lists[stmt.name]
                    loop.body.append(
                        statement_from_string(f"{name}.append({stmt.name})")
                    )
                    starts[-1].append(statement_from_string(f"{name} = []"))
        for position, start in reversed(list(zip(self.at, starts, strict=True))):
            loop = self.stmts[position]
            assert isinstance(loop, ast.For)
            self.stmts[position : position + 1] = [*start, *([loop] * bool(loop.body))]


def _closure(body: list[_Statement], roots: list[_Statement]) -> set[int]:
    """``roots`` and the statements of ``body`` they need, by node id."""
    defined = {stmt.name: stmt for stmt in body if stmt.name is not None}
    found: set[int] = set()
    stack = list(roots)
    while stack:
        stmt = stack.pop()
        if id(stmt.node) not in found:
            found.add(id(stmt.node))
            stack.extend(defined[name] for name in stmt.reads if name in defined)
    return found


def _store_sweeps(stores: list[_Store], lives: dict[str, int], final: int) -> list[int]:
    """The sweep of each store: the first that has its operands, or a later
    one until which each of its operands lives anyway, for another reader
    (``lives``) or for another store."""
    levels = [store.first for store in stores]
    changed = True
    while changed:
        changed = False
        for index, store in enumerate(stores):
            others = [
                dict.fromkeys(other.reads, levels[each])
                for each, other in enumerate(stores)
                if each != index
            ]
            level = min(
                (
                    max(live.get(name, 0) for live in (lives, *others))
                    for name in store.reads
                    if name in lives or any(name in other for other in others)
                ),
                default=store.first,
            )
            if min(level, final) > levels[index]:
                levels[index] = min(level, final)
                changed = True
    return levels


def carry_unrolled_sweeps(
    body: list[ast.stmt],
    *,
    held: Callable[[ast.For], bool],
    tensors: Collection[str],
    disjoint: Collection[frozenset[str]],
    merged: Collection[str] = (),
) -> None:
    """Rewrite, in place, the sweeps of ``body`` over the rows that ``held``
    keeps in registers (the module docstring).  ``disjoint`` holds the pairs
    of ``tensors`` proven apart; a row with a sweep that binds a name the final
    rename merges with another (``merged``) stays as it is."""
    memory = _Memory(tensors, disjoint)
    taken = set(tensors) | {
        node.id
        for stmt in body
        for node in ast.walk(stmt)
        if isinstance(node, ast.Name)
    }
    for stmts in statement_lists(body):
        rows: dict[tuple[str, str], list[ast.For]] = {}
        for stmt in stmts:
            if (
                is_constexpr_range(stmt)
                and isinstance(stmt, ast.For)
                and isinstance(stmt.target, ast.Name)
                and not stmt.orelse
                and held(stmt)
            ):
                key = (stmt.target.id, ast.unparse(stmt.iter))
                rows.setdefault(key, []).append(stmt)
        for loops in rows.values():
            if (
                len(loops) < 2
                or any(
                    isinstance(node, (ast.For, ast.While, ast.Break, ast.Continue))
                    for loop in loops
                    for inner in loop.body
                    for node in ast.walk(inner)
                )
                or any(bound_names(loop) & set(merged) for loop in loops)
            ):
                continue
            # (a row before this one moved the statements)
            where = {id(stmt): index for index, stmt in enumerate(stmts)}
            row = _Row(stmts, [where[id(loop)] for loop in loops], memory)
            row.move_stores()
            if row.changed():
                row.write(taken)

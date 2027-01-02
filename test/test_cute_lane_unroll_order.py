"""The loads that the loads-first lane unroll moves (``cute_lane_unroll``,
``helion/_compiler/cute/unroll_lane_loads.py``), and their order.

It emits the same code in every process: the pure statements a nested lane
loop's loads pull out of the outer lane body enter the load phase in the order
the loads read them, not in the iteration order of a set of their names, which
string hashing changes from one process to the next.  And a load stays where it
is when it reads an index that a branch, or an earlier lane, has changed: until
the last rename the two values of the index have names of their own
(``rename_groups``).  The loads of an inner loop of one trip move, too: that loop goes
around the lane loop."""

from __future__ import annotations

import ast

import pytest

from helion._compiler.ast_read_writes import HELION_LANE_LOOP_VAR_ATTR
from helion._compiler.cute.unroll_lane_loads import unroll_lane_loads

pytestmark = pytest.mark.cpu_only


def test_outer_dependencies_hoist_in_the_order_the_loads_read_them() -> None:
    # Eight offsets of the outer lane body, read by the nested lane loop's
    # load in reverse order: a set of their names would match that order in
    # one of 8! cases.
    names = [f"offset_{i}" for i in range(8)]
    source = "\n".join(
        [
            "for lane_1 in range(2):",
            *(f"    {name} = lane_1 + {i}" for i, name in enumerate(names)),
            "    for lane_0 in range(2):",
            f"        value = (ptr + lane_0 + {' + '.join(reversed(names))}).load()",
            "        (out + lane_0).store(value)",
        ]
    )
    (outer,) = ast.parse(source).body
    assert isinstance(outer, ast.For)
    setattr(outer, HELION_LANE_LOOP_VAR_ATTR, "lane_1")
    setattr(outer.body[-1], HELION_LANE_LOOP_VAR_ATTR, "lane_0")
    body, fired = unroll_lane_loads([outer], 2, lambda name: name)
    assert fired
    load_phase = next(
        stmt
        for stmt in body
        if isinstance(stmt, ast.For)
        and "_lane_unroll_loads_0.append" in ast.unparse(stmt)
    )
    hoisted = [
        stmt.targets[0].id  # type: ignore[union-attr]
        for stmt in load_phase.body
        if isinstance(stmt, ast.Assign)
    ]
    assert hoisted == names[::-1]


def _packet_lanes(lanes: int) -> ast.For:
    """A lane loop that loads a predicated and a plain packet per lane."""
    words = "ir.VectorType.get([4], cutlass.Uint32.mlir_type)"
    halves = "ir.VectorType.get([8], cutlass.Uint16.mlir_type)"
    product = (
        "cutlass.Float32(cutlass.Uint32(w[vec_lane_0])) "
        "* cutlass.Float32(cutlass.Uint16(x[vec_lane_0]))"
    )
    source = "\n".join(
        [
            f"for lane_0 in range({lanes}):",
            "    base = lane_0 * 16",
            f"    w = _cute_load_v16b_if(weights.iterator + base, row < rows, {words})",
            f"    x = cute.arch.load(vector.iterator + base, {halves})",
            "    for vec_lane_0 in cutlass.range_constexpr(4):",
            f"        total = total + {product}",
        ]
    )
    (loop,) = ast.parse(source).body
    assert isinstance(loop, ast.For)
    setattr(loop, HELION_LANE_LOOP_VAR_ATTR, "lane_0")
    return loop


def test_predicated_packets_issue_in_the_load_phase() -> None:
    """A predicated packet load (``_cute_load_vNb_if``) is a load like any
    other: the unroll issues it with the plain packets before the first
    lane computes, and counts it among the packets a thread holds live."""
    body, fired = unroll_lane_loads([_packet_lanes(4)], 4, lambda name: name)
    assert fired
    load_phase, compute_phase = (stmt for stmt in body if isinstance(stmt, ast.For))
    loads = ast.unparse(load_phase)
    assert "w = _cute_load_v16b_if(" in loads
    assert "_lane_unroll_loads_0.append(w)" in loads
    assert "_lane_unroll_loads_1.append(x)" in loads
    assert "_cute_load_v16b_if(" not in ast.unparse(compute_phase)
    # Two packets per lane: sixteen lanes unroll eight ways, sixteen packets.
    body, fired = unroll_lane_loads([_packet_lanes(16)], 16, lambda name: name)
    assert fired
    unrolled = ast.unparse(ast.Module(body=body, type_ignores=[]))
    assert "for lane_0_blk in range(2):" in unrolled
    assert unrolled.count("for lane_0_u in cutlass.range_constexpr(8):") == 2


def _phases(source: str, renames: dict[str, str]) -> tuple[str, str]:
    """The load and the compute phase of the lane loop ``source``, unrolled."""
    (loop,) = ast.parse(source).body
    setattr(loop, HELION_LANE_LOOP_VAR_ATTR, "lane_0")
    body, fired = unroll_lane_loads([loop], 4, lambda name: name, rename_groups=renames)
    assert fired
    load, compute = (stmt for stmt in body if isinstance(stmt, ast.For))
    return ast.unparse(load), ast.unparse(compute)


def test_a_load_stays_behind_the_branch_that_changes_its_index() -> None:
    # ``at_1`` is the ``at`` that the branch leaves; the last rename gives both
    # one name, so ``tail`` reads the changed index.  ``head`` may move, and
    # ``early``, which reads the index before the branch: with their stores
    # between the lanes' loads, a lane could load what the one before stored.
    source = """
for lane_0 in range(4):
    at = base + lane_0
    head = (x + lane_0).load()
    early = (z + at).load()
    if far:
        at_1 = at + 3
        head_1 = head * 2
    tail = (y + at).load()
    (out + lane_0).store(head * tail + early)
"""
    load, compute = _phases(source, {"at_1": "at", "head_1": "head"})
    assert "head = (x + lane_0).load()" in load
    assert "early = (z + at).load()" in load
    assert "(y + at)" not in load
    assert "tail = (y + at).load()" in compute


def test_a_value_carried_from_the_last_lane_is_not_loaded_ahead() -> None:
    # The lane reads the index that the one before it left: ``at_0`` and
    # ``at_1`` are one name in the end.
    source = """
for lane_0 in range(4):
    total = total + at_0
    at_1 = (x + lane_0).load()
    head = (y + lane_0).load()
    total = total + head
"""
    load, compute = _phases(source, {"at_0": "at", "at_1": "at"})
    assert "head = (y + lane_0).load()" in load
    assert "at_1 = (x + lane_0).load()" in compute


def test_a_load_at_a_carried_index_is_not_loaded_ahead() -> None:
    # ``at`` is assigned ahead of the loop, and moved on by every lane.
    source = """
for lane_0 in range(4):
    tail = (x + at).load()
    head = (y + lane_0).load()
    at_1 = at + 1
    total = total + head * tail
"""
    load, compute = _phases(source, {"at_1": "at"})
    assert "head = (y + lane_0).load()" in load
    assert "tail = (x + at).load()" in compute


def test_a_second_value_of_a_name_is_not_loaded_ahead() -> None:
    # The second ``at`` stays in place once the lane has read the first one, and
    # so does what reads it.
    source = """
for lane_0 in range(4):
    at = base + lane_0
    twice = at * 2
    at_1 = (ids + lane_0).load()
    head = (x + at_1).load()
    tail = (y + twice).load()
    total = total + head * tail
"""
    load, compute = _phases(source, {"at_1": "at"})
    assert "tail = (y + twice).load()" in load
    assert "at_1 = (ids + lane_0).load()" in compute
    assert "head = (x + at_1).load()" in compute


@pytest.mark.parametrize("trips", [1, 2])
@pytest.mark.parametrize("moved", [False, True])
def test_a_load_at_an_index_that_an_inner_lane_moves_on(
    moved: bool, trips: int
) -> None:
    # A second trip of the inner loop reads what the first one left in ``at``;
    # with one trip the load moves.
    source = f"""
for lane_0 in range(4):
    at = base + lane_0
    for lane_1 in range({trips}):
        head = (x + at + lane_1).load()
        {"at_1" if moved else "other"} = at + 1
        (out + lane_1).store(head)
"""
    (loop,) = ast.parse(source).body
    assert isinstance(loop, ast.For)
    setattr(loop, HELION_LANE_LOOP_VAR_ATTR, "lane_0")
    setattr(loop.body[-1], HELION_LANE_LOOP_VAR_ATTR, "lane_1")
    _, fired = unroll_lane_loads(
        [loop], 4, lambda name: name, rename_groups={"at_1": "at"}
    )
    assert fired is not (moved and trips == 2)


def _rows_with_a_loop(header: str, lanes: int = 1) -> ast.For:
    """A lane loop over rows that adds the packets of a row in an inner loop."""
    words = "ir.VectorType.get([4], cutlass.Uint32.mlir_type)"
    source = f"""
for lane_0 in range(4):
    row = (ids + lane_0).load()
    for tile_offset_1 in {header}:
        for lane_1 in range({lanes}):
            base = tile_offset_1 + lane_1
            packet = cute.arch.load(x.iterator + lane_0 * 12 + base, {words})
            (table + row * 12 + base).store(packet)
"""
    (loop,) = ast.parse(source).body
    assert isinstance(loop, ast.For)
    setattr(loop, HELION_LANE_LOOP_VAR_ATTR, "lane_0")
    setattr(loop.body[-1].body[0], HELION_LANE_LOOP_VAR_ATTR, "lane_1")  # type: ignore[attr-defined]
    return loop


def _unrolled(loop: ast.For, **options: object) -> str:
    """The code of ``loop`` with ``cute_lane_unroll=4``."""
    body, _fired = unroll_lane_loads([loop], 4, lambda name: name, **options)  # type: ignore[arg-type]
    return "\n".join(map(ast.unparse, body))


@pytest.mark.parametrize(
    ("header", "moves"),
    [
        ("range(0, 12, 16)", True),
        ("range(4, 12, 8)", True),
        ("range(cutlass.Int32(0), cutlass.Int32(12), cutlass.Int32(SIZE))", True),
        # Two tiles, a length that only the launch knows, no tile at all, and a call that
        # is no conversion.
        ("range(0, 12, 8)", False),
        ("range(0, columns, 16)", False),
        ("range(12, 12, 16)", False),
        ("range(0, operator.neg(1), 16)", False),
    ],
)
def test_the_loads_of_an_inner_loop_of_one_trip_move(header: str, moves: bool) -> None:
    code = _unrolled(_rows_with_a_loop(header), constexpr_values={"SIZE": 16})
    assert code.count(f"for tile_offset_1 in {header}:") == 1
    # The counter stays one of the kernel, which the DSL does not compute with itself.
    assert "tile_offset_1 = " not in code
    assert code.startswith("for tile_offset_1 in ") == moves
    loads, adds = code.rsplit("for lane_0 in ", 1)
    assert "packet = cute.arch.load(" in (loads if moves else adds)
    assert ("packet = _lane_unroll_loads_1[" in adds) == moves


@pytest.mark.parametrize("behind", ["a_store", "a_guard"])
def test_an_inner_loop_whose_loads_stay_keeps_its_place(behind: str) -> None:
    # Around the lane loop it would only be other code for the passes behind this one.
    def rows() -> ast.For:
        loop = _rows_with_a_loop("range(0, 12, 16)")
        packets = loop.body[-1].body[0]  # type: ignore[attr-defined]
        if behind == "a_store":
            loop.body.insert(1, *ast.parse("(out + lane_0).store(row)").body)
        else:
            guarded = ast.parse("if base < limit:\n    pass").body[0]
            assert isinstance(guarded, ast.If)
            guarded.body = packets.body[1:]
            packets.body[1:] = [guarded]
        return loop

    code = _unrolled(rows())
    assert code == _unrolled(rows(), one_trip_loops_stay=True)
    assert "    row = _lane_unroll_loads_0[" in code


@pytest.mark.parametrize(("packets", "rows"), [(8, 2), (16, 4)])
def test_a_thread_holds_sixteen_packets_of_an_inner_loop(
    packets: int, rows: int
) -> None:
    # Two rows of 8 leave together.  Two of 16 would be too many, so that loop stays, and
    # only the lookups of four rows go first.
    code = _unrolled(_rows_with_a_loop("range(0, 12, 16)", lanes=packets))
    assert f"in cutlass.range_constexpr({rows}):" in code
    assert code.startswith("for tile_offset_1 in range(0, 12, 16):") == (packets == 8)
    assert ("packet = _lane_unroll_loads_1[" in code) == (packets == 8)
    assert "row = _lane_unroll_loads_0[" in code


def test_the_lane_jam_gets_the_inner_loops_of_one_trip() -> None:
    # It takes a lane loop only if the unroll leaves it.
    loop = _rows_with_a_loop("range(0, 12, 16)")
    (row, inner) = loop.body
    loop.body = [inner]
    (body,), fired = unroll_lane_loads(
        [loop], 4, lambda name: name, one_trip_loops_stay=True
    )
    assert not fired
    assert body is loop
    loop.body = [row, inner]
    code = _unrolled(loop, one_trip_loops_stay=True)
    assert code.startswith("_lane_unroll_loads_0 = []")
    assert "packet = cute.arch.load(" in code


@pytest.mark.parametrize(
    ("statement", "moves"),
    [
        ("cute.arch.atomic_add(table + cute.crd2idx((row, 0), layout), base)", True),
        ("_cute_store_u32_vec(table + row, packet)", True),
        ("total = _cute_grouped_reduce_warp(base, 'sum', 0, lane, 32)", False),
        ("total = cute.arch.warp_reduction_sum(base, 32)", False),
        ("cute.arch.sync_threads()", False),
        ("helper(packet)", False),
    ],
)
def test_an_inner_loop_stays_where_threads_work_together(
    statement: str, moves: bool
) -> None:
    # Each copy of a row would hold a copy of the sum, with a buffer of its own.  Nor does
    # the loop move out of a nest with a sum behind it, which would be unrolled, too.
    for place in ("inside", "behind"):
        loop = _rows_with_a_loop("range(0, 12, 16)")
        body = loop.body[-1].body if place == "inside" else loop.body  # type: ignore[attr-defined]
        body.extend(ast.parse(statement).body)
        assert _unrolled(loop).startswith("for tile_offset_1 in ") == moves


@pytest.mark.parametrize("other", ["tile_offset_1", "tile_offset_2"])
def test_an_inner_loop_stays_if_its_counter_has_another_use(other: str) -> None:
    # Ahead of the loop a row would read what the loop of the row before it left there.
    # (``tile_offset_2`` gets the name of the counter at the end.)
    loop = _rows_with_a_loop("range(0, 12, 16)")
    loop.body.insert(1, *ast.parse(f"row = row + {other}").body)
    groups = {"tile_offset_1": "tile_offset_1", "tile_offset_2": "tile_offset_1"}
    code = _unrolled(loop, rename_groups=groups)
    assert not code.startswith("for tile_offset_1 in ")

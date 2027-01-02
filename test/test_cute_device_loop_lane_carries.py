"""Loop carries beside the lane loops CuTe builds around a device loop's body.

A device loop whose tile is wider than its threads walks the rest of the tile
in a per-thread lane loop, built around the loop body before the body exists.
A carry the body updates without reading the lane (a counter or a scalar sum
next to the scalar matmul fallback's per-K-lane products, or next to a
per-lane copy) must be updated once per tile, not once per lane:
``cnt = cnt + 1.0`` beside ``torch.addmm`` counts ``tiles_k``.  The body
updates the carry through a copy that the phi after the loop merges with it,
so the nest check reads the carries through both names.  An inexact nest is
placed like a grid body (each statement inside only the lane loops it depends
on) or rejected when a statement cannot leave a loop that repeats it.  An
update that cannot leave the lane loop but starts, in every lane, from the
carry as it was before the tile (that copy stands ahead of the loop) repeats
without effect and stays.

A load of ``x[row, tile]`` takes what its address reads above its packet, where a
thread runs it once a packet.  Where the loop updates ``row``, each packet starts from
the row that the tile began with, and so do the lanes that read the row ahead of its
update.  The packet of a store at ``row``, which follows the lanes, keeps the row from
where the store stands.
"""

from __future__ import annotations

import ast
import re

import torch

import helion
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import onlyBackends
from helion._testing import skipIfRefEager
import helion.language as hl


@helion.kernel(backend="cute", static_shapes=True)
def _matmul_with_counter(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty((a.size(0), b.size(1)), dtype=torch.float32, device=a.device)
    count = torch.empty_like(out)
    for tile_m, tile_n in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        cnt = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
            cnt = cnt + 1.0
        out[tile_m, tile_n] = acc
        count[tile_m, tile_n] = cnt
    return out, count


@helion.kernel(backend="cute", static_shapes=True)
def _matmul_with_scalar_sum(
    a: torch.Tensor, b: torch.Tensor, w: torch.Tensor, side: torch.Tensor
) -> torch.Tensor:
    out = torch.empty((a.size(0), b.size(1)), dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        ks = hl.zeros([], dtype=torch.float32)
        for tile_k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
            ks = ks + w[tile_k.id]
        out[tile_m, tile_n] = acc
        side[tile_m.id, tile_n.id] = ks
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _matmul_with_conditional_count(
    a: torch.Tensor, b: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty((a.size(0), b.size(1)), dtype=torch.float32, device=a.device)
    count = torch.empty_like(out)
    for tile_m, tile_n in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        cnt = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        ks = hl.zeros([], dtype=torch.float32)
        for tile_k in hl.tile(a.size(1)):
            ks = ks + w[tile_k.id]
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
            cnt = torch.where(w[tile_k.id] > 0, cnt * 0.5 + ks, cnt)
        out[tile_m, tile_n] = acc
        count[tile_m, tile_n] = cnt
    return out, count


@helion.kernel(backend="cute", static_shapes=True)
def _matmul_with_k_loop_store_and_atomic(
    a: torch.Tensor, b: torch.Tensor, w: torch.Tensor, side: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty((a.size(0), b.size(1)), dtype=torch.float32, device=a.device)
    doubled = torch.zeros(a.shape, dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
            doubled[tile_m, tile_k] = a[tile_m, tile_k].to(torch.float32) * 2.0
            hl.atomic_add(side, [tile_m.id, tile_n.id], w[tile_k.id])
        out[tile_m, tile_n] = acc
    return out, doubled


@helion.kernel(backend="cute", static_shapes=True)
def _copy_with_counter(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    y = torch.empty_like(x)
    count = torch.empty(m, device=x.device)
    for tile_m in hl.tile(m):
        cnt = hl.zeros([tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            y[tile_m, tile_k] = x[tile_m, tile_k] * 2.0
            cnt = cnt + 1.0
        count[tile_m] = cnt
    return y, count


@helion.kernel(backend="cute", static_shapes=True)
def _matmul_with_inner_loop_counter(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty((a.size(0), b.size(1)), dtype=torch.float32, device=a.device)
    count = torch.empty_like(out)
    for tile_m, tile_n in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        cnt = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
            for _tile_j in hl.tile(64, block_size=16):
                cnt = cnt + 1.0
        out[tile_m, tile_n] = acc
        count[tile_m, tile_n] = cnt
    return out, count


@helion.kernel(backend="cute", static_shapes=True)
def _per_lane_inner_loop_with_counter(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    y = torch.empty_like(x)
    count = torch.empty(m, device=x.device)
    for tile_m in hl.tile(m):
        cnt = hl.zeros([tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            for _tile_j in hl.tile(64, block_size=16):
                y[tile_m, tile_k] = x[tile_m, tile_k] * 2.0
                cnt = cnt + 1.0
        count[tile_m] = cnt
    return y, count


@helion.kernel(backend="cute", static_shapes=True)
def _row_sum_with_runtime_branch(x: torch.Tensor, beta: float) -> torch.Tensor:
    rows, cols = x.shape
    block_cols = hl.register_block_size(cols)
    block_rows = hl.register_block_size(rows)
    out = torch.zeros([rows], dtype=torch.float32, device=x.device)
    for tile_rows in hl.tile(rows, block_size=block_rows):
        acc = hl.zeros([tile_rows, block_cols], dtype=torch.float32)
        for tile_cols in hl.tile(cols, block_size=block_cols):
            v = x[tile_rows, tile_cols]
            if beta == 0.0:
                acc += v
            else:
                acc += v * 2.0
        out[tile_rows] = torch.sum(acc, dim=1)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _counter_in_runtime_branch(
    x: torch.Tensor, beta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    y = torch.empty_like(x)
    count = torch.empty(m, device=x.device)
    for tile_m in hl.tile(m):
        cnt = hl.zeros([tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            y[tile_m, tile_k] = x[tile_m, tile_k] * 2.0
            if beta == 0.0:
                cnt = cnt + 1.0
            else:
                cnt = cnt + 2.0
        count[tile_m] = cnt
    return y, count


@helion.kernel(backend="cute", static_shapes=True)
def _load_behind_the_update_of_its_row(
    x: torch.Tensor, rows: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty_like(x)
    last = torch.empty_like(rows)
    for tile_m in hl.tile(x.size(0), block_size=1):
        row = rows[tile_m] + 0
        for tile_k in hl.tile(x.size(1)):
            row = (row + 1) % 8
            out[tile_m, tile_k] = x[row, tile_k]
        last[tile_m] = row
    return out, last


@helion.kernel(backend="cute", static_shapes=True)
def _load_ahead_of_the_update_of_its_row(
    x: torch.Tensor, rows: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty_like(x)
    last = torch.empty_like(rows)
    for tile_m in hl.tile(x.size(0), block_size=1):
        row = rows[tile_m] + 0
        for tile_k in hl.tile(x.size(1)):
            out[tile_m, tile_k] = x[row, tile_k]
            row = (row + 1) % 8
        last[tile_m] = row
    return out, last


@helion.kernel(backend="cute", static_shapes=True)
def _load_at_an_address_that_the_loop_updates(
    x: torch.Tensor, rows: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty([rows.size(0), 64], device=x.device)
    last = torch.empty_like(rows)
    for tile_m in hl.tile(rows.size(0), block_size=1):
        row = rows[tile_m] + 0.0
        for tile_k in hl.tile(64):
            row = row + 1.0
            out[tile_m, tile_k] = x[64 * row.to(torch.int64)[:, None] + tile_k.index]
        last[tile_m] = row
    return out, last


@helion.kernel(backend="cute", static_shapes=True)
def _load_under_a_flag_that_the_loop_updates(
    x: torch.Tensor, flags: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty_like(x)
    last = torch.empty_like(flags)
    for tile_m in hl.tile(x.size(0), block_size=1):
        flag = flags[tile_m] + 0.0
        for tile_k in hl.tile(x.size(1)):
            keep = flag > 0.0
            flag = torch.clamp(flag - 1.0, min=0.0)
            value = x[flag.to(torch.int32), tile_k]
            mask = keep[:, None] & (tile_k.index < 36)[None, :]
            out[tile_m, tile_k] = value + hl.load(x, [tile_m, tile_k], extra_mask=mask)
        last[tile_m] = flag
    return out, last


@helion.kernel(backend="cute", static_shapes=True)
def _row_ahead_of_an_update_that_does_not_read_it(
    x: torch.Tensor, rows: torch.Tensor, next_rows: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty_like(x)
    last = torch.empty_like(rows)
    for tile_m in hl.tile(x.size(0), block_size=1):
        row = rows[tile_m] + 0.0
        for tile_k in hl.tile(x.size(1)):
            before = row
            row = next_rows[tile_m, tile_k.id] + 0.0
            out[tile_m, tile_k] = x[row.to(torch.int32), tile_k] + before[:, None]
        last[tile_m] = row
    return out, last


@helion.kernel(backend="cute", static_shapes=True)
def _stores_ahead_of_the_update_of_their_row(
    x: torch.Tensor, rows: torch.Tensor, steps: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    flat = torch.zeros(x.numel(), device=x.device)
    out, picked = torch.zeros_like(x), torch.zeros_like(x)
    for tile_m in hl.tile(rows.size(0), block_size=1):
        row = rows[tile_m.id]
        line = rows[tile_m] + 0
        for tile_k in hl.tile(x.size(1)):
            flat[64 * line.to(torch.int64)[:, None] + tile_k.index] = x[tile_m, tile_k]
            picked[tile_m, tile_k] = x[line, tile_k]
            line = line + 1
            out[row, tile_k] = x[row, tile_k] * 2.0
            if steps[tile_m.id] > 0:
                row = row + 1
    return out, flat, picked


@helion.kernel(backend="cute", static_shapes=True)
def _row_and_counter_in_a_loop_over_two_dims(
    x: torch.Tensor, y: torch.Tensor, rows: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out, doubled = torch.empty_like(y), torch.empty_like(y)
    last = torch.empty_like(rows)
    for tile_b in hl.tile(y.size(0), block_size=1):
        row = rows[tile_b] + 0
        for tile_m, tile_k in hl.tile([y.size(1), y.size(2)]):
            doubled[tile_b, tile_m, tile_k] = y[tile_b, tile_m, tile_k] * 2
            out[tile_b, tile_m, tile_k] = y[tile_b, tile_m, tile_k] + x[row, tile_k]
            row = (row + 1) % 8
        last[tile_b] = row
    return out, doubled, last


def _kernel_function(code: str) -> ast.FunctionDef:
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_"):
            return node
    raise AssertionError(code)


def _loop(function: ast.FunctionDef, prefix: str) -> ast.For:
    (loop,) = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id.startswith(prefix)
    ]
    return loop


def _matmul_inputs(
    m: int, n: int, k: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    a = torch.randn(m, k, device=DEVICE, dtype=torch.float16)
    b = torch.randn(k, n, device=DEVICE, dtype=torch.float16)
    w = torch.randn(64, device=DEVICE)
    return a, b, w


_SHAPES = [(256, 256, 512), (200, 136, 96)]
# The default config (one K thread, a 16-lane serial K loop), a wider K tile,
# a row tile split across lanes too, and a collective config whose epilogue
# falls back to the same scalar path.
_MATMUL_CONFIGS = [
    {"block_sizes": [16, 16, 16]},
    {"block_sizes": [16, 16, 32]},
    {"block_sizes": [32, 16, 16], "num_threads": [8, 16, 0]},
    {
        "block_sizes": [64, 64, 32],
        "cute_collective_mma": True,
        "cute_collective_compute": "warp",
        "cute_collective_copy": "async_cached",
        "cute_collective_stages": 2,
    },
]


@onlyBackends(["cute"])
@skipIfRefEager("counts the configured tiles; ref mode runs one tile per loop")
class TestCuteDeviceLoopLaneCarries(TestCase):
    def test_counter_beside_scalar_matmul_counts_k_tiles(self) -> None:
        for m, n, k in _SHAPES:
            a, b, _ = _matmul_inputs(m, n, k)
            for config in _MATMUL_CONFIGS:
                with self.subTest(shape=(m, n, k), config=config):
                    code, (out, count) = code_and_output(
                        _matmul_with_counter, (a, b), **config
                    )
                    block_k = config["block_sizes"][2]
                    torch.testing.assert_close(
                        count, torch.full_like(count, -(-k // block_k))
                    )
                    torch.testing.assert_close(
                        out, a.float() @ b.float(), rtol=1e-2, atol=5e-2
                    )

    def test_counter_update_leaves_the_k_lane_loop(self) -> None:
        a, b, _ = _matmul_inputs(256, 256, 512)
        code, _ = code_and_output(
            _matmul_with_counter, (a, b), block_sizes=[16, 16, 16]
        )
        function = _kernel_function(code)
        k_loop = _loop(function, "tile_offset_2")
        lane_loop = _loop(k_loop, "lane_2")
        # The products stay per lane; the counter runs once per K tile.
        self.assertIn("dot_acc", ast.unparse(lane_loop))
        self.assertNotIn("cnt", ast.unparse(lane_loop))
        self.assertIn("cnt", ast.unparse(k_loop))

    def test_scalar_sum_beside_scalar_matmul_adds_each_tile_once(self) -> None:
        for m, n, k in _SHAPES:
            a, b, w = _matmul_inputs(m, n, k)
            for config in _MATMUL_CONFIGS:
                with self.subTest(shape=(m, n, k), config=config):
                    side = torch.zeros(64, 64, device=DEVICE)
                    _, out = code_and_output(
                        _matmul_with_scalar_sum, (a, b, w, side), **config
                    )
                    block_m, block_n, block_k = config["block_sizes"]
                    tiles_m, tiles_n = -(-m // block_m), -(-n // block_n)
                    expected = torch.zeros_like(side)
                    expected[:tiles_m, :tiles_n] = w[: -(-k // block_k)].sum()
                    torch.testing.assert_close(side, expected)
                    torch.testing.assert_close(
                        out, a.float() @ b.float(), rtol=1e-2, atol=5e-2
                    )

    def test_conditional_count_beside_scalar_matmul(self) -> None:
        m, n, k = 200, 136, 96
        a, b, w = _matmul_inputs(m, n, k)
        for config in _MATMUL_CONFIGS[:3]:
            with self.subTest(config=config):
                _, (out, count) = code_and_output(
                    _matmul_with_conditional_count, (a, b, w), **config
                )
                cnt = ks = 0.0
                for weight in w[: -(-k // config["block_sizes"][2])].tolist():
                    ks += weight
                    if weight > 0:
                        cnt = cnt * 0.5 + ks
                torch.testing.assert_close(count, torch.full_like(count, cnt))
                torch.testing.assert_close(
                    out, a.float() @ b.float(), rtol=1e-2, atol=5e-2
                )

    def test_k_loop_store_and_uniform_atomic_beside_scalar_matmul(self) -> None:
        m, n, k = 200, 136, 96
        a, b, w = _matmul_inputs(m, n, k)
        for config in _MATMUL_CONFIGS[:2]:
            with self.subTest(config=config):
                side = torch.zeros(64, 64, device=DEVICE)
                _, (out, doubled) = code_and_output(
                    _matmul_with_k_loop_store_and_atomic, (a, b, w, side), **config
                )
                block_m, block_n, block_k = config["block_sizes"]
                expected = torch.zeros_like(side)
                expected[: -(-m // block_m), : -(-n // block_n)] = w[
                    : -(-k // block_k)
                ].sum()
                torch.testing.assert_close(side, expected)
                torch.testing.assert_close(doubled, a.float() * 2.0)
                torch.testing.assert_close(
                    out, a.float() @ b.float(), rtol=1e-2, atol=5e-2
                )

    def test_counter_beside_per_lane_copy_counts_k_tiles(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(64, 256, device=DEVICE)
        for num_threads in ([16, 8], [16, 4]):
            with self.subTest(num_threads=num_threads):
                _, (y, count) = code_and_output(
                    _copy_with_counter,
                    (x,),
                    block_sizes=[16, 32],
                    num_threads=num_threads,
                )
                torch.testing.assert_close(y, x * 2.0)
                torch.testing.assert_close(count, torch.full_like(count, 256 // 32))

    def test_lane_invariant_inner_loop_counter_leaves_the_k_lane_loop(self) -> None:
        a, b, _ = _matmul_inputs(64, 64, 128)
        _, (out, count) = code_and_output(
            _matmul_with_inner_loop_counter, (a, b), block_sizes=[16, 16, 16]
        )
        torch.testing.assert_close(count, torch.full_like(count, (128 // 16) * 4))
        torch.testing.assert_close(out, a.float() @ b.float(), rtol=1e-2, atol=5e-2)

    def test_counter_in_a_per_lane_inner_loop_counts_its_trips(self) -> None:
        # The inner loop stores per lane, so it runs whole once per lane and
        # its counter update cannot leave the lane loop.  The copy holding
        # the counter as it was before the K tile stands ahead of the lane
        # loop, and every lane counts the inner loop's trips from it: the
        # same value in each lane.
        torch.manual_seed(0)
        x = torch.randn(64, 256, device=DEVICE)
        for num_threads in ([16, 8], [16, 4]):
            with self.subTest(num_threads=num_threads):
                _, (y, count) = code_and_output(
                    _per_lane_inner_loop_with_counter,
                    (x,),
                    block_sizes=[16, 32],
                    num_threads=num_threads,
                )
                torch.testing.assert_close(y, x * 2.0, rtol=0, atol=0)
                torch.testing.assert_close(
                    count, torch.full_like(count, (256 // 32) * (64 // 16))
                )

    def test_carry_assigned_in_both_branches_of_a_runtime_if(self) -> None:
        # The if-join assigns the carry a default before the ``if``; both
        # branches reassign it before anything reads it, so the default is
        # no per-lane update of the carry (jsd_forward's beta branches).
        x = torch.randint(-4, 5, (64, 512), device=DEVICE).float()
        for block_sizes, num_threads in (
            ([16, 1], [2, 1]),
            ([32, 2], [4, 2]),
            ([64, 1], [32, 1]),
        ):
            with self.subTest(block_sizes=block_sizes, num_threads=num_threads):
                _, out = code_and_output(
                    _row_sum_with_runtime_branch,
                    (x, 0.5),
                    block_sizes=block_sizes,
                    num_threads=num_threads,
                )
                torch.testing.assert_close(out, (x * 2.0).sum(1), rtol=0, atol=0)

    def test_counter_updated_in_both_branches_of_a_runtime_if(self) -> None:
        # Each branch updates the counter from its own value: that is a
        # lane-invariant update, placed once per K tile.
        torch.manual_seed(0)
        x = torch.randn(64, 256, device=DEVICE)
        for num_threads in ([16, 8], [16, 4]):
            with self.subTest(num_threads=num_threads):
                _, (y, count) = code_and_output(
                    _counter_in_runtime_branch,
                    (x, 0.5),
                    block_sizes=[16, 32],
                    num_threads=num_threads,
                )
                torch.testing.assert_close(y, x * 2.0)
                torch.testing.assert_close(
                    count, torch.full_like(count, 2.0 * (256 // 32))
                )

    def test_a_row_that_the_loop_updates_beside_a_load_of_it(self) -> None:
        x = torch.arange(8 * 64, device=DEVICE).float().view(8, 64)
        rows = torch.tensor([5, 3, 1, 0, 7, 2, 6, 4], device=DEVICE)
        columns = torch.arange(64, device=DEVICE)
        tiles = columns // 16
        for fn, first in (
            (_load_behind_the_update_of_its_row, 1),
            (_load_ahead_of_the_update_of_its_row, 0),
        ):
            # A tile of 16 columns: four packets for one thread, one for each of four.
            for num_threads in (1, 4):
                with self.subTest(fn=fn.__name__, num_threads=num_threads):
                    code, (out, last) = code_and_output(
                        fn,
                        (x, rows),
                        block_sizes=[16],
                        num_threads=[num_threads],
                        cute_vector_widths=[4, 4],
                    )
                    row = (rows[:, None] + tiles + first) % 8
                    torch.testing.assert_close(out, x[row, columns], rtol=0, atol=0)
                    torch.testing.assert_close(last, (rows + 4) % 8)
                    self.assertIn("_tile_unroll_vec", code)

    def test_what_a_packet_reads_of_a_value_that_the_loop_updates(self) -> None:
        # The address and the mask of these packets hold the update itself. Behind the
        # first packet the variable has its next value.
        x = torch.arange(8 * 64, device=DEVICE).float().view(8, 64)
        rows = torch.tensor([0.0, 1.0, 2.0, 3.0], device=DEVICE)
        code, (out, last) = code_and_output(
            _load_at_an_address_that_the_loop_updates,
            (x.view(-1), rows),
            block_sizes=[16],
            num_threads=[1],
            cute_vector_widths=[4, 4],
        )
        columns = torch.arange(64, device=DEVICE)
        row = rows.long()[:, None] + columns // 16 + 1
        torch.testing.assert_close(out, x[row, columns], rtol=0, atol=0)
        torch.testing.assert_close(last, rows + 4)
        self.assertEqual(code.count("_tile_unroll_vec_1_0 ="), 1)
        flags = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 1.0, 2.0], device=DEVICE)
        code, (out, last) = code_and_output(
            _load_under_a_flag_that_the_loop_updates,
            (x, flags),
            block_sizes=[16],
            num_threads=[1],
            cute_vector_widths=[4, 4],
        )
        flag = flags[:, None] - columns // 16
        row = (flag - 1).clamp(min=0).long()
        kept = torch.where((flag > 0) & (columns < 36), x, 0.0)
        torch.testing.assert_close(out, x[row, columns] + kept, rtol=0, atol=0)
        torch.testing.assert_close(last, (flags - 4).clamp(min=0))
        # One packet at the row, one under the flag.
        self.assertEqual(len(re.findall(r"_tile_unroll_vec_1_\d =", code)), 2)

    def test_what_the_lanes_read_ahead_of_the_update_of_a_row(self) -> None:
        # A packet takes the next row ahead of the lanes, and the merge behind the loop
        # makes one variable of both rows.
        x = torch.arange(8 * 64, device=DEVICE).float().view(8, 64)
        rows = torch.arange(8, device=DEVICE).float() * 100
        next_rows = torch.arange(8 * 64, device=DEVICE).view(8, 64) * 3 % 8
        columns = torch.arange(64, device=DEVICE)
        row = next_rows[:, :4].repeat_interleave(16, 1)
        before = torch.cat([rows[:, None], next_rows[:, :3]], 1).repeat_interleave(
            16, 1
        )
        for num_threads in (1, 4):
            with self.subTest(num_threads=num_threads):
                code, (out, last) = code_and_output(
                    _row_ahead_of_an_update_that_does_not_read_it,
                    (x, rows, next_rows.float()),
                    block_sizes=[16],
                    num_threads=[num_threads],
                    cute_vector_widths=[4, 4],
                )
                torch.testing.assert_close(out, x[row, columns] + before)
                torch.testing.assert_close(last, next_rows[:, 3].float())
                self.assertIn("_tile_unroll_vec", code)

    def test_stores_ahead_of_the_update_of_their_row(self) -> None:
        # Their packets follow the lanes, which have updated the row by then. A load at the
        # same row has taken its first value ahead of the lanes, in the kernel ahead of the
        # one store and behind the other, whose address holds the row.
        x = torch.arange(20 * 64, device=DEVICE).float().view(20, 64) + 1
        rows = torch.tensor([0, 4, 8, 12], dtype=torch.int32, device=DEVICE)
        steps = torch.tensor([1, 0, 1, 0], dtype=torch.int32, device=DEVICE)
        columns = torch.arange(64, device=DEVICE)
        tiles = columns // 16
        stepped, line = rows[:, None] + tiles * steps[:, None], rows[:, None] + tiles
        expected, wanted = torch.zeros_like(x), torch.zeros_like(x)
        expected[stepped, columns] = x[stepped, columns] * 2
        wanted[line, columns] = x[:4]
        for num_threads in (1, 4):
            with self.subTest(num_threads=num_threads):
                code, (out, flat, picked) = code_and_output(
                    _stores_ahead_of_the_update_of_their_row,
                    (x, rows, steps),
                    block_sizes=[16],
                    num_threads=[num_threads],
                    cute_vector_widths=[4, 4],
                )
                torch.testing.assert_close(out, expected, rtol=0, atol=0)
                torch.testing.assert_close(flat.view(20, 64), wanted, rtol=0, atol=0)
                torch.testing.assert_close(picked[:4], x[line, columns], rtol=0, atol=0)
                self.assertEqual(code.count("_cute_store_u32_vec(out.iterator"), 1)
                self.assertEqual(code.count("_cute_store_u32_vec(flat.iterator"), 1)

    def test_a_row_that_a_loop_over_two_dims_updates(self) -> None:
        # A packet of y takes its row, the definition of a lane, above its own lanes,
        # and that definition stands in the lanes of tile_m as well. The pass that
        # orders the accesses of the threads reads it at both places.
        x = torch.arange(8 * 32, device=DEVICE).float().view(8, 32)
        y = torch.arange(3 * 8 * 32, device=DEVICE).float().view(3, 8, 32) * 256
        rows = torch.tensor([5, 3, 0], device=DEVICE)
        tiles = torch.arange(8, device=DEVICE)[:, None] // 4 * 2
        tiles = tiles + torch.arange(32, device=DEVICE) // 16
        for num_threads in ([1, 1], [2, 2], [4, 4]):
            with self.subTest(num_threads=num_threads):
                code, (out, doubled, last) = code_and_output(
                    _row_and_counter_in_a_loop_over_two_dims,
                    (x, y, rows),
                    block_sizes=[4, 16],
                    num_threads=num_threads,
                    cute_vector_widths=[4, 4, 4],
                )
                picked = x[
                    (rows[:, None, None] + tiles) % 8, torch.arange(32, device=DEVICE)
                ]
                torch.testing.assert_close(out, y + picked, rtol=0, atol=0)
                torch.testing.assert_close(doubled, y * 2, rtol=0, atol=0)
                torch.testing.assert_close(last, (rows + 4) % 8)
                self.assertIn("_tile_unroll_vec", code)

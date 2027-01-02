"""Sums of integers whose last tile has masked lanes (``cute/wide_integer_sums.py``): ptxas
can read a lane's 64-bit zero a cycle too early."""

from __future__ import annotations

import ast
import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute import cutedsl_compat
from helion._compiler.cute.backend import _cross_thread_constructs
from helion._compiler.cute.wide_integer_sums import HELPER
from helion._compiler.cute.wide_integer_sums import HELPER_IMPORTS
from helion._compiler.cute.wide_integer_sums import keep_wide_sums_apart
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import cute_offline
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion.autotuner.aot_compile import generate_standalone_file
import helion.language as hl
from helion.runtime.cute import sass_check

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True)
def _moved_and_summed(x: torch.Tensor, z: torch.Tensor, out: torch.Tensor) -> None:
    """Row r of ``z`` moves by three columns; ``out`` gets twice the sums of ``x``."""
    b, rows, _ = x.shape
    for tile, column in hl.tile([b, 16]):
        total = hl.full([tile, column], 0, dtype=torch.int32)
        for row in hl.tile(rows):
            v = x[tile, row, column + 1].to(torch.int32)
            z[tile, row, column] = z[tile, row, column + 3]
            total = total + (v * 2).sum(1).to(torch.int32)
        out[tile, column] = total


@helion.kernel(backend="cute", static_shapes=True)
def _moved_and_squared(x: torch.Tensor, z: torch.Tensor, out: torch.Tensor) -> None:
    """The sums of the squares of ``x``, computed in int64."""
    b, rows, _ = x.shape
    for tile, column in hl.tile([b, 16]):
        total = hl.zeros([tile, column], dtype=torch.int64)
        for row in hl.tile(rows):
            v = x[tile, row, column + 1].to(torch.int64)
            z[tile, row, column] = z[tile, row, column + 3]
            total = total + (v * v).sum(1)
        out[tile, column] = total


@helion.kernel(backend="cute", static_shapes=True)
def _clamped(x: torch.Tensor, z: torch.Tensor, out: torch.Tensor) -> None:
    """The compiler knows that the product fits 32 bits, whatever ``x`` is."""
    b, rows, _ = x.shape
    for tile, column in hl.tile([b, 16]):
        total = hl.zeros([tile, column], dtype=torch.int64)
        for row in hl.tile(rows):
            v = x[tile, row, column + 1]
            total = total + (v.clamp(0, 9) * 2).sum(1)
        out[tile, column] = total


_SUMS = {
    _moved_and_summed: lambda v: v * 2,
    _moved_and_squared: lambda v: v * v,
    _clamped: lambda v: v.clamp(0, 9) * 2,
}


def _config(lanes: int, order: list[int], columns: int = 16) -> helion.Config:
    return helion.Config(
        block_sizes=[1, 16, 8 * lanes],
        num_threads=[1, columns, 8],
        cute_vector_widths=[1, 1, lanes],
        loop_orders=[order],
    )


# The last tile has two rows.  All three were wrong on a B200.
_CASES = {
    "int16": (_moved_and_summed, torch.int16, 98, _config(4, [1, 0])),
    "uint8-squares": (_moved_and_squared, torch.uint8, 130, _config(8, [1, 0])),
    "int32-clamped": (_clamped, torch.int32, 130, _config(8, [0, 1], columns=8)),
}


def _output(kernel: helion.runtime.kernel.Kernel, **where: object) -> torch.Tensor:
    dtype = torch.int32 if kernel is _moved_and_summed else torch.int64
    return torch.zeros(24, 16, dtype=dtype, **where)


def test_only_what_a_sum_adds_of_a_masked_lane_moves() -> None:
    """(In braces: what moves.)"""
    lanes = """
load = (x.iterator + at).load() if mask_1 else cutlass.Int16(0)
v_1 = cutlass.Int32(load) * 2
plain = (y.iterator + at).load()
"""
    for lines in (
        "acc = acc + cutlass.Int64({v_1})",
        "acc = acc + cutlass.Int64({v_1 * 3})",
        "acc = acc + cutlass.Int64({old if mask_1 else cutlass.Int32(0)})",
        "s = _cute_grouped_reduce_warp(cutlass.Int64({v_1}), 'sum', cutlass.Int64(0), i)",
        "s = cute.arch.warp_reduction_sum(cutlass.Int64({v_1}), threads_in_group=32)",
        # By way of other names, and of a list with an entry for each lane.
        """
by_lane = []
by_lane.append(v_1)
v_2 = cutlass.Int64({by_lane[lane]})
acc = acc + v_2 * v_2""",
        # It has 64 bits already.
        """
v_2 = cutlass.Int64({load})
v_2_by_lane = []
v_2_by_lane.append(v_2)
v_2 = v_2_by_lane[lane]
acc = acc + cutlass.Int64(v_2 * v_2)""",
        """
v_2 = cutlass.Uint64(cutlass.Int64({load}))
acc = acc + cutlass.Int64(v_2 * 3)""",
        """
v_2 = cute.math.max(cutlass.Int64({load}), cutlass.Int64(k), propagate_nan=True)
acc = acc + cutlass.Int64(v_2 * 2)""",
        """
v_2 = (w.iterator + at).load() if mask_1 else cutlass.Int64(0)
acc = acc + cutlass.Int64(v_2)""",
        # No lane of it is masked.
        "acc = acc + cutlass.Int64(plain)",
        # An address, an index, a condition, a float, and what no sum adds.
        """
value = (z.iterator + cutlass.Int64(v_1)).load()
acc = acc + value""",
        """
entry = cutlass.Int64(v_1)
acc = acc + by_lane[entry]""",
        """
flag = cutlass.Int64(v_1)
acc = acc + (one if flag else two)""",
        "acc = acc + cutlass.Int32(cutlass.Int64(v_1) > k)",
        "acc = acc + cutlass.Float32(cutlass.Int64(v_1))",
        "other = cutlass.Int64(v_1)",
    ):
        body = ast.parse(lanes + re.sub("[{}]", "", lines)).body
        keep_wide_sums_apart(body)
        expected = lanes + lines.replace("{", f"{HELPER}(").replace("}", ")")
        assert ast.unparse(ast.Module(body, [])) == ast.unparse(ast.parse(expected))


@helion.kernel(backend="cute", static_shapes=True)
def _rows(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile in hl.tile(x.size(0)):
        out[tile] = (x[tile, :].to(torch.int32) * 2).sum(-1)


@pytest.mark.parametrize(("span", "lanes"), [(128, 4), (64, 1), (32, 1)])
def test_the_move_is_work_of_one_thread_and_goes_into_an_export(
    span: int, lanes: int, tmp_path: Path
) -> None:
    """``end_idle_threads`` and the launch check run behind the pass, and take a helper
    that they do not know for one that combines values across threads."""
    args = torch.empty(24, 98, dtype=torch.int16), torch.empty(24, dtype=torch.int64)
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(_rows, args)
        bound.config_spec.unversioned_aot_owner = True
        config = helion.Config(
            block_sizes=[1],
            num_threads=[1, 32],
            reduction_loops=[span],
            cute_vector_widths=[1, lanes],
        )
        code = bound.to_code(bound.config_spec.normalized_config(config))
    assert f"cutlass.Int64({HELPER}(" in code
    assert HELPER not in _cross_thread_constructs(ast.parse(code).body)
    for mode, keys in (("dynamic", None), ("static", [("one",)])):
        path = generate_standalone_file(
            _rows.name, [code], "", tmp_path / mode, dispatch_keys=keys
        )
        assert HELPER_IMPORTS[HELPER] in path.read_text().splitlines()


def _widened_over_a_zero(listing: str) -> list[str]:
    """The predicated instructions that write a 64-bit product to a zeroed register pair."""
    zeroed: set[str] = set()
    found = []
    for line in listing.splitlines():
        match = re.search(
            r"/\*[0-9a-f]+\*/\s+(?P<text>(?P<guard>@!?\w+ )?(?P<op>[\w.]+) (?P<out>R\d+)\b.*?);",
            line,
        )
        if match is None:
            continue
        if match["guard"] is None:
            if match["op"] == "CS2R" and "SRZ" in match["text"]:
                zeroed.add(match["out"])
            else:
                zeroed.discard(match["out"])
        elif (
            match["out"] in zeroed
            and match["op"].startswith("IMAD.WIDE")
            # (An address has the one of the tensor here.)
            and match["text"].rstrip().endswith(" RZ")
        ):
            found.append(match["text"])
    return found


@pytest.mark.parametrize("arch", ["sm_90a", "sm_100a", "sm_103a"])
@pytest.mark.parametrize("case", _CASES)
def test_no_masked_lane_widens_over_its_zero(
    case: str, arch: str, tmp_path: Path
) -> None:
    """``CS2R R6, SRZ`` and then ``@!P2 IMAD.WIDE R6, R12, 0x2, RZ``."""
    if cutedsl_compat.nvdisasm_path() is None:
        pytest.skip("nvdisasm is not installed")
    kernel, dtype, rows, config = _CASES[case]
    x = torch.empty(24, rows, 20, dtype=dtype)
    args = (x, torch.empty_like(x), _output(kernel))
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(kernel, args)
        code = bound.to_code(bound.config_spec.normalized_config(config))
    source = tmp_path / "generated.py"
    source.write_text(code)
    (cubin,) = cute_offline.offline_cubins(
        source, kernel.name, args, target=cpu_render_target, arch=arch, num_sm=132
    )
    listing = sass_check.disassemble(cubin)
    assert re.search(r"\bLDG\b", listing)
    assert _widened_over_a_zero(listing) == []


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("case", _CASES)
def test_cuda_sums_of_integers_match_eager(case: str) -> None:
    """An element counted twice where the last tile had masked lanes, in another set of
    sums at each launch."""
    kernel, dtype, rows, config = _CASES[case]
    low = 0 if dtype is torch.uint8 else -4
    x, z = (
        torch.randint(low, 5, (24, rows, 20), device=DEVICE).to(dtype) for _ in "xz"
    )
    out = _output(kernel, device=DEVICE)
    bound = kernel.bind((x, z, out))
    launch = bound.compile_config(bound.config_spec.normalized_config(config))
    expected = _SUMS[kernel](x[:, :, 1:17].long()).sum(1).to(out.dtype)
    for _ in range(8):
        out.zero_()
        launch(x, z, out)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)

"""Sums of 8- and 16-bit integers whose last tile has masked lanes
(``cute/wide_integer_sums.py``): ptxas can read a lane's 64-bit zero a cycle too early."""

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


def _config(lanes: int, order: list[int]) -> helion.Config:
    return helion.Config(
        block_sizes=[1, 16, 8 * lanes],
        num_threads=[1, 16, 8],
        cute_vector_widths=[1, 1, lanes],
        loop_orders=[order],
    )


# Of 98 rows the last tile has two.  The first layout was wrong on an H100, the second one
# on a B200, and the first one on a GB300.
_LAYOUTS = [(4, [1, 0]), (8, [0, 1])]


@pytest.mark.cpu_only
def test_only_what_a_sum_adds_of_a_masked_lane_moves() -> None:
    source = """
load = (x.iterator + at).load() if mask_1 else cutlass.Int16(0)
v_1 = cutlass.Int32(load) * 2
by_lane = []
by_lane.append(v_1)
v_2 = by_lane[lane]
v_3 = cutlass.Int64(v_2)
v_4 = v_3 * cutlass.Int64(load)
acc = acc + cutlass.Int64(v_4)
total = _cute_grouped_reduce_warp(cutlass.Int64(v_1), 'sum', cutlass.Int64(0), lane)
sum_1 = cutlass.Int64(cute.arch.warp_reduction_sum(v_5, threads_in_group=32))
v_5 = cutlass.Int64(v_6)
v_6 = cutlass.Int32(load) + 1
index = (i.iterator + at).load() if mask_1 else cutlass.Int32(0)
offset = cutlass.Int64(index)
plain = (y.iterator + offset).load()
acc_1 = acc_1 + cutlass.Int64(plain)
other = cutlass.Int64(v_1)
"""
    body = ast.parse(source).body
    keep_wide_sums_apart(body)
    for moved in ("v_2", "load", "v_1), 'sum'", "v_6"):
        name, _, rest = moved.partition(")")
        assert source.count(f"Int64({moved}") == 1
        source = source.replace(
            f"Int64({moved}",
            f"Int64(_cute_own_register({name}){')' if rest else ''}{rest}",
        )
    assert ast.unparse(ast.Module(body, [])) == ast.unparse(ast.parse(source))


@helion.kernel(backend="cute", static_shapes=True)
def _rows(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile in hl.tile(x.size(0)):
        out[tile] = (x[tile, :].to(torch.int32) * 2).sum(-1)


@pytest.mark.cpu_only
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


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", ["sm_90a", "sm_100a", "sm_103a"])
@pytest.mark.parametrize("dtype", [torch.int16, torch.int8], ids=["int16", "int8"])
def test_no_masked_lane_widens_over_its_zero(
    dtype: torch.dtype, arch: str, tmp_path: Path
) -> None:
    """``CS2R R6, SRZ`` and then ``@!P2 IMAD.WIDE R6, R12, 0x2, RZ``."""
    if cutedsl_compat.nvdisasm_path() is None:
        pytest.skip("nvdisasm is not installed")
    x = torch.empty(24, 98, 20, dtype=dtype)
    args = (x, torch.empty_like(x), torch.empty(24, 16, dtype=torch.int32))
    for lanes, order in _LAYOUTS:
        with mock_cuda_unavailable(), cpu_render_target():
            bound = cpu_bind(_moved_and_summed, args)
            code = bound.to_code(
                bound.config_spec.normalized_config(_config(lanes, order))
            )
        source = tmp_path / f"{arch}_{lanes}.py"
        source.write_text(code)
        (cubin,) = cute_offline.offline_cubins(
            source,
            "_moved_and_summed",
            args,
            target=cpu_render_target,
            arch=arch,
            num_sm=132,
        )
        listing = sass_check.disassemble(cubin)
        assert re.search(r"\bLDG\b", listing)
        assert _widened_over_a_zero(listing) == []


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("dtype", [torch.int16, torch.int8, torch.uint8], ids=str)
@pytest.mark.parametrize(("lanes", "order"), _LAYOUTS)
def test_cuda_sums_of_narrow_integers_match_eager(
    lanes: int, order: list[int], dtype: torch.dtype
) -> None:
    """An element counted twice where the last tile had masked lanes, in another set of
    sums at each launch."""
    low = 0 if dtype is torch.uint8 else -4
    x, z = (torch.randint(low, 5, (24, 98, 20), device=DEVICE).to(dtype) for _ in "xz")
    bound = _moved_and_summed.bind(
        (x, z, torch.empty(24, 16, dtype=torch.int32, device=DEVICE))
    )
    launch = bound.compile_config(
        bound.config_spec.normalized_config(_config(lanes, order))
    )
    expected = 2 * x[:, :, 1:17].int().sum(1, dtype=torch.int32)
    for _ in range(8):
        out = torch.zeros(24, 16, dtype=torch.int32, device=DEVICE)
        launch(x, z, out)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)

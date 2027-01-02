"""Operands with dims of one element in the place of tiles that ``flatten_loops`` makes
one dim.

``for a, b in hl.tile([4, 8], block_size=[2, 4])`` with ``flatten_loops=[True]`` gives
``x[a, b, :]`` the dims ``[8, 64]`` in Triton's code.  ``row[None, None, :]`` beside it had
the dims ``[1, 1, 64]`` there.  So their product was ``[1, 8, 64]``, and its sum along the
last dim, which Triton counts as 1, added up the rows of the tile.  Such a sum of 64 elements
did not fit the tile, and the kernel did not compile.  With 64 elements in the tile, too, it
did, and was wrong.

Triton's code runs in Triton's interpreter, and has to give what the kernel's own Python
gives."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import _get_backend
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cpu_generated_code import eager_reference
from helion._testing.cpu_generated_code import run_on_cpu
from helion._testing.triton_codegen import compile_ttgir
from helion._testing.triton_codegen import compiles_for_nvidia
from helion._testing.triton_codegen import cpu_codegen as cpu_codegen
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["triton"]),
    skipIfRefEagerMark("executes generated code, which ref mode does not make"),
]


def factor(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for a, b in hl.tile([4, 8], block_size=[2, 4]):
        row = w[1, :][None, None, :]
        out[a, b, :] = x[a, b, :] + (x[a, b, :] * row).sum(-1, keepdim=True)
    return out


def mask(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for a, b in hl.tile([4, 8], block_size=[2, 4]):
        high = (w[1, :] > 2)[None, None, :]
        kept = torch.where(high, x[a, b, :], 0)
        out[a, b, :] = x[a, b, :] + kept.sum(-1, keepdim=True)
    return out


def expanded(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for a, b in hl.tile([4, 8], block_size=[2, 4]):
        row = w[1, :][None, None, :].expand(a.block_size, b.block_size, -1)
        out[a, b, :] = x[a, b, :] + row.sum(-1, keepdim=True)
    return out


def joined(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for a, b in hl.tile([4, 8], block_size=[2, 4]):
        pairs = hl.join(x[a, b, :], w[1, :][None, None, :])
        out[a, b, :] = x[a, b, :] + pairs.sum(2, keepdim=True).sum(-1)
    return out


def indexed(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for a, b in hl.tile([4, 8], block_size=[2, 4]):
        rows = w[1, :].to(torch.int32)[None, None, :]
        taken = w[rows, x[a, b, :].to(torch.int32)]
        out[a, b, :] = x[a, b, :] + taken.sum(-1, keepdim=True)
    return out


def indexed_past_a_range(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``hl.arange(48)`` has 64 lanes, and the load's mask turns off the last 16.  They
    have a mask of their own, as no size says that ``w[1, :]`` has 48 elements."""
    out = torch.zeros_like(x)
    for a, b in hl.tile([4, 8], block_size=[2, 4]):
        rows = (w[1, :] + x[a, b, hl.arange(48)]).to(torch.int32)
        out[a, b, :] = x[a, b, :] + w[rows, 3].sum(-1, keepdim=True)
    return out


def one_element(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """A scalar in Triton's code, and a block."""
    out = torch.zeros_like(x)
    for a, b in hl.tile([4, 8], block_size=[2, 4]):
        scaled = x[a, b, :] * w[2, 3, None, None, None] * hl.full([1, 1, 1], 2.0)
        out[a, b, :] = x[a, b, :] + scaled.sum(-1, keepdim=True)
    return out


def one_element_beside_a_dim(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """As many dims in the code as in the type, but for the tiles' one."""
    out = torch.zeros_like(x)
    for a, b in hl.tile([8, 48], block_size=[4, 16]):
        out[:, a, b] = x[:, a, b] + w[2, 3, None, None]
    return out


def beside_equal_sizes(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """An operand with fewer dims than the result would go to the first dim of its size."""
    y = x.view(1, 2, 4, 8, 2, 12)
    out = torch.zeros_like(y)
    for a, b in hl.tile([4, 8], block_size=[2, 4]):
        pair = w[3, hl.arange(2)][None, None, :, None]
        out[:, :, a, b, :, :] = y[:, :, a, b, :, :] * pair
    return out


def reduced_past_a_range(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """The sum leaves the last 16 lanes of ``hl.arange(48)`` out, which hold a 1."""
    out = torch.zeros_like(x)
    for a, b in hl.tile([4, 8], block_size=[2, 4]):
        row = w[1, hl.arange(48)][None, None, :]
        above = x[a, b, 2:3] * row + 1
        out[a, b, :] = x[a, b, :] + above.sum(-1, keepdim=True)
    return out


def three_tiles(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    y = x.view(2, 2, 8, 48)
    out = torch.zeros_like(y)
    for a, b, c in hl.tile([2, 2, 8], block_size=[2, 1, 4]):
        kept = (y[a, b, c, :] * w[1, :][None, None, :]).sum(-1, keepdim=True)
        last = (y[a, b, c, :] * w[2, :][None, None, None, :]).sum(-1, keepdim=True)
        out[a, b, c, :] = y[a, b, c, :] + kept + last
    return out


def indexed_by_one_element(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """By a block in Triton's code, and by a scalar."""
    out = torch.zeros_like(x)
    for a, b in hl.tile([4, 8], block_size=[2, 4]):
        row = hl.full([1, 1, 1], 3, dtype=torch.int32)
        last = w[2, 3, None, None, None].to(torch.int32)
        columns = x[a, b, :].to(torch.int32)
        out[a, b, :] = w[row, columns] + w[columns, last]
    return out


def indexed_beside_three_tiles(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """An index tensor without a dim for the first tile, and an index that holds one."""
    y = x.view(2, 2, 8, 48)
    out = torch.zeros_like(y)
    for a, b, c in hl.tile([2, 2, 8], block_size=[2, 1, 4]):
        columns = y[a, b, c, :].to(torch.int32)
        row = w[1, :].to(torch.int32)[None, None, :]
        taken = w[row, columns].sum(-1, keepdim=True)
        one = hl.full([1, 1], 1, dtype=torch.int32)
        column = y[a, b, c, 5].to(torch.int32)
        pair = w[one + column, 2] + w[one, column]
        out[a, b, c, :] = y[a, b, c, :] + taken + pair[:, :, :, None]
    return out


def scanned_ahead_of_the_tiles(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """A constant of one element gives the value a dim ahead of the tiles."""
    y = x[:, :, 0].contiguous()
    out = torch.zeros_like(y)
    for a, b in hl.tile([4, 8], block_size=[2, 4]):
        kept = torch.where(y[a, b] > 1, y[a, b], hl.full([1, 1, 1], 1.0))
        out[a, b] = torch.cumsum(kept, 0)
    return out


def scanned_with_a_scalar_arm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """The last arm is a scalar in the code, without the dim ahead of the tiles that it is
    typed with.  ``value`` has a dim for each tile there, and the scan runs along the first.
    With one dim for both it would run along the tiles."""
    out = torch.zeros([4, 8], dtype=x.dtype, device=x.device)
    for a, b in hl.tile([4, 8], block_size=[2, 4]):
        value = x[a, b, 0:1].squeeze(-1) * hl.full([1, 1], 2.0)
        kept = torch.where(value > 0, value, w[2, 3, None, None, None])
        out[a, b] = torch.cumsum(kept, 0).squeeze(0)
    return out


def chosen_by_one_element(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """The condition is a scalar in the code, and adds none of its dims to ``chosen``.  As a
    block it would, and Triton refuses a value of more dims than its pointer has."""
    out = torch.zeros_like(x)
    for a, b in hl.tile([4, 8], block_size=[2, 4]):
        above = w[2, 3, None, None, None, None, None] > 1
        chosen = torch.where(above, x[a, b, hl.arange(48)], 0)
        out[a, b, :] = chosen
    return out


def joined_with_one_element(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """One element with more dims than the block has."""
    out = torch.zeros_like(x)
    for a, b in hl.tile([4, 8], block_size=[2, 4]):
        pairs = hl.join(x[a, b, :], w[2, 3, None, None, None, None, None])
        out[a, b, :] = pairs.amax(-1)
    return out


def chosen_by_a_dim_ahead(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``rows[:, None, None]`` is ``[1, 4, 1]`` beside ``[C, 4, A * B]``, and as written it
    would choose along the first dim."""
    y = x.view(4, 4, 4, 24)
    out = torch.zeros_like(y)
    for a, b in hl.tile([4, 24], block_size=[2, 4]):
        rows = (w[1, hl.arange(4)] > 6)[:, None, None]
        out[:, :, a, b] = torch.where(rows, y[:, :, a, b], hl.full([1, 1, 1, 1], 0.5))
    return out


def scaled_by_a_tile_ahead(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """The same for a tile ahead.  With blocks of one size it took the rows of ``i``."""
    y = x.view(4, 4, 4, 24)
    out = torch.zeros_like(y)
    for i, j in hl.tile([4, 4], block_size=[2, 2]):
        for a, b in hl.tile([4, 24], block_size=[2, 4]):
            out[i, j, a, b] = y[i, j, a, b] * w[1, j][:, None, None]
    return out


def divided(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """With the division of the kernels that Inductor generates."""
    out = torch.zeros_like(x)
    for a, b in hl.tile([4, 8], block_size=[2, 4]):
        row = w[1, :][None, None, :]
        out[a, b, :] = x[a, b, :] + hl._div_rn(row, x[a, b, :] + 1).sum(-1, True)
    return out


def _inputs() -> tuple[torch.Tensor, torch.Tensor]:
    x = (torch.arange(4 * 8 * 48) * 7 % 6).to(torch.float32).reshape(4, 8, 48)
    w = (torch.arange(48 * 48) * 11 % 13).to(torch.float32).reshape(48, 48)
    return x, w


@pytest.mark.usefixtures("cpu_codegen")
@pytest.mark.parametrize(
    "fn",
    # One for each place where the code combines operands or masks the lanes of a range,
    # and for operands of one element, with dims ahead of the tiles, and beside dims of
    # equal sizes and of three tiles.
    [
        factor,
        mask,
        expanded,
        joined,
        indexed,
        indexed_past_a_range,
        one_element,
        one_element_beside_a_dim,
        beside_equal_sizes,
        reduced_past_a_range,
        three_tiles,
        indexed_by_one_element,
        indexed_beside_three_tiles,
        scanned_ahead_of_the_tiles,
        scanned_with_a_scalar_arm,
        chosen_by_one_element,
        joined_with_one_element,
        chosen_by_a_dim_ahead,
        scaled_by_a_tile_ahead,
        pytest.param(
            divided,
            marks=pytest.mark.skipif(
                _get_backend() == "tileir", reason="TileIR has no rounded division"
            ),
        ),
    ],
    ids=lambda fn: fn.__name__,
)
def test_an_operand_has_one_dim_for_the_tiles_of_a_flattened_loop(
    fn: Callable[..., torch.Tensor], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kernel = helion.kernel(fn, static_shapes=False, autotune_effort="none")
    bound = kernel._bind_isolated(_inputs())
    # (Only the innermost loop, whose tiles are those that the operands have no dim for.)
    flatten = [False] * (len(bound.config_spec.flatten_loops) - 1) + [True]
    code = bound.to_code(helion.Config(flatten_loops=flatten))
    actual = run_on_cpu("triton", code, _inputs(), tmp_path, monkeypatch)
    torch.testing.assert_close(actual, eager_reference(fn, _inputs()))


def stacked_rows(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([4, 8], dtype=x.dtype, device=x.device)
    for a, b in hl.tile([4, 8], block_size=[2, 4]):
        ones = hl.full([1, 1], 1.0)
        weights = torch.stack([ones, ones * 2, ones * 3], -1)
        out[a, b] = (x[a, b, 0:1] * weights).sum(-1)
    return out


@pytest.mark.usefixtures("cpu_codegen")
def test_stacked_rows_in_chunks_keep_their_lanes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A loop that sums two rows at a time chooses them in each chunk.  They have two lanes
    there, and not the four of a stack of three."""
    kernel = helion.kernel(stacked_rows, static_shapes=True, autotune_effort="none")
    config = helion.Config(flatten_loops=[True], reduction_loops=[2])
    code = kernel._bind_isolated(_inputs()).to_code(config)
    actual = run_on_cpu("triton", code, _inputs(), tmp_path, monkeypatch)
    torch.testing.assert_close(actual, eager_reference(stacked_rows, _inputs()))


def summed_beside_three_elements(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([4, 8], dtype=x.dtype, device=x.device)
    for a, b in hl.tile([4, 8], block_size=[2, 4]):
        steps = hl.arange(3).unsqueeze(0).unsqueeze(0)
        pairs = hl.join(x[a, b, 0:1] + steps, hl.full([1, 1, 1], 1.0))
        first, second = hl.split(pairs)
        out[a, b] = hl.reduce(torch.add, first + second, dim=-1)
    return out


def stored_three_elements(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for a, b in hl.tile([4, 8], block_size=[2, 4]):
        steps = hl.arange(3).unsqueeze(0).unsqueeze(0)
        out[a, b, hl.arange(3)] = steps.to(torch.float32)
    return out


def stored_three_elements_in_one_tile(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([8, 3], dtype=x.dtype, device=x.device)
    for a in hl.tile(8, block_size=4):
        steps = hl.arange(3).unsqueeze(0).unsqueeze(0)
        out[a, hl.arange(3)] = steps.to(torch.float32)
    return out


def rounded_product(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for a, b in hl.tile([4, 8], block_size=[2, 4]):
        out[a, b, :] = hl._mul_rn(x[a, b, :], w[1, :][None, None, :])
    return out


def _needs_the_compiler_for_a_b200() -> None:
    if _get_backend() == "tileir" or not compiles_for_nvidia():
        pytest.skip("this Triton does not compile for an NVIDIA GPU")


@pytest.mark.usefixtures("cpu_codegen")
@pytest.mark.parametrize(
    "fn",
    [
        # Nothing gives the 3 a name in the code, and Triton refuses
        # ``tl.reshape(steps, [1, 3])``: "Shape element 1 must be a power of 2".
        summed_beside_three_elements,
        stored_three_elements,
        # (Without a flattened tile, too: the value has a dim more than its target.)
        stored_three_elements_in_one_tile,
        # The interpreter has no product with a rounding mode.
        rounded_product,
    ],
    ids=lambda fn: fn.__name__,
)
def test_triton_compiles_an_operand_beside_a_flattened_tile(
    fn: Callable[..., torch.Tensor], tmp_path: Path
) -> None:
    _needs_the_compiler_for_a_b200()
    kernel = helion.kernel(fn, static_shapes=True, autotune_effort="none")
    bound = kernel._bind_isolated(_inputs())
    config = helion.Config(flatten_loops=[True] * len(bound.config_spec.flatten_loops))
    compile_ttgir(bound.to_code(config), _inputs(), tmp_path / "generated.py")

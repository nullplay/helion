"""``hl.histogram`` on Triton counts int32 and uint32 values only.  The error for the other
dtypes names the cast, in a config that runs such a count."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEagerMark
from helion._testing import skipIfTileIR
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.triton_codegen import interpret_triton_selection
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("requires compiler IR"),
    skipUnlessBackends(["triton"]),
]


def _cast_in_small_tiles_only(x: torch.Tensor, out: torch.Tensor) -> None:
    for r in hl.grid(x.size(0)):
        counts = hl.zeros([16], dtype=torch.int32)
        for c in hl.tile(x.size(1)):
            if c.block_size > 64:
                counts = counts + hl.histogram(x[r, c], 16)
            else:
                counts = counts + hl.histogram(x[r, c].to(torch.int32), 16)
        out[r, :] = counts


def _run(size: int, dtype: torch.dtype, path: Path, mp: pytest.MonkeyPatch) -> None:
    generator = torch.Generator().manual_seed(0)
    x = torch.randint(0, 16, (2, 256), generator=generator)
    out = torch.zeros(2, 16, dtype=torch.int32)
    args = (x.to(dtype), out)
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(_cast_in_small_tiles_only, static_shapes=True), args
        )
        code = bound.to_code(helion.Config(block_sizes=[size]))
    interpret_triton_selection(code, args, path / "counts.py", mp)
    assert torch.equal(out, torch.stack([torch.bincount(v, minlength=16) for v in x]))


@pytest.mark.parametrize("dtype", [torch.int64, torch.uint8])
@skipIfTileIR("hl.histogram does not lower on TileIR")
def test_only_a_config_that_counts_another_dtype_is_refused(
    dtype: torch.dtype, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from triton.runtime.errors import InterpreterError

    _run(64, dtype, tmp_path, monkeypatch)
    # (Triton's front-end debugging leaves the interpreter's own error as it is.)
    message = re.escape(f"hl.histogram of {dtype} values: cast them, ")
    with pytest.raises(
        (InterpreterError, AssertionError), match=message + r".*\.to\(torch\.int32\)"
    ):
        _run(128, dtype, tmp_path, monkeypatch)


@skipIfTileIR("hl.histogram does not lower on TileIR")
def test_int32_values_are_counted_in_both_arms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for size in (64, 128):
        _run(size, torch.int32, tmp_path, monkeypatch)

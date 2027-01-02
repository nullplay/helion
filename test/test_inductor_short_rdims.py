"""Reductions over a short rdim take one launch (choices.element_bytes()): on the CPU, from
the generated code."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING
from unittest import mock

import pytest
import torch
from torch._inductor.exc import InductorError

from helion._compat import requires_torch_version
from helion._testing import skipUnlessBackends
from helion._testing.inductor_cpu import cuda_tensor
from helion._testing.inductor_cpu import helion_output_code
from helion._testing.inductor_cpu import helion_sources
from helion._testing.inductor_cpu import stock_inductor_fusion
from helion._testing.inductor_cpu import symbolic_size
from helion.runtime.settings import _get_backend

if not requires_torch_version("2.16"):
    pytest.skip("helion.inductor needs torch 2.16", allow_module_level=True)

from helion.inductor import choices

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute", "triton"])]

BF16, FP32 = torch.bfloat16, torch.float32
X = 384


@pytest.fixture(autouse=True)
def _stock_inductor_fusion() -> Iterator[None]:
    with stock_inductor_fusion():
        yield


def _sum(x):
    return x.sum(0)


def _partial_broadcast(x):
    return (x * x[0]).sum(0)


def _two_sums(x, w):
    return x.sum(0), (x * w).sum(0)


def _var_mean_and_sum(x):
    return *torch.var_mean(x, 0), x.sum(0)


def _sum_beside_a_mean_of_a_var_mean(x, w):
    var, mean = torch.var_mean(x, 0)
    return var, mean + w.sum(0)


def _softmax_and_sum(x, w):
    return x.softmax(0), (x * w).sum(0)


def _stored(x):
    y = x + 1
    return y, y.sum(0), x.sum(0)


def _of_a_matmul(x, w):
    return (x @ w).sum(0) + w.sum(0)


def _of_a_view(x, w):
    y = x + 1
    return y.T.sum(1), (y * w).sum(0)


def _of_a_view_of_an_input(x):
    return x.T.sum(1)


def _slices(x):
    a, b = x.chunk(2)
    return (a * b).sum(0)


def _of_a_mask(x):
    return (x[:, :1] < x[:1]).sum()


def _of_an_expand(x, w):
    y = x[:1].expand(x.shape)
    return y.amax(0), (y * w).sum(0)


def _behind_a_mean(x, w):
    return ((x - x.mean(0)) * w).sum(0)


def _beside_a_mean_of_another(x, w, z):
    return z.sum(0), ((z - x.mean(0)) * w).sum(0)


def _behind_a_softmax(x, w):
    return (x.softmax(0) * w).sum(0)


def _behind_two(x, w):
    y = x - x.mean(0)
    return (1 / y.square().mean(0) * y * w).sum(0)


def _sum_of_two(x, w):
    return x.sum(0) + w.sum(0)


def _sum_with_a_sum_behind_it(x, w):
    y = x.mean(0)
    return y + ((w - y) * x).sum(0)


def _sums_read_over_r(x, w):
    return (x - x.mean(0)) * w.mean(0)


def _times_a_stored_scale(x, w):
    scale = w[0] + 1
    return scale, (x * scale).sum(0)


def _sum_over_both_dims(x, w):
    return x.sum(0) + w.sum(1)


def _over_both_dims(x, w):
    return x.sum(0), (x * w).sum(1)


@pytest.mark.parametrize(
    ("fn", "dtypes", "element_bytes"),
    # Each case needs a condition of mark_element_bytes() that the others do not.
    [
        (_partial_broadcast, [BF16], [2]),
        (_two_sums, [BF16, FP32], [6, 6]),
        (_var_mean_and_sum, [BF16], [math.inf, math.inf]),
        (_sum_beside_a_mean_of_a_var_mean, [FP32, FP32], [math.inf, math.inf]),
        (_softmax_and_sum, [FP32, FP32], [8, 8]),
        (_stored, [FP32], [math.inf, math.inf]),
        (_of_a_matmul, [FP32, FP32], [math.inf, math.inf]),
        (_of_a_view, [FP32, FP32], [math.inf, math.inf]),
        (_of_a_view_of_an_input, [FP32], [4]),
        (_slices, [BF16], [4]),
        (_of_a_mask, [BF16], [1]),
        (_of_an_expand, [BF16, FP32], [2, 4]),
        (_behind_a_mean, [FP32, FP32], [4, 8]),
        (_beside_a_mean_of_another, [FP32, FP32, FP32], [8, 4, 8]),
        (_behind_a_softmax, [FP32, FP32], [4, 8]),
        (_behind_two, [FP32, FP32], [4, 4, 8]),
        (_sum_of_two, [BF16, FP32], [3, 3]),
        (_sum_with_a_sum_behind_it, [FP32, FP32], [4, 8]),
        (_sums_read_over_r, [FP32, BF16], [4, 2]),
        (_sum_over_both_dims, [FP32, FP32], [math.inf, math.inf]),
        (_over_both_dims, [FP32, FP32], [4, 8]),
    ],
)
def test_element_bytes(
    fn: Callable[..., object], dtypes: list[torch.dtype], element_bytes: list[float]
) -> None:
    found: list[float] = []

    def mark(graph: torch.fx.Graph) -> None:
        mark_element_bytes(graph)
        found[:] = [
            node.meta[choices.ELEMENT_BYTES]
            for node in graph.nodes
            if choices.reduces(node)
        ]

    mark_element_bytes = choices.mark_element_bytes
    with mock.patch.object(choices, "mark_element_bytes", mark):
        _launches(fn, *(cuda_tensor(1024, 1024, dtype=dtype) for dtype in dtypes))
    assert found == element_bytes


def _sources(
    fn: Callable[..., object], *args: torch.Tensor, autotune_effort: str = "full"
) -> list[str]:
    return helion_sources(
        fn, *args, backend=_get_backend(), autotune_effort=autotune_effort
    )


def _launches(
    fn: Callable[..., object], *args: torch.Tensor, autotune_effort: str = "full"
) -> int:
    code = helion_output_code(
        fn, *args, backend=_get_backend(), autotune_effort=autotune_effort
    )
    return len(re.findall(r"\bhelion_\w+\(", code.split("def call(")[1]))


@pytest.mark.parametrize(
    ("fn", "dtypes", "rdim", "launches"),
    # The limit for two dtypes, with one array and several, and what element_bytes() does not
    # know: whether Inductor splits at all, and what it stores
    [
        (_sum, [BF16], 2048, 1),
        (_sum, [BF16], 4096, 2),
        (_sum, [FP32], 1024, 1),
        # 20 chunks of 130 elements, which Inductor would split once more
        (_sum, [FP32], 2600, 2),
        (_two_sums, [BF16, BF16], 1024, 1),
        (_sum_of_two, [BF16, FP32], 1280, 1),
        # The scale has a kernel of its own.
        (_times_a_stored_scale, [FP32, FP32], 1024, 2),
        # What reads the mean over r has a kernel of its own, as with chunks. Of 100 r,
        # which Inductor does not split, it has not.
        (_behind_a_mean, [BF16, BF16], 1024, 2),
        (_behind_a_mean, [BF16, BF16], 100, 1),
    ],
)
def test_launches(
    fn: Callable[..., object],
    dtypes: list[torch.dtype],
    rdim: int,
    launches: int,
) -> None:
    args = [cuda_tensor(rdim, X, dtype=dtype) for dtype in dtypes]
    assert _launches(fn, *args) == launches


def test_without_a_search() -> None:
    # Helion's default config reads an rdim of so few x too slowly.
    assert _launches(_sum, cuda_tensor(1024, X), autotune_effort="none") == 2


def test_a_symbolic_rdim_is_refused_as_such() -> None:
    mode, rdim = symbolic_size(1024)
    with pytest.raises(InductorError, match="Unsupported: dynamic_shape"):
        _launches(_sum, cuda_tensor(rdim, X, mode=mode))


def test_a_second_kernel_loads_the_rounded_sum() -> None:
    # An x that adds up to 257 is compared with 256, as eager does.
    def fn(x):
        s = x.sum(0)
        return s, (x == s).sum(0)

    first, second = _sources(fn, cuda_tensor(1024, X, dtype=BF16))
    assert "out0[tile_x] = tmp1.to(torch.bfloat16)\n" in first
    assert "in1[tile_x].to(torch.float32)\n" in second


def _transposed(x):
    y = x + 1
    return y, y.T.sum(1)


def _padded(x):
    y = torch.nn.functional.pad(x + 1, (0, 0, 1, 0))
    return y, y.sum(0)


def _of_a_sum(x):
    y = x.view(1024, X, 64).sum(-1)
    return y, y.sum(0)


def _of_nine(x):
    # Inductor stores a value that reads nine arrays.
    y = x[0] + x[1] + x[2] + x[3] + x[4] + x[5] + x[6] + x[7] + x[8]
    return y.abs().sum(0)


@pytest.mark.parametrize(
    ("fn", "shape"),
    [
        (_transposed, (257, X)),
        (_padded, (256, X)),
        (_of_a_sum, (1024, 64 * X)),
        (_of_nine, (9, 193, X)),
    ],
)
def test_reductions_of_a_stored_value_keep_their_kernels(
    fn: Callable[..., object], shape: tuple[int, ...]
) -> None:
    x = cuda_tensor(*shape, dtype=BF16)
    with mock.patch.object(choices, "SHORT_RDIM_BYTES", 0):
        with_chunks = _sources(fn, x)
    assert _sources(fn, x) == with_chunks


@skipUnlessBackends(["cute"])
def test_a_matmul_keeps_the_sum_of_its_result() -> None:
    # The dot's kernel adds up chunks of 128, and a second one these partials.
    def fn(a, b):
        y = a @ b
        return y, y.float().sum(0)

    args = cuda_tensor(1024, 512, dtype=BF16), cuda_tensor(512, 4096, dtype=BF16)
    dot, fold = _sources(fn, *args)
    assert "ws[" in dot and "torch.sum(tmp0.to(torch.float64), -2)" in fold
    with mock.patch.object(choices, "SHORT_RDIM_BYTES", 0):
        assert _sources(fn, *args) == [dot, fold]

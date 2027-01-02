"""Reductions over a short rdim take one launch (choices.element_bytes()): on the CPU, from
the generated code."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
import torch
from torch._inductor.exc import InductorError
import torch.nn.functional as F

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


def _sum_of_a_softmax(x, w):
    return (x.softmax(0) * w).sum(0)


def _stored(x, w):
    y = x * w
    return y, y.sum(0)


def _stored_behind_the_sum(x):
    return x - x.mean(0)


def _reduced_behind_the_sum(x, w):
    return ((x - x.mean(0)) * w).sum(0)


def _stored_and_reduced_behind_the_sum(x, w):
    y = w - x.mean(0)
    return y, y.sum(0)


def _stored_before_the_sum(x, w):
    y = x * w
    return y, (y - y.mean(0)).abs().sum(0)


def _reduced_behind_two(x, w):
    y = x - x.mean(0)
    return (1 / y.square().mean(0) * y * w).sum(0)


def _and_its_double(x):
    y = x.sum(0)
    return y, y * 2


def _counts_what_it_stores(x):
    y = x + 1
    return y, (y.float() == 256).sum(0)


def _counts_a_pad(x):
    y = F.pad(x, (0, 0, 2, 2)) + 1
    return y, (y.float() == 256).sum(0)


def _reads_a_value_over_x(x, w):
    y = w[0] * 0.7
    return y, (x == y).sum(0)


def _behind_the_other_sum(x):
    y = x * x.sum(-1, keepdim=True)
    return y, y.sum(0)


def _behind_a_layer_norm(x):
    var, mean = torch.var_mean(x, -1, keepdim=True)
    y = (x - mean) / var
    return y, y.sum(0)


def _beside_what_it_is_computed_from(x):
    y = x * x.sum(-1, keepdim=True)
    return y, y.sum(0), x.sum(0)


def _slices(x):
    a, b = x.chunk(2)
    return (a * b).sum(0)


def _sum_of_two(x, w):
    return x.sum(0) + (w * w.sin()).sum(0)


def _sums_read_over_r(x, w, z):
    return (z - x.mean(0)) * w.mean(0)


def _sum_of_three(x, y, z):
    return (x * x.sin()).sum(0) + (y * y.sin()).sum(0) + z.float().sum(0)


def _of_a_mask(x):
    return (x[:, :1] < x[:1]).sum()


def _launches(
    fn: Callable[..., object], *args: torch.Tensor, autotune_effort: str = "full"
) -> int:
    code = helion_output_code(
        fn, *args, backend=_get_backend(), autotune_effort=autotune_effort
    )
    return len(re.findall(r"\bhelion_\w+\(", code.split("def call(")[1]))


# Each case is a condition of mark_element_bytes() or chunks_keep_apart(), some with an rdim
# at the limit and one past it.
@pytest.mark.parametrize(
    ("fn", "dtypes", "rdim", "launches"),
    [
        (_sum, [BF16], 2048, 1),
        (_sum, [BF16], 4096, 2),
        (_sum, [FP32], 1024, 1),
        (_sum, [FP32], 2048, 2),
        # 20 chunks of 130 elements, and with Inductor's choice two launches for each chunk
        (_sum, [FP32], 2600, 2),
        (_partial_broadcast, [BF16], 2048, 1),
        # One kernel reads x and w for both sums. Of 2048 r, a launch ends each.
        (_two_sums, [BF16, BF16], 1024, 1),
        (_two_sums, [BF16, BF16], 2048, 3),
        (_var_mean_and_sum, [BF16], 1024, 3),
        # The kernel also stores what it computes for others.
        (_stored, [BF16, BF16], 512, 1),
        (_stored, [BF16, BF16], 1024, 2),
        # What reads the sum over r has a kernel of its own.
        (_stored_behind_the_sum, [BF16], 2048, 2),
        (_stored_behind_the_sum, [BF16], 4096, 3),
        (_reads_a_value_over_x, [BF16, BF16], 2048, 2),
        # The second kernel takes two arrays, the first one only x.
        (_reduced_behind_the_sum, [FP32, FP32], 1024, 3),
        (_stored_and_reduced_behind_the_sum, [FP32, FP32], 1024, 3),
        (_sum_of_a_softmax, [FP32, FP32], 1024, 3),
        # The third one takes two, the others only x.
        (_reduced_behind_two, [FP32, FP32], 1024, 4),
        # The first one takes x, w and y, the second one only y.
        (_stored_before_the_sum, [FP32, FP32], 512, 3),
        # What takes the sum alone stays with it.
        (_and_its_double, [BF16], 257, 1),
        # Two chunks would have y in their kernel, three of 86 would not.
        (_counts_what_it_stores, [BF16], 256, 1),
        (_counts_what_it_stores, [BF16], 257, 2),
        (_counts_a_pad, [BF16], 252, 2),
        # The kernel of the other sum reads x and stores y.
        (_behind_the_other_sum, [BF16], 2048, 2),
        (_behind_a_layer_norm, [BF16], 2048, 2),
        # Of 2048 r, one kernel reads x for both sums over r and stores y.
        (_beside_what_it_is_computed_from, [BF16], 1024, 3),
        (_beside_what_it_is_computed_from, [BF16], 2048, 4),
        # Two arrays of one input
        (_slices, [BF16], 4096, 2),
        # A launch ends all of them, so that all or none go without it.
        (_sum_of_two, [BF16, FP32], 1280, 1),
        (_sum_of_three, [FP32, FP32, BF16], 2048, 4),
        # None ends both of these.
        (_sums_read_over_r, [FP32, BF16, FP32], 1280, 4),
        # Nothing of this size is loaded.
        (_of_a_mask, [BF16], 2048, 2),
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


def test_dims_of_one_size() -> None:
    # The kernel of the sum over the other dim reads x, and that over r takes y alone.
    assert _launches(_behind_the_other_sum, cuda_tensor(1024, 1024)) == 2


def test_a_softmax_shares_the_kernels_of_a_sum() -> None:
    # Both read x. The softmax alone would take 4 KB, and lose its chunks.
    sources = helion_sources(
        lambda x, w: (x.softmax(0), (x * w).sum(0)),
        cuda_tensor(1024, X),
        cuda_tensor(1024, X),
        backend=_get_backend(),
        autotune_effort="full",
    )
    assert [s.count("torch.sum(") for s in sources if "in hl.tile(128):" in s] == [2]


def test_a_second_kernel_loads_the_rounded_sum() -> None:
    # An x that adds up to 257 is compared with 256, as eager does.
    def fn(x):
        s = x.sum(0)
        return s, s * 3, (x == s).sum(0)

    x = cuda_tensor(1024, X, dtype=BF16)
    first, second = helion_sources(
        fn, x, backend=_get_backend(), autotune_effort="full"
    )
    assert "out0[tile_x] = tmp1.to(torch.bfloat16)\n" in first
    # With chunks, too, the kernel that ends the sum has both of these.
    assert "tmp3 = tmp1 * tmp2\n" in first
    assert "in1[tile_x].to(torch.float32)\n" in second

"""Stored values that the kernels that read them compute instead
(helion.inductor.lowering.computed_again): on the CPU, from the generated code."""

from __future__ import annotations

import operator
import re
from typing import TYPE_CHECKING
from unittest import mock

import pytest
import torch

from helion._compat import requires_torch_version
from helion._testing.inductor_cpu import cuda_tensor
from helion._testing.inductor_cpu import helion_output_code

if not requires_torch_version("2.16"):
    pytest.skip("helion.inductor needs torch 2.16", allow_module_level=True)

from helion.inductor import config
from helion.inductor import fusion_plan
from helion.inductor.lowering import computed_again

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.cpu_only

B, T, C = 256, 1000, 96
OPTIONS = {"autotune_effort": "full", "assert_indirect_indexing": False}
BACKENDS = pytest.mark.parametrize("backend", ["cute", "triton"])


def _inputs() -> tuple[torch.Tensor, ...]:
    """x in bf16 [B, T, C], two vectors over B, two over C, and y in fp32 [B, T, C]"""
    return (
        cuda_tensor(B, T, C, dtype=torch.bfloat16),
        cuda_tensor(B, 1, 1),
        cuda_tensor(B, 1, 1),
        cuda_tensor(C),
        cuda_tensor(C),
        cuda_tensor(B, T, C),
    )


def _scaled(x, m, s, w, b, y):
    """A value of 5 loads, which Inductor stores if more than one node reads it"""
    return (x.float() - m) * s * w + b


def _code(fn: Callable[..., object], **options: object) -> str:
    options = {"autotune_effort": "full", "assert_indirect_indexing": False, **options}
    return helion_output_code(fn, *_inputs(), **options)


def _stores(code: str) -> int:
    """How many fp32 arrays of [B, T, C] the kernels of `code` store"""
    return code.count(f"empty_strided_cuda(({B}, {T}, {C})")


def _turned(v):
    """A sum in a kernel of its own"""
    return v.transpose(0, 2).sum(0)


@BACKENDS
def test_each_reader_computes_a_value_of_small_loads(backend: str) -> None:
    def gate(*inputs):
        g = torch.sigmoid(_scaled(*inputs))
        return (inputs[0] * g).sum(1), (1 - g).sum(-1)

    code = _code(gate, backend=backend)
    assert _stores(code) == 0
    assert code.count("torch.sigmoid(") == 2
    # A kernel is named after what it computes.
    assert code.count("sigmoid") > code.count("torch.sigmoid(") + 2
    # The time of a kernel that is not searched hangs on its default config.
    assert _stores(_code(gate, backend=backend, autotune_effort="none")) == 1


@BACKENDS
def test_readers_that_shared_a_kernel_still_do(backend: str) -> None:
    def gate(*inputs):
        g = _scaled(*inputs)
        return (inputs[0] * g).sum(1), inputs[-1] - g

    code = _code(gate, backend=backend)
    assert code.count("@helion.kernel") == 1
    assert f"in hl.tile([{B}, {C}]):" in code


def test_later_limits_count_it_as_one_load() -> None:
    """Inductor's limit of 4 loads. Counted with the 5 of v, u would be stored."""

    def chain(*inputs):
        v = _scaled(*inputs)
        u = v * inputs[-1]
        return u.sum(1), _turned(u), v.sum(-1)

    assert _stores(_code(chain)) == 0


def _total(v, *_inputs):
    """A sum in a kernel of its own"""
    return v.sum((0, 1))


def _with(read, value=_scaled):
    """Two readers in two kernels, and a third one"""

    def fn(*inputs):
        v = value(*inputs)
        return v.sum(1), (v * v).sum(-1), read(v, *inputs)

    return fn


def test_a_returned_value_is_loaded() -> None:
    """Its kernel stores it in any case."""
    code = _code(_with(lambda v, *_: v.transpose(1, 2)))
    assert _stores(code) == 1
    # Of x in bf16
    assert code.count(".to(torch.float32)") == 1


def test_a_small_value_stays_stored() -> None:
    """Without it, kernels that shared it alone could need a launch each."""
    x = cuda_tensor(B, 8, C, dtype=torch.bfloat16)
    vectors = _inputs()[1:]

    def fn(*inputs):
        v = _scaled(*inputs)
        return v.sum(1), (v * v).sum(-1)

    code = helion_output_code(fn, x, *vectors, **OPTIONS)
    assert f"empty_strided_cuda(({B}, 8, {C})" in code


@pytest.mark.parametrize(
    "fn",
    [
        # Three times the operations take longer than what is not loaded.
        _with(
            _total,
            lambda *inputs: torch.tanh(torch.log(_scaled(*inputs) ** 2)),
        ),
        # A buffer rounds to 16 bits.
        _with(_total, lambda *inputs: _scaled(*inputs).bfloat16()),
        # x is another value by the time of the last sum.
        _with(lambda v, x, *_: (x.add_(1), v.sum((0, 1)))[1]),
        # A matmul reads a buffer.
        _with(lambda v, *inputs: v @ inputs[-1].transpose(1, 2)),
        # Each of the three would load y twice and z as well.
        _with(
            _total,
            lambda x, m, s, w, b, y: (
                (y * y.flip(1) + y.flip(0)) * s + y.flip(2) * w + b
            ),
        ),
        # The parts of a cat are loaded under a mask.
        _with(
            _total,
            lambda *inputs: torch.cat([v := _scaled(*inputs)[:, 500:], v * 2], 1),
        ),
        # Other numbers, or the same again at the cost of a generator.
        _with(
            _total,
            lambda *inputs: _scaled(*inputs) * torch.rand_like(inputs[-1]),
        ),
        # How much of a table a gather loads is not known.
        _with(
            _total,
            lambda *inputs: _scaled(*inputs) * inputs[3][inputs[0].long().abs() % C],
        ),
    ],
    ids=[
        "costly",
        "16-bit",
        "written",
        "matmul",
        "large_loads",
        "masked",
        "random",
        "gather",
    ],
)
def test_it_stays_stored(fn: Callable[..., object]) -> None:
    assert _stores(_code(fn)) >= 1


def test_it_is_computed_again_without_such_a_reason() -> None:
    """The program of most cases above, with the plain value"""
    assert _stores(_code(_with(_total))) == 0


def test_it_stays_stored_with_fast_math() -> None:
    """There the compiler may change more than products."""
    with config.patch(fast_math=True):
        assert _stores(_code(_with(_total))) == 1


def _asked(fn) -> list[tuple[set[str], bool]]:
    """Of each value that Inductor stores by its limits, the ops, and whether its readers
    can compute it"""
    found = []
    can_compute = computed_again._can_compute

    def asked(value, readers):
        can = can_compute(value, readers)
        found.append((set(value.data.inner_fn_opcount().used_ops), can))
        return can

    with mock.patch.object(computed_again, "_can_compute", asked):
        _code(fn)
    return found


@pytest.mark.parametrize(
    ("steps", "can"), [(20, [True] * 2), (24, [True, False, True])]
)
def test_a_reader_computes_no_more_than_100_ops(steps: int, can: list[bool]) -> None:
    """With 20 steps for each value, a reader of both takes 92 operations. With 24 it would
    take 108, so one value between the two stays stored."""

    def fn(*inputs):
        v, sums = _scaled(*inputs), []
        for _ in range(2):
            for _ in range(steps):
                v = v * 1.01 + 0.5
            sums += [v.sum((0, 1)), (v * v).sum(-1)]
        return sums

    assert [each for _, each in _asked(fn)] == can


def test_a_value_that_the_program_overwrites_is_loaded() -> None:
    """y holds v by the time of a kernel that would compute it from y."""

    def fn(x, m, s, w, b, y):
        v = _scaled(y, m, s, w, b, y)
        y.copy_(v)
        return v.amax(1), v.sum(1)

    code = _code(fn)
    assert code.count("@helion.kernel(") >= 1
    assert not any(_rounds(code))


def test_conditionals_keep_their_order() -> None:
    """The order of the plan that loads v. They can run collectives, and two ranks have to
    start them in one order."""
    N, K = 512, 16384

    def cond(p, x):
        branches = (lambda a: (a.sin(),)), (lambda a: (a.cos(),))
        return torch.ops.higher_order.cond(p, *branches, (x,))[0]

    def fn(p, x, y, m, s, w, b):
        v = (x.float() - m) * s * w + b
        first, second = cond(p, v.amax(0)), cond(p, b)
        return first, second, v.sum(-1), (v * y + second).sum(-1)

    x = cuda_tensor(N, K, dtype=torch.bfloat16)
    vectors = cuda_tensor(N, 1), cuda_tensor(N, 1), cuda_tensor(K), cuda_tensor(K)
    inputs = torch.tensor(True), x, cuda_tensor(N, K), *vectors
    code = helion_output_code(fn, *inputs, **OPTIONS)
    assert any(_rounds(code))
    with mock.patch.object(fusion_plan, "compute_again", lambda graph: {}):
        other = helion_output_code(fn, *inputs, **OPTIONS)
    assert not any(_rounds(other))
    order = [re.findall(r"# subgraph: true_graph_(\d)", each) for each in (code, other)]
    assert sorted(order[0]) == ["0", "1"]
    assert order[0] == order[1]


def test_a_mean_and_variance_stay_in_a_loop() -> None:
    """Over the rows, as the kernel that stores v takes them (Traffic.keeps_means_of())."""
    N, K = 512, 16384

    def fn(x, m, s, w, b):
        v = ((x.float() - m) * w + b) * s + m
        mean = torch.var_mean(v, -1, keepdim=True)[1]
        return (v - mean).sum(0), torch.nn.functional.layer_norm(v, (K,)).bfloat16()

    x = cuda_tensor(N, K, dtype=torch.bfloat16)
    vectors = cuda_tensor(N, 1), cuda_tensor(N, 1), cuda_tensor(K), cuda_tensor(K)
    code = helion_output_code(fn, x, *vectors, **OPTIONS)
    assert not any(_rounds(code))


def test_a_view_of_it_loads_it() -> None:
    assert _stores(_code(_with(lambda v, *_: _turned(v)))) == 1


def _rounds(code: str) -> list[bool]:
    """Of each kernel, whether it fuses no product into a sum"""
    kernels = code.split("@helion.kernel(")[1:]
    return ["fp_contraction=False" in kernel.split("\n", 1)[0] for kernel in kernels]


def _below_zero(part, x, m, s, w, b, y):
    """Three kernels: one stores where u is below 0 and counts that, one takes logarithms
    there, and one sums v. And a fourth one without a part of v"""
    u = (x.float() - m) * w + b
    v = u * s * b
    below = part(u, v) < 0
    logs = torch.where(below, (-v).log(), 0.0) / below.sum()
    return below, logs.sum(1), v.sum(-1), (y * 3 + 1).transpose(0, 2).sum(0)


@BACKENDS
@pytest.mark.parametrize(
    "part", [lambda u, v: u, lambda u, v: v], ids=["part", "value"]
)
def test_kernels_that_compute_a_value_twice_fuse_no_product(part, backend: str) -> None:
    """Where one has fused a product and another not, a value that is below 0 in one can be
    above 0 in the other, and its logarithm NaN. In 24,576 such sums on a GB300, 42 to 50
    were NaN."""

    def fn(*inputs):
        return _below_zero(part, *inputs)

    code = _code(fn, backend=backend)
    assert _stores(code) == 1  # `below`
    rounds = _rounds(code)
    assert rounds.count(False) >= 1
    for kernel, alone in zip(code.split("@helion.kernel(")[1:], rounds, strict=True):
        assert alone == (".to(torch.float32)" in kernel)


def test_a_graph_whose_values_stay_stored_fuses_products() -> None:
    code = _code(_with(lambda v, *_: v.transpose(1, 2)))
    assert not any(_rounds(code))


def test_a_kernel_of_the_other_plan_rounds_if_it_shares_a_product() -> None:
    """The kernel that counts where u is above 0 is the same in both plans. It computes a
    part of v, which is computed again."""

    def fn(x, m, s, w, b, y):
        u = (x.float() - m) * w + b
        v = u * s * b
        above = (u > 0).transpose(0, 2).sum(0)
        return v.sum(1), (v * v).sum(-1), above, (y * 3 + 1).transpose(1, 2).sum(0)

    code = _code(fn)
    assert _stores(code) == 0
    assert _rounds(code) == [True, True, True, False]


def test_a_new_kernel_rounds_even_if_it_computes_no_value_again() -> None:
    """The kernel of `highest` computes z now, which another kernel stored in the other plan.
    It takes the max of t and compares t with it, and must not fuse z into one of the two."""
    N, K, C = 4096, 64, 128

    def fn(x, m, s, w, b):
        z = x.float() * w
        t = z.mT + 1.5
        highest = t == t.amax(-1, True)
        v = (z - m) * s * w + b
        return z, v.argmax(-1), v.sum((0, 1)), highest

    rows = [cuda_tensor(N, K, 1) for _ in range(2)]
    x = cuda_tensor(N, K, C, dtype=torch.bfloat16)
    code = helion_output_code(fn, x, *rows, cuda_tensor(C), cuda_tensor(C), **OPTIONS)
    (kernel,) = (k for k in code.split("@helion.kernel(")[1:] if "torch.amax(" in k)
    assert " * " in kernel
    assert "fp_contraction=False" in kernel.split("\n", 1)[0]


def test_a_kernel_of_the_same_sums_rounds_if_it_computes_the_value() -> None:
    """The kernel of the argmax takes the same nodes in both plans, and computes v in one."""

    def fn(*inputs):
        v = _scaled(*inputs)
        return v.argmax(-1), v.sum((0, 1))

    code = _code(fn)
    assert _stores(code) == 0
    # The second one adds up the partials of the sum, and has no product.
    assert _rounds(code) == [True, False]


def test_a_16_bit_float_is_rounded_where_it_is_computed_and_stored() -> None:
    """The first kernel adds 1 to x in place. Another one loads that in bf16 and computes v
    from it. So the first one computes v from the rounded sum, too."""
    N, K, C = 4096, 64, 128

    def fn(x, y, m, s, w, b, z):
        h = (x.float() * w + b).bfloat16()
        u = (h.float() - m) * w + b
        v = u * s * z
        x.add_(1)
        return (v * y).sum(-1), u < 0, v.sum(1), h

    x, y = cuda_tensor(N, K, C, dtype=torch.bfloat16), cuda_tensor(N, K, C)
    vectors = cuda_tensor(N, 1, 1), cuda_tensor(N, 1, 1), cuda_tensor(C), cuda_tensor(C)
    code = helion_output_code(fn, x, y, *vectors, cuda_tensor(1, K, 1), **OPTIONS)
    (first,) = (
        k for k in code.split("@helion.kernel(") if "in0[tile_y, tile_x, :] =" in k
    )
    (stored,) = re.findall(r"in0\[tile_y, tile_x, :\] = (tmp\d+)\.to\(", first)
    assert re.search(rf"{stored} = tmp\d+\.to\(torch\.float32\)", first)


def test_a_list_rounds_if_one_of_its_loops_has_to() -> None:
    """The loops of a list share a kernel, and the last one computes v, which takes over 30
    operations."""
    n = 2**20

    def fn(x, y):
        v = x.float()
        for _ in range(17):
            v = v * 1.01 + 0.5
        sums = torch._foreach_add([x, y, v], 2.0)
        return (v * 3).view(1024, -1).mT.contiguous(), *sums

    x, y = cuda_tensor(n, dtype=torch.bfloat16), cuda_tensor(n + 4096)
    code = helion_output_code(fn, x, y, **OPTIONS)
    (shared,) = (k for k in code.split("@helion.kernel(") if k.count("hl.tile(") > 1)
    assert "fp_contraction=False" in shared.split("\n", 1)[0]


def _where(condition):
    return lambda v, x, w: torch.where(condition(x, w), v, w)


@pytest.mark.parametrize(
    ("op", "apply"),
    [
        ("abs", lambda v, x, w: v.abs()),
        ("add", lambda v, x, w: v + w),
        ("constant", lambda v, x, w: v * 1.5),
        ("div_rn", lambda v, x, w: torch.addcdiv(v, w, x + 2)),
        ("eq", _where(operator.eq)),
        ("exp", lambda v, x, w: v.exp()),
        ("fma", lambda v, x, w: torch.addcmul(v, v, w)),
        ("ge", _where(operator.ge)),
        ("gt", _where(operator.gt)),
        ("index_expr", lambda v, x, w: v * torch.arange(C, device=v.device)),
        ("isnan", _where(lambda x, w: x.isnan())),
        ("le", _where(operator.le)),
        ("load", lambda v, x, w: v),
        ("log", lambda v, x, w: v.log()),
        ("logical_and", _where(lambda x, w: torch.logical_and(x > 0, w > 0))),
        ("logical_not", _where(lambda x, w: torch.logical_not(x > 0))),
        ("logical_or", _where(lambda x, w: torch.logical_or(x > 0, w > 0))),
        ("lt", _where(operator.lt)),
        ("mul", lambda v, x, w: v * w),
        ("mul_rn", lambda v, x, w: torch.addcmul(v, v, w, value=0.7)),
        ("ne", _where(operator.ne)),
        ("neg", lambda v, x, w: -v),
        ("reciprocal", lambda v, x, w: 1 / v),
        ("relu", lambda v, x, w: v.relu()),
        ("rsqrt", lambda v, x, w: v.rsqrt()),
        ("sigmoid", lambda v, x, w: v.sigmoid()),
        ("sqrt", lambda v, x, w: v.sqrt()),
        ("sub", lambda v, x, w: v - w),
        ("tanh", lambda v, x, w: v.tanh()),
        ("to_dtype", lambda v, x, w: v.double().float()),
        ("truediv", lambda v, x, w: v / w),
        ("where", _where(operator.gt)),
        # Two kernels can give other bits.
        ("maximum", lambda v, x, w: torch.maximum(v, w)),
        ("minimum", lambda v, x, w: torch.minimum(v, w)),
        ("floor", lambda v, x, w: v.floor()),
        ("ceil", lambda v, x, w: v.ceil()),
        ("trunc", lambda v, x, w: v.trunc()),
        ("round", lambda v, x, w: v.round()),
        ("copysign", lambda v, x, w: torch.copysign(v, w)),
        # Not compared
        ("bitwise_and", _where(lambda x, w: (x > 0) & (w > 0))),
        ("atan2", lambda v, x, w: torch.atan2(v, w)),
        ("erf", lambda v, x, w: v.erf()),
    ],
)
def test_which_ops_a_reader_computes_again(op: str, apply) -> None:
    """A value with an op that is not on the list stays stored, whatever it takes."""

    def value(*inputs):
        return apply(_scaled(*inputs), inputs[0].float(), inputs[3])

    ((ops, can),) = _asked(_with(_total, value))
    assert op in ops
    assert can == (op in computed_again._SAME_BITS)


def test_every_op_on_the_list_has_its_case() -> None:
    (cases,) = [
        mark.args[1]
        for mark in test_which_ops_a_reader_computes_again.pytestmark
        if mark.name == "parametrize"
    ]
    assert {op for op, _ in cases} >= computed_again._SAME_BITS


def test_no_split_sum_loads_by_a_quotient_instead() -> None:
    """Inductor splits the sum over the first two dims into chunks of 4096 * 65 / 2048 rows.
    Of the stored value, the first kernel loads in0[tile_y, tile_r, tile_x]. If it computes
    the value, it loads x at [..., tile_r // 65 + ..., tile_r % 65]."""
    N, K, C = 4096, 65, 64

    def fn(x, y, m, s, r, w):
        v = (x.transpose(0, 1).float() * w - m - y * s) * r
        return v.sum(1), (v * y).sum(-1), (v * y).sum((0, 1))

    rows = [cuda_tensor(N, K, 1) for _ in range(3)]
    inputs = cuda_tensor(K, N, C), cuda_tensor(N, K, C), *rows, cuda_tensor(C)
    code = helion_output_code(fn, *inputs, **OPTIONS)
    assert "//" not in code.split("def call(")[0]
    assert f"empty_strided_cuda(({N}, {K}, {C})" in code


def test_no_loop_stores_out_of_order_for_it() -> None:
    """In the loop of v.sum((0, 1)) over rows, the array with two dims swapped would be
    stored a value here and a value there (fusion_plan._stores_out_of_order())."""
    N, K, C = 4096, 64, 128

    def fn(x, y, m, s, w, b):
        v = (x - m) * s * w + b
        return (
            (v * y).sum(-1),
            (v + 1).transpose(0, 1).contiguous(),
            (v * y).sum((0, 1)),
        )

    rows = [cuda_tensor(N, K, 1) for _ in range(2)]
    inputs = (
        cuda_tensor(N, K, C),
        cuda_tensor(N, K, C),
        *rows,
        cuda_tensor(C),
        cuda_tensor(C),
    )
    code = helion_output_code(fn, *inputs, **OPTIONS)
    assert f"empty_strided_cuda(({N}, {K}, {C})" in code


@pytest.mark.parametrize("n", [4096, 8192])
def test_more_arrays_have_to_pay_for_themselves(n: int) -> None:
    """The second kernel needs four results of the first one to compute y, which are three
    more arrays. That saves 67 MB for n = 4096, and 268 MB for 8192."""

    def fn(x, w, index):
        low, high = x.amin(-1, True), x.amax(-1, True)
        y = (x - low) * high + x * x.mean(-1, True) * w + x.abs().amax(-1, True)
        return y.sum(-1), y.gather(1, index[:, None]).sum()

    inputs = cuda_tensor(n, n), cuda_tensor(n), cuda_tensor(n, dtype=torch.int64)
    code = helion_output_code(fn, *inputs, **OPTIONS)
    assert (f"empty_strided_cuda(({n}, {n})" in code) == (n == 4096)
    if n == 4096:
        # And the graph is as if there had been no second plan.
        with mock.patch.object(fusion_plan, "compute_again", lambda graph: {}):
            other = helion_output_code(fn, *inputs, **OPTIONS)
        # (The first line numbers the graphs of this process.)
        assert code.split("\n", 1)[1] == other.split("\n", 1)[1]

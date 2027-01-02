"""Stored values that the kernels that read them compute instead, if that plan is faster.

Inductor gives a value a buffer if several nodes read it and it takes more than 4 loads
or 30 operations, or for one reader more than 8 loads (StorageBox.mark_reuse(),
has_exceeded_max_reads()). It does not ask what the loads cost. Here g takes 5, a row in
bf16 and four small ones:

    g = torch.sigmoid((x - mean) * scale * w + b)    # x [B, T, C], the others [B, 1, 1], [C]
    return (x * g).sum(1), (1 - g).sum(-1)

So the kernel of the first sum stores 4 bytes for each element, and that of the second
one loads them, in place of 2 bytes of x:

    out0[tile_y, :, tile_x] = tmp9                   # g, and in the next kernel
    tmp0 = in0[tile_y, tile_x, :]

Which is faster depends on the kernels that the readers end up in, and these are known
only after the fusion. So the lowering only notes such buffers (_Stored), and a loader of
one asks each time whether to load or to compute. fusion_plan fuses the graph both ways
and keeps the faster plan.

All kernels have to agree on the bits of a value, as they do when they load it. In

    v = (x - mean) * scale * w * b
    keep = v >= t
    return keep, (torch.where(keep, (v - t).sqrt(), 0.0) / keep.sum()).sum(1)

the last kernel takes the root where another one found v >= t. There the compiler fuses
the product v into v - t, which can be negative then, and the sum NaN. So a kernel that
computes v rounds as eager mode does: each product by itself (fp_contraction=False), and a
16-bit float that it also stores as its buffer holds it. So does a kernel that decides on a
part of v, which it computes, too (fusion_plan.ComputedAgain.rounding()).

A value stays in its buffer if it takes an op that is not in _SAME_BITS."""

from __future__ import annotations

import collections
import functools
import itertools
from typing import TYPE_CHECKING
from typing import Any

import sympy
import torch
from torch._inductor import config as inductor_config
from torch._inductor import ir
from torch._inductor import lowering as inductor_lowering
from torch._inductor.dependencies import MemoryDep
from torch._inductor.ops_handler import DefaultHandler
from torch._inductor.ops_handler import OpCounterCSE
from torch._inductor.virtualized import V
from torch.utils import _pytree as pytree

from ..support import rounds_products
from ..support import uses_fast_math

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Container
    from collections.abc import Iterable

    from torch._inductor.graph import GraphLowering

# Operations of a value, from which on Inductor stores it for its own recursion limit.
_MAX_OPS = 100
# The store of fewer bytes takes less than a tenth of a launch.
_MIN_BYTES = 2**20
# The ops that compute the same bits in every kernel that fuses no product. The arithmetic
# and the functions were compared bit for bit, in kernels that do other things beside them,
# at configs that a search can pick. A value with any other op stays in its buffer. For
# example, of 0.0 and -0.0 the maximum is the larger one in a config of a CuTe kernel with
# cute_fmnmx_extrema, and the first one in the others.
_SAME_BITS = frozenset(
    [
        "abs",
        "add",
        "constant",
        "cos",
        "div_rn",
        "eq",
        "erf",
        "exp",
        "exp2",
        "expm1",
        "fma",
        "ge",
        "gt",
        "index_expr",
        "isinf",
        "isnan",
        "le",
        "load",
        "log",
        "log10",
        "log1p",
        "log2",
        "logical_and",
        "logical_not",
        "logical_or",
        "lt",
        "mul",
        "mul_rn",
        "ne",
        "neg",
        "pow",
        "reciprocal",
        "relu",
        "rsqrt",
        "sigmoid",
        "sign",
        "sin",
        "sqrt",
        "square",
        "sub",
        "tanh",
        "to_dtype",
        "truediv",
        "where",
    ]
)
# What an op takes, in additions: nothing, or a series. A load or a store counts by its
# bytes, and takes nothing between two nodes of one kernel.
_WORK = {
    **dict.fromkeys(
        (
            "constant",
            "index_expr",
            "load",
            "output",
            "store",
            "store_reduction",
            "to_dtype",
        ),
        0,
    ),
    **dict.fromkeys(
        ("div_rn", "exp", "reciprocal", "rsqrt", "sigmoid", "sqrt", "truediv"), 10
    ),
    **dict.fromkeys(
        [
            "acos",
            "acosh",
            "asin",
            "asinh",
            "atan",
            "atan2",
            "atanh",
            "cos",
            "cosh",
            "digamma",
            "erf",
            "erfc",
            "erfinv",
            "exp2",
            "expm1",
            "fmod",
            "lgamma",
            "log",
            "log10",
            "log1p",
            "log2",
            "logit",
            "pow",
            "remainder",
            "sin",
            "sinh",
            "tan",
            "tanh",
        ],
        20,
    ),
}
# Additions that a GPU does in the time in which it loads a byte, 4.7 on a GB200. There a
# value with a sigmoid that three kernels computed ran at 1.48x of the one that was stored,
# and one with tanh(log1p(x)) at 0.76x. Any number from 2.5 to 6 tells these two apart.
ADDS_PER_BYTE = 4


class Arithmetic(OpCounterCSE):
    """Counts the additions that an element takes."""

    def __init__(self) -> None:
        super().__init__(V.MockHandler())
        self.adds = 0

    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:  # noqa: ANN401
        counted = self.op_count
        out = super()._default(name, args, kwargs)
        if self.op_count > counted:
            self.adds += _WORK.get(name, 1)
        return out


class _Sources(frozenset[str]):
    """The names of the arrays that a value is computed from. Each result of an op that has
    several, as the mean and the variance, comes from all of them."""

    def __getitem__(self, _result: int) -> _Sources:
        return self


class Products(DefaultHandler):
    """Collects what each product of a body is computed from. A product here is any op that
    is not in `exact`."""

    def __init__(self, exact: Container[str]) -> None:
        self.exact = exact
        self.found: set[_Sources] = set()

    def load(self, name: str, _index: object) -> _Sources:
        return _Sources([name])

    load_seed = load

    def indirect_indexing(self, *_args: object, **_kwargs: object) -> sympy.Symbol:
        return sympy.Symbol("i", integer=True)

    def masked(self, mask: object, body: Callable[[], object], other: object) -> object:
        return self._default("masked", (mask, body(), other), {})

    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:  # noqa: ANN401
        values = pytree.tree_leaves((args, kwargs))
        sources = _Sources(
            itertools.chain(*(each for each in values if isinstance(each, _Sources)))
        )
        if name not in self.exact:
            self.found.add(sources)
        return sources


class _Value(ir.StorageBox):
    """A value that Inductor may store by its limits."""

    def mark_reuse(self, users: int, **kwargs: Any) -> None:  # noqa: ANN401
        computed = self.data
        super().mark_reuse(users, **kwargs)
        self._note_store(computed)

    def realize_hint(self) -> None:
        computed = self.data
        super().realize_hint()
        self._note_store(computed)

    def _note_store(self, computed: ir.IRNode) -> None:
        if isinstance(computed, ir.Pointwise) and isinstance(
            self.data, ir.ComputedBuffer
        ):
            self.data.__class__ = _Stored


class _Stored(ir.ComputedBuffer):
    """A value that Inductor stores by its limits. `again`: its readers compute it."""

    again: bool = False

    def make_loader(self) -> Callable[..., Any]:
        load = super().make_loader()
        return lambda index: (self.data.make_loader() if self.again else load)(index)


def is_noted(op: object) -> bool:
    return isinstance(op, _Stored)


def compute_again(graph: GraphLowering) -> dict[str, list[ir.Operation]]:
    """Let the readers of each _Stored of `graph` compute it where they can: the names of
    these buffers, and who reads each."""
    # (The ops of _SAME_BITS were compared on CUDA.)
    if (
        uses_fast_math()
        or not rounds_products()
        or not inductor_config.triton.codegen_upcast_to_fp32
    ):
        return {}
    readers: dict[str, list[ir.Operation]] = collections.defaultdict(list)
    for op in graph.operations:
        if op.get_operation_name() not in graph.removed_operations:
            for name in op.get_read_names():
                readers[name].append(op)
    # What the program writes into holds another value later.
    written = set(graph.mutated_buffers)
    for buffer in graph.buffers:
        if names := buffer.get_inputs_that_alias_output():
            written |= {buffer.get_name(), *names}
    found = {}
    for value in graph.buffers:
        if not isinstance(value, _Stored):
            continue
        name = value.get_name()
        if (
            # A buffer rounds to 16 bits, a kernel that computes the value does not.
            value.get_dtype() not in (torch.float16, torch.bfloat16)
            and name not in graph.get_output_names()
            and readers[name]
            and written.isdisjoint((name, *value.get_read_names()))
            and not value.data.get_free_symbol_uses(unbacked_only=True)
            and _can_compute(value, readers[name])
        ):
            found[name] = readers[name]
    return found


def set_again(graph: GraphLowering, names: Iterable[str], *, again: bool) -> None:
    for name in names:
        value = graph.name_to_buffer[name]
        assert isinstance(value, _Stored)
        value.again = again


def forget_counts(op: ir.Operation) -> None:
    """Drop what Inductor has counted in `op` and in what it computes."""
    for kept in (op, op.data) if isinstance(op, ir.ComputedBuffer) else (op,):
        for key in [key for key in vars(kept) if key.endswith("_cache")]:
            del vars(kept)[key]


def _can_compute(value: _Stored, readers: list[ir.Operation]) -> bool:
    """Whether all `readers` can compute `value`. Leaves value.again so."""
    own = value.get_read_writes()
    if (
        sum(map(V.graph.get_dep_size_hint, own.writes)) < _MIN_BYTES
        or not _SAME_BITS.issuperset(value.data.inner_fn_opcount().used_ops)
        or not all(
            isinstance(dep, MemoryDep) and not dep.is_indirect() for dep in own.reads
        )
        # An extern kernel, a matmul or another stream or pool takes a buffer.
        or not all(
            isinstance(op, ir.ComputedBuffer)
            and isinstance(op.data, (ir.Pointwise, ir.Reduction))
            and op.get_reduction_type() != "dot"
            and (op.stream_idx, op.mempool) == (value.stream_idx, value.mempool)
            for op in readers
        )
    ):
        return False
    value.again = True
    for op in readers:
        work = Arithmetic()
        assert isinstance(op, ir.ComputedBuffer)
        with V.set_ops_handler(work):
            op.data.inner_fn(*op.data.inner_fn_args())
        if (
            work.op_count > _MAX_OPS
            # A view of a stored value loads it by name.
            or value.get_name() in work.getvalue().read_buffers
        ):
            value.again = False
            return False
    return True


def lowering_of_value(
    op: torch._ops.OpOverload, replaced: Callable[..., Any] | None
) -> Callable[..., Any]:
    """The lowering of `op`, whose pointwise result is a _Value."""

    def lowering(*args: object, **kwargs: object) -> object:
        out = None if replaced is None else replaced(*args, **kwargs)
        if inductor_config.cuda_backend != "helion":
            return out
        if out is None:
            out = inductor_lowering.lowerings[op](*args, **kwargs)
        if (
            isinstance(out, ir.TensorBox)
            and type(out.data) is ir.StorageBox
            and isinstance(out.data.data, ir.Pointwise)
            and not ir.is_cpu(out)
        ):
            out.data = _Value(out.data.data)
        return out

    # (With the marks of the lowering it wraps, such as register_mm()'s.)
    return lowering if replaced is None else functools.wraps(replaced)(lowering)

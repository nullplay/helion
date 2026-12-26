"""Keep the ATen search when a kernel cannot specialize its probes."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any
from unittest.mock import patch

import sympy
import torch
from torch._inductor import config
from torch._inductor.dependencies import MemoryDep
from torch._inductor.dependencies import extract_read_writes
from torch._inductor.ir import BaseView
from torch._inductor.ir import ComputedBuffer
from torch._inductor.ir import FlexibleLayout
from torch._inductor.ir import ReinterpretView
from torch._inductor.lowering import fallback_handler
from torch._inductor.lowering import lowerings
from torch._inductor.utils import is_dynamic
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

from ..._compat import target_device_capability
from ..._compiler.autotuner_heuristics.triton import TritonPointwiseSeedHeuristic
from .. import config as helion_config
from ..choices import sum_reduced_dims
from ..codegen.bucketize import wave_of_threads
from .mm import _computed_in_kernel
from .mm import _rounded_to_dtype

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from torch._inductor.ir import TensorBox
    from torch._ops import OpOverload


SEARCH = torch.ops.aten.searchsorted.Tensor
BUCKETIZE = torch.ops.aten.bucketize.Tensor
# What a kernel that sums computes itself, beside pointwise ops and views.
COMPUTED_IN_SUMS = (torch.ops.aten.index.Tensor, torch.ops.aten._to_copy.default)


def _before_promotion(x: TensorBox) -> TensorBox:
    # For half x = 1, binary_search(x.float() + 0.0001, fp32_edges, ...)
    # skips the half rounding and places the value after 1 instead of before
    # it. Round the sum as (x.float() + 0.0001).half().float() first. The
    # same applies to a computed boundary promoted to the needle's dtype.
    if x.get_dtype() in (torch.float16, torch.bfloat16) and _computed_in_kernel(x):
        return _rounded_to_dtype(x)
    return x


class _DenseLayout(FlexibleLayout):
    """A layout with any order of the dims, but no padded rows."""

    def should_pad_strides(self) -> bool:
        return False


def _dense(result: TensorBox) -> TensorBox:
    """Store the indices as ATen returns them, in dense rows.

    Inductor would store [45, 96100] indices with rows 96,112 apart. A search
    stored for a later sum then loops over [45, 96100] instead of 4,324,500,
    and the partial sums of 9,610 over [45, 10] instead of 450. Untuned on a
    B200 their mean took 1,661 us, 98 with ATen's search and 87 with dense
    rows."""
    buffer = result.data.data  # pyrefly: ignore [missing-attribute]
    if (
        isinstance(buffer, ComputedBuffer)
        and type(layout := buffer.layout) is FlexibleLayout
    ):
        buffer.layout = _DenseLayout(
            layout.device, layout.dtype, layout.size, is_pinned=layout.is_pinned
        )
    return result


def _symbolic_offset(t: TensorBox) -> bool:
    """Whether the indices of a tile are not enough to address `t`.

    is_dynamic() reads sizes and strides only. Two of a dynamic number of
    edges, edges[-2:], start at s0 - 2, the offset of their own layout. A view
    of a computed tensor has none: (edges + 1)[n:][:2] starts at index0 + s1 of
    the sum, whose layout, if it is stored already, starts at 0."""
    node = t.data
    loops = [sympy.Symbol(f"index{n}") for n in range(len(t.get_size()))]
    index: Sequence[sympy.Expr] = loops
    while isinstance(node, BaseView) and not isinstance(node, ReinterpretView):
        index = node.make_reindexer()(index)
        node = node.data
    layout = node.maybe_get_layout()
    offset = sympy.S.Zero if layout is None else layout.offset
    return bool(sympy.Tuple(*index, offset).free_symbols.difference(loops))


def _bitcast(t: TensorBox) -> bool:
    """Whether `t` views a buffer of another dtype.

    ops.bucketize passes the edges' buffer by name: binary_search(x, b, ...)
    of b.view(torch.int32) would compare against b's floats instead of their
    integer bits. Queries load through ops.to_dtype_bitcast, which a kernel
    does not have ("Unsupported: to_dtype_bitcast")."""
    view = t.data
    return (
        isinstance(view, BaseView) and view.unwrap_view().get_dtype() != t.get_dtype()
    )


def _within_buffer(t: TensorBox) -> bool:
    """Whether the view `t` stays in the buffer that a kernel is passed.

    For x = data[:2], x.as_strided((3,), (2,)) reads data[4]. in0[2*tile_x.index]
    of a two-element in0 is zero there on CuTe, and a one-element in0 is
    broadcast to any index."""
    if (layout := t.maybe_get_layout()) is None or not isinstance(t.data, BaseView):
        return True
    buffer = t.data.unwrap_view()
    known = V.graph.sizevars.statically_known_leq
    return known(sympy.S.Zero, layout.offset) and known(
        sympy.Mul(layout.storage_size(), t.get_dtype().itemsize),
        sympy.Mul(buffer.get_layout().storage_size(), buffer.get_dtype().itemsize),
    )


def _transposed(values: TensorBox) -> bool:
    """Whether an input of `values` is contiguous along another dim than the
    last. x.t() reads x[d0 + 1100*d1], where a slice of x reads
    x[1100*d0 + d1], x[:, ::2] x[1100*d0 + 2*d1] and a broadcast x[1100*d0]."""
    with patch.object(FlexibleLayout, "allow_indexing", True):
        body = extract_read_writes(values.make_loader(), values.get_size())
    loops = body.range_vars or []
    strides = [
        [read.index.coeff(var) for var in loops]
        for read in body.reads
        if isinstance(read, MemoryDep)
    ]
    return any(1 in s[:-1] and s[-1] not in (0, 1) for s in strides if s)


def _summed_across_rows(node: torch.fx.Node) -> bool:
    """Whether a kernel that sums over another dim than the last reads the
    result of FX node `node`, as in table[i].mean(0) for i of [552, 10]."""
    pending, seen = [node], OrderedSet([node])
    while pending:
        for user in pending.pop().users:
            target = user.target
            if user in seen or not isinstance(target, torch._ops.OpOverload):
                continue
            seen.add(user)
            if torch.Tag.reduction in target.tags:
                sizes = user.all_input_nodes[0].meta["val"].shape
                dims = sum_reduced_dims(user) or range(len(sizes))
                kept = (d for d in range(min(dims, default=0), len(sizes)))
                if any(sizes[d] != 1 for d in kept if d not in dims):
                    return True
            elif (
                torch.Tag.pointwise in target.tags
                or target.is_view
                or target in COMPUTED_IN_SUMS
            ):
                pending.append(user)
    return False


def _outruns_cute_default(edges: TensorBox, values: TensorBox) -> bool:
    """Whether ATen's search beats an untuned kernel of CuTe.

    With one edge no load depends on another. The default then stays at blocks
    of 32 threads: on a B200, 300,000 queries take 6.3 us instead of 2.7.

    In front of a small sum the search also slows what reads its result. The
    mean over dim 0 of table[i] for i of [552, 10] starts with
        for tile_y, tile_x in hl.tile([8, 10]):
            for tile_r in hl.tile(69):
                acc = acc + torch.sum(table[in0[tile_y, tile_r, tile_x]], -2)
    One block, on one SM, gathers through all the indices. That takes 10.2 us
    if a search kernel wrote them from all SMs, and 6.9 behind ATen's search,
    which runs in a few blocks. The search is only 0.5 us faster in a kernel.
    With more than an eighth of a wave of queries the sum has more blocks and
    the search more to gain.
    """
    device = values.get_device()
    if (
        helion_config.backend != "cute"
        or helion_config.autotune_effort != "none"
        or device is None
    ):
        return False
    queries = V.graph.sizevars.optimization_hint(values.get_numel())
    return edges.get_size()[-1] == 1 or (
        8 * queries <= wave_of_threads(device) and _summed_across_rows(V.current_node)
    )


def _outruns_triton_default(edges: TensorBox, values: TensorBox) -> bool:
    """Whether ATen's search beats an untuned kernel of Triton.

    It does where Triton promotes no seed to the default of a pointwise
    kernel, as on a GB300: 16,777,216 queries over 255 edges take 270 us there
    instead of 117.

    The promoted default gives a lane 8 queries at once, ATen's kernel gives a
    thread one. From two waves of threads on that costs more than it hides if
    the probes are many: on a B200, 4,194,304 queries over 262,143 edges take
    212 us instead of 188. Up to 10 probes, 1,023 edges, Triton stays ahead.

    A transposed input gets blocks of [64, 64] and leaves most SMs idle:
    100 x 1,100 queries over 4,095 edges take 16.2 us, with ATen's copy and
    search 8.9.
    """
    device = values.get_device()
    if (
        helion_config.backend == "cute"
        or helion_config.autotune_effort != "none"
        or device is None
    ):
        return False
    capability = target_device_capability(device)
    if capability is None or ("cuda", "sm{}{}".format(*capability)) not in (
        TritonPointwiseSeedHeuristic.PROMOTE_TARGETS or ()
    ):
        return True
    count = V.graph.sizevars.optimization_hint
    probes = count(edges.get_size()[-1]).bit_length()
    many = count(values.get_numel()) > 2 * wave_of_threads(device)
    return _transposed(values) or many and probes > 10


def _searched_in_kernel(
    op: OpOverload, a: TensorBox, b: TensorBox, kwargs: dict[str, object]
) -> bool:
    """Whether a kernel can address both inputs and specialize the probes."""
    if (
        is_dynamic(a, b)
        or _symbolic_offset(a)
        or _symbolic_offset(b)
        or kwargs.get("sorter") is not None
    ):
        return False
    edges, values = (a, b) if op is SEARCH else (b, a)
    if (
        _bitcast(edges)
        or _bitcast(values)
        or not _within_buffer(values)
        or _outruns_triton_default(edges, values)
        or _outruns_cute_default(edges, values)
    ):
        return False
    # For b = data[2:], b.as_strided((3,), (1,), 0) starts before b.
    # binary_search(x, b, 3, 1, -2, ...) would probe b[-2] through
    # b[0] on a flat argument of length one, broadcasting b[0].
    layout = edges.maybe_get_layout()
    if layout is not None and not V.graph.sizevars.statically_known_geq(
        layout.offset, 0
    ):
        return False
    # _bucketize_indices uses the output dtype: with a stride
    # of 2**31, (2147483648*tile_y.index).to(torch.int32)
    # already wrapped before the helper sees the base.
    if (
        kwargs.get("out_int32")
        and len(edges.get_size()) > 1
        and (
            layout is None
            or not V.graph.sizevars.statically_known_lt(layout.storage_size(), 2**31)
        )
    ):
        return False
    # Only the bucketize lowering promotes both inputs.
    return op is not SEARCH or a.get_dtype() == b.get_dtype()


def lowering_of_bucketize(
    op: OpOverload, replaced: Callable[..., Any] | None
) -> Callable[..., Any]:
    """Specialize Inductor's per-device BUCKETIZE feature per call.

    A lowering that this one replaced comes first. Keep ATen for mixed
    searchsorted, sorters, dynamic shapes or offsets, queries outside of
    their buffer, bitcasts and boundary views the kernel cannot address
    (negative offsets, wide int32 bases). Round computed narrow inputs
    before bucketize promotes them.
    """
    fallback = fallback_handler(op, add_to_fallback_set=False)

    def lowering(a: TensorBox, b: TensorBox, **kwargs: object) -> object:
        if replaced is not None and (result := replaced(a, b, **kwargs)) is not None:
            return result
        if (
            config.cuda_backend != "helion"
            or (device := a.get_device()) is None
            or device.type != "cuda"
        ):
            return None
        if not _searched_in_kernel(op, a, b, kwargs):
            return fallback(a, b, **kwargs)
        if a.get_dtype() != b.get_dtype():
            a, b = _before_promotion(a), _before_promotion(b)
        return _dense(lowerings[op](a, b, **kwargs))

    return lowering

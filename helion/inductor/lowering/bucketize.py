"""Keep the ATen search when a kernel cannot specialize its probes."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any

import torch
from torch._inductor import config
from torch._inductor.ir import BaseView
from torch._inductor.lowering import fallback_handler
from torch._inductor.lowering import lowerings
from torch._inductor.utils import is_dynamic
from torch._inductor.virtualized import V

from .mm import _computed_in_kernel
from .mm import _rounded_to_dtype

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch._inductor.ir import TensorBox
    from torch._ops import OpOverload


SEARCH = torch.ops.aten.searchsorted.Tensor
BUCKETIZE = torch.ops.aten.bucketize.Tensor


def _before_promotion(x: TensorBox) -> TensorBox:
    # For half x = 1, binary_search(x.float() + 0.0001, fp32_edges, ...)
    # skips the half rounding and places the value after 1 instead of before
    # it. Round the sum as (x.float() + 0.0001).half().float() first. The
    # same applies to a computed boundary promoted to the needle's dtype.
    if x.get_dtype() in (torch.float16, torch.bfloat16) and _computed_in_kernel(x):
        return _rounded_to_dtype(x)
    return x


def lowering_of_bucketize(
    op: OpOverload, replaced: Callable[..., Any] | None
) -> Callable[..., Any]:
    """Specialize Inductor's per-device BUCKETIZE feature per call.

    Round computed narrow inputs before bucketize promotes them. Keep ATen
    for mixed searchsorted, sorters, dynamic shapes and boundary views the
    kernel cannot address (bitcasts, negative offsets or wide int32 bases).
    """
    fallback = fallback_handler(op, add_to_fallback_set=False)

    def lowering(a: TensorBox, b: TensorBox, **kwargs: object) -> object:
        if (
            config.cuda_backend == "helion"
            and (device := a.get_device()) is not None
            and device.type == "cuda"
        ):
            if is_dynamic(a, b) or kwargs.get("sorter") is not None:
                return fallback(a, b, **kwargs)
            edges = a if op is SEARCH else b
            # ops.bucketize passes the buffer name, not a bitcast. For
            # b.view(torch.int32), binary_search(x, b, ...) would compare
            # against the original floats instead of their integer bits.
            view = edges.data
            if (
                isinstance(view, BaseView)
                and view.unwrap_view().get_dtype() != edges.get_dtype()
            ):
                return fallback(a, b, **kwargs)
            # For b = data[2:], b.as_strided((3,), (1,), 0) starts before b.
            # binary_search(x, b, 3, 1, -2, ...) would probe b[-2] through
            # b[0] on a flat argument of length one, broadcasting b[0].
            layout = edges.maybe_get_layout()
            if layout is not None and not V.graph.sizevars.statically_known_geq(
                layout.offset, 0
            ):
                return fallback(a, b, **kwargs)
            if kwargs.get("out_int32") and len(edges.get_size()) > 1:
                # _bucketize_indices uses the output dtype: with a stride
                # of 2**31, (2147483648*tile_y.index).to(torch.int32)
                # already wrapped before the helper sees the base.
                if layout is None or not V.graph.sizevars.statically_known_lt(
                    layout.storage_size(), 2**31
                ):
                    return fallback(a, b, **kwargs)
            if a.get_dtype() != b.get_dtype():
                # Only the bucketize lowering promotes both inputs.
                if op is SEARCH:
                    return fallback(a, b, **kwargs)
                result = replaced(a, b, **kwargs) if replaced is not None else None
                if result is not None:
                    return result
                return lowerings[op](
                    _before_promotion(a), _before_promotion(b), **kwargs
                )
        return replaced(a, b, **kwargs) if replaced is not None else None

    return lowering

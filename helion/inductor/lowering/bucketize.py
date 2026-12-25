"""Keep the ATen search when a kernel cannot specialize its probes."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any

import torch
from torch._inductor import config
from torch._inductor.lowering import fallback_handler
from torch._inductor.utils import is_dynamic
from torch._inductor.virtualized import V

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch._inductor.ir import TensorBox
    from torch._ops import OpOverload


SEARCH = torch.ops.aten.searchsorted.Tensor
BUCKETIZE = torch.ops.aten.bucketize.Tensor


def lowering_of_bucketize(
    op: OpOverload, replaced: Callable[..., Any] | None
) -> Callable[..., Any]:
    """Inductor's BUCKETIZE is per device, not per call. Keep the extern
    when the search needs a sorter or a dynamic shape (a symbolic trip
    count in binary_search or a symbolic tile range in its caller).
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
            if op is SEARCH:
                # Unlike bucketize, searchsorted takes the unpromoted inputs.
                # For a half x = 1, binary_search(x.float() + 0.0001, fp32_edges,
                # ...) skips the half rounding before promotion and places the
                # value after 1 instead of before it.
                if a.get_dtype() != b.get_dtype():
                    return fallback(a, b, **kwargs)
                if kwargs.get("out_int32") and len(a.get_size()) > 1:
                    # _bucketize_indices uses the output dtype: with a stride
                    # of 2**31, (2147483648*tile_y.index).to(torch.int32)
                    # already wrapped before the helper sees the base.
                    layout = a.maybe_get_layout()
                    if layout is None or not V.graph.sizevars.statically_known_lt(
                        layout.storage_size(), 2**31
                    ):
                        return fallback(a, b, **kwargs)
        return replaced(a, b, **kwargs) if replaced is not None else None

    return lowering

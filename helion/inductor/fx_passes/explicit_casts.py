"""The downcasts that a program asks for round, as in eager.

Inductor computes bf16 and fp16 values in fp32 and rounds them where they are
stored. For x.bfloat16().float() * 256.0 a kernel would multiply x itself,

    tmp0 = in0[tile_x]
    tmp1 = 256.0
    tmp2 = tmp0 * tmp1

and give 256.256 for x = 1.001, where eager gives 256. The conversions that
decompositions and autocast add stay so. One that the program spells out
rounds before the next use:

    tmp0 = in0[tile_x]
    tmp1 = tmp0.to(torch.bfloat16)
    tmp2 = tmp1.to(torch.float32)
    tmp3 = 256.0
    tmp4 = tmp2 * tmp3
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import torch
from torch._inductor import config as inductor_config
from torch._inductor import decomposition
from torch._inductor import lowering as inductor_lowering
from torch._inductor.virtualized import V
from torch.fx import traceback as fx_traceback
from torch.fx.experimental.proxy_tensor import get_proxy_mode

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch._inductor.ir import TensorBox
    from torch.fx.experimental.proxy_tensor import ProxyTorchDispatchMode

CONVERT = torch.ops.prims.convert_element_type.default
TO_COPY = torch.ops.aten._to_copy.default
# How Dynamo's graph spells a cast: a method, a function or an op of a traced
# graph. x.new_tensor() is torch.tensor() there.
_CASTS = {"to", "half", "bfloat16", "type", "type_as"}
_CASTS |= {"as_tensor", "asarray", "tensor"}
_CASTS |= {"_to_copy", "convert_element_type"}
_EXPLICIT = "helion_explicit_cast"


def trace_conversion(a: torch.Tensor, dtype: torch.dtype) -> object:
    """The decomposition of prims.convert_element_type. A downcast of the
    program becomes aten._to_copy, which Inductor decomposes everywhere else.

    Only Dynamo's source tells the casts apart, and only another op keeps them
    apart. As prims, (a / (torch.exp(-a) + 1)).bfloat16() + 2 with a =
    b.float() is the graph of F.silu(b) + 2 for a bf16 b, and the partitioner's
    CSE and the FX cache, which ignore the source, would give both one kernel.
    Inductor also drops the first of two adjacent conversions
    (pointless_convert) and shares equal ones (reuse_dtype_conversions). The
    partitioner recomputes aten._to_copy in the backward as it does the prim,
    where it would save the result of an op it does not know."""
    source = (fx_traceback.current_meta.get("source_fn_stack") or [("", "")])[-1][1]
    # "to" is a string, torch.as_tensor is named "as_tensor", aten.to.dtype
    # "to.dtype".
    name = str(getattr(source, "__name__", source)).partition(".")[0]
    if (
        inductor_config.cuda_backend != "helion"
        or a.device.type != "cuda"
        or dtype not in (torch.bfloat16, torch.float16)
        # Bool and 8-bit integers convert exactly, fp8 has its own lowerings.
        or a.dtype.itemsize == 1
        or a.dtype.is_complex
        or name not in _CASTS
    ):
        return NotImplemented
    mode = cast("ProxyTorchDispatchMode", get_proxy_mode())
    with mode.enable_decompositions({}):
        return TO_COPY(a, dtype=dtype)


def restore_conversions(graph: torch.fx.Graph) -> None:
    """Back to the prim, after the passes that merge conversions. Inductor
    fuses a pad or a cat only into ops tagged pointwise, which aten._to_copy
    is not: F.pad(x.sum(0), (0, 3)).bfloat16() would take three kernels, one
    for the pad's zeros, instead of two."""
    for node in list(graph.find_nodes(op="call_function", target=TO_COPY)):
        if node.kwargs.keys() != {"dtype"}:
            # From a pass of the user, such as a copy to another device.
            continue
        node.target = CONVERT
        node.args = (node.args[0], node.kwargs["dtype"])
        node.kwargs = {}
        node.meta[_EXPLICIT] = True


def round_to(x: TensorBox, *, dtype: torch.dtype) -> TensorBox:
    """As Inductor lowers a downcast under emulate_precision_casts."""
    return inductor_lowering.to_dtype(x, dtype, copy=True, use_compute_types=False)


def lowering_of_explicit_cast(replaced: Callable[..., Any]) -> Callable[..., Any]:
    """The user lowering of prims.convert_element_type: round_to() for a
    downcast of the program, else the replaced entry."""

    def lowering(x: TensorBox, dtype: torch.dtype) -> object:
        node = V.graph.current_node
        if node is not None and node.meta.get(_EXPLICIT):
            return round_to(x, dtype=dtype)
        return replaced(x, dtype)

    return lowering


def register_explicit_casts() -> None:
    """Install trace_conversion(), and a lowering of aten._to_copy for a graph
    whose inputs and outputs are all on the CPU, such as
    (x.cuda().half() * 2).cpu(): HelionPostGradPass does not run on it."""
    decomposition.decompositions.setdefault(CONVERT, trace_conversion)
    # A copy of the table that an earlier compile made.
    decomposition.fast_random_decomps.cache_clear()
    inductor_lowering.register_lowering(TO_COPY, type_promotion_kind=None)(round_to)

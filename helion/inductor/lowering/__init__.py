"""Lowerings helion.inductor puts in torch._inductor.lowering.user_lowerings,
which Inductor consults before its own (one returning None falls back to
them).

register_mm() and register_bmm() act where HelionChoices is the compile's
choices, the lowerings of register_lowerings() where cuda_backend is
"helion" on a CUDA device; each hands the op to the entry it replaced (a
user's lowering, or none, which leaves the op to Inductor's own) wherever it
declines."""

from __future__ import annotations

import functools

from torch._inductor import lowering as inductor_lowering

from ..fx_passes.explicit_casts import lowering_of_explicit_cast
from .bucketize import BUCKETIZE
from .bucketize import SEARCH
from .bucketize import lowering_of_bucketize
from .complex_outputs import CONVERT
from .complex_outputs import lowering_of_complex_conversion
from .division_modes import DIV_MODES
from .division_modes import lowering_of_division_modes
from .max_pool_gradient import SCATTER_ADD
from .max_pool_gradient import lowering_of_max_pool_gradient
from .mm import register_bmm
from .mm import register_mm
from .padded_softmax import ONLINE
from .padded_softmax import lowering_of_padded_softmax
from .padded_softmax import record_softmax_scores
from .planes import SELECT_SCATTER
from .planes import lowering_of_select_scatter
from .reduction_order import REDUCTIONS
from .reduction_order import reduce_in_memory_order
from .scatter import INDEX_PUT
from .scatter import lowering_of_index_put
from .softmax_division import DIV
from .softmax_division import lowering_of_softmax_division
from .transposed_pads import PAD
from .transposed_pads import lowering_of_pads

__all__ = ["register_bmm", "register_lowerings", "register_mm"]


def register_lowerings() -> None:
    """Replace the entries of aten.select_scatter, aten.scatter_add, the INDEX_PUT
    overloads, each reduction of REDUCTIONS, aten.constant_pad_nd,
    prims.convert_element_type, of bucketize and searchsorted, of
    prepare_softmax_online and of
    aten.div (Tensor, Tensor_mode, Scalar_mode) once. Registering again
    (helion.inductor._register() runs again in tests) keeps the one wrapper,
    where wrapping it would apply it twice (reduce_in_memory_order() would
    permute its input twice, which undoes a swap of two dims, the
    [0, 1, 3, 2] of an H/W-swapped tensor). A pad tries the padded softmax
    first, then the transposed pads; online softmax records its scores for
    it; a downcast that the program asks for rounds; a division by an online
    softmax's sum multiplies by its reciprocal. Float floor division takes out
    the remainder first and truncating tensor division rounds the quotient
    before truncation."""
    for op, wrap in [
        *(
            (op, functools.partial(lowering_of_bucketize, op))
            for op in (BUCKETIZE, SEARCH)
        ),
        (SCATTER_ADD, lowering_of_max_pool_gradient),
        (SELECT_SCATTER, lowering_of_select_scatter),
        *((op, functools.partial(lowering_of_index_put, op)) for op in INDEX_PUT),
        *((op, functools.partial(reduce_in_memory_order, op)) for op in REDUCTIONS),
        (PAD, lambda replaced: lowering_of_padded_softmax(lowering_of_pads(replaced))),
        (
            CONVERT,
            lambda replaced: lowering_of_explicit_cast(
                lowering_of_complex_conversion(replaced)
            ),
        ),
        (ONLINE, record_softmax_scores),
        (DIV, lowering_of_softmax_division),
        *((op, lowering_of_division_modes) for op in DIV_MODES),
    ]:
        current = inductor_lowering.user_lowerings.get(op)
        if not getattr(current, _WRAPPER, False):
            lowering = wrap(current)
            setattr(lowering, _WRAPPER, True)
            inductor_lowering.user_lowerings[op] = lowering


# Marks the user lowerings register_lowerings() installed.
_WRAPPER = "_helion_lowering"

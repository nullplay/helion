"""The register move of ``wide_integer_sums``.

Called while CuTe traces the kernel (plain Python): only then the type of a value is
known.
"""

from __future__ import annotations

import cutlass

from .inline_asm_helpers import inline_asm_elementwise


def own_register(value: object) -> object:
    """``value`` behind a move that no compiler looks through, if it is an integer of up
    to 32 bits.  One of 64 bits has nothing to widen."""
    if isinstance(value, (cutlass.Int8, cutlass.Int16, cutlass.Int32)):
        return inline_asm_elementwise(
            (cutlass.Int32(value),),
            asm="mov.b32 $0, $1;",
            constraints="=r,r",
            dtype=cutlass.Int32,
        )
    if isinstance(value, (cutlass.Uint8, cutlass.Uint16, cutlass.Uint32)):
        return inline_asm_elementwise(
            (cutlass.Uint32(value),),
            asm="mov.b32 $0, $1;",
            constraints="=r,r",
            dtype=cutlass.Uint32,
        )
    return value

"""Turn an accumulating scatter with provably disjoint writes into an add.

For example x.index_put((2 * arange(n),), v, accumulate=True) can read and
write a stride-2 view of x. An atomic would do a compare-and-swap per bf16
value, and stop the scheduler from forwarding the result to a reduction.
The same applies to one unknown index into x: its offset shifts all writes
by a constant. Two unknown indices could coincide and keep hl.atomic_add.
"""

from __future__ import annotations

import copy
from dataclasses import replace
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from unittest.mock import patch

import sympy
import torch
from torch._inductor import config
from torch._inductor import inductor_prims
from torch._inductor import ir
from torch._inductor import lowering
from torch._inductor.dependencies import MemoryDep
from torch._inductor.virtualized import V
from torch._inductor.virtualized import ops

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence


INDEX_PUT = (
    torch.ops.aten.index_put.default,
    torch.ops.aten.index_put_.default,
    torch.ops.aten._unsafe_index_put.default,
    inductor_prims._unsafe_index_put_,
)


def disjoint_add(
    buffer: ir.ComputedBuffer, scalar_indices: bool, source: ir.TensorBox | None
) -> ir.TensorBox | None:
    """Rewrite an accumulating mutation when each iteration writes once
    to its own location. Return a new result only for a full functional
    update whose clone can be dropped; otherwise preserve the mutation.
    """
    scatter = buffer.data
    layout = buffer.layout
    if (
        not isinstance(scatter, ir.Scatter)
        or scatter.scatter_mode != "atomic_add"
        or not isinstance(layout, ir.MutationLayoutSHOULDREMOVE)
        or not all(
            isinstance(s, (int, sympy.Integer)) and s > 0 for s in scatter.ranges
        )
    ):
        return None
    # Use the loop body's store index: arange(n) * 2 becomes 2*q0 here,
    # still an opaque tmp0 in buffer.get_read_writes(). Include *all* the
    # iteration variables: writing 7*q0 + q2 over q0, q1, q2 adds once per
    # q1 even if the values do not use q1 either. Trace on a copy so the
    # buffer does not cache its pre-rewrite loop body. As in Inductor's
    # get_read_writes(), a flexible layout uses its current dense strides.
    with patch.object(ir.FlexibleLayout, "allow_indexing", True):
        _, body, _ = copy.copy(buffer).get_default_sizes_body()
    index = body.get_write_expr(buffer.get_name())
    if scalar_indices:
        # With one element per index tensor, indirect0 is constant across
        # iterations. Subtract just the constant term: 7*indirect0 + q0
        # becomes q0, while indirect0*q0 still fails the proof.
        offset = index.xreplace(dict.fromkeys(body.var_ranges, sympy.S.Zero))
        index = index - offset  # pyrefly: ignore [unsupported-operation]
    write = MemoryDep(
        buffer.get_name(),
        index,
        tuple(body.var_ranges),
        tuple(body.var_ranges.values()),
    )
    if not write.is_non_overlapping():
        return None

    # When every destination is written once, a functional update needs no
    # copy into a temporary that is then mutated and read back:
    #     out0[tile_x] = in0[tile_x] + in1[tile_x]
    # instead of out0[tile_x] = in0[tile_x] in a separate first kernel.
    full = source is not None and source.get_numel() == scatter.get_numel()
    old = (source if full else layout.target).make_loader()
    dtype = scatter.dtype

    def update(index: Sequence[sympy.Expr]) -> object:
        # Scatter.store_output passes this same sequence to its indexer.
        dest = cast("Sequence[sympy.Expr]", scatter.output_indexer(index))
        a = old(dest)
        b = scatter.inner_fn(index)
        if dtype not in (torch.float16, torch.bfloat16):
            return ops.add(a, b)

        # A fused producer must pass the same rounded addend to the add as
        # to hl.atomic_add(). And a fused consumer should see
        # sum((a + b).bfloat16().float()), not sum(a + b).
        def rounded(x: object) -> object:
            narrow = ops.to_dtype(x, dtype, use_compute_types=False)
            return ops.to_dtype(narrow, torch.float32, src_dtype=dtype)

        return rounded(ops.add(rounded(a), rounded(b)))

    buffer.data = replace(scatter, inner_fn=update, scatter_mode=None)
    # ComputedBuffer.make_loader inlines an input-free expression. It
    # would then call update with the *destination* coordinates, not the
    # scatter's. For y[j, i] = 2*i + j, a consumer of y[i, j] would see
    # 2*i + j instead of 2*j + i. Keep the mutation in that case so the
    # consumer reads the scatter's actual output.
    if full and buffer.num_reads() != 0:
        buffer.layout = layout.target.get_layout().as_fixed()
        return ir.TensorBox.create(buffer)
    return None


def lowering_of_index_put(
    op: torch._ops.OpOverload, replaced: Callable[..., Any] | None
) -> Callable[..., Any]:
    def lower(*args: object, **kwargs: object) -> object:
        out = replaced(*args, **kwargs) if replaced is not None else None
        if out is not None:
            return out
        if config.cuda_backend != "helion" or len(args) < 2:
            return None
        x, indices = args[:2]
        if not isinstance(x, ir.TensorBox) or not isinstance(indices, (list, tuple)):
            return None
        device = x.get_device()
        if device is None or device.type != "cuda":
            return None
        # Let index_put_impl_ handle aliases, broadcasting, deterministic
        # algorithms, boolean masks and unsupported dtypes. Only change a
        # scatter it actually lowered, never the fallback or a plain store.
        start = len(V.graph.operations)
        result = lowering.lowerings[op](*args, **kwargs)
        if len(V.graph.operations) > start:
            node = V.graph.operations[-1]
            if isinstance(node, ir.ComputedBuffer):
                source = None if op._schema.is_mutable else x
                scalar = all(i is None or i.get_numel() == 1 for i in indices)
                updated = disjoint_add(node, scalar, source)
                if updated is not None:
                    return updated
        return result

    return lower

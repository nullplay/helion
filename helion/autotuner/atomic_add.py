"""A tuning-only reference for Inductor's low precision atomic adds."""

from __future__ import annotations

import ast
import dataclasses
import gc
import logging
import os
import tempfile
from typing import TYPE_CHECKING
from typing import cast

import torch
from torch._inductor.codecache import PyCodeCache

from .accuracy import AtomicBounds
from .accuracy import _flat_chunks
from .benchmarking import synchronize_device
from .kernel_args import _clone_args
from .logger import match_unrecoverable_runtime_error
from .precompile_future import PrecompileContext
from .precompile_future import PrecompileFuture

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..runtime.kernel import BoundKernel


class _RecordAdds(ast.NodeTransformer):
    """Replay the same fused producers, including their final narrowing casts."""

    def __init__(self, targets: set[str]) -> None:
        self.targets = targets
        self.found: set[str] = set()

    def visit_Expr(self, node: ast.Expr) -> ast.Expr | list[ast.stmt]:
        call = node.value
        if not (
            isinstance(call, ast.Call)
            and ast.unparse(call.func) == "hl.atomic_add"
            and len(call.args) == 3
            and not call.keywords
            and (out := ast.unparse(call.args[0])) in self.targets
        ):
            return node
        index = ast.unparse(call.args[1])
        value = ast.unparse(call.args[2])
        self.found.add(out)
        # hl.atomic_add(out0, [tmp5], tmp6.to(torch.bfloat16)) becomes
        # the four operations below. Use double so the judge itself
        # neither flushes bf16 subnormals nor overflows on bf16 inputs.
        # With hl.atomic_add(out0[2], index, 1), the count can run in
        # the first pass of a reduction while the other three writes
        # need its result. The compiler can then refuse the replay
        # because it cannot prove the tuple elements disjoint. Counting
        # finite values keeps all four writes in the same pass. A
        # nonfinite sum already requires ordinary validation in _bounds.
        return ast.parse(
            f"_value = ({value}).to(torch.float64)\n"
            f"hl.atomic_add({out}[0], {index}, _value)\n"
            f"hl.atomic_add({out}[1], {index}, torch.abs(_value))\n"
            f"hl.atomic_add({out}[2], {index}, torch.isfinite(_value).to(torch.int64))\n"
            f"hl.atomic_max({out}[3], {index}, torch.abs(_value).float())\n"
        ).body


def _bounds(
    initial: torch.Tensor,
    baseline: torch.Tensor,
    total: torch.Tensor,
    magnitude: torch.Tensor,
    count: torch.Tensor,
    maximum: torch.Tensor,
) -> torch.Tensor | AtomicBounds:
    # A negative bound keeps the ordinary check. Process a multi-GiB
    # embedding in chunks to bound the temporary storage.
    error = torch.empty(initial.shape, device=initial.device, dtype=torch.float32)
    noise = total.new_zeros(())
    chunks = (
        _flat_chunks(t, 2**22)
        for t in (initial, baseline, total, magnitude, count, maximum, error)
    )
    for x, y, center, mag, n, peak, limit in zip(*chunks, strict=True):
        start = x.double()
        updates = mag - start.abs()
        # Identical contributions are order independent even past the
        # point where bf16 stops counting (1024 ones always give 256).
        identical = ((center - start).abs() == updates) & (updates == n.double() * peak)
        # From zero the first add is exact. Two updates commute.
        collisions = (n > 2) | ((n == 2) & (x != 0))
        # Forward error of n rounded additions. Rounding a+b also errs
        # by at most |b| (a is representable), so cap gamma_n at one.
        # Include the small rounding errors in the two double sums.
        nu = n.double() * (torch.finfo(initial.dtype).eps / 2)
        gamma = (nu / (1 - nu).clamp_min_(0.5)).clamp_max_(1)
        bound = mag * (gamma + n * (4 * torch.finfo(torch.float64).eps))
        delta = (y - center).abs()
        # A different tiling of a fused producer may change the addends.
        # Only use the replay where it also explains the baseline.
        allow = collisions & ~identical & torch.isfinite(bound) & (delta <= bound)
        noise += torch.where(allow, delta.square(), 0).sum()
        limit.copy_(torch.where(allow, bound, -1))
    # A small output can have an exact baseline by chance. Retaining the
    # ordinary check then can still reject a legal reorder of [256,-256,1].
    energy = float(noise)
    if not energy:
        return baseline
    return AtomicBounds(baseline, total, error, energy)


def atomic_baseline(
    kernel: BoundKernel,
    args: Sequence[object],
    post_args: Sequence[object],
    precompile: PrecompileContext | None,
) -> Sequence[object]:
    """Keep only the comparison data, including on a recoverable OOM."""
    try:
        return _replay(kernel, args, post_args, precompile)
    except Exception as error:
        if match_unrecoverable_runtime_error(error) or (
            error.__cause__ is not None
            and match_unrecoverable_runtime_error(error.__cause__)
        ):
            raise
        logging.getLogger(__name__).info(
            "Atomic reference unavailable for %s: %s", kernel.kernel.name, error
        )
    finally:
        # Binding and compilation can retain the probe arguments in cycles.
        gc.collect()
    return post_args


def _replay(
    kernel: BoundKernel,
    args: Sequence[object],
    post_args: Sequence[object],
    precompile: PrecompileContext | None,
) -> Sequence[object]:
    from ..runtime.kernel import Kernel

    slots = kernel.kernel._atomic_add_args
    tensors = cast("Sequence[torch.Tensor]", args)
    storage = [arg.untyped_storage() for arg in tensors]
    if any(storage.count(storage[i]) != 1 for i in slots):
        return post_args
    module = ast.parse(kernel.kernel.kernel_source())
    (fn,) = module.body
    assert isinstance(fn, ast.FunctionDef)
    rewrite = _RecordAdds({fn.args.args[i].arg for i in slots})
    fn.decorator_list = []
    rewrite.visit(fn)
    if rewrite.found != rewrite.targets:
        return post_args
    key, path = PyCodeCache.write(
        "from __future__ import annotations\n" + ast.unparse(fn) + "\n"
    )
    original = kernel.kernel.fn
    generated = PyCodeCache.load_by_key_path(
        key,
        path,
        attrs={
            name: original.__globals__[name]
            for name in original.__code__.co_names
            if name in original.__globals__
        }
        | {"torch": torch},
    )
    probe = Kernel(generated.kernel, settings=kernel.settings)
    # Inductor names read-only parameters in0, in1, ... . Reuse those
    # inputs, cloning sibling stores, in_out arguments and workspaces.
    siblings = [
        i
        for i, param in enumerate(fn.args.args)
        if i not in slots and not param.arg.removeprefix("in").isdigit()
    ]
    inputs = list(
        _clone_args(args, kernel.env.process_group_name, idx_to_clone=siblings)
    )
    for i in slots:
        # Preserve overlapping views such as a stride-zero scatter.
        arg = tensors[i]
        size = 1 + sum(
            (n - 1) * s for n, s in zip(arg.size(), arg.stride(), strict=True)
        )
        if not arg.numel():
            return post_args
        flat = arg.as_strided((size,), (1,)).double()
        inputs[i] = tuple(
            t.as_strided(arg.size(), arg.stride())
            for t in (
                flat,
                flat.abs(),
                torch.zeros_like(flat, dtype=torch.int64),
                torch.zeros_like(flat, dtype=torch.float32),
            )
        )
    bound = probe._bind_isolated(tuple(inputs))
    config = bound.config_spec.autotune_reference_config()
    run = bound.compile_config(config, allow_print=False)
    if precompile is not None:
        # The extra atomics can make the backend compiler time out or
        # crash even when the original kernel compiled. Keep the baseline's
        # subprocess deadline and never retry a failed compile in-process.
        with tempfile.TemporaryDirectory() as directory:
            args_path = None
            if precompile.settings.autotune_precompile == "spawn":
                args_path = os.path.join(directory, "args.pt")
                torch.save(inputs, args_path)
            future = PrecompileFuture.create(
                dataclasses.replace(precompile, kernel=bound, args=inputs),
                config,
                run,
                inputs,
                os.path.join(directory, "result.pkl"),
                args_path,
            )
            if not future():
                logging.getLogger(__name__).info(
                    "Atomic reference precompile failed: %s", future.failure_error()
                )
                return post_args
    run(*inputs)
    synchronize_device()
    results = list(post_args)
    for i in slots:
        fields = cast(
            "tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]",
            inputs[i],
        )
        results[i] = _bounds(tensors[i], cast("torch.Tensor", post_args[i]), *fields)
    return tuple(results) if isinstance(post_args, tuple) else results

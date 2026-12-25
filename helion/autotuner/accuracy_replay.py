"""Tuning-only replays of generated Inductor kernels."""

from __future__ import annotations

import ast
import dataclasses
import gc
import logging
import math
import os
import tempfile
from typing import TYPE_CHECKING

import torch
from torch._inductor.codecache import PyCodeCache

from .benchmarking import synchronize_device
from .kernel_args import _clone_args
from .logger import match_unrecoverable_runtime_error
from .precompile_future import PrecompileFuture
from .rounding_errors import RoundingErrors
from .rounding_errors import rounding_errors

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..runtime.config import Config
    from ..runtime.kernel import BoundKernel
    from .precompile_future import PrecompileContext


def run_probe(
    kernel: BoundKernel,
    fn: ast.FunctionDef,
    inputs: Sequence[object],
    precompile: PrecompileContext | None,
    config: Config | None = None,
) -> bool:
    """Run a modified body with the baseline's compilation safeguards."""
    from ..runtime.kernel import Kernel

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
    bound = probe._bind_isolated(tuple(inputs))
    if config is None:
        config = bound.config_spec.autotune_reference_config()
    run = bound.compile_config(config, allow_print=False)
    if precompile is not None:
        # The probe operations can make the backend compiler time out or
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
                    "Accuracy replay precompile failed: %s", future.failure_error()
                )
                return False
    run(*inputs)
    synchronize_device()
    return True


def _step(terms: int) -> float:
    # Independent fp32 rounding errors grow roughly as sqrt(n). Allow at
    # least eight steps for the short arithmetic chain around a reduction.
    return max(8.0, math.sqrt(terms)) * torch.finfo(torch.float32).eps


def rounding_fraction(casts: tuple[tuple[str, int], ...]) -> float:
    # A bf16 binade has 2**16 fp32 spacings per bf16 spacing. With
    # uniform residues, shifting k fp32 positions crosses a midpoint
    # about k / 2**16 of the time. Keep this conservative one-site
    # sparsity guard for fp16 too. It is not an accumulation bound.
    return max(_step(n) for _, n in casts) / torch.finfo(torch.bfloat16).eps


def _perturb(
    source: str, casts: tuple[tuple[str, int], ...], direction: int
) -> ast.FunctionDef:
    (fn,) = ast.parse(source).body
    assert isinstance(fn, ast.FunctionDef)
    fn.decorator_list = []
    remaining = dict(casts)
    for node in ast.walk(fn):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name) or target.id not in remaining:
            continue
        value = node.value
        if not (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Attribute)
            and value.func.attr == "to"
            and len(value.args) == 1
            and ast.unparse(value.args[0]) in ("torch.bfloat16", "torch.float16")
        ):
            raise ValueError("Missing narrow cast")
        # tmp3 = tmp2.to(torch.bfloat16) becomes, for a 256-term sum,
        # tmp3 = (tmp2 * (1 +/- 2**-19)).to(torch.bfloat16). Moving the
        # fp32 value only changes casts near a midpoint. Moving every
        # rounded value one step could cancel across two weighted sums.
        step = _step(remaining.pop(target.id))
        dtype = (
            torch.bfloat16
            if ast.unparse(value.args[0]) == "torch.bfloat16"
            else torch.float16
        )
        if step >= torch.finfo(dtype).eps / 4:
            raise ValueError("Perturbation could cross two midpoints")
        value.func.value = ast.BinOp(
            value.func.value, ast.Mult(), ast.Constant(1.0 + direction * step)
        )
    if remaining:
        raise ValueError("Missing cast assignment")
    return fn


def rounding_alternatives(
    kernel: BoundKernel,
    args: Sequence[object],
    slots: Sequence[int],
    config: Config,
    precompile: PrecompileContext | None,
    atol: float,
    rtol: float,
) -> RoundingErrors:
    """Replay only after a sparse mismatch. Keep no device tensors."""
    casts = kernel.kernel._rounding_casts
    try:
        source = kernel.kernel.kernel_source()
        # Another source of nondeterminism could also change the two
        # replay values, without any cast crossing a midpoint.
        if "hl.atomic_" in source:
            return {}
        probes = []
        for direction in (-1, 1):
            fn = _perturb(source, casts, direction)
            # In Inductor only in0, in1, ... are read-only. Even outputs
            # unchanged by the original baseline need their own storage.
            writes = [
                i
                for i, param in enumerate(fn.args.args)
                if not param.arg.removeprefix("in").isdigit()
            ]
            if not set(slots).issubset(writes):
                return {}
            inputs = _clone_args(args, None, idx_to_clone=writes)
            if not run_probe(kernel, fn, inputs, precompile, config):
                return {}
            probes.append(inputs)
        return (
            rounding_errors(probes[0], probes[1], slots, atol, rtol, replay=True) or {}
        )
    except Exception as error:
        if match_unrecoverable_runtime_error(error) or (
            error.__cause__ is not None
            and match_unrecoverable_runtime_error(error.__cause__)
        ):
            raise
        logging.getLogger(__name__).info(
            "Rounding replay unavailable for %s: %s", kernel.kernel.name, error
        )
        return {}
    finally:
        gc.collect()

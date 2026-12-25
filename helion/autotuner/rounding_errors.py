"""Sparse evidence for failed post-argument comparisons during tuning."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from .accuracy import _comparison_chunks
from .accuracy import _scaled_atol

if TYPE_CHECKING:
    from collections.abc import Sequence

# Argument slot -> logical flat index -> (actual, expected). Keep integer
# endpoints as Python ints: a float conversion can lose bits of an index.
RoundingErrors = dict[int, dict[int, tuple[float, float]]]

_CHUNK_SIZE = 2**22
# Bound the worker's message and the cached replay even for very large tensors.
_MAX_PAIRS = 2**16


def rounding_errors(
    actual: Sequence[object],
    expected: Sequence[object],
    slots: Sequence[int],
    atol: float,
    rtol: float,
    fraction: float = 0.0,
    *,
    replay: bool = False,
) -> RoundingErrors | None:
    """Collect ordinary failures or, for replay, possible endpoint pairs.

    Only marked arguments can contribute failures. A replay compares the two
    perturbed runs, so it has neither a known baseline direction nor its RMS.
    """
    if type(actual) is not type(expected) or len(actual) != len(expected):
        return None
    result: RoundingErrors = {}
    remaining = _MAX_PAIRS
    for slot, (a, b) in enumerate(zip(actual, expected, strict=True)):
        marked = slot in slots
        if replay and not marked:
            continue
        if (
            (type(a) is not torch.Tensor and type(a) is not torch.nn.Parameter)
            or (type(b) is not torch.Tensor and type(b) is not torch.nn.Parameter)
            or a.layout != torch.strided
            or b.layout != torch.strided
            or a.is_nested
            or b.is_nested
            or a.shape != b.shape
            or a.device != b.device
            or a.dtype != b.dtype
            or a.dtype
            not in (
                torch.bfloat16,
                torch.float16,
                torch.float32,
                torch.float64,
                torch.bool,
                torch.uint8,
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
            )
        ):
            return None
        limit = remaining
        floor = atol
        if not replay:
            limit = min(remaining, int(fraction * b.numel())) if marked else 0
            if b.is_floating_point():
                floor = _scaled_atol(b, atol, _CHUNK_SIZE, "rms")
        pairs: dict[int, tuple[float, float]] = {}
        offset = 0
        for x, y in _comparison_chunks(a, b, _CHUNK_SIZE):
            close = torch.isclose(x, y, atol=floor, rtol=rtol, equal_nan=True)
            if replay:
                close &= torch.isclose(y, x, atol=atol, rtol=rtol, equal_nan=True)
            indices = (~close).nonzero().flatten()
            if len(pairs) + indices.numel() > limit:
                return None
            if indices.numel():
                left, right = torch.stack((x[indices], y[indices])).tolist()
                for i, u, v in zip(indices.tolist(), left, right, strict=True):
                    if not (math.isfinite(u) and math.isfinite(v)):
                        return None
                    pairs[offset + i] = (u, v)
            offset += x.numel()
        if pairs:
            result[slot] = pairs
            remaining -= len(pairs)
    return result


def accepts_rounding(errors: RoundingErrors, alternatives: RoundingErrors) -> bool:
    """Every failure must reproduce both endpoints at the same position."""

    def same(x: float, y: float) -> bool:
        return x == y and (x != 0 or math.copysign(1, x) == math.copysign(1, y))

    for slot, pairs in errors.items():
        endpoints = alternatives.get(slot, {})
        for index, (a, b) in pairs.items():
            if index not in endpoints:
                return False
            x, y = endpoints[index]
            if not ((same(x, a) and same(y, b)) or (same(x, b) and same(y, a))):
                return False
    return bool(errors)

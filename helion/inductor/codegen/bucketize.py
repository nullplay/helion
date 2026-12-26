"""Inductor's ops.bucketize as a helper Helion inlines into the kernel."""

from __future__ import annotations

import torch
from torch._inductor.runtime.hints import DeviceProperties

from ... import language as hl


def wave_of_threads(device: torch.device) -> int:
    """The threads that `device` can hold at once, 0 if it does not say."""
    props = DeviceProperties.create(device)
    return (props.max_threads_per_multi_processor or 0) * props.multi_processor_count


def search_lookahead(device: torch.device, queries: int, edge_bytes: int) -> bool:
    """Issue both possible next probes if they fit in one wave of threads.

    For 15 edges, read edges[7], edges[3] and edges[11] together instead of
    edges[7] followed by edges[where(left, 3, 11)]. On small grids this cuts
    the load dependency chain in half. With enough independent searches to
    hide latency, keep two loads per two decisions rather than three. Edges
    that do not fit in L1 make the third load dearer: on a B200, 150,000
    queries over 262,143 fp32 edges take 11.2 us with it and 10.1 without,
    100,000 take 9.0 and 9.6.
    """
    waves = 3 if edge_bytes > 2**17 else 2
    return waves * queries <= wave_of_threads(device)


def binary_search(
    values: torch.Tensor,
    edges: torch.Tensor,
    n: int,
    stride: int,
    base: torch.Tensor | int,
    right: bool,
    dtype: torch.dtype,
    lookahead: bool = False,
) -> torch.Tensor:
    """Return insertion positions in the last dim of a sorted tensor.

    The comparisons that decide are eager's, even for NaNs in the boundaries;
    ``lookahead`` reads more edges and ignores half of them. For left
    insertion the test is ``value <= edge`` rather than ``value > edge``
    with the arms exchanged: an unordered comparison must advance lo.
    """
    if n == 0:
        return torch.zeros_like(values, dtype=dtype)

    # Round the needle once as the original ATen call did. For half x = 1,
    # binary_search(x.float() + 0.0001, half_edges, ...) would otherwise
    # place it after an edge at 1 instead of before it.
    values = values.to(edges.dtype)
    # hi + lo and the strided address must both fit. An int64 output does
    # not by itself require int64 throughout the search.
    index = torch.int32 if max(2 * n, edges.numel()) < 2**31 else torch.int64
    lo = torch.zeros_like(values, dtype=index)
    hi = torch.full_like(lo, n)

    def below(i: torch.Tensor) -> torch.Tensor:
        pivot = hl.load(edges, [base + i * stride])
        return values < pivot if right else values <= pivot

    # Only the last of ceil(log2(n+1)) steps can start with lo == hi.
    # Re-probing that upper bound keeps lo: it previously compared left.
    # For lo == n, probe n-1 instead (it previously compared right). With
    # [1, 2] and value 3, edges[lo] here would read edges[2].
    depth = n.bit_length()
    for level in range(0, depth - 1, 2 if lookahead else 1):
        mid = (lo + hi) >> 1
        left = below(mid)
        if lookahead:
            lower = (lo + mid) >> 1
            upper = (mid + 1 + hi) >> 1
            if level + 2 == depth:
                upper = torch.clamp_max(upper, n - 1)
            before_lower = below(lower)
            before_upper = below(upper)
            lo = torch.where(
                left,
                torch.where(before_lower, lo, lower + 1),
                torch.where(before_upper, mid + 1, upper + 1),
            )
            hi = torch.where(
                left,
                torch.where(before_lower, lower, mid),
                torch.where(before_upper, upper, hi),
            )
        else:
            lo = torch.where(left, lo, mid + 1)
            hi = torch.where(left, mid, hi)
    if not lookahead or depth % 2:
        mid = torch.clamp_max(lo, n - 1)
        lo = torch.where(below(mid), mid, mid + 1)
    return lo.to(dtype)

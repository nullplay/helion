"""Kernels whose lane loops keep values in registers from one pass over the
thread's lanes to the next, shared by codegen tests and their GPU twin
(``test/test_cute_lane_loop_reduce_two_pass.py``).
"""

from __future__ import annotations

import torch

import helion.language as hl


def online_softmax_stats(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's max and sum of ``exp(x - max)``, one block at a time.

    An online softmax's row statistics (``test/test_cute_stash_lane_loads.py``):
    over an ``hl.tile`` loop the block max and the sum are two passes over the
    thread's lanes, the second reading the elements the first loaded.
    """
    rows, n = x.shape
    row_max = torch.empty([rows], dtype=torch.float32, device=x.device)
    row_sum = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_v in hl.tile(n):
            v = x[tile_r, tile_v].to(torch.float32)
            new_max = torch.maximum(run_max, torch.amax(v, dim=-1))
            run_sum = run_sum * torch.exp(run_max - new_max) + torch.sum(
                torch.exp(v - new_max[:, None]), dim=-1
            )
            run_max = new_max
        row_max[tile_r] = run_max
        row_sum[tile_r] = run_sum
    return row_max, row_sum


def rows_below_their_maximum(
    x: torch.Tensor, row_sums: torch.Tensor, column_sums: torch.Tensor
) -> None:
    """The row and column sums of ``row - row.amax()`` over 16 rows of 64.

    One thread of a tile of 16 rows holds them all
    (``test/test_cute_lane_stash_values.py``): each row's maximum takes a slot
    per lane, and the sweep of the column sums computes ``row - maximum``
    again.
    """
    for tile in hl.tile(16):
        row = x[tile, :]
        below = row - row.amax(-1, keepdim=True)
        row_sums[tile] = below.sum(-1).to(row_sums.dtype)
        hl.atomic_add(column_sums, [hl.arange(64)], below.sum(0).to(column_sums.dtype))

"""A partial tile that a reshape merges with tiles of one element.

``x[a, b].reshape(-1)`` with a block of 1 for ``b`` holds the elements of ``a``, and ends where
``a`` does (``DeviceFunction.block_of_dim``)::

    for a, b in hl.tile([6, 1], block_size=[8, 1]):
        total = total + (x[a, b] + 1).reshape(-1).sum(-1)  # six elements, not eight

If blocks are wider beside the partial tile, a sum over a merged dim counts whole blocks, in
reference mode as well (``_Fold`` in ``helion/runtime/ref_mode.py``, ``test/test_ref_eager.py``)."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import torch

import helion
from helion._testing import DEVICE
from helion._testing import RefEagerTestDisabled
from helion._testing import TestCase
from helion._testing import onlyBackends
from helion._testing import skipUnlessBackends
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable


def _reductions(
    x: torch.Tensor, out: torch.Tensor, first: hl.constexpr, second: hl.constexpr
) -> torch.Tensor:
    for row in hl.tile(x.size(0)):
        total = hl.zeros([row], dtype=torch.float32)
        product = hl.full([row], 1.0, dtype=torch.float32)
        largest = hl.full([row], float("-inf"), dtype=torch.float32)
        mean = hl.zeros([row], dtype=torch.float32)
        variance = hl.zeros([row], dtype=torch.float32)
        ones = hl.zeros([row], dtype=torch.float32)
        for a, b in hl.tile([x.size(1), x.size(2)], block_size=[first, second]):
            # (A load past the end is 0.  So 0 would win an amax of these values.)
            values = x[row, a, b].reshape(row, -1)
            total = total + (values + 1).sum(-1)
            product = product * (values * 0.5).prod(-1)
            largest = torch.maximum(largest, values.amax(-1))
            mean = mean + values.mean(-1)
            variance = variance + values.var(-1, unbiased=False)
            ones = ones + (hl.zeros([row, a, b]) + 1).reshape(row, -1).sum(-1)
        out[0, row] = total
        out[1, row] = product
        out[2, row] = largest
        out[3, row] = mean
        out[4, row] = variance
        out[5, row] = ones
    return out


def _three_tiles(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for row in hl.grid(x.size(0)):
        total = hl.zeros([], dtype=torch.float32)
        for a, b, c in hl.tile([x.size(1), x.size(2), x.size(3)], block_size=[1, 4, 1]):
            # (Here the partial tile is neither the first nor the last of the merged dim.)
            total = total + (x[row, a, b, c] + 1).permute(2, 1, 0).reshape(-1).sum(-1)
        out[row] = total
    return out


def _one_element_twice(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for row in hl.grid(x.size(0)):
        total = hl.zeros([], dtype=torch.float32)
        mean = hl.zeros([], dtype=torch.float32)
        for a, b in hl.tile([x.size(1), x.size(2)], block_size=[8, 1]):
            total = total + hl.full([a, b, b], 1.0).reshape(-1).sum(-1)
            values = x[row, a, b][:, :, None].expand(a, b, b)
            mean = mean + (values + 1).reshape(-1).mean(-1)
        out[row] = total + mean
    return out


def _read_at_merged_places(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Past the end the places are those of other elements, so the loads are not 0 there."""
    for row in hl.grid(x.size(0)):
        total = hl.zeros([], dtype=torch.float32)
        for a, b in hl.tile([6, 1], block_size=[8, 1]):
            places = (a.index[:, None] + b.index[None, :]).reshape(-1)
            total = total + x[row, places].sum(-1) * 100 + x[row, places].mean(-1)
        out[row] = total
    return out


def _read_at_a_range_as_long_as_the_tiles(
    x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for row in hl.grid(x.size(0)):
        total = hl.zeros([], dtype=torch.float32)
        for a, b in hl.tile([6, 1], block_size=[8, 1]):
            values = x[row, hl.arange(a.block_size * b.block_size)]
            total = total + values.sum(-1) * 100 + values.mean(-1)
        out[row] = total
    return out


def _selected(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for row in hl.grid(x.size(0)):
        total = hl.zeros([], dtype=torch.float32)
        for a, b in hl.tile([x.size(1), x.size(2)], block_size=[8, 1]):
            ones = torch.select(hl.full([2, a, b], 1.0), 0, 0)
            total = total + ones.reshape(-1).sum(-1)
        out[row] = total
    return out


def _changed_in_a_while_loop(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """The mask has to go with ``values`` into the loop, which adds 1 past the end, too."""
    for row in hl.grid(x.size(0)):
        total = hl.zeros([2], dtype=torch.float32)
        for t, a, b in hl.tile([2, x.size(1), 1], block_size=[2, 8, 1]):
            values = x[row, a, b][None, :, :].expand(t, a, b).reshape(t, -1)
            step = hl.full([], 0, dtype=torch.int32)
            while step < 2:
                total = total + values.sum(-1)
                values = values + 1.0
                step = step + 1
        out[row] = total.sum(-1)
    return out


def _jagged_rows(
    values: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The mask of a jagged tile has a dim for its rows, which the value has not any more."""
    for row in hl.tile(out.size(0), block_size=1):
        starts = offsets[row]
        total = hl.zeros([row], dtype=torch.float32)
        for column in hl.jagged_tile(offsets[row.index + 1] - starts):
            at = starts[:, None] + column.index[None, :]
            total = total + (values[at] + 1).reshape(-1).sum(-1)
        out[row] = total
    return out


def _jagged_columns(
    values: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for row in hl.tile(out.size(0), block_size=2):
        starts = offsets[row]
        total = hl.zeros([row], dtype=torch.float32)
        for column in hl.jagged_tile(offsets[row.index + 1] - starts):
            loaded = values[starts[:, None] + column.index[None, :]]
            for once in hl.tile(1, block_size=1):
                value = loaded[:, :, None].expand(row, column, once)
                total = total + (value + 1).reshape(row, -1).sum(-1)
        out[row] = total
    return out


@onlyBackends(["triton", "cute", "pallas"])
class TestMergedPartialTiles(RefEagerTestDisabled, TestCase):
    def _check(
        self,
        fn: Callable[..., torch.Tensor],
        x: torch.Tensor,
        rows: int,
        *args: int,
        static_shapes: bool,
        config: helion.Config | None = None,
    ) -> None:
        x = x.to(DEVICE)
        out = torch.zeros([rows, x.size(0)] if rows else [x.size(0)], device=DEVICE)
        reference = helion.kernel(fn, ref_mode=helion.RefMode.EAGER)
        expected = reference(x, out.clone(), *args)
        kernel = helion.kernel(
            fn, static_shapes=static_shapes, autotune_effort="none", config=config
        )
        torch.testing.assert_close(kernel(x, out, *args), expected)

    def _check_reductions(
        self,
        a: int,
        b: int,
        blocks: tuple[int, int],
        *,
        static_shapes: bool,
        config: helion.Config | None = None,
    ) -> None:
        x = -3.0 - (torch.arange(3 * a * b) * 7 % 5).view(3, a, b)
        self._check(
            _reductions, x, 6, *blocks, static_shapes=static_shapes, config=config
        )

    def test_a_partial_tile_ahead_of_a_tile_of_one_element(self) -> None:
        self._check_reductions(6, 1, (8, 1), static_shapes=True)

    def test_a_partial_tile_behind_a_tile_of_one_element(self) -> None:
        self._check_reductions(1, 6, (1, 4), static_shapes=False)

    def test_a_partial_tile_beside_several_tiles_of_one_element(self) -> None:
        self._check_reductions(5, 2, (4, 1), static_shapes=True)

    def test_full_tiles_of_dynamic_size(self) -> None:
        # (They get a mask, too, as the kernel does not know that they are full.)
        self._check_reductions(8, 2, (4, 1), static_shapes=False)

    def test_a_partial_tile_between_two_others(self) -> None:
        x = torch.arange(2.0 * 2 * 6 * 3).view(2, 2, 6, 3)
        self._check(_three_tiles, x, 0, static_shapes=True)

    def test_a_config_that_flattens_the_loop(self) -> None:
        # The tiles of a flattened loop share one index, so its mask has 4 elements and the
        # merged dim 4 x 4.  The loop stays unflattened.  Its config keeps the choice, so one
        # that was saved still loads.
        for flattened in (False, True):
            config = helion.Config(block_sizes=[2], flatten_loops=[flattened])
            self._check_reductions(6, 1, (4, 1), static_shapes=True, config=config)

    def test_a_tile_of_one_element_that_has_two_dims(self) -> None:
        x = torch.arange(2.0 * 6).view(2, 6, 1)
        self._check(_one_element_twice, x, 0, static_shapes=True)

    def test_loads_at_an_index_of_merged_tiles(self) -> None:
        x = torch.arange(1.0, 33).view(2, 16)
        for static_shapes in (True, False):
            self._check(_read_at_merged_places, x, 0, static_shapes=static_shapes)

    # (CuTe refuses this one.)
    @skipUnlessBackends(["triton"])
    def test_loads_at_a_range_as_long_as_merged_tiles(self) -> None:
        x = torch.arange(1.0, 33).view(2, 16)
        self._check(_read_at_a_range_as_long_as_the_tiles, x, 0, static_shapes=True)

    @skipUnlessBackends(["cute"])
    def test_a_value_of_cutes_computed_fragments(self) -> None:
        self._check(_selected, torch.ones(2, 6, 1), 0, static_shapes=True)

    # (On CuTe a loop over chunks of the merged dim counts each element many times, for full
    # tiles too: KNOWN_GAPS.md, loop-over-chunks-of-tiles-that-a-reshape-merges.)
    @skipUnlessBackends(["triton"])
    def test_a_value_that_a_while_loop_changes(self) -> None:
        x = torch.arange(2.0 * 6).view(2, 6, 1)
        self._check(_changed_in_a_while_loop, x, 0, static_shapes=True)

    # (CuTe refuses these two.)
    @skipUnlessBackends(["triton"])
    def test_a_jagged_tile(self) -> None:
        values = torch.arange(1.0, 11, device=DEVICE)
        offsets = torch.tensor([0, 3, 3, 4, 10], device=DEVICE)
        ends = itertools.pairwise(offsets.tolist())
        expected = torch.stack([(values[a:b] + 1).sum() for a, b in ends])
        for fn in (_jagged_rows, _jagged_columns):
            kernel = helion.kernel(fn, autotune_effort="none")
            result = kernel(values, offsets, torch.zeros(4, device=DEVICE))
            torch.testing.assert_close(result, expected)


if __name__ == "__main__":
    import unittest

    unittest.main()

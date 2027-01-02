"""Reductions over a tile in a serial loop inside it, where a thread has several elements
(``cute/lane_shares.py``, ``_lanes_inside_serial_loop`` of ``cute/lane_loops/split.py``).

Each of a thread's lanes has one element.  Around the serial loop each of them adds its own
share of a sum, which is right if nothing else is made of a share::

    for lane in range(4):
        for q in range(3):
            acc = acc + <the lane's element>

Else the lanes go into the serial loop, or the config is refused.
"""

from __future__ import annotations

import functools
import inspect
import itertools
from typing import TYPE_CHECKING
from unittest import mock

import pytest
import torch

import helion
from helion import exc
from helion._testing import DEVICE
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_thread_model import execute_thread_program
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable

pytestmark = pytest.mark.cpu_only

_KERNEL = {"backend": "cute", "static_shapes": True, "autotune_effort": "none"}
# Four and eight elements for each thread.
_CONFIGS = (
    helion.Config(block_sizes=[16], num_threads=[4]),
    helion.Config(block_sizes=[8], num_threads=[1]),
)


# The lanes may leave their shares.


def _sums(x, y, out, rows):
    for s in hl.grid(2):
        acc = hl.zeros([], dtype=torch.float32)
        for t in hl.tile(13):
            for q in hl.grid(3):
                acc = acc - x[t, q].sum(-1) * 2
            for q in range(2):
                acc = acc + y[t].mean(-1) / 4 + (x[t, q] * y[t]).sum(-1)
        out[s, 0] = acc


def _sums_of_a_part(x, y, out, rows):
    for s in hl.grid(2):
        acc = hl.zeros([], dtype=torch.float32)
        for t in hl.tile(13):
            part = hl.zeros([], dtype=torch.float32)
            for q in hl.grid(3):
                part = part - x[t, q].sum(-1)
            acc = acc - part
        out[s, 0] = acc


def _sums_in_branches(x, y, out, rows):
    for s in hl.grid(2):
        acc = hl.zeros([], dtype=torch.float32)
        for t in hl.tile(13):
            for q in hl.grid(3):
                if out[s, 3 + q] > 0:
                    acc = acc + x[t, q].sum(-1)
                else:
                    acc = acc - x[t, q].sum(-1)
        out[s, 0] = acc


def _extrema(x, y, out, rows):
    for s in hl.grid(2):
        most = hl.zeros([], dtype=torch.float32)
        least = hl.zeros([], dtype=torch.float32)
        found = hl.zeros([], dtype=torch.bool)
        for t in hl.tile(13):
            for q in hl.grid(3):
                most = torch.maximum(most, x[t, q].amax(-1) * 2 + 1)
                value = x[t, q].amin(-1)
                least = torch.where(value < least, value, least)
                found = found | (x[t, q].amax(-1) > 5)
        out[s, 0] = most
        out[s, 1] = least
        out[s, 2] = found.to(torch.float32)


def _maximum_by_a_branch(x, y, out, rows):
    for s in hl.grid(2):
        best = hl.zeros([], dtype=torch.float32)
        for t in hl.tile(13):
            for q in hl.grid(3):
                value = x[t, q].amax(-1)
                if value > best:
                    best = value
        out[s, 0] = best


def _stored_by_the_last_lane(x, y, out, rows):
    for s in hl.grid(2):
        acc = hl.zeros([], dtype=torch.float32)
        for t in hl.tile(13):
            for q in hl.grid(3):
                acc = acc + x[t, q].sum(-1)
                out[s, 1] = acc * 2
                for r in hl.grid(2):
                    out[s, 6 + r] = acc + r
            root = torch.sqrt(acc * acc)
            out[s, 0] = root


def _stored_in_the_last_trip(x, y, out, rows):
    for s in hl.grid(2):
        acc = hl.zeros([], dtype=torch.float32)
        other = hl.zeros([], dtype=torch.float32)
        kept = hl.zeros([], dtype=torch.float32)
        for t in hl.tile(13):
            for q in hl.grid(x.size(1)):
                acc = acc + x[t, q].sum(-1)
                if q == x.size(1) - 1:
                    out[s, q] = acc
                    kept = acc * 2
            for q in range(0, 3, 2):
                other = other - x[t, q].sum(-1)
                if q > 1:
                    out[s, 1] = other
        out[s, 0] = kept


def _in_other_variables(x, y, out, rows):
    for s in hl.grid(2):
        most = hl.zeros([], dtype=torch.float32)
        best = hl.zeros([], dtype=torch.float32)
        kept = hl.zeros([], dtype=torch.float32)
        for t in hl.tile(13):
            out[s, 1] = most  # (the store behind the loops takes its place)
            for q in hl.grid(3):
                most = torch.maximum(most, x[t, q].amax(-1))
            root = hl.zeros([], dtype=torch.float32)
            for _ in hl.grid(1):
                most = torch.maximum(most, y[t].amax(-1))
                root = root + torch.sqrt(most * most)
            best = torch.maximum(best, most)
            kept = most
            out[s, 1] = most
            out[s, 3] = root
        out[s, 0] = best
        out[s, 2] = kept


def _factors_that_cancel(x, y, out, rows):
    for s in hl.grid(2):
        acc = hl.zeros([], dtype=torch.float32)
        for t in hl.tile(13):
            for q in hl.grid(3):
                acc = acc * 0.5
                acc = acc + x[t, q].sum(-1)
                acc = acc * 2
                acc = acc + y[t].sum(-1)
        out[s, 0] = acc


# Something else is made of a share, and the lanes go into the loop.


def _one_more_for_each_trip(x, y, out, rows):
    for s in hl.grid(2):
        acc = hl.zeros([], dtype=torch.float32)
        for t in hl.tile(13):
            for q in hl.grid(3):
                acc = acc + x[t, q].sum(-1) + 1
        out[s, 0] = acc


def _doubled_for_each_trip(x, y, out, rows):
    for s in hl.grid(2):
        acc = hl.zeros([], dtype=torch.float32)
        for t in hl.tile(13):
            for q in hl.grid(3):
                acc = acc * 2 + x[t, q].sum(-1)
        out[s, 0] = acc


def _doubled_for_each_tile(x, y, out, rows):
    for s in hl.grid(2):
        acc = hl.zeros([], dtype=torch.float32)
        for t in hl.tile(13):
            acc = acc * 2
            for q in hl.grid(3):
                acc = acc + x[t, q].sum(-1)
        out[s, 0] = acc


def _squares_of_the_sums(x, y, out, rows):
    for s in hl.grid(2):
        acc = hl.zeros([], dtype=torch.float32)
        for t in hl.tile(13):
            for q in hl.grid(3):
                acc = acc + x[t, q].sum(-1) ** 2
        out[s, 0] = acc


def _roots_of_the_sums_so_far(x, y, out, rows):
    for s in hl.grid(2):
        acc = hl.zeros([], dtype=torch.float32)
        for t in hl.tile(13):
            roots = hl.zeros([], dtype=torch.float32)
            for q in hl.grid(3):
                acc = acc + x[t, q].sum(-1)
                roots = roots + torch.sqrt(acc * acc)
            out[s, 1] = roots
        out[s, 0] = acc


def _the_sum_of_the_tiles_before(x, y, out, rows):
    for s in hl.grid(2):
        acc = hl.zeros([], dtype=torch.float32)
        for t in hl.tile(13):
            out[s, 1] = acc
            for q in hl.grid(3):
                acc = acc + x[t, q].sum(-1)
        out[s, 0] = acc


def _the_old_value_of_one_of_two(x, y, out, rows):
    for s in hl.grid(2):
        first = hl.zeros([], dtype=torch.float32)
        second = hl.zeros([], dtype=torch.float32)
        for t in hl.tile(13):
            old = first
            if out[s, 4] > 0:
                old = second
            out[s, 1] = old
            for q in hl.grid(3):
                first = first + x[t, q].sum(-1)
                second = second - x[t, q].sum(-1) * 2
        out[s, 0] = first + second


def _whether_there_are_any(x, y, out, rows):
    for s in hl.grid(2):
        count = hl.zeros([], dtype=torch.int32)
        for t in hl.tile(13):
            for q in hl.grid(3):
                some = (x[t, q] > 3).sum(-1).to(torch.bool)
                count = count + some.to(torch.int32)
        out[s, 0] = count.to(torch.float32)


def _squares_of_matrix_products(x, y, out, rows):
    for s in hl.grid(2):
        acc = hl.zeros([1, 1], dtype=torch.float32)
        for t in hl.tile(13):
            for q in hl.grid(3):
                product = x[t, q][None, :] @ y[t][:, None]
                acc = acc + product * product
        out[s, 0] = acc.sum(0).sum(0)


def _a_row_for_each_lane(x, y, out, rows):
    for s in hl.grid(2):
        acc = hl.zeros([], dtype=torch.float32)
        for t in hl.tile(13):
            for q in hl.grid(3):
                acc = acc + x[t, q].sum(-1)
            rows[s, t] = acc


# Something else is made of a share, and the lanes can't go into the loop.


def _less_the_mean(x, y, out, rows):
    for s in hl.grid(2):
        for t in hl.tile(13):
            value = y[t]
            for _ in hl.grid(2):
                value = value - value.sum(0, keepdim=True)
            rows[s, t] = value


def _a_half_less_its_mean(x, y, out, rows, pairs):
    for s in hl.grid(2):
        for t in hl.tile(13):
            pair = pairs[t, :]
            value, _ = hl.split(pair.reshape([pair.size(0), 1, 2]))
            for _ in hl.grid(2):
                value = value - value.sum(0, keepdim=True)
            rows[s, t] = value.reshape([pair.size(0)])


def _stored_in_some_trips(x, y, out, rows):
    for s in hl.grid(2):
        acc = hl.zeros([], dtype=torch.float32)
        for t in hl.tile(13):
            for q in hl.grid(3):
                acc = acc + x[t, q].sum(-1)
                if q < 1:
                    out[s, 1] = acc
        out[s, 0] = acc


def _stored_for_each_trip(x, y, out, rows):
    for s in hl.grid(2):
        acc = hl.zeros([], dtype=torch.float32)
        for t in hl.tile(13):
            for q in hl.grid(3):
                acc = acc + x[t, q].sum(-1)
                out[s, 3 + q] = acc
        out[s, 0] = acc


def _stored_in_several_last_trips(x, y, out, rows):
    for s in hl.grid(2):
        acc = hl.zeros([], dtype=torch.float32)
        for t in hl.tile(13):
            for q, r in hl.grid([3, 2]):
                acc = acc + x[t, q].sum(-1)
                if q == 2:
                    out[s, 6 + r] = acc
        out[s, 0] = acc


def _stored_as_often_as_a_trip_says(x, y, out, rows):
    for s in hl.grid(2):
        acc = hl.zeros([], dtype=torch.float32)
        for t in hl.tile(13):
            for q in hl.grid(3):
                acc = acc + x[t, q].sum(-1)
                for r in hl.grid(2 - q):
                    out[s, 6 + r] = acc
        out[s, 0] = acc


_ADD_UP = [
    _sums,
    _sums_of_a_part,
    _sums_in_branches,
    _extrema,
    _maximum_by_a_branch,
    _stored_by_the_last_lane,
    _stored_in_the_last_trip,
    _in_other_variables,
    _factors_that_cancel,
]
_LANES_IN_THE_LOOP = [
    _one_more_for_each_trip,
    _doubled_for_each_trip,
    _doubled_for_each_tile,
    _squares_of_the_sums,
    _roots_of_the_sums_so_far,
    _the_sum_of_the_tiles_before,
    _the_old_value_of_one_of_two,
    _whether_there_are_any,
    _squares_of_matrix_products,
    _a_row_for_each_lane,
]
_REFUSED = [
    _less_the_mean,
    _a_half_less_its_mean,
    _stored_in_some_trips,
    _stored_for_each_trip,
    _stored_in_several_last_trips,
    _stored_as_often_as_a_trip_says,
]


def _arguments(device: str = "cpu", *, pairs: bool = False) -> tuple[torch.Tensor, ...]:
    """``x``, ``y``, ``out`` with tests for the branches, ``rows``, and ``pairs``."""
    x = (torch.arange(39.0, device=device).view(13, 3) * 7) % 11 - 4
    y = torch.arange(13.0, device=device) % 5 - 1
    out = torch.zeros(2, 8, device=device)
    out[:, 3] = out[0, 5] = out[1, 4] = 1
    arguments = x, y, out, torch.zeros(2, 13, device=device)
    return (*arguments, x[:, 1:].contiguous()) if pairs else arguments


def _expected(function: Callable[..., None], block: int) -> tuple[torch.Tensor, ...]:
    """What ``function`` leaves, run as Python with tiles of ``block`` elements."""
    arguments = _arguments(pairs=function is _a_half_less_its_mean)

    def tiles(size: int) -> list[slice]:
        return [slice(t, min(t + block, size)) for t in range(0, size, block)]

    def trips(size: int | list[int]) -> Iterable[object]:
        if isinstance(size, int):
            return range(size)
        return itertools.product(*map(range, size))

    with (
        mock.patch.object(hl, "tile", tiles),
        mock.patch.object(hl, "grid", trips),
        mock.patch.object(hl, "zeros", torch.zeros),
        mock.patch.object(hl, "split", lambda value: value.unbind(-1)),
    ):
        function(*arguments)
    return arguments


def _config(function: Callable[..., None], config: helion.Config) -> helion.Config:
    """``config`` as ``function`` runs it: a matrix product has tiles of 16 or more."""
    return _bound(function).config_spec.normalized_config(config)


@functools.cache
def _bound(function: Callable[..., None]) -> object:
    arguments = _arguments(pairs=function is _a_half_less_its_mean)
    return cpu_bind(helion.kernel(function, **_KERNEL), arguments)


def _lanes_around_the_loop(code: str) -> bool:
    """Whether a lane loop of ``code`` has a serial loop in it."""
    lines = inspect.cleandoc(code[code.index("def _helion_") :]).split("\n")
    depth = [len(line) - len(line.lstrip()) for line in lines]
    for at, line in enumerate(lines):
        if line.lstrip().startswith("for lane_"):
            for inner, text in zip(depth[at + 1 :], lines[at + 1 :], strict=True):
                if inner <= depth[at]:
                    break
                if text.lstrip().startswith("for tile_offset_"):
                    return True
    return False


def _check(function: Callable[..., None], config: helion.Config, got: object) -> None:
    (block,) = _config(function, config).block_sizes
    for value, expected in zip(got, _expected(function, block), strict=True):
        torch.testing.assert_close(value.cpu(), expected)


@pytest.mark.parametrize("config", _CONFIGS, ids=["4_lanes", "8_lanes"])
@pytest.mark.parametrize("function", [*_ADD_UP, *_LANES_IN_THE_LOOP])
def test_sums_in_a_serial_loop(
    function: Callable[..., None], config: helion.Config
) -> None:
    code = _bound(function).to_code(config)
    assert _lanes_around_the_loop(code) == (function in _ADD_UP)
    arguments = _arguments()
    execute_thread_program(code, arguments)
    _check(function, config, arguments)


@pytest.mark.parametrize("config", _CONFIGS, ids=["4_lanes", "8_lanes"])
@pytest.mark.parametrize("function", _REFUSED)
def test_a_share_is_not_taken_for_the_sum(
    function: Callable[..., None], config: helion.Config
) -> None:
    """Right with an element for each thread, and refused with more: they stored or went on with one lane's share."""
    with pytest.raises(exc.BackendUnsupported):
        _bound(function).to_code(config)
    (block,) = config.block_sizes
    config = helion.Config(block_sizes=[block], num_threads=[block])
    code = _bound(function).to_code(config)
    arguments = _arguments(pairs=function is _a_half_less_its_mean)
    execute_thread_program(code, arguments)
    _check(function, config, arguments)


@pytest.mark.cuda
@pytest.mark.parametrize("function", [*_ADD_UP, *_LANES_IN_THE_LOOP])
def test_cuda_sums_in_a_serial_loop(function: Callable[..., None]) -> None:
    for config in _CONFIGS:
        arguments = _arguments(DEVICE)
        helion.kernel(function, **_KERNEL, config=config)(*arguments)
        _check(function, config, arguments)

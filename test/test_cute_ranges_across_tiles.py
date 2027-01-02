"""An ``hl.arange``, or a full slice, whose length is that of a tile beside it.

Each lane of a tile holds one row.  A range along the columns that takes the same
lanes gives each row one element: at a block of 8 rows, ``out[t, hl.arange(8)] =
a[t][:, None].expand(t, 8)`` stored the diagonals of ``out`` only."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_thread_model import execute_thread_program
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

ROWS, COLUMNS = 16, 8
A = torch.arange(1.0, ROWS + 1)
REVERSED = torch.arange(ROWS).flip(0)


def _code(kernel: helion.Kernel, args: tuple[object, ...], **config: object) -> str:
    with cpu_target():
        bound = cpu_bind(kernel, args)
        return bound.to_code(
            bound.config_spec.normalized_config(helion.Config.from_dict(config))
        )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_through_a_range(
    a: torch.Tensor, i: torch.Tensor, out: torch.Tensor, form: hl.constexpr
) -> None:
    for t in hl.tile(a.size(0)):
        value = a[t][:, None].expand(t, 8)
        if form == "tile":
            hl.store(out, [t, hl.arange(8)], value)
        elif form == "loaded":
            hl.store(out, [i[t], hl.arange(8)], value)
        else:
            columns = hl.zeros([t, 8]).size(1)
            flat = hl.arange(columns) + 8 * i[t].reshape([t, 1])
            hl.store(out, [flat], value)


@pytest.mark.parametrize("form", ["tile", "loaded", "flat"])
def test_a_range_beside_a_tile_takes_lanes_of_its_own(form: str) -> None:
    expected = torch.empty(ROWS, COLUMNS)
    expected[torch.arange(ROWS) if form == "tile" else REVERSED] = A[:, None]
    for block in (1, 8, 16):
        out = torch.zeros(ROWS, COLUMNS)
        args = (A, REVERSED, out.view(-1) if form == "flat" else out, form)
        code = _code(_stored_through_a_range, args, block_sizes=[block])
        execute_thread_program(code, args)
        torch.testing.assert_close(out, expected)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_ranges_along_the_columns(
    x: torch.Tensor, out: torch.Tensor, form: hl.constexpr
) -> None:
    for t, u in hl.tile(x.shape):
        first = (hl.arange(8) < 5)[None, :]
        if form == "value":
            hl.store(out, [t, hl.arange(8)], hl.arange(8)[None, :] * 1.0)
        elif form == "mask":
            hl.store(out, [t, hl.arange(8)], 1.0, extra_mask=first)
        else:
            hl.store(out, [t, hl.arange(8)], hl.load(x, [t, hl.arange(8)], first))
        x[t, u] = x[t, u] * 1.0


@pytest.mark.parametrize("form", ["value", "mask", "masked load"])
def test_the_ranges_of_one_store_share_their_lanes(form: str) -> None:
    # The range in the value or the mask took the lanes of the tile, or of the second
    # one, and the range in the index had lanes of its own.
    x = torch.arange(1.0, 129.0).view(ROWS, COLUMNS)
    columns = torch.arange(COLUMNS)
    row = {"value": columns * 1.0, "mask": (columns < 5) * 1.0}.get(form)
    expected = x * (columns < 5) if row is None else row.expand(ROWS, COLUMNS)
    for blocks in ([1, 8], [8, 1], [8, 8], [16, 8]):
        out = torch.zeros(ROWS, COLUMNS)
        args = (x.clone(), out, form)
        code = _code(_two_ranges_along_the_columns, args, block_sizes=blocks)
        execute_thread_program(code, args)
        torch.testing.assert_close(out, expected)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _summed_over_the_tile(
    x: torch.Tensor, out: torch.Tensor, loaded: hl.constexpr
) -> None:
    for b in hl.tile(out.size(0), block_size=1):
        total = hl.zeros([b, 8])
        for t in hl.tile(x.size(0)):
            r = hl.arange(8)
            value = x[t, r] if loaded else x[t, 0:1] * r[None, :]
            total = total + value.sum(0, keepdim=True)
        hl.store(out, [b, hl.arange(8)], total)


@pytest.mark.parametrize("loaded", [True, False])
def test_a_range_beside_a_tile_that_is_summed_takes_lanes_of_its_own(
    loaded: bool,
) -> None:
    # The store does not see the tile. On its lanes, the sum was that of a diagonal.
    x = torch.arange(1.0, 129.0).view(ROWS, COLUMNS)
    expected = x.sum(0, keepdim=True)
    if not loaded:
        expected = expected[:, :1] * torch.arange(COLUMNS)
    for block in (1, 8, 16):
        out = torch.zeros(1, COLUMNS)
        code = _code(_summed_over_the_tile, (x, out, loaded), block_sizes=[block])
        execute_thread_program(code, (x, out, loaded))
        torch.testing.assert_close(out, expected)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _refused_store(
    x: torch.Tensor, i: torch.Tensor, out: torch.Tensor, form: hl.constexpr
) -> None:
    for t in hl.tile(x.size(0)):
        if form == "rolled sum":
            total = torch.sum(x[t, :], -1)
            out[t, :] = (x[t, 0:1] + hl.arange(128)) * total[:, None]
        elif form == "beside a top-k mask":
            # The mask alone would take the lanes of the tile.
            r = hl.arange(8)
            top, _ = torch.topk(x[t, :], 4, dim=-1)
            hl.store(out, [t, slice(None)], top, extra_mask=(r < 5)[:, None])
            hl.store(x, [t, r], 1.0)
        elif form == "index along, mask beside":
            r = hl.arange(8)
            hl.store(out, [r], x[t, 0])
            hl.store(x, [t, r], 1.0, extra_mask=(t.index[:, None] == r))
        elif form == "stack":
            member = hl.stacktensor_like(x, i[0].to(torch.uint64))
            member[t, hl.arange(8)] = 3.0
        elif form == "half a block":
            half = t.block_size // 2
            hl.store(out, [t, hl.arange(half)], x[t, 0:1].expand(t, half))
        else:
            r = hl.arange(8)
            hl.store(out, [t], 1.0, extra_mask=r < 4)
            hl.store(x, [t, r], 1.0, extra_mask=(t.index[:, None] == r))


@pytest.mark.parametrize(
    ("form", "shape", "loops", "match"),
    [
        # The sum runs over the 128 columns in a loop of 32, so behind it no thread has
        # an element of the range.
        ("rolled sum", (128, 128), [32], "outside a rolled reduction"),
        ("beside a top-k mask", (8, 4), [], "along a tile and beside it"),
        ("half a block", (8, 4), [], "requires a proven active coordinate"),
        ("stack", (8,), [], "requires an active tile/reduction axis"),
        ("index along, mask beside", (8,), [], "along a tile and beside it"),
        ("along and beside", (8,), [], "along a tile and beside it"),
    ],
)
def test_a_store_without_lanes_for_a_range_is_refused(
    form: str, shape: tuple[int, ...], loops: list[int], match: str
) -> None:
    # All but the last two stored a diagonal of each block, or with a mask on it. In these
    # the first store needs the lanes of the tile, and the second one others.
    n = shape[0]
    # (Not 8: the top-k would run over a reduction block of the range's length.)
    columns = 32 if form == "beside a top-k mask" else n
    args = (torch.empty(n, columns), torch.arange(n), torch.empty(shape), form)
    with pytest.raises(helion.exc.BackendUnsupported, match=match):
        _code(_refused_store, args, block_sizes=[n], reduction_loops=loops)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sum_spread_over_a_loaded_row(
    x: torch.Tensor, i: torch.Tensor, out: torch.Tensor, as_wide: hl.constexpr
) -> None:
    for t in hl.tile(x.size(0)):
        total = torch.sum(x[t, :], -1)
        # A value of the tile's length along the slice is still one value a row.
        out[i[t], :] = total[:, None].expand(t, t if as_wide else out.size(1))


@pytest.mark.parametrize("as_wide", [False, True])
def test_a_slice_beside_a_loaded_index_is_not_along_its_tile(as_wide: bool) -> None:
    # As many rows as columns, and a sum in a loop of 4 over them: behind it the slice
    # took the lanes of the rows, and each row got one element.
    x, i = torch.arange(64.0).reshape(8, 8), torch.arange(8).flip(0)
    out = torch.zeros(8, 8)
    args = (x, i, out, as_wide)
    code = _code(
        _sum_spread_over_a_loaded_row, args, block_sizes=[8], reduction_loops=[4]
    )
    execute_thread_program(code, args)
    torch.testing.assert_close(out[i], x.sum(1, keepdim=True).expand(8, 8))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _slice_beside_an_index(
    a: torch.Tensor, i: torch.Tensor, out: torch.Tensor, form: hl.constexpr
) -> None:
    for t in hl.tile(a.size(0)):
        value = a[t][:, None, None].expand(t, 8, 8)
        if form == "range":
            hl.store(out, [i[t], slice(None), hl.arange(8)], value)
        elif form == "table":
            out[i[t], i[:8] % 8, :] = value
        else:
            out[t, :, i[:8] % 8, :] = 3.0


@pytest.mark.parametrize("form", ["range", "table", "two slices"])
def test_a_slice_beside_an_index_of_its_length_has_a_loop(form: str) -> None:
    # The slice and the index had the lanes of one reduction block, and the store wrote
    # a diagonal.
    shape = (ROWS, 8, 8, 8) if form == "two slices" else (ROWS, 8, 8)
    expected = torch.empty(shape)
    expected[REVERSED] = A[:, None, None] if form != "two slices" else 3.0
    for block in (1, 8, 16):
        out = torch.zeros(shape)
        code = _code(
            _slice_beside_an_index, (A, REVERSED, out, form), block_sizes=[block]
        )
        execute_thread_program(code, (A, REVERSED, out, form))
        torch.testing.assert_close(out, expected)


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _range_along_a_slice(
    x: torch.Tensor, out: torch.Tensor, form: hl.constexpr
) -> None:
    for t in hl.tile(x.size(0)):
        if form == "loaded":
            out[t, :] = x[t, hl.arange(8)] * 2
        elif form == "loaded, by size":
            out[t, 0 : x.size(1)] = x[t, hl.arange(8)] * 2
        elif form == "added":
            hl.atomic_add(out, [t, slice(None)], x[t, 0:1] * hl.arange(8)[None, :])
        elif form == "times a row":
            products = x[t, :][:, :, None] * hl.arange(8)[None, None, :]
            out[t, :] = products.sum(1)
        else:
            total = torch.sum(x[t, :], -1)
            out[t, :] = total[:, None] + hl.arange(8)[None, :]


@pytest.mark.parametrize("form", ["loaded", "loaded, by size", "added", "beside a sum"])
def test_a_range_stored_along_a_slice_has_its_lanes(form: str) -> None:
    # Without static shapes the length of the slice is not known to be that of the range,
    # which took the lanes of the tile, or had lanes of its own.
    x = torch.arange(1.0, 129.0).view(ROWS, COLUMNS)
    columns = torch.arange(COLUMNS)
    expected = {
        "loaded": x * 2,
        "loaded, by size": x * 2,
        "added": x[:, :1] * columns,
        "beside a sum": x.sum(1, keepdim=True) + columns,
    }[form]
    for block in (1, 8, 16):
        out = torch.zeros(ROWS, COLUMNS)
        code = _code(_range_along_a_slice, (x, out, form), block_sizes=[block])
        execute_thread_program(code, (x, out, form))
        torch.testing.assert_close(out, expected)
    if form == "beside a sum":
        # Behind a loop over the slice's block, no thread has an element of it.
        with pytest.raises(helion.exc.BackendUnsupported, match="requires an active"):
            _code(
                _range_along_a_slice,
                (x, out, form),
                block_sizes=[8],
                reduction_loops=[4],
            )


def test_a_range_along_a_slice_and_beside_it_is_refused() -> None:
    # The store's slice and the row of x have the lanes of one block. On them each thread
    # multiplied its element of the row with the number of its own lane.
    args = (torch.empty(ROWS, COLUMNS), torch.empty(ROWS, COLUMNS), "times a row")
    for block in (1, 8):
        with pytest.raises(
            helion.exc.BackendUnsupported, match="along a slice and beside it"
        ):
            _code(_range_along_a_slice, args, block_sizes=[block])


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _on_a_tile_and_along_a_slice(
    x: torch.Tensor, firsts: torch.Tensor, out: torch.Tensor, form: hl.constexpr
) -> None:
    for t, u in hl.tile(x.shape):
        r = hl.arange(8)
        hl.store(firsts, [t, u], x[t, u], extra_mask=(r < 3)[None, :])
        if form == "stored":
            out[t, :] = x[t, r]
        else:
            hl.atomic_add(out, [t, slice(None)], x[t, r])


@pytest.mark.parametrize("form", ["stored", "added"])
def test_a_range_on_a_tile_is_not_along_a_slice(form: str) -> None:
    # The slice has lanes of its own.  A thread of ``u`` has one element of the range,
    # and each of the 8 added its own to all columns.
    args = (*(torch.empty(ROWS, 8) for _ in range(3)), form)
    for blocks in ([1, 8], [4, 8]):
        with pytest.raises(helion.exc.BackendUnsupported, match="has other lanes"):
            _code(_on_a_tile_and_along_a_slice, args, block_sizes=blocks)


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _meeting_ranges(
    x: torch.Tensor, j: torch.Tensor, out: torch.Tensor, form: hl.constexpr
) -> None:
    for t in hl.tile(x.size(0)):
        r, q = hl.arange(8), hl.arange(8)
        if form == "through a loop":
            row = j[r] * 1.0
            for _ in hl.grid(2):
                row = row + j[r]
            hl.store(out, [t, q], x[t, 0][:, None] + row[None, :])
        elif form == "through the next pass of a loop":
            row = r * 1.0
            for _ in hl.grid(2):
                hl.store(out, [t, q], x[t, 0][:, None] + row[None, :])
                row = j[hl.arange(8)] * 1.0
        elif form == "through a while loop":
            row, step = r * 1.0, j[5]
            while step > 0:
                row = row + j[hl.arange(8)]
                step = step - 1
            hl.store(out, [t, q], x[t, 0][:, None] + row[None, :])
        elif form == "through a table":
            hl.store(out, [t, j[r]], x[t, :])
        elif form == "in what is added at a table":
            hl.atomic_add(out, [t, j[:]], x[t, :] + r[None, :])
        elif form == "through a sum over rows":
            values = x[t, :] - hl.arange(8)[None, :]
            hl.store(out, [t, q], values * (r < 5)[None, :])
        else:
            hl.store(out, [t, r], x[t, 0][:, None], extra_mask=(q != 2)[None, :])


@pytest.mark.parametrize(
    "form",
    [
        "through a loop",
        "through the next pass of a loop",
        "through a while loop",
        "through a table",
        "in what is added at a table",
        "through a sum over rows",
        "in a mask",
    ],
)
def test_ranges_that_meet_have_one_lane(form: str) -> None:
    x = torch.arange(1.0, 129.0).view(ROWS, COLUMNS)
    j, columns = torch.arange(COLUMNS).flip(0), torch.arange(COLUMNS)
    expected = {
        "through a loop": x[:, :1] + 3.0 * j,
        "through the next pass of a loop": x[:, :1] + j,
        "through a while loop": x[:, :1] + columns + 2.0 * j,
        "through a table": x[:, j],
        "in what is added at a table": (x + columns)[:, j],
        "through a sum over rows": (x - columns) * (columns < 5),
        "in a mask": x[:, :1] * (columns != 2),
    }[form]
    for block in (1, 8, 16):
        out = torch.zeros(ROWS, COLUMNS)
        args = (x, j, out, form)
        code = _code(_meeting_ranges, args, block_sizes=[block])
        execute_thread_program(code, args)
        torch.testing.assert_close(out, expected)


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _one_range_along_two_dims(
    x: torch.Tensor, j: torch.Tensor, out: torch.Tensor, form: hl.constexpr
) -> None:
    for t in hl.tile(x.size(0)):
        r, q = hl.arange(8), hl.arange(8)
        row = (x[t, 0][:, None] * (q if form == "two ranges" else r))[:, None, :]
        mask = (r < 3)[None, None, :] if form == "mask" else None
        hl.store(
            out, [t, r, j[:]], x[t, :][:, None, :] if mask is not None else row, mask
        )


@pytest.mark.parametrize("form", ["value", "mask", "two ranges"])
def test_one_range_along_two_dims_of_a_store_is_refused(form: str) -> None:
    # On one lane the store wrote a diagonal.  The value's range can have another lane if
    # it is a range of its own.
    x = torch.arange(1.0, 129.0).view(ROWS, COLUMNS)
    j = torch.arange(COLUMNS).flip(0)
    for block in (1, 8, 16):
        out = torch.zeros(ROWS, COLUMNS, COLUMNS)
        args = (x, j, out, form)
        if form != "two ranges":
            with pytest.raises(
                helion.exc.BackendUnsupported, match="another dim beside it on one lane"
            ):
                _code(_one_range_along_two_dims, args, block_sizes=[block])
            continue
        code = _code(_one_range_along_two_dims, args, block_sizes=[block])
        execute_thread_program(code, args)
        expected = (x[:, :1] * j)[:, None, :].expand_as(out)
        torch.testing.assert_close(out, expected)


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _range_on_lanes_that_an_exchange_leaves(
    x: torch.Tensor, j: torch.Tensor, out: torch.Tensor, form: hl.constexpr
) -> None:
    for t in hl.tile(x.size(0)):
        r = hl.arange(6)
        if form == "at a table":
            hl.store(out, [t, j[:]], r[None, :] * 1.0)
        elif form == "added to a row":
            hl.store(out, [t, slice(None)], r[None, :] * 1.0 + x[t, :])
            hl.store(x, [t, r], x[t, :] * 2)
        else:
            hl.store(out, [t, slice(None)], hl.load(x, [t, r], (r < 3)[None, :]))


@pytest.mark.parametrize("form", ["at a table", "added to a row", "masked load"])
def test_a_range_beside_an_exchange_still_compiles(form: str) -> None:
    # A range of six has the lanes of a reduction block of six, and the row or the table of
    # symbolic size another.  Shared memory brings the elements from one to the other.
    x, out = torch.empty(ROWS, 6), torch.empty(ROWS, 6)
    args = (x, torch.arange(6), out, form)
    for block in (1, 8):
        code = _code(_range_on_lanes_that_an_exchange_leaves, args, block_sizes=[block])
        assert "rebind_smem" in code


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _sum_that_nothing_reads(
    x: torch.Tensor, j: torch.Tensor, out: torch.Tensor
) -> None:
    for t in hl.tile(x.size(0)):
        row = hl.arange(8) * 1.0
        for _ in hl.grid(2):
            row = row + j[hl.arange(8)]
        hl.store(out, [t], x[t, 0])


def test_ranges_in_values_that_nothing_reads_need_no_common_lane() -> None:
    # Ahead of the loop the range has the lanes of a tile of 16 rows, in it an axis of its own.
    # As no store reads the row, that does no harm.
    x, out = torch.arange(1.0, 129.0).view(ROWS, COLUMNS), torch.zeros(ROWS)
    args = (x, torch.arange(COLUMNS), out)
    code = _code(_sum_that_nothing_reads, args, block_sizes=[16])
    execute_thread_program(code, args)
    torch.testing.assert_close(out, x[:, 0])


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _range_of_one_element(
    x: torch.Tensor, i: torch.Tensor, out: torch.Tensor, form: hl.constexpr
) -> None:
    for t in hl.tile(x.size(0)):
        one, r = hl.arange(1), hl.arange(8)
        if form == "along the rows and the columns":
            hl.store(out, [t, r], x[t, r] + one[:, None] + one[None, :])
        else:
            hl.store(out, [i[t] + one, r + one], x[t, r])


@pytest.mark.parametrize("form", ["along the rows and the columns", "in both indices"])
def test_a_range_of_one_element_needs_no_lane(form: str) -> None:
    x = torch.arange(1.0, 129.0).view(ROWS, COLUMNS)
    i = torch.arange(ROWS).flip(0)
    for block in (1, 8, 16):
        out = torch.zeros_like(x)
        args = (x, i, out, form)
        code = _code(_range_of_one_element, args, block_sizes=[block])
        execute_thread_program(code, args)
        torch.testing.assert_close(out, x[i] if form == "in both indices" else x)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _range_masks_the_columns_of_a_pointer_table(
    example: torch.Tensor, table: torch.Tensor, out: torch.Tensor
) -> None:
    for t in hl.tile(out.size(2)):
        tensors = hl.stacktensor_like(example, table[:, :])
        mask = hl.full([2, 1], False, dtype=torch.bool) | (hl.arange(2)[:, None] == 0)
        out[:, :, t] = hl.load(tensors, [t], extra_mask=mask)


def test_a_range_can_mask_the_columns_of_a_square_pointer_table() -> None:
    # A thread has the flags of both columns and copies them in a loop.  So the range needs
    # no lane beside that of the rows, which have its length.
    table = torch.empty(2, 2, dtype=torch.uint64)
    args = (torch.empty(32), table, torch.empty(2, 2, 32))
    _code(_range_masks_the_columns_of_a_pointer_table, args, block_sizes=[32])


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _range_along_a_whole_dim(x: torch.Tensor, out: torch.Tensor) -> None:
    for t in hl.tile(x.size(0)):
        hl.store(out, [t], x[t, 0], extra_mask=hl.arange(8) < 5)


def test_a_range_along_a_tile_of_the_whole_dim() -> None:
    x = torch.arange(1.0, 65.0).view(8, 8)
    for block in (8, 16, 32):
        out = torch.zeros(8)
        code = _code(_range_along_a_whole_dim, (x, out), block_sizes=[block])
        execute_thread_program(code, (x, out))
        torch.testing.assert_close(out, x[:, 0] * (torch.arange(8) < 5))
    with pytest.raises(helion.exc.BackendUnsupported, match="along a tile of 4"):
        _code(_range_along_a_whole_dim, (x, out), block_sizes=[4])


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _range_beside_a_sum(x: torch.Tensor, sums: torch.Tensor, out: torch.Tensor) -> None:
    for t in hl.tile(x.size(0)):
        sums[t] = x[t, :].sum(-1)
    for t in hl.tile(x.size(0)):
        r = hl.arange(6)
        hl.store(out, [t, r], (x[t, :][:, :, None] * r[None, None, :]).sum(1))


@pytest.mark.parametrize("chunks", [{}, {"reduction_loops": [4]}])
def test_a_range_beside_a_sum_is_not_on_its_lanes(chunks: dict[str, object]) -> None:
    """The first loop has the row on the threads that the second one has for the range. The
    sum would add one element of the row six times, or with a loop over chunks, which
    starts behind the range, the product with one element of the range only."""
    x = torch.arange(1.0, 97.0).view(ROWS, 6)
    args = (x, torch.zeros(ROWS), torch.zeros(ROWS, 6))
    with pytest.raises(helion.exc.BackendUnsupported, match="beside it on one lane"):
        _code(_range_beside_a_sum, args, block_sizes=[8, 8], **chunks)
    code = _code(_range_beside_a_sum, args, block_sizes=[16, 16], **chunks)
    execute_thread_program(code, args)
    torch.testing.assert_close(args[2], x.sum(1, keepdim=True) * torch.arange(6))


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _range_stored_along_a_slice(
    x: torch.Tensor, out: torch.Tensor, y: torch.Tensor
) -> None:
    for t, u in hl.tile(x.shape):
        r = hl.arange(6)
        out[t, :] = r[None, :] * x[t, :].sum(-1)[:, None]
        y[t, u] = x[t, u] * 2


def test_a_slice_on_a_tile_of_one_element_is_not_along_a_range() -> None:
    """``indices_1`` is then the column of ``u``, the same on all threads.  They all stored
    their element of the range there."""
    x = torch.arange(1.0, 97.0).view(ROWS, 6)
    args = (x, torch.zeros(ROWS, 6), torch.zeros(ROWS, 6))
    code = _code(_range_stored_along_a_slice, args, block_sizes=[1, 1])
    execute_thread_program(code, args)
    torch.testing.assert_close(args[1], x.sum(1, keepdim=True) * torch.arange(6))
    with pytest.raises(helion.exc.BackendUnsupported, match="has other lanes"):
        _code(
            _range_stored_along_a_slice, args, block_sizes=[1, 1], reduction_loops=[4]
        )


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _range_that_nothing_reads(
    x: torch.Tensor, v: torch.Tensor, out: torch.Tensor, flag: int
) -> None:
    for t, u in hl.tile(x.shape):
        row = v[:]
        if flag > 0:
            row = row + hl.arange(8)
        out[t, u] = x[t, u] * 2


def test_a_range_that_nothing_reads_needs_no_lane() -> None:
    x, out = torch.arange(1.0, 129.0).view(ROWS, COLUMNS), torch.zeros(ROWS, COLUMNS)
    args = (x, torch.arange(8.0), out, 1)
    config = {"block_sizes": [1, 8], "flatten_loops": [True]}
    execute_thread_program(_code(_range_that_nothing_reads, args, **config), args)
    torch.testing.assert_close(out, x * 2)


def _placed(
    x: torch.Tensor,
    j: torch.Tensor,
    out: torch.Tensor,
    cube: torch.Tensor,
    y: torch.Tensor,
    n: hl.constexpr,
    form: hl.constexpr,
) -> None:
    for t in hl.tile(x.size(0)):
        r, one = hl.arange(n), x[t, 0][:, None]
        if form == "the rest of its lanes":
            hl.store(out, [t, j[r]], one * r)
        elif form == "at a table, beside a slice":
            hl.store(cube, [t, slice(None), j[r]], x[t, :][:, None, :] * 1.0)
        elif form == "added to a row":
            hl.store(out, [t, hl.arange(n)], x[t, :] + r)
        elif form == "taken from a row":
            hl.store(out, [t, hl.arange(n)], x[t, :] * one - r[None, :] * 1.0)
        elif form == "two starts":
            total = x[t, :].sum(-1)[:, None]
            value = (r * total)[:, None, :] * 1.0
            hl.store(cube, [t, slice(None), hl.arange(1, n + 1) - 1], value)
        elif form == "exchanged":
            out[t, :] = x[t, :] - (x[t, :].sum(-1)[:, None] + r[None, :])
        elif form == "read by a condition":
            if hl.load(x, [0, slice(None)], r < 3).sum(-1) < 7:
                out[t, :] = one.expand_as(x[t, :]) * 1.0
        else:
            sevens = hl.zeros([], dtype=torch.float32)
            while hl.load(x, [0, slice(None)], r < 3).sum(-1) > sevens:
                sevens = sevens + 7
            out[t, :] = one.expand_as(x[t, :]) * sevens


def _placed_beside_two_tiles(
    x: torch.Tensor,
    j: torch.Tensor,
    out: torch.Tensor,
    cube: torch.Tensor,
    y: torch.Tensor,
    n: hl.constexpr,
    form: hl.constexpr,
) -> None:
    for t, u in hl.tile(x.shape):
        r, one = hl.arange(n), x[t, 0][:, None]
        if form == "at a table":
            hl.store(out, [t, j[r]], x[t, :])
        elif form == "at a table, without a row":
            hl.store(out, [t, j[r]], one * x[0, r])
        elif form == "at a table, with a row from a loop":
            row = x[0, r]
            for _ in hl.grid(2):
                row = row + x[0, hl.arange(n)]
            hl.store(out, [t, j[hl.arange(n)]], one * row)
        elif form == "at a table, on a wider tile":
            row = x[0, r]
            for _ in hl.grid(2):
                row = row + x[0, r]
            hl.store(out, [t, j[r]], one * row)
        elif form == "at a table of rows, on a wider tile":
            row = x[0, r]
            for _ in hl.grid(2):
                row = row + x[0, r]
            hl.store(out, [j[r], u], row[:, None] * x[0, u])
        elif form == "flattened tiles":
            hl.store(out, [t, r], one.expand(t, n))
        else:
            hl.store(cube, [t, slice(None), slice(None)], (one * r)[:, None, :] * 1.0)
            if form == "in two slices, and a mask":
                total = x[t, :].sum(-1)[:, None]
                hl.store(out, [t, slice(None)], total * r, (r < 3)[None, :])
        y[t, u] = x[t, u] * 1.0


def _placed_along_tiles(
    x: torch.Tensor,
    j: torch.Tensor,
    out: torch.Tensor,
    cube: torch.Tensor,
    y: torch.Tensor,
    n: hl.constexpr,
    form: hl.constexpr,
) -> None:
    for t, u in hl.tile(x.shape, block_size=[8, 8]):
        r, q = hl.arange(n), hl.arange(n)
        if form == "both tiles":
            out[t, u] = x[t, u] + r[:, None] * q[None, :]
        else:
            # Each row has one value, also in a value of 8 columns.
            hl.store(out, [t, r], x[t, 0][:, None].expand(t, t))
            y[t, u] = x[t, u] * 1.0


# Each form with both kinds of shapes: with static ones the trace has the length of a
# row as a number, and a range meets the row by its dims only.  With dynamic ones the
# row names a block, whose lanes the range takes, or which an exchange brings to those
# of the range.
@pytest.mark.parametrize("static", [True, False])
@pytest.mark.parametrize(
    ("kernel", "form", "shape", "configs"),
    [
        # 8 threads count to 12 in two passes of a loop, and store nothing past the 12.
        (_placed, "the rest of its lanes", (128, 12), [{"block_sizes": [128]}]),
        (_placed, "at a table, beside a slice", (16, 8), None),
        (_placed, "added to a row", (16, 8), None),
        # An exchange brings the row to the lanes of the range.
        (_placed, "taken from a row", (16, 6), None),
        (_placed, "two starts", (16, 8), None),
        (_placed, "exchanged", (16, 6), None),
        (_placed, "read by a condition", (16, 8), None),
        (_placed, "read by the condition of a loop", (16, 8), None),
        # The lanes past the 6 elements of the range load and store nothing.
        (_placed_beside_two_tiles, "at a table", (16, 6), None),
        (_placed_beside_two_tiles, "at a table, without a row", (16, 6), None),
        (_placed_beside_two_tiles, "at a table, with a row from a loop", (16, 6), None),
        # Two lanes of a tile of 16 have each element of the range.  The tile ends after the
        # 8 columns, with half of the range.
        (
            _placed_beside_two_tiles,
            "at a table, on a wider tile",
            (16, 8),
            [{"block_sizes": [4, block]} for block in (16, 32)],
        ),
        # As many rows as columns: the bound of the other tile is none for the range.
        (
            _placed_beside_two_tiles,
            "at a table, on a wider tile",
            (16, 16),
            [{"block_sizes": [8, 32]}],
        ),
        (
            _placed_beside_two_tiles,
            "at a table of rows, on a wider tile",
            (16, 16),
            [{"block_sizes": [32, 8]}],
        ),
        (_placed_beside_two_tiles, "in two slices", (16, 8), None),
        (_placed_beside_two_tiles, "in two slices, and a mask", (16, 8), None),
        (
            _placed_beside_two_tiles,
            "flattened tiles",
            (32, 4),
            [{"block_sizes": [8, 4], "flatten_loops": [True], "loop_orders": [[1, 0]]}],
        ),
        (_placed_along_tiles, "both tiles", (16, 8), [{}]),
        (_placed_along_tiles, "beside an expanded value", (16, 8), [{}]),
    ],
)
def test_a_range_has_lanes_of_its_own_or_those_of_what_it_meets(
    kernel: object,
    form: str,
    shape: tuple[int, int],
    configs: list[dict[str, object]] | None,
    static: bool,
) -> None:
    rows, columns = shape
    x = (torch.arange(rows * columns) % 5 + 1.0).view(shape)
    j, r = torch.arange(columns).flip(0), torch.arange(columns)
    one, total = x[:, :1], x.sum(1, keepdim=True)
    expected = {
        "the rest of its lanes": one * j,
        "at a table, beside a slice": x[:, None, j],
        "added to a row": x + r,
        "taken from a row": x * one - r,
        "two starts": (r * total)[:, None, :],
        "exchanged": x - (total + r),
        # 1 + 2 + 3, the first three elements of x.
        "read by a condition": one.expand(shape),
        "read by the condition of a loop": one.expand(shape) * 7,
        "at a table": x[:, j],
        "at a table, without a row": one * x[0, j],
        "at a table, with a row from a loop": one * 3 * x[0, j],
        "at a table, on a wider tile": one * 3 * x[0, j],
        "at a table of rows, on a wider tile": 3 * x[0, j][:, None] * x[:1],
        "in two slices": (one * r)[:, None, :],
        "in two slices, and a mask": (one * r)[:, None, :],
        "flattened tiles": one.expand(shape),
        "both tiles": x + (torch.arange(rows) % 8)[:, None] * r,
        "beside an expanded value": one.expand(shape),
    }[form]
    if configs is None:
        tiles = 1 if kernel is _placed else 2
        configs = [{"block_sizes": [block] * tiles} for block in (1, 8, 16)]
        if form == "two starts" and not static:
            configs.append({"block_sizes": [8], "reduction_loops": [4]})
    for config in configs:
        out, cube = torch.zeros(shape), torch.zeros(rows, columns, columns)
        args = (x, j, out, cube, torch.empty(shape), columns, form)
        bound = helion.kernel(
            kernel, backend="cute", static_shapes=static, autotune_effort="none"
        )
        execute_thread_program(_code(bound, args, **config), args)
        if form == "in two slices, and a mask":
            torch.testing.assert_close(out, total * r * (r < 3))
        torch.testing.assert_close(
            cube if expected.ndim == 3 else out,
            expected.expand_as(cube) if expected.ndim == 3 else expected,
        )


def _refused(
    x: torch.Tensor,
    j: torch.Tensor,
    out: torch.Tensor,
    cube: torch.Tensor,
    form: hl.constexpr,
) -> None:
    for t, u in hl.tile(x.shape):
        r, q = hl.arange(8), hl.arange(8)
        if form == "a row's lanes, for two dims":
            hl.store(out, [t, q], x[t, :] * x[0, q])
            hl.store(cube, [t, q, j[:]], x[0, :][None, None, :] * 1.0)
        elif form == "a tile's lanes, for two dims":
            row = x[0, r]
            for _ in hl.grid(2):
                row = row + r
            hl.store(cube, [t, r, q], (row[:, None] * q)[None, :, :])
        elif form == "a loop over the table":
            hl.store(out, [t, j[:]], x[t, r])
        elif form == "a loop over the slice":
            hl.store(cube, [t, r, 0], x[t, 0][:, None] * 1.0)
            out[t, :] = x[t, :].sum(-1)[:, None] * r
        elif form == "ahead of the loop":
            hl.store(out, [t, j[:]], r[None, :] * 1.0)
        elif form == "along two tiles":
            hl.store(out, [t, 0], x[t, 0], extra_mask=r < 5)
            hl.store(cube, [0, 1, u], x[0, u], extra_mask=r < 5)
        elif form == "a mask of another size":
            hl.store(out, [t, 0], x[t, 0], extra_mask=r < 5)
            squares = (x[t, :][:, :, None] * q[None, None, :]).sum(1)
            hl.store(cube, [t, 0, r], x[t, r] - squares)
        else:
            row = r * 1.0
            for _ in hl.grid(2):
                row = row + j[hl.arange(8)]
            hl.store(out, [0, hl.arange(8)], row)
        x[t, u] = x[t, u] * 1.0


@pytest.mark.parametrize(
    ("form", "static", "rows", "config", "match"),
    [
        ("a row's lanes, for two dims", False, 16, {}, "beside it on one lane"),
        ("a tile's lanes, for two dims", True, 16, {}, "beside it on one lane"),
        # The loop is over the table, whose length is symbolic, and with it over the range.
        (
            "a loop over the table",
            False,
            16,
            {"reduction_loops": [4]},
            "requires an active",
        ),
        # The same for a slice of the length that the sum runs over.
        (
            "a loop over the slice",
            False,
            16,
            {"reduction_loops": [4]},
            "requires an active",
        ),
        # Nor has it the lanes of a tile of 8 that it has nothing to do with.
        (
            "a loop over the table",
            False,
            16,
            {"block_sizes": [4, 8], "reduction_loops": [4]},
            "requires an active",
        ),
        ("ahead of the loop", False, 32, {"block_sizes": [32, 8]}, "ahead of the loop"),
        ("along two tiles", True, 8, {"flatten_loops": [True]}, "two dims with lanes"),
        (
            "along two tiles",
            True,
            8,
            {"block_sizes": [8, 1], "flatten_loops": [True]},
            "whose loop has not started",
        ),
        ("a mask of another size", True, 16, {"block_sizes": [1, 8]}, "a mask of"),
        # Ahead of the loop the range runs on the tile of 16, in the loop on lanes of its own.
        ("in a loop", True, 16, {"block_sizes": [16, 1]}, "meet on two lanes"),
    ],
)
def test_a_range_without_a_lane_for_all_that_it_meets_is_refused(
    form: str, static: bool, rows: int, config: dict[str, object], match: str
) -> None:
    args = (
        torch.empty(rows, 8),
        torch.arange(8),
        torch.empty(rows, 8),
        torch.empty(rows, 8, 8),
        form,
    )
    kernel = helion.kernel(
        _refused, backend="cute", static_shapes=static, autotune_effort="none"
    )
    with pytest.raises(helion.exc.BackendUnsupported, match=match):
        _code(kernel, args, **{"block_sizes": [8, 8], **config})


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _index_tensors_that_broadcast(
    i: torch.Tensor, m: torch.Tensor, out: torch.Tensor, form: hl.constexpr
) -> None:
    for t in hl.tile(m.size(0)):
        columns = hl.arange(1, 5)
        if form == "a table":
            hl.store(out, [t, i[hl.arange(4)][None, :], columns], 1.0)
        elif form == "a row":
            hl.store(out, [t.index[:, None], m[t, :], columns[None, :]], 1.0)
        else:
            value = hl.arange(4)[None, None, :] + 1.0
            hl.store(out, [t, i[hl.arange(4)][None, :], columns], value)


@pytest.mark.parametrize("static", [True, False])
@pytest.mark.parametrize("form", ["a table", "a row", "a value"])
def test_index_tensors_that_broadcast_together_have_one_lane(
    form: str, static: bool
) -> None:
    # Each row stores 4 elements, (i[j], j + 1).  On two thread axes it stored 16.
    i, t = torch.arange(6).flip(0), torch.arange(ROWS)[:, None]
    m = torch.stack([torch.arange(4).roll(row) for row in range(ROWS)])
    for block in (1, 4, 8, 16):
        out = torch.zeros(ROWS, 6, 5)
        expected = torch.zeros_like(out)
        rows = m if form == "a row" else i[:4][None, :]
        value = torch.arange(4) + 1.0 if form == "a value" else 1.0
        expected[t, rows, torch.arange(1, 5)[None, :]] = value
        args = (i, m, out, form)
        kernel = helion.kernel(
            _index_tensors_that_broadcast.fn,
            backend="cute",
            static_shapes=static,
            autotune_effort="none",
        )
        execute_thread_program(_code(kernel, args, block_sizes=[block]), args)
        torch.testing.assert_close(out, expected)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _shorter_in_a_branch(a: torch.Tensor, out: torch.Tensor) -> None:
    for t in hl.tile(a.size(0)):
        if t.begin == 0:
            hl.store(out, [t, hl.arange(8)], a[t][:, None].expand(t, 8))
        else:
            hl.store(out, [t, hl.arange(4)], a[t][:, None].expand(t, 4))


def test_a_shorter_range_has_its_own_bound() -> None:
    # Both ranges have the 8 threads of one axis.  The second one's bound was 8, too.
    for block in (1, 4, 8):
        out = torch.zeros(ROWS, COLUMNS)
        args = (A, out)
        execute_thread_program(
            _code(_shorter_in_a_branch, args, block_sizes=[block]), args
        )
        expected = A[:, None].repeat(1, COLUMNS)
        expected[block:, 4:] = 0
        torch.testing.assert_close(out, expected)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_ranges_in_a_branch_beside_a_sum(
    x: torch.Tensor, a: torch.Tensor, b: torch.Tensor, total: torch.Tensor
) -> None:
    for i in hl.grid(8):
        total[i] = (x[i, hl.arange(32)] * 2).sum(-1)
        if i < 4:
            c = hl.arange(4)
            a[i, c] = x[i, c] + 1
        else:
            d = hl.arange(8)
            b[i, d] = x[i, d] + 1


def test_a_longer_range_has_its_own_bound_beside_a_sum() -> None:
    # Both stores asked for ``thread_idx()[1] < 4``.
    x = torch.arange(256.0).view(8, 32)
    args = (x, torch.zeros(8, 32), torch.zeros(8, 32), torch.zeros(8))
    execute_thread_program(
        _code(_two_ranges_in_a_branch_beside_a_sum, args, block_sizes=[]), args
    )
    _, a, b, total = args
    torch.testing.assert_close(total, 2 * x.sum(-1))
    torch.testing.assert_close(a[:4, :4], x[:4, :4] + 1)
    torch.testing.assert_close(b[4:, :8], x[4:, :8] + 1)
    assert not a[4:].any() and not a[:, 4:].any()
    assert not b[:4].any() and not b[:, 8:].any()


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _a_row_for_each_element(
    x: torch.Tensor, ids: torch.Tensor, out: torch.Tensor, form: hl.constexpr
) -> None:
    for t, u in hl.tile(x.shape):
        value = x[t, 0][:, None].expand(t, 8)
        r = hl.arange(8)
        shift = hl.zeros([], dtype=torch.int32)
        if ids[u] < 3:
            shift = shift + 1
            if form == "a branch":
                hl.store(out, [t, hl.arange(8)], value)
        if form != "a branch":
            hl.store(out, [t, r + shift], value)
        if form == "a place, and along it":
            hl.store(ids, [u], 0, extra_mask=r < 5)


@pytest.mark.parametrize("form", ["a branch", "a place"])
def test_a_range_is_beside_a_tile_whose_elements_decide_on_its_store(form: str) -> None:
    # On the threads of ``u`` each element stored one of its 8 columns.
    x = torch.arange(128.0).view(8, 16) + 1
    for blocks in ([1, 8], [4, 4], [4, 8], [8, 32]):
        args = (x, torch.arange(16), torch.zeros(8, 9), form)
        execute_thread_program(
            _code(_a_row_for_each_element, args, block_sizes=blocks), args
        )
        expected = x[:, :1].repeat(1, 9)
        if form == "a branch":
            expected[:, 8] = 0
        torch.testing.assert_close(args[2], expected)


def test_a_range_along_a_tile_whose_elements_decide_on_its_store_is_refused() -> None:
    args = (
        torch.ones(8, 16),
        torch.arange(16),
        torch.zeros(8, 9),
        "a place, and along it",
    )
    for blocks in ([4, 8], [8, 8]):
        with pytest.raises(
            helion.exc.BackendUnsupported, match="along a tile and beside it"
        ):
            _code(_a_row_for_each_element, args, block_sizes=blocks)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _half_a_block(a: torch.Tensor, out: torch.Tensor, form: hl.constexpr) -> None:
    for t in hl.tile(a.size(0)):
        half = t.block_size // 2
        r = hl.arange(half)
        if form == "beside its tile":
            hl.store(out, [t, t.begin // 2 + r], a[t][:, None].expand(t, half))
        else:
            out[0, t.begin // 2 + r] = a[t.begin + r * 2]


def test_half_a_block_is_not_along_its_tile() -> None:
    # On the threads of the tile each row stored one of its 4 elements.
    args = (A, torch.zeros(ROWS, COLUMNS), "beside its tile")
    with pytest.raises(helion.exc.BackendUnsupported, match="derived tile extent"):
        _code(_half_a_block, args, block_sizes=[8])
    # Where the tile is not beside the range, its threads have the 4 elements.
    out = torch.zeros(ROWS, COLUMNS)
    args = (A, out, "")
    execute_thread_program(_code(_half_a_block, args, block_sizes=[8]), args)
    torch.testing.assert_close(out[0], A[::2])


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sums_along_a_slice(
    x: torch.Tensor, i: torch.Tensor, out: torch.Tensor, form: hl.constexpr
) -> None:
    for t in hl.tile(x.size(0)):
        total = x[t, :].sum(-1)[None, :].expand(t, t)
        row = i[t.index * 0] if "one row" in form else i[t]
        if form.startswith("store"):
            out[row, :] = total
        else:
            hl.atomic_add(out, [row, slice(None)], total)


@pytest.mark.parametrize("form", ["store", "atomic", "atomic at one row"])
def test_sums_of_the_rows_along_a_slice_beside_an_index_are_refused(form: str) -> None:
    # A thread has one sum, and with the row i[t] of that thread it stored one element.
    # Where all 8 threads name one row, that is added 8 times, and they did it once.
    args = (torch.ones(8, 8), torch.arange(8).flip(0), torch.zeros(8, 8), form)
    with pytest.raises(helion.exc.BackendUnsupported, match="lanes of one tile"):
        _code(_sums_along_a_slice, args, block_sizes=[8], reduction_loops=[4])


def test_a_tile_that_is_one_row_stores_its_sums_there() -> None:
    x = (torch.arange(64.0) * 5 % 29).view(8, 8)
    out = torch.zeros(8, 8)
    args = (x, torch.arange(8).flip(0), out, "store at one row")
    code = _code(_sums_along_a_slice, args, block_sizes=[8], reduction_loops=[4])
    execute_thread_program(code, args)
    torch.testing.assert_close(out[7], x.sum(-1))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _summed_where_it_is_constant(
    v: torch.Tensor, out: torch.Tensor, form: hl.constexpr
) -> None:
    for t in hl.tile(out.size(0)):
        r = hl.arange(8)
        row = r * 1.0 if form == "range" else v[r]
        total = row[None, :].expand(t, 8)
        if form == "no step":
            hl.store(out, [t.id, r], total.sum(0))
        else:
            hl.store(out, [t.id, r], (total * 1.0).sum(0))


@pytest.mark.parametrize("form", ["range", "table", "no step"])
def test_a_range_is_not_on_the_tile_that_its_value_is_summed_over(form: str) -> None:
    # On the threads of the tile, each column got the sum of the 8 columns.
    v, out = torch.arange(8.0) * 3 + 1, torch.zeros(ROWS, COLUMNS)
    args = (v, out, form)
    execute_thread_program(
        _code(_summed_where_it_is_constant, args, block_sizes=[8]), args
    )
    expected = torch.zeros_like(out)
    expected[:2] = 8 * (torch.arange(8.0) if form == "range" else v)
    torch.testing.assert_close(out, expected)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _through_an_operation(
    w: torch.Tensor, out: torch.Tensor, form: hl.constexpr
) -> None:
    for t in hl.tile(out.size(0)):
        v = w[hl.arange(8)]
        if form == "gather":
            v = v.gather(0, 7 - hl.arange(8))
        elif form == "assembly":
            v = hl.inline_asm_elementwise(
                "popc.b32 $0, $1;", "=r,r", [v.to(torch.int32)], torch.int32, True, 1
            ).to(torch.float32)
        elif form == "gelu":
            v = torch.nn.functional.gelu(v, approximate="tanh")
        else:
            v = v.view(torch.int32).view(torch.float32)
        hl.store(out, [t, hl.arange(8)], v[None, :])


@pytest.mark.parametrize("form", ["assembly", "gelu", "other dtype"])
def test_ranges_meet_behind_an_operation(form: str) -> None:
    # The value has the lanes of the first range, and is stored at the second.  (The
    # thread model knows none of these operations.)
    args = (torch.ones(8), torch.empty(ROWS, COLUMNS), form)
    code = _code(_through_an_operation, args, block_sizes=[1])
    assert "thread_idx()[0]" in code
    assert "thread_idx()[1]" not in code


def test_a_gathered_row_has_the_lanes_of_its_index() -> None:
    # The store had a thread axis of its own, and each row 8 times the element of a
    # thread.
    w, out = torch.arange(8.0) * 3 + 1, torch.zeros(ROWS, COLUMNS)
    for block in (1, 8, 16):
        args = (w, out.zero_(), "gather")
        execute_thread_program(
            _code(_through_an_operation, args, block_sizes=[block]), args
        )
        torch.testing.assert_close(out, w.flip(0).expand(ROWS, 8))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _as_long_as_a_block(x: torch.Tensor, out: torch.Tensor, form: hl.constexpr) -> None:
    for t in hl.tile(20, block_size=16):
        rows = t.begin + hl.arange(t.block_size)
        if form == "beside its tile":
            row = x[hl.arange(t.block_size), 0][None, :]
            hl.store(out, [t, hl.arange(t.block_size)], row.expand(t, t.block_size))
        else:
            out[rows, :] = x[rows, :] + x[rows, :].sum(-1)[:, None]


@pytest.mark.parametrize("form", ["beside its tile", "along its tile"])
def test_a_range_as_long_as_a_block(form: str) -> None:
    x = (torch.arange(80.0) + 1).view(20, 4).repeat(1, 4)
    out = torch.full((40, 16), -1.0)
    args = (x, out, form)
    execute_thread_program(_code(_as_long_as_a_block, args), args)
    expected = torch.full_like(out, -1.0)
    if form == "beside its tile":
        # Each row has all 16 elements, on a thread axis of their own.
        expected[:20] = x[:16, 0]
    else:
        # On the lanes of the tile, those past its 20 rows store nothing.  Without the
        # tile's mask they stored the zeros of the masked load.
        expected[:20] = x + x.sum(1, keepdim=True)
    torch.testing.assert_close(out, expected)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _half_of_a_fixed_block(
    x: torch.Tensor, out: torch.Tensor, form: hl.constexpr
) -> None:
    for t in hl.tile(20, block_size=16):
        r = hl.arange(t.block_size // 2)
        # Two ranges that meet can have a thread axis ahead of the one of the tile.
        q = hl.arange(t.block_size // 2) if form == "two ranges" else r
        out[t.begin // 2 + q] = x[t.begin + r * 2]


@pytest.mark.parametrize("form", ["one range", "two ranges"])
def test_half_a_block_does_not_end_with_its_tile(form: str) -> None:
    # The last tile has 4 rows, and the range 8 elements there, too.
    x, out = torch.arange(40.0) + 1, torch.zeros(20)
    args = (x, out, form)
    execute_thread_program(_code(_half_of_a_fixed_block, args), args)
    torch.testing.assert_close(out[:16], x[:32:2])


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sums_beside_a_wider_tile(
    x: torch.Tensor, out: torch.Tensor, y: torch.Tensor
) -> None:
    for t, u in hl.tile(x.shape):
        sums = x[t, :].sum(-1)
        hl.store(out, [t, hl.arange(8)], sums[:, None] + hl.arange(8)[None, :])
        y[t, u] = x[t, u] * 2


def test_a_range_has_no_mask_of_a_wider_tile() -> None:
    # With the mask of the tile of 32 over the 8 columns beside that of the 8 lanes of
    # the sum, which the range has, nothing says any more which thread stores an
    # element.
    x = (torch.arange(128.0) % 7 + 1).view(ROWS, 8)
    out, y = torch.zeros(ROWS, 8), torch.zeros(ROWS, 8)
    args = (x, out, y)
    code = _code(_sums_beside_a_wider_tile, args, block_sizes=[8, 32])
    execute_thread_program(code, args)
    torch.testing.assert_close(out, x.sum(-1)[:, None] + torch.arange(8.0))
    torch.testing.assert_close(y, x * 2)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _beside_a_narrower_tile(
    x: torch.Tensor, j: torch.Tensor, out: torch.Tensor, y: torch.Tensor
) -> None:
    for t, u in hl.tile(x.shape):
        r, q = 5 - hl.arange(6), 5 - hl.arange(6)
        if t.begin == 0:
            hl.store(out, [t, r], x[t, q] * 2)
        else:
            hl.store(out, [t, j[:]], x[t, 0][:, None] + hl.arange(6)[None, :])
        y[t, u] = x[t, u] * 2


def test_a_range_has_no_mask_of_a_narrower_tile() -> None:
    # The range of 6 has the 8 threads of the slice. A tile of 4 over the 6 columns
    # bounds none of them: the threads past the 6 loaded at the columns -1 and -2, and
    # under the mask of the tile's second block only 2 of its lanes stored.
    x = (torch.arange(48.0) % 7 + 1).view(8, 6)
    out, y = torch.zeros(8, 6), torch.zeros(8, 6)
    args = (x, torch.arange(6), out, y)
    execute_thread_program(
        _code(_beside_a_narrower_tile, args, block_sizes=[4, 4]), args
    )
    expected = x[:, :1] + torch.arange(6.0)
    expected[:4] = x[:4] * 2
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(y, x * 2)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _table_beside_a_sum(x: torch.Tensor, j: torch.Tensor, out: torch.Tensor) -> None:
    for t in hl.tile(x.size(0)):
        r = hl.arange(6)
        columns = j[hl.arange(6)]
        hl.store(out, [t, columns], x[t, :].sum(-1)[:, None] * r)


def test_a_table_as_long_as_a_sum_is_on_its_lanes() -> None:
    # A row of 6 has 8 lanes, and so has the sum, whose lanes the table takes.  The
    # ranges had those of the tile of 8, and each row got one element.
    args = (torch.empty(ROWS, 6), torch.arange(6), torch.empty(ROWS, 6))
    for block in (1, 8):
        with pytest.raises(helion.exc.BackendUnsupported, match="two dims with lanes"):
            _code(_table_beside_a_sum, args, block_sizes=[block])


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _product_at_a_range(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    n: hl.constexpr,
    form: hl.constexpr,
) -> None:
    for t in hl.tile(a.size(0)):
        r, q = hl.arange(n), hl.arange(n)
        if form == "columns":
            hl.store(out, [t, q], a[t, :] @ b[:, r])
        elif form == "columns, along a slice":
            out[t, :] = a[t, :] @ b[:, r]
        elif form == "with an accumulator":
            hl.store(out, [t, q], torch.addmm(b[0, r][None, :], a[t, :], b[:, r]))
        elif form == "summed":
            out[t, :] = a[t, r] @ b[r, :]
        else:
            out[t, :] = a[t, r] @ b[q, :]


# With static shapes the sum and a range of its length have one block, with dynamic ones
# two.
@pytest.mark.parametrize("static", [True, False])
@pytest.mark.parametrize(
    ("form", "shape"),
    [
        # The product has the lanes of the range along its columns.
        ("columns", (16, 8, 4)),
        ("columns, along a slice", (16, 8, 4)),
        ("with an accumulator", (16, 4, 8)),
        # With one block for the sum and for the columns, a serial loop sums the
        # product.
        ("columns", (8, 8, 8)),
        ("summed", (8, 8, 8)),
        ("summed over two ranges", (8, 8, 8)),
    ],
)
def test_a_product_at_a_range(
    form: str, shape: tuple[int, int, int], static: bool
) -> None:
    rows, summed, columns = shape
    a = (torch.arange(rows * summed) * 7 % 11 + 1.0).view(rows, summed)
    b = (torch.arange(summed * columns) * 5 % 13 + 1.0).view(summed, columns)
    kernel = helion.kernel(
        _product_at_a_range.fn,
        backend="cute",
        static_shapes=static,
        autotune_effort="none",
    )
    for block in (1, 8):
        out = torch.zeros(rows, columns)
        args = (a, b, out, columns, form)
        execute_thread_program(_code(kernel, args, block_sizes=[block]), args)
        product = a @ b + (b[0] if form == "with an accumulator" else 0)
        torch.testing.assert_close(out, product)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _product_beside_a_masked_tile(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    firsts: torch.Tensor,
    form: hl.constexpr,
) -> None:
    for t, u in hl.tile(a.shape):
        r = hl.arange(8)
        hl.store(firsts, [t, u], a[t, u], extra_mask=(r < 3)[None, :])
        if form == "columns":
            hl.store(out, [t, hl.arange(8)], a[t, :] @ b[:, r])
        else:
            out[t, :] = a[t, r] @ b[:, :]


@pytest.mark.parametrize("block", [1, 8])
def test_a_serial_product_leaves_its_range_to_a_tile(block: int) -> None:
    # The sum and the columns have one block, so that a serial loop reads ``b`` itself.
    a = (torch.arange(ROWS * 8) * 7 % 11 + 1.0).view(ROWS, 8)
    b = (torch.arange(64) * 5 % 13 + 1.0).view(8, 8)
    out, firsts = torch.zeros(ROWS, 8), torch.zeros(ROWS, 8)
    args = (a, b, out, firsts, "columns")
    code = _code(_product_beside_a_masked_tile, args, block_sizes=[block, 8])
    execute_thread_program(code, args)
    torch.testing.assert_close(out, a @ b)
    torch.testing.assert_close(firsts, torch.where(torch.arange(8) < 3, a, 0.0))


def test_a_product_is_not_summed_on_a_tile() -> None:
    # The threads of ``u`` would each have one product of the 8, and the sum none of
    # them.
    args = (*(torch.empty(s) for s in ((ROWS, 8), (8, 4), (ROWS, 4), (ROWS, 8))), "sum")
    with pytest.raises(helion.exc.BackendUnsupported, match="along another dimension"):
        _code(_product_beside_a_masked_tile, args, block_sizes=[4, 8])


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _product_of_one_element(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    for t in hl.tile(a.size(0)):
        hl.store(out, [t, hl.arange(8)], hl.dot(a[t, 0:1], b[0:1, hl.arange(8)]))


def test_a_product_of_one_element_has_the_lanes_of_its_range() -> None:
    # It needs no loop: each thread multiplies the elements that it has loaded.
    a = (torch.arange(ROWS * 2) * 7 % 11 + 1.0).view(ROWS, 2)
    b = (torch.arange(16) * 5 % 13 + 1.0).view(2, 8)
    for block in (1, 8):
        out = torch.zeros(ROWS, 8)
        args = (a, b, out)
        code = _code(_product_of_one_element, args, block_sizes=[block])
        execute_thread_program(code, args)
        torch.testing.assert_close(out, a[:, :1] * b[:1])


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _mask_beside_a_dot(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    firsts: torch.Tensor,
    shape: hl.constexpr,
) -> None:
    for t, u in hl.tile(shape or a.shape):
        out[t, :] = hl.dot(a[t, :], b[:, :] * 1.0)
        first = a[0, hl.arange(6)] < 3
        hl.store(firsts, [t, u], a[t, u], extra_mask=first[None, :])


@pytest.mark.parametrize(
    ("static", "shape"),
    # With dynamic shapes the mask of 6 is padded to 8, and ``a.shape`` has no numbers.
    [(True, None), (False, (ROWS, 6)), (False, None)],
)
def test_a_tile_wider_than_its_rows_takes_their_mask(
    static: bool, shape: tuple[int, int] | None
) -> None:
    # The mask has all columns, and so has the tile of 16.  One of 4 has not.
    shapes = ((ROWS, 6), (6, 8), (ROWS, 8), (ROWS, 6))
    args = (*map(torch.empty, shapes), shape)
    kernel = helion.kernel(
        _mask_beside_a_dot.fn,
        backend="cute",
        static_shapes=static,
        autotune_effort="none",
    )
    for width in (8, 16):
        assert "fragment_" in _code(kernel, args, block_sizes=[8, width])
    with pytest.raises(helion.exc.BackendUnsupported, match="a mask of"):
        _code(kernel, args, block_sizes=[8, 4])

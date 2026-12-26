"""Write disjoint alternatives of a pointwise select in sibling tile loops.

For independently computed a, b, ... the loop

    for z, y, x in hl.tile([n, h, w]):
        u = torch.where((z.index == 0).reshape([z, 1, 1]), a[y, x], 0.)
        v = torch.where((z.index == 1).reshape([z, 1, 1]), b[y, x], u)
        ...
        out[z, y, x] = torch.sin(result)

reads all n inputs for each z. When each z selects exactly one plane,
write only that plane. As for a foreach, concatenate the grids and share
block sizes. Keep the surrounding pointwise expressions in each body:

    for y, x in hl.tile([h, w], block_size=[by, bx]):
        out[0, y, x] = torch.sin(a[y, x])
    for y, x in hl.tile([h, w], block_size=[by, bx]):
        out[1, y, x] = torch.sin(b[y, x])

The two-arm example shows the code, not the crossover. With padded
transposes of float32 inputs and a clamp on B200, four 8 x 32 planes took
1.34 us in one select vs 1.44 with siblings; four 1024 x 256 planes took
4.70 vs 5.66. At nine planes both won with siblings (2.24 vs 1.47 and
11.46 vs 10.85); at 32 the latter took 66.86 vs 34.72. Keep short chains.
"""

from __future__ import annotations

import ast
import math
from typing import TYPE_CHECKING

from torch._inductor import config
from torch._inductor.runtime.hints import DeviceProperties
from torch.fx.experimental.optimization import UnionFind

from .tiling import static_int

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

    from .kernel import HelionParam


def _group_size(device: torch.device, elements: int) -> int:
    # Each body can store more than one plane without another grid dispatch:
    #     out[0, y, x] = a[y, x]
    #     out[1, y, x] = b[y, x]
    # Keep a wave of independent elements. For 32 planes of 8 x 32 on a
    # B200, one per loop took 1.82 us vs 4.00 at eight. For 320 x 128,
    # four per loop took 6.18 us vs 7.58 at one. At 1024 x 256 eight
    # took 21.47 us vs 34.80 at one; sixteen bought no more (21.42 us).
    props = DeviceProperties.create(device)
    threads = props.max_threads_per_multi_processor
    if not threads:
        return 1
    wave = threads * props.multi_processor_count
    # Packing k planes gives each tile k stores and leaves elements / k
    # independent positions. Don't pack more than one pointwise cat's worth.
    return max(1, min(config.max_pointwise_cat_inputs, elements // wave))


def _groups(
    readers: dict[str, list[int]],
    params: Sequence[HelionParam],
    count: int,
    elements: int,
    group: int,
) -> list[list[int]] | None:
    # Never split a plane-sized read. If out[0] and out[8] both use x,
    # emit them in the same loop even if out[1:8] read other tensors.
    # But in out[i, y, x] = a_i[y, x] * w[x], joining every arm on w
    # would bring back all the a_i loads for each z to save a vector.
    # Bound the extra reads of smaller operands by one output plane,
    # charging even two uses that may end up in the same grid.
    components = UnionFind(count)
    for i in range(count):
        components.make_set(i)
    broadcast_bytes = 0
    plane_bytes = 0
    for param in params:
        operand = param.args[0].operand
        if param.name == "out0":
            plane_bytes = elements * operand.get_dtype().itemsize
            continue
        uses = readers[param.name]
        if len(uses) < 2:
            continue
        size = static_int(operand.get_numel())
        if size is None:
            return None
        if size < elements:
            broadcast_bytes += (len(uses) - 1) * size * operand.get_dtype().itemsize
            continue
        for i in uses[1:]:
            components.join(uses[0], i)
    if broadcast_bytes >= plane_bytes:
        return None
    together: dict[int, list[int]] = {}
    for i in range(count):
        together.setdefault(components.find(i), []).append(i)
    grids: list[list[int]] = []
    for arms in together.values():
        if len(arms) > config.max_pointwise_cat_inputs:
            return None
        if not grids or len(grids[-1]) + len(arms) > group:
            grids.append([])
        grids[-1].extend(arms)
    return grids


def write_planes(
    source: str,
    axes: Sequence[str],
    count: int,
    selects: dict[str, tuple[int, str, str]],
    device: torch.device,
    params: Sequence[HelionParam],
) -> str | None:
    """Slice the straight-line CSE body at the selected value, once per arm.

    `selects` maps the result of where(eq(axis, i), value, rest) to
    (i, value, rest), after checking the shapes, dtypes and index cast.
    Decline a repeated index, partial coverage or a second writer. Pack
    arms that share a plane-sized load together and keep small broadcast
    operands from forcing otherwise independent arms into the same grid.
    """
    # A stack is a cat of unsqueezed arms. Use Inductor's existing budget
    # for the width of its pointwise select, not the number of buffers:
    # where(z == i, x + i, ...) still has one select per arm.
    limit = config.max_pointwise_cat_inputs
    if count <= limit or len(selects) < count:
        return None
    tree = ast.parse(source)
    kernel = tree.body[-1]
    if not isinstance(kernel, ast.FunctionDef) or len(kernel.body) != 1:
        return None
    loop = kernel.body[0]
    if not (
        isinstance(loop, ast.For)
        and isinstance(loop.iter, ast.Call)
        and not loop.iter.keywords
        and isinstance(loop.iter.args[0], ast.List)
        and len(loop.iter.args[0].elts) == len(axes)
        and all(isinstance(size, ast.Constant) for size in loop.iter.args[0].elts)
    ):
        return None
    defs: dict[str, ast.Assign] = {}
    deps: dict[str, list[str]] = {}
    store = loop.body[-1]
    if not isinstance(store, ast.Assign) or len(store.targets) != 1:
        return None
    target = store.targets[0]
    if not (
        isinstance(target, ast.Subscript)
        and isinstance(target.value, ast.Name)
        and target.value.id == "out0"
        and isinstance(target.slice, ast.Tuple)
        and len(target.slice.elts) == len(axes)
        and all(
            isinstance(idx, ast.Name) and idx.id == axis
            for idx, axis in zip(target.slice.elts, axes, strict=True)
        )
    ):
        return None
    for stmt in loop.body[:-1]:
        if not (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(name := stmt.targets[0], ast.Name)
            and stmt.end_lineno == stmt.lineno
            and name.id not in defs
        ):
            return None
        defs[name.id] = stmt
        deps[name.id] = [n.id for n in ast.walk(stmt.value) if isinstance(n, ast.Name)]

    # Find the head of the one complete chain. A disjoint second chain
    # would also need projecting, so leave the original loop in that case.
    rests = {rest for _, _, rest in selects.values()}
    heads = selects.keys() - rests
    if len(heads) != 1:
        return None
    (head,) = heads
    values: dict[int, str] = {}
    key = head
    while key in selects:
        position, arm, key = selects[key]
        if position in values or not 0 <= position < count:
            return None
        values[position] = arm
    if len(values) != count or head not in defs:
        return None

    outer, *tiles = axes
    sizes = [ast.unparse(size) for size in loop.iter.args[0].elts[1:]]
    blocks = [f"block_{tile}" for tile in tiles]
    header = source.splitlines()[: loop.lineno - 1]
    for block, size in zip(blocks, sizes, strict=True):
        header.append(f"    {block} = hl.register_block_size({size})")
    tile_sizes = ", ".join(sizes)
    block_names = ", ".join(blocks)
    if len(tiles) > 1:
        tile_sizes, block_names = f"[{tile_sizes}]", f"[{block_names}]"
    tile_names = ", ".join(tiles)
    elements = math.prod(map(int, sizes))
    group = _group_size(device, count * elements)
    body = header
    lines = source.splitlines()
    # Bound expansion by the same fan-in as a pointwise cat. Splitting
    # out[z, y, x] = sin(where(...)) trades the selects for one sin per
    # plane. With a long sin(sin(...)) epilogue, keep the original loop
    # rather than emit more than `limit` copies of the original body.
    # Charge each arm as we walk it: n planes followed by n operations
    # should not take quadratic work just to decide against splitting.
    budget = limit * len(defs)
    readers: dict[str, list[int]] = {p.name: [] for p in params if p.name != "out0"}
    per_arm: list[set[str]] = []
    output = ast.unparse(store.value)
    outputs = [n.id for n in ast.walk(store.value) if isinstance(n, ast.Name)]
    for i in range(count):
        live: set[str] = set()
        todo = outputs.copy()
        while todo:
            name = todo.pop()
            if name == outer:
                return None
            if (uses := readers.get(name)) is not None:
                if not uses or uses[-1] != i:
                    uses.append(i)
                continue
            if name not in deps or name in live:
                continue
            live.add(name)
            if name == head:
                todo.append(values[i])
            else:
                todo.extend(deps[name])
        budget -= len(live)
        if head not in live or budget < 0:
            return None
        per_arm.append(live)

    grids = _groups(readers, params, count, elements, group)
    if grids is None:
        return None
    # Only common reads need sharing. Keep other assignments in the same
    # order as in a grid of independent stores.
    repeated = {name for name, uses in readers.items() if len(uses) > 1}
    loads = {
        name
        for name, args in deps.items()
        if defs[name].lineno < defs[head].lineno and not repeated.isdisjoint(args)
    }
    for grid in grids:
        body.append(
            f"    for {tile_names} in hl.tile({tile_sizes}, block_size={block_names}):"
        )
        loaded: set[str] = set()
        for i in grid:
            for name in sorted(per_arm[i] - loaded, key=lambda n: defs[n].lineno):
                if name in loads:
                    loaded.add(name)
                if name == head:
                    body.append(f"        {head} = {values[i]}")
                else:
                    body.append(lines[defs[name].lineno - 1])
            body.append(f"        out0[{i}, {tile_names}] = {output}")
    return "\n".join(body) + "\n"

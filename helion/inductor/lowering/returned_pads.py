"""Pads of one value that a graph returns: one kernel writes all of them.

A backward graph can return one gradient padded in two orders, for two matmuls:

    z = -x                                         # [m, 4]
    return F.pad(z, (0, 4)), F.pad(z.t(), (0, 0, 0, 4))

Inductor lowers a pad as a cat with its fill. If something else reads the padded value
as well, the cat computes it into its own slice, from where the others read it back
(lowering.cat()). That takes three kernels:

    for tile_y, tile_x in hl.tile([m, 4]): ...     # z into the first pad
    for tile_y, tile_x in hl.tile([m, 4]): ...     # the fill of the first pad
    for tile_y, tile_x in hl.tile([8, m]): ...     # the second pad, from the first

Here the pads stay pointwise values. They have the same loops, so the scheduler fuses
them, and nothing is read back:

    for tile_y, tile_x in hl.tile([8, m]):
        ...
        out0[tile_y, tile_x] = tmp17.to(torch.bfloat16)
        out1[tile_y, tile_x] = tmp17.to(torch.bfloat16)   # a transposed view

The values are the same. Only for pads that the graph returns: a matmul or a sum would
take a pointwise pad into its own kernel, and every such kernel would compute the value
again. (A value that Inductor has stored already is for transposed_pads.)"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import torch
from torch._inductor import config as inductor_config
from torch._inductor import ir
from torch._inductor import lowering as inductor_lowering
from torch._inductor.dependencies import MemoryDep
from torch._inductor.utils import is_dynamic
from torch._inductor.utils import sympy_product
from torch._inductor.virtualized import V

from .. import config as helion_config
from .transposed_pads import PAD
from .transposed_pads import PERMUTE
from .transposed_pads import VIEWS
from .transposed_pads import _dims
from .transposed_pads import _pad_args
from .transposed_pads import _reads_only_input
from .transposed_pads import _writes_between

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    import sympy

# What gives the same elements in another shape or order
ORDERS = VIEWS | {PERMUTE, torch.ops.aten.clone.default}

# How many ops a kernel may run on the padding for each element of the value
# (_computes_too_much())
PADDING_OPS = 10


def _is_returned(
    node: torch.fx.Node, *, viewed: bool = False, permuted: bool = False
) -> bool:
    """Whether all that the graph does with `node` is to return it, in another order of its
    dims or as a view. Not both on one way to the output, as
        F.pad(z, (0, 4)).view(4, 16, 128).mT.contiguous()
    with z of [64, 124]: the loops of that copy are not those of the pad in another
    order."""
    return not (viewed and permuted) and all(
        user.op == "output"
        or (
            user.target in ORDERS
            and _is_returned(
                user,
                viewed=viewed or user.target in VIEWS,
                permuted=permuted or user.target is PERMUTE,
            )
        )
        for user in node.users
    )


def _is_permuted(node: torch.fx.Node) -> bool:
    """Whether the graph returns `node` in another order of its dims. A copy writes it in
    that order, as F.pad(z, (0, 4)).t().contiguous()."""
    return any(user.target is PERMUTE or _is_permuted(user) for user in node.users)


def _returned_pads(
    pad: torch.fx.Node,
) -> tuple[torch.fx.Node, list[torch.fx.Node], bool] | None:
    """The value that `pad` and other pads read, each in an order of its dims, these pads
    as the graph has them, and whether they have more than one order. None if nothing or
    something else reads the value, or if the graph does not return a pad. Also if two
    pads put the value elsewhere, as
        F.pad(z, (0, 4)), F.pad(z, (4, 0))
    do: no kernel takes both, as one would load x[tile_x] and x[tile_x - 4]."""
    read = cast("torch.fx.Node", pad.args[0])
    while read.target is PERMUTE:
        read = cast("torch.fx.Node", read.args[0])
    dims = list(range(read.meta["val"].dim()))
    pads, orders, paddings = [], [], []
    permuted = [(read, dims)]
    while permuted:
        node, order = permuted.pop()
        for user in node.users:
            if not _reads_only_input(user, node):
                return None
            if user.target is PERMUTE:
                permuted.append((user, [order[dim] for dim in _dims(user)]))
            elif user.target is PAD and _is_returned(user):
                pads.append(user)
                orders.append(order)
                paddings.append(sorted(zip(order, _pad_args(user)[0], strict=True)))
            else:
                return None
    # A view of the value, if nothing else reads what it views
    value = read
    while value.op == "call_function" and value.target in VIEWS:
        value = cast("torch.fx.Node", value.args[0])
        if len(value.users) != 1:
            return None
    pads.sort()
    if (
        len(pads) == 1
        or any(padding != paddings[0] for padding in paddings)
        or _writes_between(value, pads[-1])
    ):
        return None
    reordered = any(order != orders[0] for order in orders)
    return value, pads, reordered or any(map(_is_permuted, pads))


def _fuse(pad: ir.IRNode, reordered: bool) -> bool:
    """Whether the scheduler fuses `pad`, a pointwise pad, with the other pads of its value.
    Otherwise each of their kernels would compute the value.

    It asks for a few bytes of common loads. For pads in two orders (`reordered`) it turns
    the loops of one. It compares one load of each array, the last one, and takes the order
    from the largest array (Scheduler._try_reorder_loops_for_candidates()). That load has
    to run over all loops, each with a stride of its own. In
        x[:, :1] * y[:1]
    no load does, nor in table[i], where the index itself is loaded."""
    sizevars = V.graph.sizevars
    threshold = inductor_config.score_fusion_memory_threshold
    reads = pad.get_reads()
    shared = sum(V.graph.get_dep_size_hint(dep) for dep in reads)
    if shared < max(threshold, 1):
        return False
    if not reordered:
        return True
    loops = sum(size != 1 for size in pad.get_size())
    loads = list({dep.name: dep for dep in reads}.values())
    sizes = [sizevars.optimization_hint(dep.get_numel(), fallback=0) for dep in loads]
    largest = max(sizes)
    # (Without a threshold the scheduler turns no loops.)
    return (
        inductor_config.loop_ordering_after_fusion
        and threshold > 0
        and all(
            isinstance(dep, MemoryDep)
            and not dep.is_indirect()
            # (A dep leaves out the innermost loops that it does not run over.)
            and dep.num_vars == loops
            and dep.decide_loop_order_to_match(dep) is not None
            for dep, size in zip(loads, sizes, strict=True)
            if size == largest
        )
    )


def _computes_too_much(value: ir.Pointwise, pad: torch.fx.Node) -> bool:
    """Whether a kernel that also computes `value` for the padding, where the fill replaces
    it, can take longer than one that reads it back from a pad. Two pads to the given size
    in one kernel, compared with Inductor's three (float32, B200, Triton):

        value            pads             -x, tanh, gelu    three times log1p(exp(sin(x)))
        [2097152, 32]    [2097152, 64]    1.05x to 1.47x    1.24x
        [2097152, 16]    [2097152, 64]    1.01x to 1.56x    0.59x
        [32768, 64]      [2097152, 64]    1.03x to 1.17x    0.26x
    """
    padded = cast("torch.fx.Node", pad.args[0]).meta["val"].numel()
    padding = pad.meta["val"].numel() - padded
    return padding * value.inner_fn_opcount().num_ops > padded * PADDING_OPS


def _elements(sizes: Sequence[int | sympy.Expr]) -> int:
    """How many elements `sizes` have. (Of a value of dynamic size, whose slice is padded,
    as many as in the example.)"""
    numel = sympy_product(cast("Sequence[sympy.Expr]", sizes))
    return V.graph.sizevars.optimization_hint(numel, fallback=0)


def _does_more_work(
    value: ir.Pointwise, node: torch.fx.Node, pads: list[torch.fx.Node]
) -> bool:
    """Whether one kernel for `pads` loads or computes more than Inductor's kernels, where
    another kernel can store `value`, the result of `node`, in passing. For

        y = F.layer_norm(x, x.shape[-1:])  # [m, 1020] in float32
        z = y.bfloat16()
        return y, F.pad(z, (0, 4)), F.pad(z.t(), (0, 0, 0, 4))

    the kernel of y stores z into the first pad. The second pad loads 2 bytes for each
    element from there, and one kernel for both would load y, which has 4. With m = 40000
    the graph takes 76 us and 84 us (GB300, CuTe)."""
    graph = V.graph
    reads = {dep.name: dep for dep in value.get_reads()}
    buffers = {
        name: buffer
        for name in reads
        if isinstance(buffer := graph.try_get_buffer(name), ir.ComputedBuffer)
    }
    size = _elements(value.get_size())
    for buffer in buffers.values():
        if isinstance(reduction := buffer.data, ir.Reduction):
            # The kernel of the mean loads x in any case, and writes the first pad of
            #     x - x.mean(-1, keepdim=True)
            # If that one has the dims in another order, it writes the others as well.
            result = _elements(reduction.get_size())
            reduced = _elements(reduction.get_reduction_size())
            if size in (result, result * reduced):
                return True
    read_back = size * value.dtype.itemsize
    if (first := pads[0].args[0]) is not node:
        # Of a permuted value cat() stores a copy. Pads of that value only are all stored
        # in passing. For another order Inductor computes the value again.
        if any(pad.args[0] is not first for pad in pads):
            return False
        read_back = 0
    computed = {buffer.get_origin_node(): name for name, buffer in buffers.items()}
    # The nodes that nothing but `value` needs, and what they read
    own = {node}
    for other in reversed(graph.graph.nodes):
        if other.users and own.issuperset(other.users) and other not in computed:
            own.add(other)
    shared = set()
    for other in itertools.chain(*(user.all_input_nodes for user in own)):
        while other.op == "call_function" and other.target in ORDERS:
            other = cast("torch.fx.Node", other.args[0])
        shared.add(other)
    shared -= own
    if any(other.op == "call_function" for other in shared - computed.keys()):
        # One kernel for the pads would also compute the sine again in
        #     y = x.sin()
        #     return y.sum(-1), F.pad(y + 1, (0, 4)), F.pad((y + 1).t(), (0, 0, 0, 4))
        return True
    names = {
        computed.get(other) or graph.qualify_name(cast("str", other.target))
        for other in shared
        if other in computed or other.op == "placeholder"
    }
    loads = sum(graph.get_dep_size_hint(reads[name]) for name in names & reads.keys())
    return loads > read_back


def returned_pad(x: object, *args: object, **kwargs: object) -> object:
    """The pointwise lowering of the pad V.graph.current_node, if one kernel is to write
    it and the other pads of its value. None for Inductor's own."""
    pad = V.graph.current_node
    if not (
        inductor_config.cuda_backend == "helion"
        and isinstance(x, ir.TensorBox)
        and (device := x.get_device()) is not None
        and device.type == "cuda"
        and not is_dynamic(x)
        and all(isinstance(size, int) for size in pad.meta["val"].shape)
    ):
        return None
    # Without a search one kernel can be much slower than three. CuTe stores one of two
    # orders element by element: for -x of [4096, 4096] in float32 it takes 1.7x as long
    # (B200). And what Inductor would compute beside the first pad gets a kernel of its
    # own. Beside two pads of x.sin(), x * 3 of that size takes 267 us with Triton (GB300):
    # 319 us for the graph, and 113 us with Inductor's kernels.
    if helion_config.autotune_effort == "none":
        return None
    storage = x.data.unwrap_view() if isinstance(x.data, ir.BaseView) else x.data
    if not (isinstance(storage, ir.StorageBox) and type(storage.data) is ir.Pointwise):
        return None
    found = _returned_pads(pad)
    if found is None:
        return None
    value, pads, reordered = found
    if _computes_too_much(storage.data, pad):
        return None
    if _does_more_work(storage.data, value, pads):
        return None
    with inductor_config.patch(force_pointwise_cat=True):
        out = inductor_lowering.lowerings[PAD](x, *args, **kwargs)
    return out if _fuse(out, reordered) else None


def lowering_of_returned_pads(first: Callable[..., Any]) -> Callable[..., Any]:
    """The user lowering of aten.constant_pad_nd: `first` (the other lowerings of
    helion.inductor for it, or a user's), else returned_pad()."""

    def lowering(x: object, *args: object, **kwargs: object) -> object:
        out = first(x, *args, **kwargs)
        return returned_pad(x, *args, **kwargs) if out is None else out

    return lowering

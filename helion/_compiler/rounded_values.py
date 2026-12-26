"""Which outputs of a kernel hold values that it rounded to fp16 or bf16."""

from __future__ import annotations

import ast
import contextlib
import itertools
from typing import TYPE_CHECKING
from typing import Any
from typing import NamedTuple
from typing import cast

import torch
from torch.utils._pytree import tree_flatten

from ..language import _tracing_ops
from ..language import memory_ops
from ..language.atomic_ops import atomic_add
from ..language.atomic_ops import atomic_cas
from .inductor_lowering import ReductionLowering
from .loop_dependency_checker import _storage_id
from .loop_dependency_checker import memory_write_target
from .loop_dependency_checker import target_tensor

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Sequence

    from torch.utils._pytree import TreeSpec

    from ..runtime.kernel import BoundKernel
    from .device_ir import GraphInfo


class RoundedLeaves(NamedTuple):
    """The fp16 or bf16 each leaf of a structure was rounded to, or None."""

    casts: list[torch.dtype | None]
    spec: TreeSpec


# The coarser first.
_HALF_DTYPES = (torch.bfloat16, torch.float16)

# Elementwise operations (``torch.Tag.pointwise``) whose value has the same bits
# under every config: they pick or convert a value, or round one product once.
_EXACT_POINTWISE = frozenset(
    [
        "abs",
        "ceil",
        "clamp",
        "clamp_max",
        "clamp_min",
        "clone",
        "convert_element_type",
        "copysign",
        "floor",
        "fmax",
        "fmin",
        "fmod",
        "hardtanh",
        "heaviside",
        "masked_fill",
        "maximum",
        "minimum",
        "mul",
        "nan_to_num",
        "neg",
        "relu",
        "round",
        "sign",
        "square",
        "threshold",
        "trunc",
        "where",
    ]
)
_PRODUCTS = frozenset({"mul", "square"})
# What a sum may still fuse with a product behind it: a view, a sign, a mask.
_KEEPS_PRODUCT = frozenset(
    [
        "clone",
        "expand",
        "masked_fill",
        "neg",
        "permute",
        "reshape",
        "select",
        "slice",
        "squeeze",
        "subscript",
        "transpose",
        "unsqueeze",
        "view",
        "where",
        "_mask_select",
        "_mask_to",
        "_new_var",
        "_phi",
    ]
)
# Reductions that pick one of their values.
_SELECTIONS = frozenset({"amax", "amin", "max", "min"})
# What adds in an order of the config's choice, or approximates, without the tag
# or a ``ReductionLowering``.
_OTHER_ROUNDING = frozenset(
    [
        "addmm",
        "addmv",
        "baddbmm",
        "bmm",
        "cumprod",
        "cumsum",
        "dot",
        "dot_scaled",
        "logcumsumexp",
        "matmul",
        "mm",
        "mv",
        "std_mean",
        "var_mean",
        "_associative_scan",
        "_gelu_erf",
        "_gelu_tanh_approx",
        "_reduce",
    ]
)


def rounded_dtypes(
    bound: BoundKernel[Any],
) -> tuple[RoundedLeaves, RoundedLeaves]:
    """The fp16 or bf16 that every value of an output was rounded to on its
    way to it after arithmetic that may differ between configs, among the
    leaves of the kernel's result, and for the written arguments among those
    of its arguments; None for any other leaf. In

        r = torch.rsqrt(x[i, :].square().sum(-1))
        y = (x[i, :] * r[:, None]).to(torch.bfloat16).to(torch.float32)
        out[i, :] = y * w[:]            # an fp32 out: bf16
        norm[i] = r                     # no cast on its way: None
        half[i, :] = x[i, :]            # a bf16 half, but always the same: None

    a sum that ends one fp32 ulp apart, in another order of its adds, moves
    an element of ``y`` near a rounding midpoint by one bf16 step.
    Where both dtypes round a value, the coarser counts. The structure of a
    result may differ from the run-time one, which the caller compares: it is
    one leaf where it is known at run time only (a comprehension with a
    condition), and holds a record's fields where the record is one leaf.
    """
    host = bound.host_function
    assert host is not None
    result: object = None
    for stmt in reversed(host.body):
        if isinstance(stmt, ast.Return) and stmt.value is not None:
            with contextlib.suppress(NotImplementedError):
                # pyrefly: ignore [missing-attribute]
                result = stmt.value._type_info.proxy()
            break
    # Tensors that overlap are one storage inside the kernel's environment.
    with bound.env:
        storages = _rounded_storages(host.device_ir.graphs)

        def casts(tree: object) -> RoundedLeaves:
            leaves, spec = tree_flatten(tree)
            return RoundedLeaves(
                [
                    storages.get(_storage_id(leaf))
                    if isinstance(leaf, torch.Tensor)
                    else None
                    for leaf in leaves
                ],
                spec,
            )

        return casts(result), casts(tuple(bound.fake_args))


def _rounded_storages(graphs: Sequence[GraphInfo]) -> dict[int, torch.dtype]:
    """The storages (``_storage_id``) that hold such values only."""
    readers: dict[object, list[object]] = {}
    flows = list(_value_flows(graphs))
    for source, reader, _dtype in flows:
        readers.setdefault(source, []).append(reader)

    def reached(starts: Iterable[object]) -> set[object]:
        seen = set(starts)
        pending = [*seen]
        while pending:
            fresh = {r for r in readers.get(pending.pop(), ()) if r not in seen}
            seen |= fresh
            pending += fresh
        return seen

    def narrows(value: object, dtype: torch.dtype | None) -> bool:
        wide = _float_dtype(value)
        return wide is not None and dtype is not None and wide.itemsize > dtype.itemsize

    differing = dict(_differing(graphs))
    varying = reached(differing)
    # What a cast rounds, or a store into a tensor the kernel then loads, or
    # the varying operation itself, computed in fp32 and rounded.
    rounded = {
        half: reached(
            [
                *(
                    reader
                    for source, reader, dtype in flows
                    if dtype is half and source in varying and narrows(source, half)
                ),
                *(value for value, dtype in differing.items() if dtype is half),
            ]
        )
        for half in _HALF_DTYPES
    }

    found: dict[int, torch.dtype] = {}
    others: set[int] = set()
    for tensor, node in _writes(graphs):
        storage = _storage_id(tensor)
        for half in _HALF_DTYPES:
            if storage in rounded[half]:
                found.setdefault(storage, half)
        value = node.args[3 if node.target is atomic_cas else 2]
        if not (
            any(value in values for values in rounded.values())
            or (
                tensor.dtype in _HALF_DTYPES
                and (
                    node.target is atomic_add
                    or (value in varying and narrows(value, tensor.dtype))
                )
            )
        ):
            others.add(storage)
    return {key: half for key, half in found.items() if key not in others}


def _traced(graphs: Sequence[GraphInfo]) -> Iterator[GraphInfo]:
    """``graphs`` but the rolled copies of a reduction's statements, which
    refer to nodes of no other graph here."""
    from .device_ir import ReductionLoopGraphInfo

    return (each for each in graphs if not isinstance(each, ReductionLoopGraphInfo))


def _writes(
    graphs: Sequence[GraphInfo],
) -> Iterator[tuple[torch.Tensor, torch.fx.Node]]:
    """The stores and atomic operations of the kernel, with their tensors."""
    for graph_info in _traced(graphs):
        for node in graph_info.graph.nodes:
            tensor = target_tensor(memory_write_target(node))
            if tensor is not None:
                yield tensor, node


def _differing(
    graphs: Sequence[GraphInfo],
) -> Iterator[tuple[object, torch.dtype | None]]:
    """The nodes whose floating-point value may differ by its rounding between
    configs, and the storages of atomic additions, each with its dtype: a
    reduction or a dot product adds in another order, an approximate function
    has several lowerings, and ``a * b + c`` may round once or twice."""
    for tensor, node in _writes(graphs):
        if node.target is atomic_add and tensor.dtype.is_floating_point:
            yield _storage_id(tensor), tensor.dtype
    for graph_info in _traced(graphs):
        products: set[torch.fx.Node] = set()
        several: set[torch.fx.Node] = set()
        for node in graph_info.graph.nodes:
            dtype = _float_dtype(node)
            if node.op != "call_function" or (dtype is None and not _several(node)):
                continue
            if not several.isdisjoint(node.all_input_nodes[:1]):
                yield node, dtype
                continue
            name = getattr(node.target, "__name__", "").split(".")[0]
            of_product = not products.isdisjoint(node.all_input_nodes)
            if isinstance(node.meta.get("lowering"), ReductionLowering):
                differs = name not in _SELECTIONS
            elif torch.Tag.pointwise not in getattr(node.target, "tags", ()):
                differs = name in _OTHER_ROUNDING
            elif name in ("add", "sub"):
                differs = of_product or node.kwargs.get("alpha", 1) != 1
            else:
                differs = name not in _EXACT_POINTWISE
            if differs and _several(node):
                several.add(node)
            elif differs:
                yield node, dtype
            elif name in _PRODUCTS or (of_product and name in _KEEPS_PRODUCT):
                products.add(node)


def _float_dtype(value: object) -> torch.dtype | None:
    if isinstance(value, torch.fx.Node):
        value = value.meta.get("val")
    dtype = getattr(value, "dtype", None)
    return dtype if isinstance(dtype, torch.dtype) and dtype.is_floating_point else None


def _several(node: torch.fx.Node) -> bool:
    """Whether ``node`` has several results, such as ``torch.var_mean``, whose
    ``getitem``s hold a dtype each."""
    return isinstance(node.meta.get("val"), (list, tuple))


def _value_flows(
    graphs: Sequence[GraphInfo],
) -> Iterator[tuple[object, object, torch.dtype | None]]:
    """The flows of a floating-point value into another one, as ``(source,
    reader, dtype the reader holds it in)``: both are nodes of the device IR
    or, for memory, a storage. Subscripts and masks are no such source, nor is
    a node of several results: which of them an operand reaches is not known."""
    from .device_ir import NodeArgsGraphInfo

    for graph_info in _traced(graphs):
        if isinstance(graph_info, NodeArgsGraphInfo):
            yield from zip(
                graph_info.node_args,
                graph_info.graph.find_nodes(op="placeholder"),
                itertools.repeat(None),
            )
        for node in graph_info.graph.nodes:
            if node.op != "call_function" or _called_graphs(node):
                continue
            called = node.args[0] if node.args else None
            if (tensor := target_tensor(memory_write_target(node))) is not None:
                for value in node.args[2:]:
                    if _float_dtype(value) is not None:
                        yield value, _storage_id(tensor), tensor.dtype
            if node.target is memory_ops.load:
                if (tensor := target_tensor(called)) is not None:
                    yield _storage_id(tensor), node, None
            elif isinstance(called, torch.fx.Node) and _called_graphs(called):
                yield from _returned_flows(graphs, called, node)
            else:
                for value in node.all_input_nodes:
                    if _float_dtype(value) is not None:
                        yield value, node, _float_dtype(node)


def _called_graphs(node: torch.fx.Node) -> tuple[int, ...]:
    """The bodies of a loop or a branch, whose outputs a ``getitem`` names."""
    if _tracing_ops.is_for_loop_target(node.target):
        ids = node.args[:1]
    elif node.target is _tracing_ops._while_loop:
        ids = node.args[1:2]
    elif node.target is _tracing_ops._if:
        ids = node.args[1:3]
    else:
        return ()
    return tuple(i for i in ids if isinstance(i, int))


def _returned_flows(
    graphs: Sequence[GraphInfo], call: torch.fx.Node, item: torch.fx.Node
) -> Iterator[tuple[object, object, None]]:
    """What ``item`` takes from the graphs ``call`` runs. ``call[k]`` is output
    k of a loop's body; the next trip reads it too, as the placeholder of the
    value ``init`` that ``_phi(init, call[k])`` merges it with. A branch's
    results are those of its two graphs (``IfGraphInfo.result_source``)."""
    from .device_ir import IfGraphInfo
    from .device_ir import NodeArgsGraphInfo

    index = cast("int", item.args[1])

    def output_of(graph_id: int, index: int) -> object:
        outputs = graphs[graph_id].graph.output_node().args[0]
        assert isinstance(outputs, (list, tuple))
        return outputs[index]

    called = _called_graphs(call)
    if call.target is _tracing_ops._if:
        branch = graphs[called[0]]
        assert isinstance(branch, IfGraphInfo)
        source = branch.result_source(call, index)
        yield output_of(*source) if isinstance(source, tuple) else source, item, None
        return
    for graph_id in called:
        body = graphs[graph_id]
        assert isinstance(body, NodeArgsGraphInfo)
        output = output_of(graph_id, index)
        yield output, item, None
        merged = {
            init
            for phi in item.users
            if phi.target is _tracing_ops._phi
            for init in phi.args
        }
        for init, inner in zip(
            body.node_args, body.graph.find_nodes(op="placeholder"), strict=True
        ):
            if init in merged:
                yield output, inner, None

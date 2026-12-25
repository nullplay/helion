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
from .loop_dependency_checker import _storage_id
from .loop_dependency_checker import memory_write_target
from .loop_dependency_checker import target_tensor

if TYPE_CHECKING:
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


def rounded_dtypes(
    bound: BoundKernel[Any],
) -> tuple[RoundedLeaves, RoundedLeaves]:
    """The fp16 or bf16 that the values of each output were rounded to on
    their way to it, among the leaves of the kernel's result, and for the
    written arguments among those of its arguments; None for any other leaf.
    In

        y = (x[i, :] * r[:, None]).to(torch.bfloat16).to(torch.float32)
        out[i, :] = y * w[:]            # an fp32 out: bf16
        norm[i] = r                     # no cast on its way: None

    a sum that ends one fp32 ulp apart (``r``, in another order of its adds)
    moves an element of ``y`` near a rounding midpoint by one bf16 step.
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
    """The storages (``_storage_id``) the kernel writes such values to."""
    readers: dict[object, list[object]] = {}
    reached: dict[torch.dtype, set[object]] = {dtype: set() for dtype in _HALF_DTYPES}
    for source, reader, dtype in _value_flows(graphs):
        readers.setdefault(source, []).append(reader)
        # A cast, or a store into a tensor the kernel then loads.
        wide = _float_dtype(source)
        if dtype in reached and wide is not None and wide.itemsize > dtype.itemsize:
            reached[dtype].add(reader)
    rounded: dict[int, torch.dtype] = {}
    for dtype, seen in reached.items():
        pending = [*seen]
        while pending:
            value = pending.pop()
            if isinstance(value, int):
                rounded.setdefault(value, dtype)
            fresh = [r for r in readers.get(value, ()) if r not in seen]
            seen.update(fresh)
            pending.extend(fresh)
    return rounded


def _float_dtype(value: object) -> torch.dtype | None:
    if isinstance(value, torch.fx.Node):
        value = value.meta.get("val")
    dtype = getattr(value, "dtype", None)
    return dtype if isinstance(dtype, torch.dtype) and dtype.is_floating_point else None


def _value_flows(
    graphs: Sequence[GraphInfo],
) -> Iterator[tuple[object, object, torch.dtype | None]]:
    """The flows of a floating-point value into another one, as ``(source,
    reader, dtype the reader holds it in)``: both are nodes of the device IR
    or, for memory, a storage. Subscripts and masks are no such source."""
    from .device_ir import NodeArgsGraphInfo

    for graph_info in graphs:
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

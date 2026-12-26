"""What the host code of a kernel does to where its tensors start.

A packet is issued where the launched pointer is proven a multiple of its
bytes: the residue that the binding keys of an argument's pointer, plus the
bytes from the argument to the tensor.  The trace measures that distance on
stand-ins, which start their storage.  For ``x = buf[3:]`` it is right for
``x[5:]``, and wrong for ``x.as_strided((n,), (1,), 5)``, which the trace puts
five elements past ``x`` as well, though it starts two past it.

So the operators that a host call runs are watched, those inside a helper that
the wrapper calls included, and ``CompileEnvironment.traced_base_offset_holds``
answers from what they were."""

from __future__ import annotations

import ast
import contextlib
from typing import TYPE_CHECKING
from typing import Any

import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from .tensor_utils import host_dispatch_mode

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

    from torch._ops import OpOverload

    from .compile_environment import CompileEnvironment
    from .host_function import HostFunction

# What tells a tensor's place in its storage, which is another one on a
# stand-in.  ``_base`` and ``_is_view`` tell a view from the whole.
_PLACE_READS = (
    torch.Tensor.storage_offset,
    torch.Tensor.data_ptr,
    torch.Tensor.untyped_storage,
    torch.Tensor.storage,
    torch.Tensor._typed_storage,
    torch.Tensor._is_view,
    torch.Tensor.is_set_to,
    torch.Tensor._base.__get__,  # pyrefly: ignore [missing-attribute]
    torch.ops.aten.storage_offset,
    torch.ops.aten.storage_offset.default,
    torch.ops.aten.sym_storage_offset,
    torch.ops.aten.sym_storage_offset.default,
)
# These give a tensor another shape where it is.
_VIEWS_IN_PLACE = (
    torch.ops.aten.detach_,
    torch.ops.aten.squeeze_,
    torch.ops.aten.swapaxes_,
    torch.ops.aten.swapdims_,
    torch.ops.aten.t_,
    torch.ops.aten.transpose_,
    torch.ops.aten.unsqueeze_,
)
# What a call of another name runs only for the layout that it finds:
# ``x.contiguous()`` of an ``x`` that is contiguous already is ``x``.
_CONDITIONAL_COPIES = (torch.ops.aten.clone.default, torch.ops.aten._to_copy.default)


def own_offset_read(call: ast.AST) -> ast.expr | None:
    """The ``x.storage_offset()`` of ``x.as_strided(size, stride,
    x.storage_offset())``, a view that starts where the tensor ``x`` does,
    wherever that is; None for any other call."""
    if not (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "as_strided"
        and isinstance(call.func.value, ast.Name)
        and len(call.args) == 3
        and not any(isinstance(node, ast.NamedExpr) for node in ast.walk(call))
    ):
        return None
    offset = call.args[2]
    if (
        isinstance(offset, ast.Call)
        and isinstance(offset.func, ast.Attribute)
        and offset.func.attr == "storage_offset"
        and isinstance(offset.func.value, ast.Name)
        and offset.func.value.id == call.func.value.id
        and not (offset.args or offset.keywords)
    ):
        return offset
    return None


def own_names(statement: ast.AST, call: ast.AST, host: HostFunction) -> tuple[str, ...]:
    """The names that stand for the value of ``call`` and never for another:
    ``w`` of ``w = torch.ones(n)``, where ``statement`` is one of the wrapper's
    own and the wrapper sets ``w`` in no other place."""
    if (
        isinstance(statement, ast.Assign)
        and statement.value is call
        and statement in host.body
    ):
        return tuple(
            target.id
            for target in statement.targets
            if isinstance(target, ast.Name) and host.binding_counts[target.id] == 1
        )
    return ()


@host_dispatch_mode
class _Placements(TorchDispatchMode):
    """Records the views, the allocations and the moves that the operators of a
    host call make."""

    def __init__(self, env: CompileEnvironment) -> None:
        super().__init__()
        self.env = env

    def __torch_dispatch__(
        self,
        func: OpOverload,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> object:
        result = func(*args, **(kwargs or {}))
        self._record(func, args, kwargs or {}, result)
        return result

    def _record(
        self,
        func: OpOverload,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        result: object,
    ) -> None:
        env = self.env
        operands = [
            leaf
            for leaf in tree_leaves((args, kwargs))
            if isinstance(leaf, torch.Tensor)
        ]
        if torch.Tag.inplace_view in func.tags:
            if func.overloadpacket not in _VIEWS_IN_PLACE:
                # x.as_strided_(x.shape, x.stride(), x.storage_offset() // 4)
                # leaves a stand-in at 0 and takes buf[4:] to buf[1:].
                env.note_moved_tensor(operands[0])
            return
        names = [argument.name for argument in func._schema.arguments]
        given = dict(zip(names, args, strict=False), **kwargs)
        absolute = given.get("storage_offset") is not None
        for made in tree_leaves(result):
            if not isinstance(made, torch.Tensor) or any(made is x for x in operands):
                continue
            storage = made.untyped_storage()
            sources = [x for x in operands if x.untyped_storage() == storage]
            if sources:
                if not absolute:
                    env.register_relative_view(sources, made)
            elif made.storage_offset() == 0 and (
                env.settings.static_shapes or func not in _CONDITIONAL_COPIES
            ):
                env.placed_tensors[made] = None


class _PlaceReads(TorchFunctionMode):
    """Records what runs no operator: reads of a tensor's place, and a pointer
    that Python sets."""

    def __init__(self, env: CompileEnvironment) -> None:
        super().__init__()
        self.env = env

    def __torch_function__(
        self,
        func: Callable[..., Any],
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> object:
        result: Any = func(*args, **(kwargs or {}))
        if func in _PLACE_READS and not isinstance(result, torch.SymInt):
            # A symbol, of a trace with dynamic shapes, is every launch's number.
            self.env.host_reads_placement = True
        # pyrefly: ignore [missing-attribute]
        elif func == torch.Tensor.data.__set__:
            self.env.note_moved_tensor(args[0])
        return result


@contextlib.contextmanager
def observed_placements(env: CompileEnvironment) -> Iterator[None]:
    """Records for ``env`` what the host code that runs inside does to where
    its tensors start."""
    with _PlaceReads(env), _Placements(env):
        yield

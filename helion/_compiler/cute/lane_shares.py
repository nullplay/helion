"""Whether the lanes of a tile may each leave their own share of a reduction.

A thread with several elements of a tile runs the body of the tile's loop once for each,
in a loop over its lanes.  A reduction over the tile in a device loop inside that body
then has the elements of one lane only, its share::

    acc = hl.zeros([])
    for t in hl.tile(16):  # four elements for each thread, in four lanes
        for q in hl.grid(3):
            acc = acc + x[t, q].sum(-1)
    out[s] = acc

Here that is right: ``acc`` goes through the lanes one after the other, each adds its
share, and the last lane has the sum.  It is wrong where something else is made of a
share, or of ``acc`` before the last lane has added its own::

    acc = acc + x[t, q].sum(-1) + 1  # the 1 comes once a lane
    out[s, q] = acc  # lacks the shares of later lanes
    acc = acc + x[t, q].sum(-1) ** 2  # squares of partial sums
    acc = acc * 2 + x[t, q].sum(-1)  # doubles it once a lane

``shares_add_up`` gives each value a state (``_State``), from its operands.
"""

from __future__ import annotations

import enum
import itertools
import operator
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

import sympy
import torch

from ...language import _tracing_ops
from ...language import memory_ops
from ...language import view_ops
from ...language.atomic_ops import ATOMIC_OPS
from ...language.atomic_ops import atomic_add
from ...language.atomic_ops import atomic_max
from ...language.atomic_ops import atomic_min
from ...language.reduce_ops import _reduce
from ..compile_environment import CompileEnvironment
from ..device_ir import ForLoopGraphInfo
from ..device_ir import IfGraphInfo
from ..device_ir import RootGraphInfo
from ..device_ir import control_flow_child_graph_ids
from ..fx_side_effects import is_impure_node
from ..host_function import HostFunction
from ..inductor_lowering import ReductionLowering
from ..literal_dims import MATMUL_TARGETS
from ..variable_origin import GridOrigin
from .block_uniform import loads_none_of
from .dependence import FULL
from .dependence import RESHAPES
from .dependence import SAME_VALUE
from .dependence import is_elementwise
from .dependence import shared_size

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Sequence

    from torch.fx import Node

    from ..device_ir import GraphInfo

_aten = torch.ops.aten
_CAST = torch.ops.prims.convert_element_type.default
_ADD = frozenset({operator.add, _aten.add.Tensor, _aten.add.Scalar})
_SUB = frozenset({operator.sub, _aten.sub.Tensor, _aten.sub.Scalar})
_MUL = frozenset({operator.mul, _aten.mul.Tensor, _aten.mul.Scalar})
_DIV = frozenset({operator.truediv, _aten.div.Tensor, _aten.div.Scalar})
_OR = frozenset({_aten.bitwise_or.Tensor, _aten.logical_or.default})
_AND = frozenset({_aten.bitwise_and.Tensor, _aten.logical_and.default})
# What joins two shares, by the type of the reduction.
_JOINS = {
    "sum": _ADD,
    "prod": _MUL,
    "max": frozenset({_aten.maximum.default}),
    "min": frozenset({_aten.minimum.default}),
    "any": _OR,
    "all": _AND,
}
# A value that all lanes join as well changes nothing in these.
_IDEMPOTENT = frozenset({"max", "min", "any", "all"})
_NEUTRAL = {"sum": 0, "prod": 1}
# ``x + 0``, ``x - 0``, ``x * 1`` and ``x / 1`` are ``x``.
_LEAVES = {**dict.fromkeys(_ADD | _SUB, 0), **dict.fromkeys(_MUL | _DIV, 1)}
_GREATER = frozenset(
    {_aten.gt.Tensor, _aten.ge.Tensor, _aten.gt.Scalar, _aten.ge.Scalar}
)
_LESS = frozenset({_aten.lt.Tensor, _aten.le.Tensor, _aten.lt.Scalar, _aten.le.Scalar})
# Increasing functions of their first argument: the largest of some values stays so.
_INCREASING = frozenset(
    {
        _aten.clamp.default,
        _aten.clamp_min.default,
        _aten.clamp_max.default,
        _aten.maximum.default,
        _aten.minimum.default,
    }
)
_ATOMICS: dict[object, str] = {
    atomic_add: "sum",
    atomic_max: "max",
    atomic_min: "min",
}


class _Is(enum.Enum):
    NUMBER = "one literal number"
    SAME = "the same in all lanes, as no share or element of the tile is in it"
    OWN = "of the lane's own element, without a share"
    SHARE = "a share: the lanes' values, joined by ``kind``, are the whole"
    # ``kind`` is None before the first share.
    CARRIED = "what the lanes before left in the variable ``of``, joined with a share"
    # As after the last share of a variable: the last lane computes it from the whole.
    LAST = (
        "right in the last lane, or what was in the variable ``of``, by a test for all"
    )
    WRONG = "not known to be right in any lane"


class _State(NamedTuple):
    is_: _Is
    kind: str | None = None
    of: Node | None = None
    number: object = None
    # Of a CARRIED value: it has what the lanes before left this many times.  ``acc * 0.5
    # + share``, then ``acc * 2 + share`` has it once.
    factor: float = 1
    # The last lane has it right, with the last share: in the last trip of these loops
    # and in each trip of all others.  None if it never has.
    right_behind: frozenset[torch.fx.Graph] | None = None


_SAME = _State(_Is.SAME)
_OWN = _State(_Is.OWN)
_LAST = _State(_Is.LAST, right_behind=frozenset())
_WRONG = _State(_Is.WRONG)
_PLAIN = frozenset({_Is.NUMBER, _Is.SAME})


def shares_add_up(
    reduction: Node,
    block_id: int,
    graphs: Sequence[GraphInfo],
    known: dict[tuple[int, int], bool],
) -> bool:
    """Whether the reductions over ``block_id`` in the serial loops around ``reduction``, in the body of the tile's loop, may be each lane's share.

    ``known`` keeps the answers, by the graph of the tile's loop and the block: it is the
    same for all reductions there."""
    env = CompileEnvironment.current()
    block_id = env.canonical_block_id(block_id)
    by_id = {info.graph_id: info for info in reversed(graphs)}
    parents = {
        child: info.graph_id
        for info in reversed(graphs)
        for node in info.graph.nodes
        for child in control_flow_child_graph_ids(node)
    }
    graph_id = next(
        (i for i, info in by_id.items() if info.graph is reduction.graph), None
    )
    while graph_id is not None:
        info = by_id[graph_id]
        if isinstance(info, RootGraphInfo) or (
            isinstance(info, ForLoopGraphInfo)
            and block_id in map(env.canonical_block_id, info.block_ids)
        ):
            key = graph_id, block_id
            if key not in known:
                known[key] = _LaneShares(by_id, graph_id, block_id).add_up()
            return known[key]
        graph_id = parents.get(graph_id)
    return False


class _LaneShares:
    """The states of the values in the tile's loop ``loop``, where the reductions over ``block_id`` in its serial loops are shares."""

    def __init__(self, graphs: dict[int, GraphInfo], loop: int, block_id: int) -> None:
        self._env = CompileEnvironment.current()
        self._graphs = graphs
        self._loop = loop
        self._block_id = block_id
        # The call that runs each graph, and whether a serial loop is around it.
        self._calls: dict[torch.fx.Graph, tuple[Node, int]] = {}
        self._in_loop = {graphs[loop].graph: False}
        self._nodes: list[Node] = []
        pending = [loop]
        while pending:
            graph = graphs[pending.pop()].graph
            self._nodes += graph.nodes
            for node in graph.nodes:
                for child in control_flow_child_graph_ids(node):
                    inner = graphs[child].graph
                    if inner not in self._calls:
                        self._calls[inner] = node, child
                        is_loop = node.target is not _tracing_ops._if
                        self._in_loop[inner] = self._in_loop[graph] or is_loop
                        pending.append(child)
        self._outputs_of_inputs = self._find_outputs()
        # The values that a variable of the tile's loop has behind its last share, by the
        # value and the variable: the loops in whose last trip that is.
        self._last = {
            (value, variable): loops
            for variable, output in self._outputs_of_inputs.items()
            for value, loops in self._same_as(output)
        }
        self._states: dict[Node, _State] = {}
        # The inputs of the tile's loop in which a lane finds the shares of those before it.
        self._shared: set[Node] = set()

    def add_up(self) -> bool:
        """Whether nothing but the whole is made of the shares.

        What ``a`` holds at the top of the tile's loop has the shares of the lanes before,
        if the loop adds a share to it.  Then ``out[s, 1] = a`` there is wrong, too.  So the
        states are found again once such a variable is known."""
        while self._settle():
            shared = {
                node
                for node, output in self._outputs_of_inputs.items()
                if self._has_shares(self._of(output))
            }
            if shared <= self._shared:
                return (
                    all(map(self._observed_right, self._nodes))
                    and self._handed_on_right()
                )
            self._shared |= shared
            self._states.clear()
        return False

    def _settle(self) -> bool:
        """Find the states, and whether there are any that hold in every trip.

        The states that a round leaves as they are do: a loop's variable has that of its
        first value and of what a trip makes of it."""
        for _ in self._nodes:
            before = dict(self._states)
            for node in self._nodes:
                if (state := self._state(node)) is not None:
                    self._states[node] = self._with_last_share(node, state)
            if self._states == before:
                return True
        return False

    def _with_last_share(self, node: Node, state: _State) -> _State:
        """``state`` of ``node``, which a variable of the tile's loop may be behind its last share."""
        loops = None if state.of is None else self._last.get((node, state.of))
        if loops is None:
            return state
        if state.is_ is _Is.CARRIED and state.kind is not None and state.factor == 1:
            return state._replace(right_behind=loops)
        if state.is_ is _Is.LAST:
            # A test for all lanes leaves what was in it, as it did in the lanes before.
            return state._replace(
                of=None, right_behind=(state.right_behind or loops) | loops
            )
        return state

    # Where the states are seen.

    def _observed_right(self, node: Node) -> bool:
        """Whether the store or atomic ``node`` does the right thing."""
        is_store = node.target is memory_ops.store
        if not is_store and node.target not in ATOMIC_OPS:
            return not (
                node.op == "call_function"
                and node.target not in _tracing_ops.__dict__.values()
                and is_impure_node(node)
                and any(map(self._has_shares, self._all((node.args, node.kwargs))))
            )
        _tensor, index, value, *rest = node.args
        states = [self._of(value), *self._all((index, rest, node.kwargs))]
        control = self._control(node.graph)
        if not any(map(self._has_shares, (*states, *control))):
            return True
        if is_store and self._is_overwritten(node):
            return True
        if (
            any(map(self._has_shares, (*states[1:], *control)))
            # (The lanes before the last one store at other places, or it does not store.)
            or _OWN in (*states[1:], *control)
            or self._names_lane(index)
        ):
            return False
        if not is_store:
            return (
                states[0].is_ is _Is.SHARE
                and _ATOMICS.get(node.target) == states[0].kind
                and not node.users
            )
        # Where only the last trip of a loop has the whole, it has to store, and where the
        # trips before did.
        loops = states[0].right_behind or frozenset()
        return (
            self._is_last(states[0])
            and self._fixed(index, loops - self._in_last_trip_alone(node.graph))
            and self._runs_in_last_trip(node.graph, loops)
        )

    def _is_overwritten(self, store: Node) -> bool:
        """Whether the tile's loop always stores at the place of ``store`` again behind it."""
        at = store
        while at.graph in self._calls:
            at, _ = self._calls[at.graph]
        place = self._place(store)
        return place is not None and any(
            at < node and self._place(node) == place
            for node in at.graph.nodes
            if node.target is memory_ops.store
        )

    @staticmethod
    def _place(store: Node) -> tuple[object, ...] | None:
        """The tensor and index of ``store``, None if the index has more than numbers and indices of loops."""
        tensor, index, *_ = store.args
        assert isinstance(tensor, torch.fx.Node)
        if tensor.target is not _tracing_ops._host_tensor:
            return None
        place: list[object] = [tensor.args[0]]
        for entry in cast("Sequence[object]", index):
            if isinstance(entry, torch.fx.Node):
                if entry.target is not _tracing_ops._get_symnode:
                    return None
                entry = entry.args[0]
            elif not isinstance(entry, int):
                return None
            place.append(entry)
        return tuple(place)

    def _is_in(self, graph: torch.fx.Graph, loops: Collection[torch.fx.Graph]) -> bool:
        while graph in self._calls:
            if graph in loops:
                return True
            graph = self._calls[graph][0].graph
        return False

    def _runs_in_last_trip(
        self, graph: torch.fx.Graph, loops: Collection[torch.fx.Graph]
    ) -> bool:
        """Whether the last trip of ``loops`` runs ``graph``, and as often as any other."""
        while self._is_in(graph, loops):
            call, child = self._calls[graph]
            if self._is_in(call.graph, loops):
                if call.target is _tracing_ops._while_loop:
                    return False
                if call.target is _tracing_ops._if:
                    if not self._fixed(call.args[0], loops) and (
                        self._passes_in_last_trip(call, loops)
                        is not (child == call.args[1])
                    ):
                        return False
                elif not self._fixed((*call.args[1:3], *call.args[4:]), loops):
                    return False
            graph = call.graph
        return True

    def _passes_in_last_trip(
        self, branch: Node, loops: Iterable[torch.fx.Graph]
    ) -> bool | None:
        """How the test of ``branch`` comes out in the last trip of ``loops``, as ``q == n - 1`` does, None if that's not known."""
        test = self._expression(branch.args[0])
        if test is None:
            return None
        last: dict[sympy.Symbol, sympy.Expr] = {}
        for loop in loops:
            last |= self._last_indices(loop)
        found = test.subs(last)
        return bool(found) if found in (sympy.true, sympy.false) else None

    def _in_last_trip_alone(self, graph: torch.fx.Graph) -> set[torch.fx.Graph]:
        """The loops that run ``graph`` in their last trip alone: in a branch on ``q == n - 1``."""
        found: set[torch.fx.Graph] = set()
        tests = []
        while graph in self._calls:
            call, child = self._calls[graph]
            if call.target is not _tracing_ops._if:
                info = self._graphs[child]
                last = self._last_indices(graph)
                # (``for q, r in hl.grid([3, 2])`` has several trips with the last ``q``.)
                tested = {
                    index
                    for index, end in last.items()
                    if any(
                        isinstance(test, sympy.Eq)
                        and {test.lhs, test.rhs} == {index, end}
                        for test in tests
                    )
                }
                if (
                    isinstance(info, ForLoopGraphInfo)
                    and len(tested) == len(info.block_ids) > 0
                ):
                    found.add(graph)
            elif child == call.args[1]:
                tests.append(self._expression(call.args[0]))
            graph = call.graph
        return found

    def _last_indices(self, loop: torch.fx.Graph) -> dict[sympy.Symbol, sympy.Expr]:
        """The indices of ``loop`` and what they are in its last trip."""
        call, child = self._calls[loop]
        info = self._graphs[child]
        if not isinstance(info, ForLoopGraphInfo):
            return {}
        begins, ends = (
            [self._expression(bound) for bound in cast("Sequence[object]", bounds)]
            for bounds in call.args[1:3]
        )
        steps = cast("Sequence[int | None]", call.args[4] if call.args[4:] else [])
        origins = HostFunction.current().expr_to_origin
        found: dict[sympy.Symbol, sympy.Expr] = {}
        for node in self._nodes:
            if node.target is _tracing_ops._get_symnode:
                index = self._expression(node)
                origin = origins[index].origin if index in origins else None
                # (An inner tile's ``begin`` grows by the tile's size.)
                if (
                    isinstance(index, sympy.Symbol)
                    and type(origin) is GridOrigin
                    and origin.block_id in info.block_ids
                ):
                    dim = info.block_ids.index(origin.block_id)
                    begin, end = begins[dim], ends[dim]
                    step = (steps[dim] if steps else None) or 1
                    if (
                        isinstance(begin, sympy.Expr)
                        and isinstance(end, sympy.Expr)
                        and step > 0
                    ):
                        trips = sympy.ceiling(
                            sympy.Mul(sympy.Add(end, -begin), sympy.Rational(1, step))
                        )
                        found[index] = sympy.Add(begin, sympy.Mul(trips, step), -step)
        return found

    @staticmethod
    def _expression(value: object) -> sympy.Basic | None:
        """``value``, of sizes, indices and numbers, as an expression, None for any other."""
        if isinstance(value, torch.fx.Node):
            value = value.meta.get("val")
        if isinstance(value, (torch.SymInt, torch.SymBool)):
            return _tracing_ops._val_to_sympy(value)
        return sympy.sympify(value) if isinstance(value, (bool, int)) else None

    def _handed_on_right(self) -> bool:
        """Whether the variables that leave the tile's loop are right in the last lane."""
        for node, output in self._outputs_of_inputs.items():
            state = self._of(output)
            if not self._has_shares(state):
                continue
            if state.is_ is _Is.CARRIED and state.of is node and state.factor != 1:
                return False
            if state.of is not node and not self._is_last(state):
                return False
        # A variable that only this loop makes: no input of its own stands for it.
        known = {id(output) for output in self._outputs_of_inputs.values()}
        return all(
            id(output) in known or not self._has_shares(self._of(output))
            for output in self._body_outputs()
        )

    def _control(self, graph: torch.fx.Graph) -> list[_State]:
        """The states that decide whether the nodes of ``graph`` run."""
        found: list[_State] = []
        while graph in self._calls:
            call, _ = self._calls[graph]
            found.append(self._test(call))
            graph = call.graph
        return found

    def _test(self, call: Node) -> _State:
        """The state of a branch's test, or of the bounds or condition of a loop."""
        if call.target is _tracing_ops._if:
            return self._of(call.args[0])
        if call.target is _tracing_ops._while_loop:
            states = self._all(self._output_values(cast("int", call.args[0])))
        else:
            states = self._all((*call.args[1:3], *call.args[4:]))
        if any(map(self._has_shares, states)):
            return _WRONG
        return _OWN if _OWN in states else _SAME

    # The states of values.

    def _of(self, value: object) -> _State:
        if isinstance(value, torch.fx.Node):
            return self._states.get(value, _SAME)
        if isinstance(value, (bool, int, float)):
            return _State(_Is.NUMBER, number=value)
        return _SAME

    def _all(self, values: object) -> list[_State]:
        nodes: list[Node] = []
        torch.fx.node.map_arg(cast("torch.fx.node.Argument", values), nodes.append)
        return [self._states[node] for node in nodes if node in self._states]

    def _has_shares(self, state: _State) -> bool:
        if state.is_ is _Is.CARRIED:
            return state.kind is not None or state.of in self._shared
        return state.is_ in (_Is.SHARE, _Is.LAST, _Is.WRONG)

    @staticmethod
    def _is_last(state: _State) -> bool:
        """Whether a value with shares is right in the last lane, in some trips."""
        return state.right_behind is not None and (
            state.is_ is _Is.CARRIED or state.of is None
        )

    def _joined(self, old: _State | None, new: _State | None) -> _State | None:
        """The state of a value that is the one or the other, by a branch or a trip."""
        if old is None or new is None or old == new:
            return old if new is None else new
        if old.is_ is new.is_ is _Is.CARRIED:
            if (old.of, old.factor) == (new.of, new.factor) and (
                old.kind == new.kind or None in (old.kind, new.kind)
            ):
                return old._replace(kind=old.kind or new.kind, right_behind=None)
            if not self._has_shares(old) and not self._has_shares(new):
                return _SAME
        for a, b in ((old, new), (new, old)):
            if b.is_ is _Is.WRONG:
                return b
            if b.right_behind is not None:
                # What was in a variable, if neither side gives the value a new one.
                kept = {s.of for s in (a, b) if s.is_ is _Is.LAST} - {None}
                if a == _State(_Is.CARRIED, None, a.of):
                    kept.add(a.of)
                elif a.right_behind is None and a.is_ not in _PLAIN:
                    continue
                if len(kept) > 1:
                    return _WRONG
                return self._last_of(a, b)._replace(of=kept.pop() if kept else None)
            if a.is_ in _PLAIN and b.is_ in _PLAIN:
                return _SAME
            if b.is_ is _Is.SHARE and a.is_ in _PLAIN:
                return b if self._is_neutral(a, b.kind) else _WRONG
            if a.is_ is _Is.OWN and b.is_ in _PLAIN:
                return a
            if not self._has_shares(a) and not self._has_shares(b):
                # A variable that the loop leaves as it is, or gives a value without one.
                return _OWN if _OWN in (a, b) else _SAME
        return _WRONG

    @staticmethod
    def _last_of(*states: _State) -> _State:
        """The state of a value from ``states``, each right in the last lane or plain."""
        loops = [s.right_behind for s in states if s.right_behind is not None]
        return _LAST._replace(right_behind=frozenset().union(*loops))

    @staticmethod
    def _is_neutral(state: _State, kind: str | None) -> bool:
        """Whether joining ``state`` in each lane is as good as once."""
        return kind in _IDEMPOTENT or (
            state.is_ is _Is.NUMBER
            and kind in _NEUTRAL
            and state.number == _NEUTRAL[kind]
        )

    def _join(self, kind: str, first: _State, second: _State) -> _State | None:
        """The state of two values that an operation joins as the reduction does, None if neither is a share of ``kind`` or a variable with one."""
        for a, b in ((first, second), (second, first)):
            if (
                b.is_ is _Is.CARRIED
                and b.kind == kind in _IDEMPOTENT
                and b.factor == 1
                and self._is_last(b)
                and a.is_ is _Is.CARRIED
                and a.of is not b.of
            ):
                # ``best = torch.maximum(best, most)``: ``most`` grows from lane to lane.
                b = _State(_Is.SHARE, kind)
            if b.is_ is _Is.SHARE and b.kind == kind:
                if a.is_ is _Is.SHARE and a.kind == kind:
                    return b
                if a.is_ is _Is.CARRIED and a.kind in (None, kind):
                    return a._replace(kind=kind, right_behind=None)
                if a.is_ in _PLAIN and self._is_neutral(a, kind):
                    return b
            if a.is_ is _Is.CARRIED and a.kind in (None, kind) and b.is_ in _PLAIN:
                if self._is_neutral(b, kind):
                    return a._replace(kind=kind)
        return None

    def _state(self, node: Node) -> _State | None:
        """The state of ``node`` by those of its operands, None before they are known."""
        if node.op == "output":
            return _SAME
        if node.op == "placeholder":
            return self._input(node)
        if node.op != "call_function":
            return _SAME
        target = node.target
        if target is _tracing_ops._get_symnode:
            return _OWN if self._names_lane(node) else _SAME
        if target in (_tracing_ops._host_tensor, _tracing_ops._constant_tensor):
            return _SAME
        if target in FULL or target is _aten.scalar_tensor.default:
            value = node.args[0 if target is _aten.scalar_tensor.default else 1]
            return self._of(value)
        if control_flow_child_graph_ids(node):
            return _SAME
        operands = [
            argument
            for argument in node.all_input_nodes
            if argument not in self._states
        ]
        if operands and target is not _tracing_ops._phi:
            return None
        if target is _tracing_ops._phi:
            return self._merged(node)
        source = node.args[0] if node.args else None
        if target is operator.getitem and isinstance(source, torch.fx.Node):
            if control_flow_child_graph_ids(source):
                return self._result(source, cast("int", node.args[1]))
            return self._of(source)
        states = self._all((node.args, node.kwargs))
        if target in _LEAVES and len(node.args) == 2:
            first, second = map(self._of, node.args)
            if second.is_ is _Is.NUMBER:
                if second.number == _LEAVES[target]:
                    return first
                if (scaled := self._scaled(target, first, second.number)) is not None:
                    return scaled
        if not any(map(self._has_shares, states)):
            return self._without_shares(node, states)
        if target in SAME_VALUE or target in RESHAPES:
            return self._of(source)
        if target is view_ops.subscript:
            rest = self._all(node.args[1:])
            if not any(map(self._has_shares, rest)):
                return self._of(source)
        return self._operation(node, states) or self._computed(node, states)

    @staticmethod
    def _scaled(target: object, state: _State, number: object) -> _State | None:
        """The state of ``acc * number`` or ``acc / number``, None for any other."""
        if (
            state.is_ is not _Is.CARRIED
            or state.kind not in (None, "sum")
            or target not in _MUL | _DIV
            or not isinstance(number, (int, float))
            or number == 0
        ):
            return None
        factor = state.factor * number if target in _MUL else state.factor / number
        return state._replace(factor=factor)

    def _without_shares(self, node: Node, states: Sequence[_State]) -> _State:
        if (kind := self._reduces(node)) is not None:
            if self._in_loop[node.graph]:
                return _State(_Is.SHARE, kind) if kind in _JOINS else _WRONG
            return _SAME
        if len(node.args) == 2 and not node.kwargs:
            for kind, joins in _JOINS.items():
                if node.target in joins:
                    for a, b in itertools.permutations(map(self._of, node.args)):
                        if a.is_ is _Is.CARRIED and self._is_neutral(b, kind):
                            return a if b.is_ in _PLAIN else _OWN
        if node.target in SAME_VALUE or node.target in RESHAPES:
            state = self._of(node.args[0])
            if state.is_ is not _Is.OWN or self._names_lane(node.meta.get("val")):
                return state
        if node.target is memory_ops.load:
            if (state := self._loaded(node)) is not None:
                return state
            if self._names_lane(node.args[1]):
                return _OWN
        return _OWN if _OWN in states else _SAME

    def _loaded(self, load: Node) -> _State | None:
        """The state of a load that may see what a store or atomic of the tile's loop makes of shares, None for any other.

        Behind a store for the whole tile the last lane loads the whole.  Ahead of it, each
        lane loads what the one before has stored, where the program loads what was there."""
        state = None
        for node in self._nodes:
            if (
                node.target is memory_ops.store or node.target in ATOMIC_OPS
            ) and self._has_shares(self._of(node.args[2])):
                tensor = cast("Node", node.args[0]).meta.get("val")
                if isinstance(tensor, torch.Tensor) and loads_none_of([tensor], load):
                    continue
                if (
                    node.target is not memory_ops.store
                    or not self._is_last(self._of(node.args[2]))
                    or node.graph is not load.graph
                    or node.graph in self._calls
                    or load < node
                ):
                    return _WRONG
                state = _LAST
        return state

    def _operation(self, node: Node, states: Sequence[_State]) -> _State | None:
        """The state of an operation that leaves a share one, None for any other."""
        target = node.target
        first = self._of(node.args[0]) if node.args else _SAME
        if target is _CAST:
            return self._cast(node, first)
        if isinstance(node.meta.get("lowering"), ReductionLowering):
            # A reduction over another dim of shares.
            kind = cast("ReductionLowering", node.meta["lowering"]).reduction_type
            fits = first.is_ is _Is.SHARE and first.kind == kind
            return first if fits and self._reduces(node) is None else None
        if target is _aten.mean.dim:
            (state,) = states
            return state if state == _State(_Is.SHARE, "sum") else None
        if target is _aten.where.self:
            return self._selected(node)
        alpha = node.kwargs.get("alpha", 1)
        if set(node.kwargs) - {"alpha"} or self._of(alpha).is_ not in _PLAIN:
            return None
        if len(node.args) == 1:
            if target is _aten.neg.default and first.kind == "sum":
                return first if first.is_ is _Is.SHARE else None
            if target is _aten.logical_not.default and first.is_ is _Is.SHARE:
                other = {"any": "all", "all": "any"}.get(cast("str", first.kind))
                return first._replace(kind=other) if other else None
            return None
        if len(node.args) > 2 and target not in _INCREASING:
            return None
        second = self._of(node.args[1])
        for kind, joins in _JOINS.items():
            if target in joins and (joined := self._join(kind, first, second)):
                # ``torch.add(share, acc, alpha=2)`` scales what the variable had.
                return joined if alpha == 1 or second.is_ is _Is.SHARE else None
        if target in _SUB and second == _State(_Is.SHARE, "sum"):
            return self._join("sum", first, second)
        if first.is_ is not _Is.SHARE and target in _MUL:
            first, second = second, first
        others = [self._of(argument) for argument in node.args]
        others.remove(first)
        if first.is_ is not _Is.SHARE or any(s.is_ not in _PLAIN for s in others):
            return None
        if first.kind == "sum" and target in _MUL | _DIV:
            return first
        if first.kind in ("max", "min"):
            if target in _INCREASING | _ADD | _SUB:
                return first
            number = second.number if second.is_ is _Is.NUMBER else None
            if target in _MUL | _DIV and isinstance(number, (int, float)):
                return first if number > 0 else None
            tests = _GREATER if first.kind == "max" else _LESS
            if target in tests:  # (one of the lanes passes)
                return _State(_Is.SHARE, "any")
        return None

    def _computed(self, node: Node, states: Sequence[_State]) -> _State:
        """The state of any other operation: the last lane has it right if all that it reads is complete there."""
        read = list(filter(self._has_shares, map(self._of, node.all_input_nodes)))
        if self._reduces(node) is not None:
            return _WRONG
        if not all(map(self._is_last, read)):
            return _WRONG
        return self._last_of(*read)

    @staticmethod
    def _cast(node: Node, state: _State) -> _State | None:
        source = cast("Node", node.args[0]).meta["val"].dtype
        to = node.meta["val"].dtype
        if state.is_ not in (_Is.SHARE, _Is.CARRIED) or source == to:
            return state
        if state.kind in ("any", "all"):
            # As numbers, 0 and 1.
            other = "max" if state.kind == "any" else "min"
            return state._replace(kind=other) if state.is_ is _Is.SHARE else None
        if state.kind in ("max", "min"):
            return state if to != torch.bool else None
        # (A sum of rounded shares is no rounded sum, and one of bools has no carry.)
        fits = source.is_floating_point == to.is_floating_point and to != torch.bool
        return state if fits else None

    def _selected(self, node: Node) -> _State | None:
        """``torch.where``."""
        test, yes, no = node.args
        if (found := self._larger(test, yes, no)) is not None:
            return found
        if self._of(test).is_ not in _PLAIN:
            return None
        found = self._joined(self._of(yes), self._of(no))
        return found if found != _WRONG else None

    def _larger(self, test: object, yes: object, no: object) -> _State | None:
        """The state of ``yes if test else no`` where that is the larger or smaller one of the two: ``b if b > a else a``."""
        if not isinstance(test, torch.fx.Node) or not (
            test.target in _GREATER or test.target in _LESS
        ):
            return None
        pair = [self._origin(argument) for argument in test.args[:2]]
        sides = [self._origin(yes), self._origin(no)]
        if sides != pair and sides != pair[::-1]:
            return None
        kind = "max" if (test.target in _GREATER) == (sides == pair) else "min"
        return self._join(kind, self._of(yes), self._of(no))

    def _origin(self, value: object) -> object:
        """The node whose value ``value`` is, through new names and the inputs of branches."""
        while isinstance(value, torch.fx.Node):
            if value.target is _tracing_ops._new_var:
                value = value.args[0]
            elif (
                value.op == "placeholder"
                and value.graph in self._calls
                and self._calls[value.graph][0].target is _tracing_ops._if
            ):
                value = self._outer(value)
            else:
                break
        return value

    def _merged(self, phi: Node) -> _State | None:
        unknown = [
            argument
            for argument in phi.args
            if isinstance(argument, torch.fx.Node) and argument not in self._states
        ]
        if (sides := self._sides(phi)) is not None:
            if unknown:
                return None
            call, yes, no = sides
            if (found := self._larger(call.args[0], yes, no)) is not None:
                return found
            if (found := self._of_last_trip(call, yes, no)) is not None:
                return found
        found = None
        for argument in phi.args:
            if argument not in unknown:
                found = self._joined(found, self._of(argument))
        return found

    def _of_last_trip(self, branch: Node, yes: object, no: object) -> _State | None:
        """The state of ``yes`` or ``no``, whichever a test like ``q == n - 1`` takes in the last trip, None without such a test."""
        loops = set()
        graph = branch.graph
        while graph in self._calls:
            loops.add(graph)
            graph = self._calls[graph][0].graph
        passes = self._passes_in_last_trip(branch, loops)
        if passes is None or self._fixed(branch.args[0], loops):
            return None
        taken, left = map(self._of, (yes, no) if passes else (no, yes))
        if not self._has_shares(left) or not (
            taken.is_ in _PLAIN or self._is_last(taken)
        ):
            return None
        return _LAST._replace(
            right_behind=frozenset(taken.right_behind or ()).union(
                loop for loop in loops if not self._fixed(branch.args[0], [loop])
            )
        )

    def _sides(self, phi: Node) -> tuple[Node, object, object] | None:
        """The branch whose two results ``phi`` merges, with what each side leaves."""
        sides: dict[bool, object] = {}
        call = None
        for value in phi.args:
            if (
                not isinstance(value, torch.fx.Node)
                or value.target is not operator.getitem
            ):
                return None
            call = cast("Node", value.args[0])
            if call.target is not _tracing_ops._if:
                return None
            info = self._graphs[cast("int", call.args[1])]
            assert isinstance(info, IfGraphInfo) and info.branches_outputs is not None
            index = cast("int", value.args[1])
            sides[index < len(info.branches_outputs)] = self._result_of(call, index)
        if call is None or len(sides) != 2:
            return None
        return call, sides[True], sides[False]

    def _result(self, call: Node, index: int) -> _State | None:
        """The state of result ``index`` of a branch or loop."""
        test = self._test(call)
        value = self._result_of(call, index)
        state = self._states.get(value) if isinstance(value, torch.fx.Node) else _SAME
        if state is None:
            return None
        if self._has_shares(test):
            return _WRONG  # (``_merged`` looks at both sides before.)
        if test.is_ is _Is.OWN:
            return _WRONG if self._has_shares(state) else _OWN
        if state.right_behind and call.target is not _tracing_ops._if:
            # Behind a loop there's the value of its last trip.
            body = self._graphs[self._body(call)].graph
            return state._replace(right_behind=state.right_behind - {body})
        return state

    @staticmethod
    def _runs_once(call: Node) -> bool:
        """Whether ``call`` is a loop of one trip, as one over a dim of size one is."""
        if call.target is not _tracing_ops._for_loop:
            return False
        begins, ends = (cast("Sequence[object]", bound) for bound in call.args[1:3])
        return all(
            isinstance(begin, int) and isinstance(end, int) and end - begin == 1
            for begin, end in zip(begins, ends, strict=True)
        )

    @staticmethod
    def _body(call: Node) -> int:
        """The id of the graph that the loop ``call`` runs in each trip."""
        return cast(
            "int", call.args[1 if call.target is _tracing_ops._while_loop else 0]
        )

    def _result_of(self, call: Node, index: int) -> object:
        if call.target is not _tracing_ops._if:
            return self._output_values(self._body(call))[index]
        info = self._graphs[cast("int", call.args[1])]
        assert isinstance(info, IfGraphInfo)
        source = info.result_source(call, index)
        if isinstance(source, tuple):
            return self._output_values(source[0])[source[1]]
        return source

    def _input(self, node: Node) -> _State | None:
        if node.graph not in self._calls:
            return _State(_Is.CARRIED, None, node)
        call, _ = self._calls[node.graph]
        outer = self._outer(node)
        state = (
            self._states.get(outer)
            if isinstance(outer, torch.fx.Node)
            else self._of(outer)
        )
        if call.target is _tracing_ops._if:
            return state
        if self._runs_once(call):
            return state
        for value in self._updates(call, outer):
            if isinstance(value, torch.fx.Node):
                state = self._joined(state, self._states.get(value))
        if state is not None and node.graph in (state.right_behind or ()):
            # ``b = b + acc ** 2``: what the trip before made of a part.
            return _WRONG
        return state

    # The graphs.

    def _reduces(self, node: Node) -> str | None:
        """The type of the reduction over the tile's elements that ``node`` is, if any."""
        lowering = node.meta.get("lowering")
        if isinstance(lowering, ReductionLowering):
            block = self._env.canonical_block_id(lowering.block_index)
            return lowering.reduction_type if block == self._block_id else None
        if node.target in MATMUL_TARGETS and self._names_lane(shared_size(node)):
            return "sum"
        if node.target is _reduce:
            return "hl.reduce"
        return None

    def _names_lane(self, value: object) -> bool:
        """Whether ``value`` has the elements of the tile, or its size, in it."""
        found: list[object] = []
        if isinstance(value, torch.Tensor):
            found += value.shape
        elif isinstance(value, slice):
            found += [value.start, value.stop, value.step]
        elif isinstance(value, (list, tuple)):
            return any(map(self._names_lane, value))
        elif isinstance(value, torch.fx.Node):
            return (
                value.target is _tracing_ops._get_symnode or value.op == "call_function"
            ) and (self._names_lane(value.meta.get("val")))
        elif isinstance(value, (torch.SymInt, sympy.Expr)):
            found.append(value)
        blocks = (self._env.resolve_block_id(item) for item in found)
        return any(
            block is not None and self._env.canonical_block_id(block) == self._block_id
            for block in blocks
        )

    def _fixed(self, value: object, loops: Collection[torch.fx.Graph]) -> bool:
        """Whether ``value`` is the same in all trips of ``loops``."""
        nodes: list[Node] = []
        torch.fx.node.map_arg(cast("torch.fx.node.Argument", value), nodes.append)
        return all(
            not self._is_in(node.graph, loops) or self._is_fixed(node, loops)
            for node in nodes
        )

    def _is_fixed(self, node: Node, loops: Collection[torch.fx.Graph]) -> bool:
        if node.target is _tracing_ops._get_symnode:
            blocks = {
                self._env.canonical_block_id(block)
                for graph, (_, child) in self._calls.items()
                if graph in loops
                and isinstance(info := self._graphs[child], ForLoopGraphInfo)
                for block in info.block_ids
            }
            block = self._env.resolve_block_id(node.meta["val"])
            return block is not None and (
                self._env.canonical_block_id(block) not in blocks
            )
        if node.op == "placeholder":
            call, _ = self._calls[node.graph]
            outer = self._outer(node)
            is_kept = call.target is _tracing_ops._if or not self._updates(call, outer)
            return is_kept and self._fixed(outer, loops)
        if node.target is memory_ops.load and not self._is_written(node):
            return self._fixed(node.args, loops)
        return (
            is_elementwise(node.target)
            or node.target in SAME_VALUE | RESHAPES | FULL
            or node.target in (_CAST, _tracing_ops._host_tensor, view_ops.subscript)
        ) and self._fixed((node.args, node.kwargs), loops)

    def _is_written(self, load: Node) -> bool:
        """Whether the tile's loop may write what ``load`` loads."""
        for node in self._nodes:
            if node.target is memory_ops.store or node.target in ATOMIC_OPS:
                tensor = cast("Node", node.args[0]).meta.get("val")
                if not (
                    isinstance(tensor, torch.Tensor) and loads_none_of([tensor], load)
                ):
                    return True
        return False

    def _output_values(self, graph_id: int) -> Sequence[object]:
        (output,) = self._graphs[graph_id].graph.find_nodes(op="output")
        values = output.args[0]
        return values if isinstance(values, (list, tuple)) else ()

    def _body_outputs(self) -> Iterable[object]:
        """The results of the tile's loop that something reads."""
        if isinstance(self._graphs[self._loop], RootGraphInfo):
            return []
        calls = [
            node
            for info in self._graphs.values()
            for node in info.graph.nodes
            if self._loop in control_flow_child_graph_ids(node)
        ]
        values = self._output_values(self._loop)
        return [
            values[cast("int", user.args[1])]
            for call in calls
            for user in call.users
            if user.target is operator.getitem and any(phi.users for phi in user.users)
        ]

    def _find_outputs(self) -> dict[Node, object]:
        """What the body of the tile's loop makes of each of its inputs."""
        found: dict[Node, object] = {}
        for info in self._graphs.values():
            for call in info.graph.nodes:
                if self._loop not in control_flow_child_graph_ids(call):
                    continue
                inputs = self._graphs[self._loop].graph.find_nodes(op="placeholder")
                slot = 2 if call.target is _tracing_ops._while_loop else 3
                outers = cast("Sequence[object]", call.args[slot])
                for node, outer in zip(inputs, outers, strict=True):
                    for value in self._updates(call, outer):
                        found[node] = value
        return found

    def _updates(self, call: Node, initial: object) -> list[object]:
        """What the trips of the loop ``call`` make of ``initial``, a value from ahead of it."""
        values = self._output_values(self._body(call))
        return [
            values[cast("int", user.args[1])]
            for user in call.users
            if user.target is operator.getitem
            and any(
                phi.target is _tracing_ops._phi and phi.args[0] is initial
                for phi in user.users
            )
        ]

    def _same_as(
        self, value: object
    ) -> Iterator[tuple[Node, frozenset[torch.fx.Graph]]]:
        """``value`` and the values that it is another name of, or that the last trip of a serial loop leaves, with the loops in whose last trip they are it."""
        loops: frozenset[torch.fx.Graph] = frozenset()
        while isinstance(value, torch.fx.Node):
            yield value, loops
            if value.target is _tracing_ops._new_var:
                value = value.args[0]
            elif value.target is _tracing_ops._phi:
                result = value.args[1]
                if not (
                    isinstance(result, torch.fx.Node)
                    and result.target is operator.getitem
                ):
                    return
                call = cast("Node", result.args[0])
                if call.target is _tracing_ops._if:
                    return
                yield result, loops
                if not self._runs_once(call):
                    loops |= {self._graphs[self._body(call)].graph}
                value = self._result_of(call, cast("int", result.args[1]))
            else:
                return

    def _outer(self, node: Node) -> object:
        """What is handed over for ``node``, an input of a graph in the tile's loop."""
        call, graph_id = self._calls[node.graph]
        position = list(node.graph.find_nodes(op="placeholder")).index(node)
        if call.target is _tracing_ops._while_loop:
            slot = 2
        elif call.target is _tracing_ops._if and graph_id == call.args[2]:
            slot = 4
        else:
            slot = 3
        return cast("Sequence[object]", call.args[slot])[position]

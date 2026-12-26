"""Which registers of a compiled kernel's PTX a path may read before it has
set them.

LLVM leaves a register unset where the source has no value for it: ahead of a
loop whose first pass reads a register array and drops what it read, or behind
an ``if`` that loads a name in some passes only. The PTX is right, but ptxas
13.4 can assemble a wrong program from it. Where such a register is copied into
the next pass of a loop, it may run the copy under a predicate register that it
has reused by then, and the pass reads a stale value:

    @P0 LDG.E.SYS R12, [R4] ;          // the load of some passes
    ISETP.NE.AND P0, PT, R9, RZ, PT ;  // P0 holds another condition now
    @P0 R2UR UR8, R12 ;                // the copy of every pass

A kernel that sets each register on every path cannot run into this. The check
needs no device: it reads the PTX of an offline compile
(``cute_offline.compile_offline``).

The control flow is ``cute_ptx_waits``'s, which refuses what it has no edges
for; an instruction that the lists below do not know is refused as well. Every
conditional branch is taken both ways, a superset of the feasible paths.
"""

from __future__ import annotations

from itertools import chain
import re
from typing import TYPE_CHECKING

from .cute_ptx_waits import _BRANCH
from .cute_ptx_waits import _blocks
from .cute_ptx_waits import _lines

if TYPE_CHECKING:
    from collections.abc import Iterator

# The registers that the compiler declares, ``.reg .b32 %r<96>;``. The digits
# of ``%clock64`` or ``%envreg3`` are part of a special register's name.
_DECLARED = re.compile(r"\.reg\s+\.\w+\s+(%[a-z]+)<\d+>;")
_REGISTER = re.compile(r"(%[a-z]+)\d+")
# One such register by itself, ``.reg .b32 %r1;``: the kernel's or a scope's.
_DECLARED_ALONE = re.compile(r"\.reg\s+\.\w+\s[^;<]*%[a-z]+\d+\s*[,;]")
_GUARD = re.compile(r"@!?([\w$%]+)\s+(.*)", re.DOTALL)
# The instructions whose first operand is the result, and those without one,
# whose operands are all read. The variants of one opcode can differ:
# ``bar.red.popc.u32 %r1, 0, %p1`` sets ``%r1``, ``bar.warp.sync %r1`` reads it.
_RESULT = re.compile(
    r"(?:abs|activemask|addc?|and|atom|bar(?:rier)?(?:\.cta)?\.red|bfe|bfi|bfind"
    r"|bmsk|brev|clz|cnot|copysign|cos|createpolicy|cvta?|div|dp[24]a|ex2|fma|fns"
    r"|isspacep|ldu?|lg2|lop3|mad24|madc?|match|max|mbarrier\.(?:arrive|pending_count)"
    r"|mbarrier\.(?:test|try)_wait|min|mma|mov|mul|mul24|neg|not|or|popc|prmt|rcp"
    r"|redux|rem|rsqrt|sad|selp|setp?|shf|shfl|shl|shr|sin|slct|sqrt|subc?|szext"
    r"|tanh|tcgen05\.ld|testp|vote|xor)\b"
)
_NO_RESULT = re.compile(
    r"(?:bar(?:rier)?(?:\.cta)?\.(?:arrive|sync)|bar\.warp\.sync|cp|fence"
    r"|griddepcontrol|mbarrier\.(?:complete_tx|expect_tx|init|inval)|membar"
    r"|nanosleep|prefetchu?|red|ret|setmaxnreg|st"
    r"|tcgen05\.(?:alloc|commit|cp|dealloc|mma|st)|trap)\b"
)


def _statements(line: str) -> Iterator[str]:
    """The instructions of the PTX line ``line``. Inline assembly puts several
    on one, in a scope with registers of its own:

        { .reg .pred p; setp.ne.b32 p, %r1, 0; @p mov.b32 %r2, 0; }

    A statement starts with a guard, a mnemonic or a directive, so a brace
    ahead of one is the scope's."""
    for part in line.split(";"):
        text = part.lstrip(" \t{}").rstrip()
        if text and not text.startswith("."):
            yield text


def _operands(text: str) -> tuple[str, str]:
    """The operands of the instruction ``text`` that it writes, and those that
    it reads. An instruction that is in neither list above is refused."""
    if _NO_RESULT.match(text):
        return "", text
    assert _RESULT.match(text), f"unsupported instruction: {text}"
    # The result is one register, several in braces (``ld.global.v4``) or two
    # predicates (``setp ... %p1|%p2``).
    operands = text.split(None, 1)[1]
    end = operands.find("}") if operands.startswith("{") else operands.find(",")
    return (operands, "") if end < 0 else (operands[:end], operands[end:])


def _body(lines: list[str]) -> int:
    """Where the body of the PTX module's kernel entry starts: the line behind
    its opening brace. ``cute_ptx_waits._entry`` also names the parameters,
    which it knows as ``.param .u64 kernel_param_0`` and not as the structs of
    an offline compile, ``.param .align 8 .b8 kernel_param_0[8]``."""
    entry = max(
        index
        for index, line in enumerate(lines)
        if line.startswith((".visible .entry", ".entry"))
    )
    return next(i for i in range(entry, len(lines)) if lines[i].strip() == "{") + 1


def registers_read_unset(ptx: str) -> set[str]:
    """The registers that some path of the PTX module's kernel entry reads
    without having set them. A write under a predicate may not happen, so it
    sets nothing for the statements behind it."""
    lines = _lines(ptx)
    body = _body(lines)
    declared = set(_DECLARED.findall("\n".join(lines[body:])))
    alone = [line.strip() for line in lines[body:] if _DECLARED_ALONE.search(line)]
    assert not alone, f"unsupported declaration: {alone[0]}"

    def registers(text: str) -> set[str]:
        return {
            match.group()
            for match in _REGISTER.finditer(text)
            if match.group(1) in declared
        }

    blocks, where = _blocks(lines, body)
    exposed: list[set[str]] = []
    settled: list[set[str]] = []
    follow: list[set[int]] = []
    for index, (_label, block) in enumerate(blocks):
        early: set[str] = set()
        written: set[str] = set()
        targets: set[int] = set()
        falls = True
        for text in chain.from_iterable(map(_statements, block)):
            branch = _BRANCH.match(f"{text};")
            if branch:
                early |= registers(branch.group(2) or "") - written
                targets.add(where[branch.group(3)])
                falls = branch.group(2) is not None
                break
            guard = _GUARD.match(text)
            results, sources = _operands(guard.group(2) if guard else text)
            if guard:
                sources = f"{guard.group(1)} {sources}"
            early |= registers(sources) - written
            if guard:
                continue
            written |= registers(results)
            if text.startswith(("ret", "trap")):
                falls = False
                break
        if falls and index + 1 < len(blocks):
            targets.add(index + 1)
        exposed.append(early)
        settled.append(written)
        follow.append(targets)
    # What a block needs from ahead of it: its own early reads, and what the
    # blocks behind it need and it does not set.
    needed = [set(early) for early in exposed]
    changed = True
    while changed:
        changed = False
        for index in reversed(range(len(blocks))):
            behind = set().union(*(needed[target] for target in follow[index]))
            wanted = exposed[index] | (behind - settled[index])
            if wanted != needed[index]:
                needed[index] = wanted
                changed = True
    return needed[0]

"""Prototype: the PTX of a CuTe kernel reads each component of %tid and %ctaid once, at the entry of the kernel.

A hook of the CuTe DSL's (trace_finalize_hooks) rewrites the traced module before the DSL hashes and compiles it."""
import re

from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm

_SREG = re.compile(r"nvvm\.read\.ptx\.sreg\.(tid|ctaid)\.([xyz])")
_HOW = "bits"
_LIMIT = {"tid.x": 1024, "tid.y": 1024, "tid.z": 64, "ctaid.x": 2**31, "ctaid.y": 2**16, "ctaid.z": 2**16}


def _ops(root, name):
    found = []

    def visit(op):
        op = getattr(op, "operation", op)
        if re.fullmatch(name, op.name):
            found.append(op)
        return ir.WalkResult.ADVANCE

    root.operation.walk(visit)
    return found


def _constant(value):
    op = value.owner
    op = getattr(op, "operation", op)
    if getattr(op, "name", None) == "arith.constant":
        return int(ir.IntegerAttr(op.attributes["value"]).value)
    return None


def _blocks(module):
    """The block of each kernel, where every launch of it names the same constant one."""
    blocks = {}
    for launch in _ops(module, r"cuda\.launch_ex"):
        create = getattr(launch.operands[0].owner, "operation", launch.operands[0].owner)
        symbol = next(m[1] for a in launch.attributes if (m := re.search(r"@([\w.$]+)$", str(launch.attributes[a] if isinstance(a, str) else a.attr))))
        assert create.name == "cuda.launch_cfg.create", create.name
        block = tuple(_constant(create.operands[k]) for k in range(3))
        blocks[symbol] = block if blocks.get(symbol, block) == block else (None,) * 3
    return blocks


def _parent(op, names):
    while (op := getattr(op.parent, "operation", op.parent)) is not None:
        if op.name in names:
            return op
    return None


def read_indices_once(dsl, module, name):
    blocks, entry = _blocks(module), {}
    for op in _ops(module, _SREG.pattern):
        if not list(op.results[0].uses):
            op.erase()
            continue
        function = _parent(op, ("cuda.kernel", "cuda.func", "gpu.func", "func.func", "llvm.func"))
        symbol = ir.StringAttr(function.attributes["sym_name"]).value
        entry.setdefault(symbol, (function.regions[0].blocks[0], {}))
        start, values = entry[symbol]
        register = ".".join(_SREG.fullmatch(op.name).groups())
        if register not in values:
            limit = _LIMIT[register]
            if register.startswith("tid") and (extent := blocks.get(symbol, (None,) * 3)["xyz".index(register[-1])]) is not None:
                limit = extent
            i32, first = ir.IntegerType.get_signless(32), ir.InsertionPoint.at_block_begin(start)
            with first, op.location:
                if limit == 1:
                    values[register] = llvm.mlir_constant(ir.IntegerAttr.get(i32, 0))
                else:
                    value = llvm.inline_asm(i32, [], f"mov.u32 $0, %{register};", "=r", has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)
                    mask = (1 << (limit - 1).bit_length()) - 1
                    if _HOW == "mask":
                        value = llvm.and_(value, llvm.mlir_constant(ir.IntegerAttr.get(i32, mask)))
                    elif _HOW == "bits":
                        high = llvm.and_(value, llvm.mlir_constant(ir.IntegerAttr.get(i32, ~mask if mask < 2**31 else 0)))
                        llvm.intr_assume(llvm.icmp(llvm.ICmpPredicate.eq, high, llvm.mlir_constant(ir.IntegerAttr.get(i32, 0))), [], [])
                    if (limit <= mask or _HOW == "bits") and register.startswith("tid"):
                        llvm.intr_assume(llvm.icmp(llvm.ICmpPredicate.ult, value, llvm.mlir_constant(ir.IntegerAttr.get(i32, limit))), [], [])
                    values[register] = value
        op.results[0].replace_all_uses_with(values[register])
        op.erase()

"""Prototype: the CuTe DSL reads %tid and %ctaid once, at the entry of the kernel, through inline asm that libNVVM cannot repeat."""
import threading
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm, nvvm

state = threading.local()
REGS = {f"{n}_{d}": f"%{n}.{d}" for n in ("tid", "ctaid") for d in "xyz"}
_own = {k: getattr(nvvm, f"read_ptx_sreg_{k}") for k in REGS}
FUNCS = ("gpu.func", "func.func", "llvm.func", "cuda.kernel", "cuda.func")
# Architectural limits. libNVVM drops a later check of the index where it is told "index < %ntid" instead (seen with ptxas 13.4.59's libNVVM).
LIMIT = {"tid_x": 1024, "tid_y": 1024, "tid_z": 64, "ctaid_x": 0x7FFFFFFF, "ctaid_y": 0xFFFF, "ctaid_z": 0xFFFF}

def _next(block, op):
    ops = list(block.operations); k = next(i for i, o in enumerate(ops) if getattr(o, "operation", o) == getattr(op, "operation", op)); return ops[k + 1]

def _entry(ip):
    op = (ip or ir.InsertionPoint.current).block.owner
    names = []
    while op is not None:
        op = getattr(op, "operation", op); names.append(op.name)
        if op.name in FUNCS or op.name.endswith(".func"): break
        op = op.parent
    else: raise RuntimeError(f"no function around the read: {names}")
    return op.regions[0].blocks[0]

def _make(key):
    def read(res, *, range=None, loc=None, ip=None):
        if not getattr(state, "on", False) or not globals().get("_FORCE", True): return _own[key](res, range=range, loc=loc, ip=ip)
        block = _entry(ip); text = f"mov.u32 $0, {REGS[key]};"
        for op in block.operations:
            op = getattr(op, "operation", op)
            if op.name not in ("llvm.inline_asm", "llvm.intr.assume", "llvm.icmp", "llvm.mlir.constant"): break
            if op.name == "llvm.inline_asm" and str(op.attributes["asm_string"]) == f'"{text}"': return op.results[0]
        at = ir.InsertionPoint.at_block_begin(block)
        value = llvm.inline_asm(res, [], text, "=r", has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=at)
        after = ir.InsertionPoint(_next(block, value.owner))
        bound = llvm.mlir_constant(ir.IntegerAttr.get(res, LIMIT[key]), loc=loc, ip=after)
        llvm.intr_assume(llvm.icmp(llvm.ICmpPredicate.ult, value, bound, loc=loc, ip=after), [], [], loc=loc, ip=after)
        return value
    return read

def install():
    for k in REGS: setattr(nvvm, f"read_ptx_sreg_{k}", _make(k))

install()

"""Static memory analysis of a bufferized module (after one-shot-bufferize).

  activations: every memref.alloc in @main (heap buffers = SRAM on an MCU)
  weights:     memref.global constant (read-only data = flash on an MCU)
  io:          @main's memref arguments (input image + output logits)

Two peaks:
  as_compiled: replay alloc/dealloc in program order (where the dealloc pipeline put the frees)
  liveness:    same op order, but each buffer freed right after its last use (lower bound
               without reordering ops or reusing buffers)
"""
from typing import Dict

from torch_mlir import ir

_BYTES = {"f64": 8, "f32": 4, "f16": 2, "bf16": 2, "i64": 8, "i32": 4, "i16": 2, "i8": 1, "i1": 1}
_VIEWS = {"memref.subview", "memref.expand_shape", "memref.collapse_shape",
          "memref.cast", "memref.reinterpret_cast"}


def _bytes(t: ir.Type) -> int:
    mt = ir.MemRefType(t)
    n = 1
    for d in mt.shape:
        if d < 0:
            raise ValueError(f"dynamic shape not supported: {mt}")
        n *= d
    return n * _BYTES[str(mt.element_type)]


def analyze(module: ir.Module) -> Dict[str, object]:
    main = None
    weights = 0
    for op in module.body.operations:
        name = op.operation.name
        if name == "memref.global" and "constant" in op.attributes:
            weights += _bytes(ir.TypeAttr(op.attributes["type"]).value)
        elif name == "func.func" and ir.StringAttr(op.attributes["sym_name"]).value == "main":
            main = op
    if main is None:
        raise ValueError("no @main")

    block = main.regions[0].blocks[0]
    io = sum(_bytes(a.type) for a in block.arguments)

    ops = list(block.operations)
    size: Dict[ir.Value, int] = {}      # alloc result -> bytes
    root: Dict[ir.Value, ir.Value] = {} # any view of an alloc -> that alloc
    start: Dict[ir.Value, int] = {}
    last: Dict[ir.Value, int] = {}
    events = []                         # (op index, +bytes / -bytes) in program order, as compiled

    for i, op in enumerate(ops):
        name = op.operation.name
        if name == "memref.alloc":
            v = op.operation.results[0]
            size[v] = _bytes(v.type)
            root[v] = v
            start[v] = last[v] = i
            events.append((i, size[v]))
            continue
        if name == "memref.dealloc":
            r = root.get(op.operation.operands[0])
            if r is not None:
                events.append((i, -size[r]))
            continue
        for v in op.operation.operands:            # any other op: a use of every buffer it touches
            r = root.get(v)
            if r is not None:
                last[r] = i
        if name in _VIEWS:                          # result aliases its source buffer
            r = root.get(op.operation.operands[0])
            if r is not None:
                root[op.operation.results[0]] = r

    def peak(evts):
        cur = best = 0
        for _, b in sorted(evts, key=lambda e: (e[0], e[1] > 0)):   # frees before allocs at the same index
            cur += b
            best = max(best, cur)
        return best

    live = [(start[v], size[v]) for v in size] + [(last[v] + 0.5, -size[v]) for v in size]
    return {
        "alloc_count": len(size),
        "alloc_total_bytes": sum(size.values()),
        "peak_as_compiled_bytes": peak(events),
        "peak_liveness_bytes": peak(live),
        "weights_bytes": weights,
        "io_bytes": io,
    }
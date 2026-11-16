"""Lower a linalg-on-tensors module to LLVM, JIT it, and expose run(x) -> logits.

Stages (each removes one abstraction):
  1. bufferize : tensors -> memrefs; function results -> caller-provided out-params; deallocation
  2. loops     : linalg ops -> scf.for loop nests (keeps reduction order -> L2 bit-exactness)
  3. llvm      : scf/memref/arith/math/func -> llvm dialect
Then ExecutionEngine: LLVM IR -> LLVM -O3 -> host x86 code (ORC JIT).
"""
import argparse
import ctypes
import glob
import os
import time

import memory
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from torch_mlir import ir
from torch_mlir.execution_engine import ExecutionEngine
from torch_mlir.passmanager import PassManager
from torch_mlir.runtime import get_ranked_memref_descriptor

STAGES: List[Tuple[str, str]] = [
    # 1. tensors -> buffers. Public function gets plain contiguous memref args (identity layout).
    ("bufferize", ",".join([
        "one-shot-bufferize{bufferize-function-boundaries=true "
        "function-boundary-type-conversion=identity-layout-map}",
        "buffer-results-to-out-params{hoist-static-allocs=true modify-public-functions=true}",  # (verify option name)
        "buffer-deallocation-pipeline",                             # free every internal alloc
    ])),
    # 2. structured ops -> plain loops, one scf.for per iterator, in iterator order.
    ("loops", "convert-linalg-to-loops"),
    # 3. everything -> llvm dialect. Order matters: metadata/affine before memref->llvm.
    ("llvm", ",".join([
        "convert-scf-to-cf",            # loops -> branches
        "expand-strided-metadata",      # subview/expand_shape -> explicit offset/size/stride math
        "lower-affine",                 # affine.apply produced above -> arith
        "convert-vector-to-llvm",       # vector.transfer/shuffle (strategy B2); no-op without vector ops
        "convert-ub-to-llvm",           # ub.poison left by convert-vector-to-llvm
        "finalize-memref-to-llvm",      # memref -> descriptors, load/store -> getelementptr
        "convert-math-to-llvm",         # rsqrt, ...
        "convert-arith-to-llvm",
        "convert-func-to-llvm",         # + _mlir_ciface_main wrapper (needs llvm.emit_c_interface)
        "convert-cf-to-llvm",
        "reconcile-unrealized-casts",   # leftover casts here = a stage was missed
    ])),
]
PIPELINE = "builtin.module(" + ",".join(p for _, p in STAGES) + ")"   # recorded by env.py

def _main_func(module: ir.Module):
    """Return the func.func @main op (top level of the module)."""
    for op in module.body.operations:
        if op.operation.name == "func.func" and ir.StringAttr(op.attributes["sym_name"]).value == "main":
            return op
    raise ValueError("module has no func.func @main")


def _io_shapes(module: ir.Module) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Static input/output shapes of @main, read from its tensor signature (before lowering)."""
    ftype = ir.FunctionType(ir.TypeAttr(_main_func(module).attributes["function_type"]).value)
    if len(ftype.inputs) != 1 or len(ftype.results) != 1:
        raise ValueError(f"expected 1 input / 1 result, got {ftype}")
    shape = lambda t: tuple(ir.RankedTensorType(t).shape)
    return shape(ftype.inputs[0]), shape(ftype.results[0])


def _runtime_libs() -> List[str]:
    """Path to libmlir_c_runner_utils (provides memrefCopy etc.), derived from $MLIR_DIR."""
    candidates = []
    if os.environ.get("MLIR_DIR"):                      # .../install/lib/cmake/mlir
        candidates.append(Path(os.environ["MLIR_DIR"]).parents[2])
    candidates.append(Path.home() / "mlir" / "install")
    for root in candidates:
        hits = sorted(glob.glob(str(root / "lib" / "libmlir_c_runner_utils.so*")))
        if hits:
            return [hits[0]]
    return []                                           # JIT will fail loudly if a symbol is missing


def lower(module: ir.Module, dump_prefix: Optional[Path] = None) -> dict:
    """Lower `module` in place through STAGES. Returns the memory analysis taken after bufferization."""
    _main_func(module).attributes["llvm.emit_c_interface"] = ir.UnitAttr.get()
    mem = None
    for name, pipe in STAGES:
        PassManager.parse(f"builtin.module({pipe})").run(module.operation)
        module.operation.verify()
        if name == "bufferize":
            mem = memory.analyze(module)            # buffers are explicit only at this point
        if dump_prefix is not None:
            path = dump_prefix.with_name(f"{dump_prefix.name}.{name}.mlir")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(module.operation.get_asm())     # full IR: dumps must be re-usable
            print(f"[lower] {name:9s} -> {path}")
    return mem

def _arg(arr: np.ndarray):
    """ctypes argument for invoke(): pointer to (pointer to memref descriptor of arr). No data copy."""
    return ctypes.pointer(ctypes.pointer(get_ranked_memref_descriptor(arr)))


class CompiledModel:
    """JIT-compiled model. m(x) with x: float32 [1,3,32,32] -> logits [1,10]."""

    def __init__(self, mlir_path: str, opt_level: int = 3, dump_prefix: Optional[Path] = None):
        self.ctx = ir.Context()                          # must outlive module and engine
        with self.ctx:
            self.module = ir.Module.parse(Path(mlir_path).read_text())
            self.in_shape, self.out_shape = _io_shapes(self.module)
            self.memory = lower(self.module, dump_prefix)
            self.engine = ExecutionEngine(self.module, opt_level=opt_level,
                                          shared_libs=_runtime_libs())
        # Pre-built buffers + descriptors for run_prepared (kernel-only timing).
        self._x = np.zeros(self.in_shape, dtype=np.float32)
        self._y = np.zeros(self.out_shape, dtype=np.float32)
        self._x_arg, self._y_arg = _arg(self._x), _arg(self._y)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """End-to-end call: fresh descriptors every time (includes marshalling)."""
        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.shape != self.in_shape:
            raise ValueError(f"input shape {x.shape} != compiled {self.in_shape}")
        y = np.empty(self.out_shape, dtype=np.float32)
        self.engine.invoke("main", _arg(x), _arg(y))     # writes logits into y
        return y

    def set_input(self, x: np.ndarray) -> None:
        np.copyto(self._x, x)                            # same memory, so descriptors stay valid

    def run_prepared(self, _unused: Optional[np.ndarray] = None) -> np.ndarray:
        """Kernel-only call on the pre-built descriptors (use after set_input)."""
        self.engine.invoke("main", self._x_arg, self._y_arg)
        return self._y

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mlir", required=True, help="linalg-on-tensors .mlir")
    p.add_argument("--ref", required=True, help="*_ref1k.npz from freeze.py --save-ref")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--dump", default=None, help="prefix for per-stage IR dumps, e.g. compiler/ir/resnet8")
    a = p.parse_args()

    t0 = time.perf_counter()
    m = CompiledModel(a.mlir, dump_prefix=Path(a.dump) if a.dump else None)
    print(f"[compile] {time.perf_counter() - t0:.1f}s  in {m.in_shape} -> out {m.out_shape}")

    ref = np.load(a.ref)
    xs, ref_logits = ref["inputs"][: a.n], ref["logits"][: a.n]
    out = np.concatenate([m(xs[i:i + 1]) for i in range(len(xs))])

    rel = np.abs(out - ref_logits).max() / np.abs(ref_logits).max()
    flips = int((out.argmax(1) != ref_logits.argmax(1)).sum())
    print(f"[smoke] n={a.n}  rel diff {rel:.2e}  flips {flips}  -> {'PASS' if rel < 1e-5 and flips <= 1 else 'FAIL'}")


if __name__ == "__main__":
    main()


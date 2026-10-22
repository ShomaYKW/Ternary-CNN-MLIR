"""
import a folded ternary ExportedProgram into MLIR and dump 
it at 3 lowering stage

raw : wdhat the importer emitted : 1:1, ATen ops, scalar still runtime values
torch : normalized torch dialect 
linalg-on-tensor : after torch to linalg conversion, which the pass will consume
"""

import argparse
from collections import Counter
from pathlib import Path

import torch
from torch_mlir import fx           # fx importer: ExportedProgram -> MLIR module
from torch_mlir.ir import WalkResult           # MLIR Python bindings bundled in torch_mlir (verify import path)

STAGES = ["raw", "torch", "linalg-on-tensors"]  # OutputType names accepted by export_and_import  

"""
torch.export.lead : restore the exportedprogram saved by freeze.py
export_and_import : 
     - imports the program as a frozen program, so params become torech.vtensor.literal constants
     - runs the lowering pipeline for the requested output_type
"""

def load_program(pt2_path: str) -> torch.export.ExportedProgram:
    ep = torch.export.load(pt2_path)
    print(f"[load] {pt2_path}: {len(ep.graph.nodes)} fx nodes, "
          f"{len(ep.state_dict)} params/buffers")
    return ep

def import_stage(ep: torch.export.ExportedProgram, stage: str):
    """Import + lower to `stage`. Returns an MLIR Module (verified by the pipeline)."""
    module = fx.export_and_import(ep, output_type=stage, func_name="main")
    module.operation.verify()                  # explicit: raises if the IR is malformed
    return module

"""
Full (.mlir) contains every weight byte. 
This is the file mlir-opt and your pass will read.
Elided (.view.mlir) replaces large constants with __elided__.
This is the file you read. ResNet-18’s full IR is about 45 MB of hex, 
which no human can read.
 """

def write_views(module, out_prefix: Path, stage: str) -> Path:
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    full = out_prefix.with_name(f"{out_prefix.name}.{stage}.mlir")
    view = out_prefix.with_name(f"{out_prefix.name}.{stage}.view.mlir")

    full.write_text(module.operation.get_asm())                          # everything, re-parsable
    view.write_text(module.operation.get_asm(large_elements_limit=16))   # weights elided, human-readable
    print(f"[write] {stage:18s} -> {full}  ({full.stat().st_size / 1e6:.2f} MB), view: {view.name}")
    return full

"""
count ops with an IR walk
walk visits every op in the module recursively, including ops nested inside regions
such as scalar body of a linalg.generic

exmaple : 
torch.aten.convolution disappears;
linalg.conv_2d_* appears;
the elementwise ops (BN, ReLU) turn into linalg.generic.
"""

def op_histogram(module) -> Counter:
    counts: Counter = Counter()

    def visit(op):
        counts[op.operation.name] += 1         # e.g. "linalg.conv_2d_nchw_fchw"
        return WalkResult.ADVANCE              # keep walking (INTERRUPT would stop early)

    module.operation.walk(visit)               # default order: post-order (children before parents)
    return counts


def print_histogram(stage: str, counts: Counter, top: int = 15) -> None:
    print(f"\n[{stage}] {sum(counts.values())} ops total")
    for name, n in counts.most_common(top):
        print(f"  {n:5d}  {name}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pt2", required=True, help="folded ExportedProgram from train/freeze.py")
    p.add_argument("--out", required=True, help="output prefix, e.g. compiler/ir/resnet8")
    p.add_argument("--stages", nargs="+", default=STAGES, choices=STAGES)
    a = p.parse_args()

    ep = load_program(a.pt2)
    for stage in a.stages:
        module = import_stage(ep, stage)
        write_views(module, Path(a.out), stage)
        print_histogram(stage, op_histogram(module))


if __name__ == "__main__":
    main()
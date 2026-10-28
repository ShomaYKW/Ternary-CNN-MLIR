"""Full pipeline per model: FP32 training -> ternary QAT -> test evaluation -> export.

  1. FP32 from scratch     (lr 0.1, 200 epochs)          -> runs/<model>_fp32/best.pt
  2. Ternary QAT           (from FP32 best, lr 0.01, 100) -> runs/<model>_qat/best.pt
  3. Test-set evaluation of both best-on-val checkpoints  -> eval.json in each run dir
  4. Freeze + torch.export of the QAT model               -> runs/<model>_qat/<model>_ternary.pt2
  A combined summary is written to <runs>/summary.json.

Stages whose run already finished (last.pt reached the target epoch) are skipped,
so an interrupted pipeline can be relaunched with the same command.

Usage:
  python main.py                                       # all three models, full schedule
  python main.py --models resnet8 --config configs/resnet8_qat.yaml
  python main.py --models resnet8 --fp32_epochs 1 --qat_epochs 1 --set num_workers=0   # smoke test
"""
import argparse
import json
from pathlib import Path
from typing import Any, Dict

import torch

from train.eval import evaluate
from train.export import export_checkpoint
from train.train import MODELS, apply_overrides, make_cfg, train
from analysis.per_layer_analysis import analyze

def stage_done(out_dir: Path, epochs: int) -> bool:
    """True if this run already trained for the requested number of epochs."""
    last = out_dir / "last.pt"
    if not (last.exists() and (out_dir / "best.pt").exists()):
        return False
    return torch.load(last, map_location="cpu")["epoch"] >= epochs


def run_model(name: str, args: argparse.Namespace, device: torch.device) -> Dict[str, Any]:
    runs = Path(args.runs)

    # ---- 1. FP32 from scratch
    fp32_dir = runs / f"{name}_fp32"
    fp32_cfg = make_cfg(args.config, args.set)
    apply_overrides(fp32_cfg, [
        f"model={name}", "mode=fp32", "fp32_ckpt=null", f"out_dir={fp32_dir}",
        f"epochs={args.fp32_epochs}", f"lr={args.fp32_lr}",
    ])
    if stage_done(fp32_dir, args.fp32_epochs):
        print(f"== skip FP32 {name}: already trained ({fp32_dir})")
    else:
        train(fp32_cfg, device)
    fp32_best = fp32_dir / "best.pt"

    # ---- 2. Ternary QAT from the best FP32 checkpoint
    qat_dir = runs / f"{name}_qat"
    qat_cfg = make_cfg(args.config, args.set)
    apply_overrides(qat_cfg, [
        f"model={name}", "mode=qat", f"fp32_ckpt={fp32_best}", f"out_dir={qat_dir}",
        f"epochs={args.qat_epochs}", f"lr={args.qat_lr}",
        f"latent_weight_decay={args.latent_wd}",
    ])
    if stage_done(qat_dir, args.qat_epochs):
        print(f"== skip QAT {name}: already trained ({qat_dir})")
    else:
        train(qat_cfg, device)
    qat_best = qat_dir / "best.pt"

    # ---- 3. Test evaluation (once, on best-on-val checkpoints)
    fp32_eval = evaluate(str(fp32_best), device, data_root=fp32_cfg["data_root"])
    qat_eval = evaluate(str(qat_best), device, data_root=qat_cfg["data_root"])

    # ---- 4. Freeze + torch.export (CPU)
    export = export_checkpoint(str(qat_best))

    return {
        "fp32_test_top1": fp32_eval["test_top1"],
        "qat_test_top1": qat_eval["test_top1"],
        "num_params": qat_eval["num_params"],
        "size_bytes_fp32": fp32_eval["size_bytes"]["fp32"],
        "size_bytes_ternary": qat_eval["size_bytes"]["ternary_2bit_packed"],
        "compression": qat_eval["size_bytes"]["compression"],
        "overall_ternary_sparsity": qat_eval["overall_ternary_sparsity"],
        "ternary_values_valid": qat_eval["all_ternary_values_valid"],
        "export": export,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--config", default=None, help="base YAML applied to both stages")
    p.add_argument("--set", action="append", default=[], help="dotted.key=value, both stages")
    p.add_argument("--runs", default="runs", help="root output directory")
    p.add_argument("--fp32_epochs", type=int, default=200)
    p.add_argument("--fp32_lr", type=float, default=0.1)
    p.add_argument("--qat_epochs", type=int, default=100)
    p.add_argument("--qat_lr", type=float, default=0.01)
    p.add_argument("--latent_wd", type=float, default=0.0,
                   help="QAT weight decay on latent ternary weights (others keep weight_decay)")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    summary: Dict[str, Any] = {}
    for name in args.models:
        summary[name] = run_model(name, args, device)

    Path(args.runs).mkdir(parents=True, exist_ok=True)
    with open(Path(args.runs) / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n== summary")
    print(f"{'model':20s} {'fp32 top1':>9s} {'qat top1':>9s} {'size fp32':>11s} {'size tern':>11s} {'export':>7s}")
    for name, s in summary.items():
        print(f"{name:20s} {s['fp32_test_top1']:9.2f} {s['qat_test_top1']:9.2f} "
              f"{s['size_bytes_fp32'] / 1024:9.1f}KB {s['size_bytes_ternary'] / 1024:9.1f}KB "
              f"{'PASS' if s['export']['pass'] else 'FAIL':>7s}")


if __name__ == "__main__":
    #main()
    PATH = "ternary-cnn-mlir/runs/resnet8_fp32/best.pt"
    PATH = "ternary-cnn-mlir/runs/resnet8_qat/resnet8_ternary.pt2"
    #PATH = "ternary-cnn-mlir/runs/mobilenetv3_small_fp32/best.pt"
    #PATH = "ternary-cnn-mlir/runs/mobilenetv3_small_qat/best.pt"
    #PATH = "ternary-cnn-mlir/runs/resnet18_fp32/best.pt"
    #PATH = "ternary-cnn-mlir/runs/resnet18_qat/best.pt"
    analyze(PATH)




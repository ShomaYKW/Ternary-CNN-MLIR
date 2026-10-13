"""Freeze ternary weights and torch.export a trained QAT model.

Steps:
  1. Load the QAT checkpoint (latent FP32 weights + quantizer in the forward).
  2. Freeze: replace each ternary layer by a plain Conv2d/Linear holding w_t (no quantizer ops).
  3. Verify frozen weights only take values in {-alpha, 0, +alpha} (per channel/layer).
  4. Compare frozen vs QAT outputs (max abs diff) on a fixed 1x3x32x32 input.
  5. torch.export with batch 1 and save the ExportedProgram (.pt2).

Usage (from the repo root):
  python train/export.py --ckpt runs/resnet8_qat/best.pt [--out runs/resnet8_qat/model.pt2]
"""
import argparse
import copy
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train.ternary import freeze_ternary, ternary_layers  # noqa: E402
from train.train import load_trained  # noqa: E402

ATOL = 1e-5  # frozen and QAT forward use the same w_t, so they should agree to float rounding


@torch.no_grad()
def _check_frozen_values(frozen: nn.Module, qat: nn.Module) -> bool:
    """Every frozen weight that came from a ternary layer must be in {-alpha, 0, +alpha}."""
    ok = True
    for name, m in ternary_layers(qat).items():
        _, alpha, _ = m.ternary_weight()
        w = frozen.get_submodule(name).weight
        a = alpha.expand_as(w)
        layer_ok = bool(((w == 0) | (w == a) | (w == -a)).all())
        if not layer_ok:
            print(f"  [!] {name}: frozen weight has values outside {{-alpha, 0, +alpha}}")
        ok &= layer_ok
    return ok


def export_checkpoint(ckpt_path: str, out_path: Optional[str] = None,
                      device: Optional[torch.device] = None) -> Dict[str, Any]:
    """Freeze + export one checkpoint. Returns a summary dict."""
    device = device or torch.device("cpu")  # export on CPU: deterministic, device-independent graph
    qat, cfg = load_trained(ckpt_path, device)
    if cfg["mode"] != "qat":
        print(f"  note: {ckpt_path} is an FP32 checkpoint; exporting without freezing")

    frozen = freeze_ternary(copy.deepcopy(qat)).eval()
    values_ok = _check_frozen_values(frozen, qat)
    assert not ternary_layers(frozen), "freeze_ternary left ternary layers behind"

    # Fixed input so the comparison is reproducible.
    x = torch.randn(1, 3, 32, 32, generator=torch.Generator().manual_seed(0)).to(device)
    with torch.no_grad():
        y_qat = qat(x)
        diff_frozen = (frozen(x) - y_qat).abs().max().item()

    # Trace outside no_grad so the exported graph contains no grad-mode ops.
    ep = torch.export.export(frozen, (x,))
    with torch.no_grad():
        diff_export = (ep.module()(x) - y_qat).abs().max().item()

    out = Path(out_path) if out_path else Path(ckpt_path).parent / f"{cfg['model']}_ternary.pt2"
    torch.export.save(ep, str(out))

    passed = values_ok and diff_frozen <= ATOL and diff_export <= ATOL
    print(f"[export] {cfg['model']}: max|frozen - qat| = {diff_frozen:.3e}, "
          f"max|exported - qat| = {diff_export:.3e}, values valid: {values_ok} "
          f"-> {'PASS' if passed else 'FAIL'} | saved {out}")
    return {"exported_program": str(out), "max_abs_diff_frozen": diff_frozen,
            "max_abs_diff_exported": diff_export, "values_valid": values_ok, "pass": passed}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", default=None, help=".pt2 path (default: <ckpt dir>/<model>_ternary.pt2)")
    a = p.parse_args()
    export_checkpoint(a.ckpt, a.out)


if __name__ == "__main__":
    main()

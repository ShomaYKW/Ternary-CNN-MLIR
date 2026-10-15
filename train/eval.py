"""Evaluate a trained checkpoint (FP32 or QAT) on the CIFAR-10 test set.

Reports: test top-1, parameter count, model size (FP32 vs 2-bit-packed ternary),
per-layer sparsity and alpha statistics, and a check that every ternarized weight
tensor only takes values in {-alpha, 0, +alpha}. Results are written to JSON.

Usage (from the repo root):
  python train/eval.py --ckpt runs/resnet8_qat/best.pt [--out runs/resnet8_qat/eval.json]
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.dataloader import DATA_ROOT, get_cifar10_loaders  # noqa: E402
from train.ternary import ternary_layers  # noqa: E402
from train.train import load_trained, run_epoch  # noqa: E402

FP32_BYTES = 4


def _stats(x: torch.Tensor) -> Dict[str, float]:
    x = x.float().flatten()
    return {"mean": x.mean().item(), "std": x.std(unbiased=False).item(),
            "min": x.min().item(), "max": x.max().item()}


@torch.no_grad()
def ternary_report(model: nn.Module) -> Dict[str, Any]:
    """Per-layer sparsity / alpha stats, value check, and model size."""
    tern = ternary_layers(model)
    tern_weight_ids = {id(m.weight) for m in tern.values()}

    layers: List[Dict[str, Any]] = []
    all_valid = True
    alpha_count = 0  # number of FP32 scale factors stored alongside the 2-bit weights
    for name, m in tern.items():
        w_t, alpha, delta = m.ternary_weight()
        alpha_count += alpha.numel()
        # Exact check: each entry equals -alpha, 0 or +alpha of its own channel (or layer).
        a = alpha.expand_as(w_t)
        valid = bool(((w_t == 0) | (w_t == a) | (w_t == -a)).all())
        all_valid &= valid
        layers.append({
            "name": name,
            "type": type(m).__name__,
            "shape": list(w_t.shape),
            "numel": w_t.numel(),
            "sparsity": (w_t == 0).float().mean().item(),
            "alpha_mode": "per_channel" if m.per_channel else "per_layer",
            "alpha": _stats(alpha),
            "delta": _stats(delta),
            "channels_all_zero": int((alpha.flatten() == 0).sum()),
            "values_in_{-a,0,+a}": valid,
        })

    # Size: every parameter at 4 B in FP32. In the ternary model, ternary weights cost
    # 2 bits each (packed) plus one FP32 alpha per channel/layer; everything else stays 4 B.
    n_params = sum(p.numel() for p in model.parameters())
    tern_numel = sum(m.weight.numel() for m in tern.values())
    other_numel = sum(p.numel() for p in model.parameters() if id(p) not in tern_weight_ids)
    fp32_bytes = n_params * FP32_BYTES
    ternary_bytes = (tern_numel * 2 + 7) // 8 + alpha_count * FP32_BYTES + other_numel * FP32_BYTES

    total_zero = sum(L["sparsity"] * L["numel"] for L in layers)
    return {
        "num_params": n_params,
        "num_ternary_weights": tern_numel,
        "num_fp32_params": other_numel,
        "size_bytes": {
            "fp32": fp32_bytes,
            "ternary_2bit_packed": ternary_bytes,
            "compression": fp32_bytes / ternary_bytes,
        },
        "overall_ternary_sparsity": total_zero / tern_numel if tern_numel else None,
        "all_ternary_values_valid": all_valid,
        "layers": layers,
    }


def evaluate(ckpt_path: str, device: Optional[torch.device] = None,
             data_root: Optional[str] = None, batch_size: int = 256, num_workers: int = 4,
             out_json: Optional[str] = None) -> Dict[str, Any]:
    """Evaluate one checkpoint on the test set and write <ckpt_dir>/eval.json (or out_json)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_trained(ckpt_path, device)
    # Use the given root, else the loader's default; the path stored in the checkpoint may be stale.
    _, _, test_loader = get_cifar10_loaders(data_root or DATA_ROOT, batch_size, num_workers)
    _, test_acc = run_epoch(model, test_loader, nn.CrossEntropyLoss(), device, amp=False)

    result = {
        "ckpt": str(ckpt_path),
        "model": cfg["model"],
        "mode": cfg["mode"],
        "ternary_cfg": cfg["ternary"] if cfg["mode"] == "qat" else None,
        "test_top1": test_acc,
        **ternary_report(model),
    }
    out = Path(out_json) if out_json else Path(ckpt_path).parent / "eval.json"
    with open(out, "w") as f:
        json.dump(result, f, indent=2)

    sz = result["size_bytes"]
    print(f"[eval] {cfg['model']} [{cfg['mode']}] test top-1 {test_acc:.2f}% | "
          f"{result['num_params']:,} params | {sz['fp32'] / 1024:.1f} KiB fp32 -> "
          f"{sz['ternary_2bit_packed'] / 1024:.1f} KiB ternary ({sz['compression']:.1f}x) | "
          f"values valid: {result['all_ternary_values_valid']} -> {out}")
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", default=None, help="JSON path (default: <ckpt dir>/eval.json)")
    p.add_argument("--data_root", default=None)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=4)
    a = p.parse_args()
    evaluate(a.ckpt, data_root=a.data_root, batch_size=a.batch_size,
             num_workers=a.num_workers, out_json=a.out)


if __name__ == "__main__":
    main()

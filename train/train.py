"""Training loop: FP32 from scratch, or ternary QAT fine-tuned from an FP32 checkpoint.

Single run (main.py chains FP32 -> QAT -> eval -> export for you). Usage (from the repo root):
  python train/train.py --config configs/resnet8_fp32.yaml
  python train/train.py --config configs/resnet8_tern.yaml --set ternary.t=0.6 --set out_dir=runs/r8_t06

Config precedence: DEFAULTS < YAML < --set overrides (dotted keys, YAML-parsed values).

Assumed interfaces (from the rest of the repo):
  data.dataloader.get_cifar10_loaders(root, batch_size, num_workers, seed) -> (train, val, test)
  ternary.ternarize_model(model, cfg: dict) -> nn.Module   (ternary.py at the repo root)
  ternary.TernaryConv2d / ternary.TernaryLinear
"""
import argparse
import copy
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml

# Make the repo root importable when this file is run as a script (python train/train.py).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.dataloader import get_cifar10_loaders  # noqa: E402
from model.resnet import resnet18, resnet8  # noqa: E402
from model.mobilnet import mobilenetv3_small_cifar  # noqa: E402
from train.ternary import TernaryConv2d, TernaryLinear, ternarize_model  # noqa: E402

MODELS = {
    "resnet18": resnet18,
    "resnet8": resnet8,
    "mobilenetv3_small": mobilenetv3_small_cifar,
}

DEFAULTS = {
    "model": "resnet8",
    "mode": "fp32",               # "fp32" | "qat"
    "fp32_ckpt": None,            # required for qat
    "data_root": "data",          # CIFAR dir (holds the .tar.gz / cifar-10-batches-py); relative to the repo root
    "out_dir": "runs/default",
    "seed": 0,
    "epochs": 200,
    "batch_size": 128,
    "num_workers": 4,
    "lr": 0.1,
    "momentum": 0.9,
    "nesterov": False,            # spec: plain SGD with momentum
    "weight_decay": 5e-4,
    "latent_weight_decay": None,  # qat only: wd on ternary latent weights (None -> same as weight_decay)
    "label_smoothing": 0.0,
    "amp": False,                 # spec: FP32 activations; set True for fp16 autocast (faster, not spec)
    "ternary": {                  # passed to ternarize_model()
        "t": 0.7,
        "alpha": "per_channel",   # "per_channel" | "per_layer"
        "keep_first_fp32": True,
        "keep_last_fp32": True,
        "keep_depthwise_fp32": False,
        "keep_se_fp32": False,
    },
}


# ---------------------------------------------------------------- config
def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def apply_overrides(cfg: dict, overrides: List[str]) -> dict:
    """Apply 'dotted.key=value' strings in place; values are YAML-parsed (1e-3, true, null...)."""
    for kv in overrides:
        key, val = kv.split("=", 1)
        node = cfg
        *path, leaf = key.split(".")
        for k in path:
            node = node.setdefault(k, {})
        node[leaf] = yaml.safe_load(val)
    return cfg


def make_cfg(config_path: Optional[str] = None, overrides: List[str] = ()) -> dict:
    """DEFAULTS < YAML file < overrides."""
    cfg = copy.deepcopy(DEFAULTS)
    if config_path:
        with open(config_path) as f:
            _deep_update(cfg, yaml.safe_load(f) or {})
    return apply_overrides(cfg, list(overrides))


def validate_cfg(cfg: dict) -> None:
    if cfg["model"] not in MODELS:
        raise ValueError(f"model must be one of {list(MODELS)}, got {cfg['model']}")
    if cfg["mode"] not in ("fp32", "qat"):
        raise ValueError(f"mode must be fp32|qat, got {cfg['mode']}")
    if cfg["mode"] == "qat" and not cfg["fp32_ckpt"]:
        raise ValueError("qat mode requires fp32_ckpt")


def load_cfg() -> dict:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--set", action="append", default=[], help="dotted.key=value")
    args = p.parse_args()
    return make_cfg(args.config, args.set)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------- model / optim
def build_model(cfg: dict, device: torch.device) -> nn.Module:
    model = MODELS[cfg["model"]](num_classes=10)
    if cfg["mode"] == "qat":
        # Load FP32 weights first, then swap layers: the ternary layers inherit them as latent weights.
        ckpt = torch.load(cfg["fp32_ckpt"], map_location="cpu")
        model.load_state_dict(ckpt["model"])
        model = ternarize_model(model, cfg["ternary"])
    return model.to(device)


def load_trained(ckpt_path: str, device: torch.device) -> Tuple[nn.Module, dict]:
    """Rebuild the exact architecture saved in a checkpoint (FP32 or QAT) and load its weights."""
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt["cfg"]
    model = MODELS[cfg["model"]](num_classes=10)
    if cfg["mode"] == "qat":
        ternarize_model(model, cfg["ternary"])  # same layer swap as in training -> keys match
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), cfg


def build_optimizer(model: nn.Module, cfg: dict) -> torch.optim.Optimizer:
    wd = cfg["weight_decay"]
    lwd = cfg["latent_weight_decay"]
    if cfg["mode"] != "qat" or lwd is None:
        params = [{"params": model.parameters(), "weight_decay": wd}]
    else:
        latent = {id(m.weight) for m in model.modules() if isinstance(m, (TernaryConv2d, TernaryLinear))}
        params = [
            {"params": [p for p in model.parameters() if id(p) in latent], "weight_decay": lwd},
            {"params": [p for p in model.parameters() if id(p) not in latent], "weight_decay": wd},
        ]
    return torch.optim.SGD(params, lr=cfg["lr"], momentum=cfg["momentum"], nesterov=cfg["nesterov"])


# ---------------------------------------------------------------- loops
def run_epoch(model, loader, criterion, device, amp: bool, optimizer=None, scaler=None):
    """One pass. Trains if optimizer is given, else evaluates. Returns (loss, top-1 acc %)."""
    train = optimizer is not None
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
                loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            n += x.size(0)
    return total_loss / n, 100.0 * correct / n


def train(cfg: dict, device: Optional[torch.device] = None) -> Dict[str, Any]:
    """Run one training job (FP32 or QAT) described by cfg.

    Returns {"best_ckpt", "last_ckpt", "best_val_acc"}.
    """
    validate_cfg(cfg)
    seed_everything(cfg["seed"])
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = cfg["amp"] and device.type == "cuda"
    print(f"== train {cfg['model']} [{cfg['mode']}] on {device} -> {cfg['out_dir']}")

    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.json", "w") as f:
        json.dump(cfg, f, indent=2)

    train_loader, val_loader, _ = get_cifar10_loaders(
        cfg["data_root"], cfg["batch_size"], cfg["num_workers"], cfg["seed"])  # test set untouched here

    model = build_model(cfg, device)
    optimizer = build_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    log_path = out / "log.csv"
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "sec"])

    best_acc = -1.0
    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, amp, optimizer, scaler)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device, amp)
        scheduler.step()
        dt = time.time() - t0

        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{lr:.5f}", f"{tr_loss:.4f}", f"{tr_acc:.2f}",
                                    f"{va_loss:.4f}", f"{va_acc:.2f}", f"{dt:.1f}"])
        print(f"[{epoch:3d}/{cfg['epochs']}] lr {lr:.4f} | train {tr_loss:.3f}/{tr_acc:.2f}% "
              f"| val {va_loss:.3f}/{va_acc:.2f}% | {dt:.0f}s")

        state = {"model": model.state_dict(), "epoch": epoch, "val_acc": va_acc, "cfg": cfg}
        torch.save(state, out / "last.pt")
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save(state, out / "best.pt")

    print(f"done. best val acc {best_acc:.2f}% -> {out / 'best.pt'}")
    return {"best_ckpt": str(out / "best.pt"), "last_ckpt": str(out / "last.pt"),
            "best_val_acc": best_acc}


def main() -> None:
    train(load_cfg())


if __name__ == "__main__":
    main()
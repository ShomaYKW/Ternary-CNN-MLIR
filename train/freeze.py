"""Freeze + fold a trained ternary QAT model for the MLIR pipeline.

After this step every ternary layer is a plain Conv2d/Linear whose weight is EXACTLY in {-1, 0, +1},
followed by a per-output-channel affine  y = s * z + b  that absorbs alpha, the conv bias and BN:

    s_f = gamma_f * alpha_f / sigma_hat_f            sigma_hat_f = sqrt(var_f + eps)
    b_f = beta_f + gamma_f * (c_f - mu_f) / sigma_hat_f

  - ternary conv -> BN (BN is the conv's only user): conv <- T, BN buffers rewritten to compute s*z + b
  - ternary layer with no BN after it (SE convs, MobileNetV3 classifier[0]): layer <- T, then ScaleBias(alpha, c)

Blocks:
  1. graph walk     find_pairs()
  2. math           compute_fold()
  3. emit (BN)      emit_pair()
  4. emit (no BN)   ScaleBias, emit_unpaired()
  5. verify         check_weights(), compare_on_test()
  6. export         freeze_and_export(), main()

Usage (from the repo root):
  python train/freeze.py --ckpt runs/resnet8_qat/best.pt
  python train/freeze.py --ckpt runs/mobilenetv3_small_qat/best.pt --device cuda
"""
import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.fx as fx
import torch.nn as nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from data.dataloader import DATA_ROOT, get_cifar10_loaders  # noqa: E402
from train.ternary import TERNARY_TYPES, TernaryConv2d, TernaryLinear, _set_submodule  # noqa: E402
from train.train import load_trained  # noqa: E402

REL_TOL = 1e-5  # max|y_fold - y_qat| / max|y_qat| over the test set (fp32 reordering noise is ~1e-7..1e-6)


# ================================================================ 1. graph walk
class TernaryLeafTracer(fx.Tracer):
    """Keep ternary layers as single call_module nodes (default rule only covers torch.nn.* modules)."""

    def is_leaf_module(self, m: nn.Module, qualname: str) -> bool:
        if isinstance(m, TERNARY_TYPES):
            return True
        return super().is_leaf_module(m, qualname)


def find_pairs(model: nn.Module) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Return (pairs, unpaired).

    pairs:    [(ternary_layer_name, bn_name)] where the BN is the layer's ONLY user
    unpaired: every other ternary layer (folded with ScaleBias instead)
    """
    graph = TernaryLeafTracer().trace(model)
    pairs, unpaired = [], []
    for node in graph.nodes:
        if node.op != "call_module":
            continue
        if not isinstance(model.get_submodule(node.target), TERNARY_TYPES):
            continue

        user = next(iter(node.users)) if len(node.users) == 1 else None
        if (user is not None and user.op == "call_module"
                and isinstance(model.get_submodule(user.target), nn.BatchNorm2d)):
            pairs.append((node.target, user.target))
        else:
            unpaired.append(node.target)

    # Sanity: every ternary module must be reached exactly once (catches modules called twice / skipped).
    all_ternary = {n for n, m in model.named_modules() if isinstance(m, TERNARY_TYPES)}
    seen = [c for c, _ in pairs] + unpaired
    assert len(seen) == len(set(seen)) and set(seen) == all_ternary, "graph walk missed or repeated a ternary layer"
    return pairs, unpaired


# ================================================================ 2. math
@torch.no_grad()
def compute_fold(layer: nn.Module, bn: Optional[nn.BatchNorm2d]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (T, s, b) such that  bn(layer(x)) == s * layer_T(x) + b  per output channel.

    T: same shape as layer.weight, exactly in {-1, 0, +1}.  s, b: shape [F], float32.
    The fold itself is done in float64 so only the final cast rounds.
    """
    W = layer.weight
    F = W.shape[0]

    _, alpha, delta = layer.ternary_weight()                       # same delta as QAT used
    T = W.sign() * (W.abs() > delta).to(W.dtype)                   # exact by construction

    alpha = alpha.double().flatten().expand(F)                     # [F,1,..] or 0-dim -> [F]
    c = (layer.bias.double() if layer.bias is not None
         else torch.zeros(F, dtype=torch.float64, device=W.device))

    if bn is None:
        s, b = alpha, c
    else:
        gamma, beta = bn.weight.double(), bn.bias.double()
        mean, var = bn.running_mean.double(), bn.running_var.double()
        sigma_hat = torch.sqrt(var + bn.eps)
        s = gamma * alpha / sigma_hat
        b = beta + gamma * (c - mean) / sigma_hat
    return T, s.float(), b.float()


# ================================================================ 3. emit (conv -> BN)
@torch.no_grad()
def make_plain(layer: nn.Module, T: torch.Tensor) -> nn.Module:
    """Plain Conv2d/Linear with the same configuration as `layer`, weight = T, no bias (c lives in b)."""
    kw = dict(device=layer.weight.device, dtype=layer.weight.dtype)
    if isinstance(layer, TernaryConv2d):
        plain = nn.Conv2d(
            layer.in_channels, layer.out_channels, layer.kernel_size,
            stride=layer.stride, padding=layer.padding, dilation=layer.dilation,
            groups=layer.groups,                    # wrong groups = depthwise silently becomes dense
            bias=False, padding_mode=layer.padding_mode, **kw,
        )
    elif isinstance(layer, TernaryLinear):
        plain = nn.Linear(layer.in_features, layer.out_features, bias=False, **kw)
    else:
        raise TypeError(f"not a ternary layer: {type(layer)}")
    plain.weight.copy_(T)                           # in place: stays a registered Parameter
    return plain


@torch.no_grad()
def emit_pair(model: nn.Module, layer_name: str, bn_name: str) -> None:
    layer = model.get_submodule(layer_name)
    bn = model.get_submodule(bn_name)

    T, s, b = compute_fold(layer, bn)               # needs the ternary layer -> before any mutation
    _set_submodule(model, layer_name, make_plain(layer, T))

    # Eval-mode BN: gamma*(z - mu)/sqrt(var + eps) + beta  ->  s*z/sqrt((1-eps)+eps) + b  ~=  s*z + b
    bn.weight.copy_(s)
    bn.bias.copy_(b)
    bn.running_mean.zero_()
    bn.running_var.fill_(1.0 - bn.eps)


# ================================================================ 4. emit (no BN)
class ScaleBias(nn.Module):
    """y = x * s + b, broadcast over dim 1 (channels for NCHW, features for NC)."""

    def __init__(self, s: torch.Tensor, b: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("s", s.clone())        # buffers: saved in state_dict, no gradients
        self.register_buffer("b", b.clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = (1, -1) + (1,) * (x.dim() - 2)      # [1,F,1,1] for conv output, [1,F] for linear
        return x * self.s.view(shape) + self.b.view(shape)

    def extra_repr(self) -> str:
        return f"features={self.s.numel()}"


@torch.no_grad()
def emit_unpaired(model: nn.Module, layer_name: str) -> None:
    layer = model.get_submodule(layer_name)
    T, s, b = compute_fold(layer, None)             # s = alpha, b = c
    _set_submodule(model, layer_name, nn.Sequential(make_plain(layer, T), ScaleBias(s, b)))


def freeze_fold(qat: nn.Module) -> Tuple[nn.Module, Dict[str, list]]:
    """Return a folded deep copy of `qat` (the QAT model is left untouched as the reference)."""
    folded = copy.deepcopy(qat).eval()              # BN must use running stats; keep eval forever
    pairs, unpaired = find_pairs(folded)            # walk BEFORE mutating
    for layer_name, bn_name in pairs:
        emit_pair(folded, layer_name, bn_name)
    for layer_name in unpaired:
        emit_unpaired(folded, layer_name)
    assert not any(isinstance(m, TERNARY_TYPES) for m in folded.modules()), "ternary layer left behind"
    return folded, {"pairs": pairs, "unpaired": unpaired}


# ================================================================ 5. verify
def _plain_weight(folded: nn.Module, name: str) -> torch.Tensor:
    m = folded.get_submodule(name)
    return m[0].weight if isinstance(m, nn.Sequential) else m.weight


@torch.no_grad()
def check_weights(folded: nn.Module, qat: nn.Module, report: Dict[str, list]) -> bool:
    """Structural check (exact): every folded weight is in {-1,0,+1} and equals sign(W)*mask from QAT."""
    ok = True
    names = [c for c, _ in report["pairs"]] + report["unpaired"]
    for name in names:
        w = _plain_weight(folded, name)
        q = qat.get_submodule(name)
        w_t, _, _ = q.ternary_weight()
        values_ok = bool(((w == -1) | (w == 0) | (w == 1)).all())
        match_ok = torch.equal(w, torch.sign(w_t))   # QAT forward used alpha*T; sign recovers T where alpha > 0
        if not (values_ok and match_ok):
            print(f"  [!] {name}: values_ok={values_ok} match_qat={match_ok}")
        ok &= values_ok and match_ok
    return ok


@torch.no_grad()
def compare_on_test(folded: nn.Module, qat: nn.Module, loader, device: torch.device) -> Dict[str, float]:
    """Task-level check on the full test set: relative logit error, accuracies, prediction flips."""
    max_abs, max_ref, flips, c_qat, c_fold, n = 0.0, 0.0, 0, 0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        y_qat, y_fold = qat(x), folded(x)
        max_abs = max(max_abs, (y_fold - y_qat).abs().max().item())
        max_ref = max(max_ref, y_qat.abs().max().item())
        p_qat, p_fold = y_qat.argmax(1), y_fold.argmax(1)
        flips += (p_qat != p_fold).sum().item()
        c_qat += (p_qat == y).sum().item()
        c_fold += (p_fold == y).sum().item()
        n += y.numel()
    return {"max_abs_diff": max_abs, "rel_diff": max_abs / max_ref,
            "qat_top1": 100.0 * c_qat / n, "folded_top1": 100.0 * c_fold / n, "pred_flips": flips}


# ================================================================ 6. export
def freeze_and_export(ckpt_path: str, device: torch.device, data_root: Optional[str] = None,
                      out_path: Optional[str] = None) -> Dict:
    qat, cfg = load_trained(ckpt_path, device)
    if cfg["mode"] != "qat":
        raise ValueError(f"{ckpt_path} is not a QAT checkpoint")

    folded, report = freeze_fold(qat)
    print(f"[fold] {cfg['model']}: {len(report['pairs'])} conv->BN pairs, "
          f"{len(report['unpaired'])} ScaleBias: {report['unpaired']}")

    weights_ok = check_weights(folded, qat, report)

    # Use the given root, else the loader's default (repo data/); the path stored in the
    # checkpoint cfg may be stale. Relative paths are resolved against the repo root by the loader.
    _, _, test_loader = get_cifar10_loaders(data_root or DATA_ROOT, batch_size=256, num_workers=2)
    stats = compare_on_test(folded, qat, test_loader, device)

    # Export on CPU, batch 1, static shape (what the MLIR pipeline consumes).
    folded_cpu = folded.cpu().eval()
    x = torch.randn(1, 3, 32, 32, generator=torch.Generator().manual_seed(0))
    ep = torch.export.export(folded_cpu, (x,))
    with torch.no_grad():
        export_diff = (ep.module()(x) - folded_cpu(x)).abs().max().item()

    out = Path(out_path) if out_path else Path(ckpt_path).parent / f"{cfg['model']}_ternary_folded.pt2"
    torch.export.save(ep, str(out))

    passed = weights_ok and stats["rel_diff"] < REL_TOL and stats["pred_flips"] <= 1 and export_diff == 0.0
    result = {"model": cfg["model"], **report, "weights_exact": weights_ok, **stats,
              "export_vs_folded_max_abs": export_diff, "exported_program": str(out), "pass": passed}

    print(f"[verify] weights exact: {weights_ok} | rel diff {stats['rel_diff']:.2e} "
          f"(max abs {stats['max_abs_diff']:.2e}) | top1 qat {stats['qat_top1']:.2f} "
          f"vs folded {stats['folded_top1']:.2f} | flips {stats['pred_flips']} "
          f"| export diff {export_diff:.1e} -> {'PASS' if passed else 'FAIL'}")
    print(f"[export] saved {out}")

    with open(Path(ckpt_path).parent / "freeze.json", "w") as f:
        json.dump(result, f, indent=2)
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="QAT checkpoint, e.g. runs/resnet8_qat/best.pt")
    p.add_argument("--device", default="cpu")
    p.add_argument("--data-root", default=None, help="CIFAR root (default: data/ in the repo)")
    p.add_argument("--out", default=None, help=".pt2 path (default: <ckpt dir>/<model>_ternary_folded.pt2)")
    a = p.parse_args()
    freeze_and_export(a.ckpt, torch.device(a.device), a.data_root, a.out)


if __name__ == "__main__":
    main()

"""TWN-style ternary weight quantization with a straight-through estimator.

    w_t   = alpha * sign(w) * 1[|w| > delta]
    delta = t * mean(|w|)
    alpha = mean(|w| over weights with |w| > delta)

delta and alpha are computed per output channel (default) or per layer.
Only weights are ternarized; activations, BatchNorm and biases stay FP32.

Public API:
  ternarize_weight(w, t, per_channel) -> (w_t, alpha, delta)
  TernaryConv2d / TernaryLinear       drop-in replacements holding the latent FP32 weight
  layer_tags(model)                   which Conv2d/Linear layers are first/last/depthwise/se
  ternarize_model(model, cfg)         swap layers in place according to cfg
  freeze_ternary(model)               replace ternary layers by plain layers with frozen w_t (for export)
"""
from typing import Any, Dict, Set, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops.misc import SqueezeExcitation


# ---------------------------------------------------------------- quantizer
def ternarize_weight(
    w: torch.Tensor, t: float = 0.7, per_channel: bool = True
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (w_t, alpha, delta). Not differentiable on its own; see _ste_ternarize.

    For per_channel, statistics reduce over every dim except dim 0 (output channel),
    and alpha/delta have shape (C_out, 1, ..., 1) so they broadcast against w.
    For per_layer they are 0-dim tensors.
    """
    w_abs = w.detach().abs()
    dims = tuple(range(1, w.dim())) if per_channel else tuple(range(w.dim()))
    delta = t * w_abs.mean(dim=dims, keepdim=per_channel)
    mask = (w_abs > delta).to(w.dtype)
    # Mean of |w| over the kept weights; clamp avoids 0/0 if a channel is entirely pruned.
    alpha = (w_abs * mask).sum(dim=dims, keepdim=per_channel) / mask.sum(
        dim=dims, keepdim=per_channel
    ).clamp_min(1.0)
    w_t = alpha * torch.sign(w.detach()) * mask
    return w_t, alpha, delta


def _ste_ternarize(w: torch.Tensor, t: float, per_channel: bool) -> torch.Tensor:
    """Forward: ternary weights. Backward: identity (STE), gradient goes to latent w."""
    w_t, _, _ = ternarize_weight(w, t, per_channel)
    return w + (w_t - w).detach()


# ---------------------------------------------------------------- layers
class TernaryConv2d(nn.Conv2d):
    """nn.Conv2d whose weight is ternarized on every forward.

    Parameter names (weight, bias) are unchanged, so state_dicts are compatible
    with the FP32 model and with ternarize_model() applied to a fresh model.
    """

    def __init__(self, *args: Any, t: float = 0.7, per_channel: bool = True, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.t = t
        self.per_channel = per_channel

    @classmethod
    def from_float(cls, conv: nn.Conv2d, t: float, per_channel: bool) -> "TernaryConv2d":
        """Build from an existing Conv2d, sharing its weight/bias as latent parameters."""
        new = cls(
            conv.in_channels, conv.out_channels, conv.kernel_size,
            stride=conv.stride, padding=conv.padding, dilation=conv.dilation,
            groups=conv.groups, bias=conv.bias is not None, padding_mode=conv.padding_mode,
            t=t, per_channel=per_channel,
            device=conv.weight.device, dtype=conv.weight.dtype,
        )
        new.weight = conv.weight
        new.bias = conv.bias
        return new

    def ternary_weight(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(w_t, alpha, delta) for the current latent weight (no gradient)."""
        return ternarize_weight(self.weight, self.t, self.per_channel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._conv_forward(x, _ste_ternarize(self.weight, self.t, self.per_channel), self.bias)

    def extra_repr(self) -> str:
        mode = "per_channel" if self.per_channel else "per_layer"
        return f"{super().extra_repr()}, t={self.t}, alpha={mode}"


class TernaryLinear(nn.Linear):
    """nn.Linear whose weight is ternarized on every forward."""

    def __init__(self, *args: Any, t: float = 0.7, per_channel: bool = True, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.t = t
        self.per_channel = per_channel

    @classmethod
    def from_float(cls, fc: nn.Linear, t: float, per_channel: bool) -> "TernaryLinear":
        new = cls(
            fc.in_features, fc.out_features, bias=fc.bias is not None,
            t=t, per_channel=per_channel,
            device=fc.weight.device, dtype=fc.weight.dtype,
        )
        new.weight = fc.weight
        new.bias = fc.bias
        return new

    def ternary_weight(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return ternarize_weight(self.weight, self.t, self.per_channel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, _ste_ternarize(self.weight, self.t, self.per_channel), self.bias)

    def extra_repr(self) -> str:
        mode = "per_channel" if self.per_channel else "per_layer"
        return f"{super().extra_repr()}, t={self.t}, alpha={mode}"


TERNARY_TYPES = (TernaryConv2d, TernaryLinear)


# ---------------------------------------------------------------- layer selection
def is_depthwise(m: nn.Module) -> bool:
    return isinstance(m, nn.Conv2d) and m.groups > 1 and m.groups == m.in_channels


def layer_tags(model: nn.Module) -> Dict[str, Set[str]]:
    """Map each Conv2d/Linear name -> tags in {'first', 'last', 'depthwise', 'se'}.

    'first'/'last' are the first and last weighted layers in module registration order
    (stem conv and classifier for every model in this repo). 'se' marks layers inside a
    torchvision SqueezeExcitation block.
    """
    se_prefixes = [n for n, m in model.named_modules() if isinstance(m, SqueezeExcitation)]
    weighted = [(n, m) for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]

    tags: Dict[str, Set[str]] = {}
    for n, m in weighted:
        t: Set[str] = set()
        if is_depthwise(m):
            t.add("depthwise")
        if any(n.startswith(p + ".") for p in se_prefixes):
            t.add("se")
        tags[n] = t
    tags[weighted[0][0]].add("first")
    tags[weighted[-1][0]].add("last")
    return tags


def _set_submodule(model: nn.Module, name: str, new: nn.Module) -> None:
    parent_name, _, child = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    setattr(parent, child, new)


def ternarize_model(model: nn.Module, cfg: Dict[str, Any]) -> nn.Module:
    """Replace Conv2d/Linear layers by ternary drop-ins, in place.

    cfg keys (all optional):
      t (float, 0.7), alpha ("per_channel" | "per_layer"),
      keep_first_fp32, keep_last_fp32, keep_depthwise_fp32, keep_se_fp32 (bool, False).
    Layers matching any enabled keep_* rule stay FP32.
    """
    t = float(cfg.get("t", 0.7))
    alpha_mode = cfg.get("alpha", "per_channel")
    if alpha_mode not in ("per_channel", "per_layer"):
        raise ValueError(f"alpha must be per_channel|per_layer, got {alpha_mode}")
    per_channel = alpha_mode == "per_channel"

    keep = {
        tag for tag, flag in [
            ("first", cfg.get("keep_first_fp32", False)),
            ("last", cfg.get("keep_last_fp32", False)),
            ("depthwise", cfg.get("keep_depthwise_fp32", False)),
            ("se", cfg.get("keep_se_fp32", False)),
        ] if flag
    }

    for name, tags in layer_tags(model).items():
        if tags & keep:
            continue
        m = model.get_submodule(name)
        if isinstance(m, TERNARY_TYPES):
            continue  # already ternary
        if isinstance(m, nn.Conv2d):
            _set_submodule(model, name, TernaryConv2d.from_float(m, t, per_channel))
        elif isinstance(m, nn.Linear):
            _set_submodule(model, name, TernaryLinear.from_float(m, t, per_channel))
    return model


@torch.no_grad()
def freeze_ternary(model: nn.Module) -> nn.Module:
    """Replace every ternary layer with a plain Conv2d/Linear holding w_t, in place.

    The result has no quantizer ops, so torch.export sees ordinary conv/linear.
    """
    for name, m in list(model.named_modules()):
        if isinstance(m, TernaryConv2d):
            plain: nn.Module = nn.Conv2d(
                m.in_channels, m.out_channels, m.kernel_size,
                stride=m.stride, padding=m.padding, dilation=m.dilation,
                groups=m.groups, bias=m.bias is not None, padding_mode=m.padding_mode,
                device=m.weight.device, dtype=m.weight.dtype,
            )
        elif isinstance(m, TernaryLinear):
            plain = nn.Linear(
                m.in_features, m.out_features, bias=m.bias is not None,
                device=m.weight.device, dtype=m.weight.dtype,
            )
        else:
            continue
        plain.weight.copy_(m.ternary_weight()[0])
        if m.bias is not None:
            plain.bias.copy_(m.bias)
        _set_submodule(model, name, plain)
    return model


def ternary_layers(model: nn.Module) -> Dict[str, Union[TernaryConv2d, TernaryLinear]]:
    """All ternary layers by name (for eval statistics)."""
    return {n: m for n, m in model.named_modules() if isinstance(m, TERNARY_TYPES)}

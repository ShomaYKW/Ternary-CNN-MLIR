"""MobileNetV3-Small adapted for CIFAR-10 (32x32 input).

CIFAR adaptation (only change vs. torchvision):
  - Stem conv stride 2 -> 1.
  Overall downsampling becomes 16x, so the final feature map is 2x2 instead of 1x1.

Note: torchvision's BatchNorm uses eps=0.001, momentum=0.01 (ImageNet setting), so
running stats adapt slowly; early QAT val accuracy may lag while they catch up.

Layer tagging (first / last / depthwise / se) lives in train.ternary.layer_tags().
"""
import torch.nn as nn
from torchvision.models.mobilenetv3 import MobileNetV3, _mobilenet_v3_conf  # private API (torchvision >= 0.13)


def mobilenetv3_small_cifar(num_classes: int = 10, width_mult: float = 1.0,
                            dropout: float = 0.2) -> MobileNetV3:
    setting, last_channel = _mobilenet_v3_conf("mobilenet_v3_small", width_mult=width_mult)
    model = MobileNetV3(setting, last_channel, num_classes=num_classes, dropout=dropout)
    model.features[0][0].stride = (1, 1)  # stem conv: no downsampling
    _init_weights(model)
    return model


def _init_weights(model: nn.Module) -> None:
    """Same init scheme as torchvision MobileNetV3."""
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.01)
            nn.init.zeros_(m.bias)


if __name__ == "__main__":
    # Run from the repo root: python -m model.mobilnet
    from train.ternary import layer_tags

    model = mobilenetv3_small_cifar()
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    for name, t in layer_tags(model).items():
        if t:
            print(f"{name:40s} {sorted(t)}")

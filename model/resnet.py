"""CIFAR-adapted ResNets: ResNet-8 (MLPerf Tiny) and ResNet-18.

Both models take 3x32x32 inputs. The first conv is named ``conv1`` and the
classifier ``fc`` in both, so ternarization code can find the first/last layer.
"""

from typing import List, Type, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# ResNet-8 (MLPerf Tiny image-classification reference model)
# ---------------------------------------------------------------------------

class TinyBlock(nn.Module):
    """MLPerf Tiny residual block: conv-BN-ReLU-conv-BN, add shortcut, ReLU.

    When the block downsamples, the shortcut is a strided 1x1 conv *with bias and
    without BN*, matching the reference Keras model.
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

        # Identity shortcut unless the shape changes.
        self.shortcut: nn.Module = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ResNet8(nn.Module):
    """ResNet-8: 3x3 stem (16 ch), three stacks of one block each (16/32/64 ch),
    global average pool, linear classifier."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.stack1 = TinyBlock(16, 16, stride=1)  # 32x32
        self.stack2 = TinyBlock(16, 32, stride=2)  # 16x16
        self.stack3 = TinyBlock(32, 64, stride=2)  # 8x8
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.stack3(self.stack2(self.stack1(out)))
        out = torch.flatten(self.pool(out), 1)
        return self.fc(out)


# ---------------------------------------------------------------------------
# ResNet-18 (CIFAR variant: 3x3 stride-1 stem, no maxpool)
# ---------------------------------------------------------------------------

class BasicBlock(nn.Module):
    """Standard ResNet basic block with a 1x1 conv + BN projection shortcut."""

    expansion: int = 1

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

        self.shortcut: nn.Module = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ResNetCIFAR(nn.Module):
    """ResNet for 32x32 inputs. Stages run at 32/16/8/4 spatial resolution."""

    def __init__(
        self,
        block: Type[BasicBlock],
        num_blocks: List[int],
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.in_ch = 64
        # CIFAR stem: 3x3 stride-1 conv, no maxpool (ImageNet uses 7x7/2 + maxpool).
        self.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(
        self, block: Type[BasicBlock], out_ch: int, n: int, stride: int
    ) -> nn.Sequential:
        # Only the first block of a stage downsamples.
        layers: List[nn.Module] = []
        for s in [stride] + [1] * (n - 1):
            layers.append(block(self.in_ch, out_ch, s))
            self.in_ch = out_ch * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer4(self.layer3(self.layer2(self.layer1(out))))
        out = torch.flatten(self.pool(out), 1)
        return self.fc(out)


def _init_weights(model: nn.Module) -> None:
    """He-normal init for convs (as in the MLPerf Tiny reference), unit BN."""
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)


def resnet8(num_classes: int = 10) -> ResNet8:
    model = ResNet8(num_classes)
    _init_weights(model)
    return model


def resnet18(num_classes: int = 10) -> ResNetCIFAR:
    model = ResNetCIFAR(BasicBlock, [2, 2, 2, 2], num_classes)
    _init_weights(model)
    return model


def get_resnet(name: str, num_classes: int = 10) -> Union[ResNet8, ResNetCIFAR]:
    """Build a ResNet by name: 'resnet8' or 'resnet18'."""
    builders = {"resnet8": resnet8, "resnet18": resnet18}
    if name not in builders:
        raise ValueError(f"Unknown model '{name}'; choose from {list(builders)}")
    return builders[name](num_classes)


if __name__ == "__main__":
    # Quick shape check: python -m model.resnet
    for name in ("resnet8", "resnet18"):
        net = get_resnet(name)
        y = net(torch.randn(2, 3, 32, 32))
        n_params = sum(p.numel() for p in net.parameters())
        print(f"{name}: output {tuple(y.shape)}, {n_params:,} params")

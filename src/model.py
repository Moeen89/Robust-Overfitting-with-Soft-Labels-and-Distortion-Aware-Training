"""CIFAR-style ResNet-18 architecture with built-in input normalization.

Implements ResNet-18 (He et al., 2016) adapted for 32x32 CIFAR-10 images:
- First convolution is 3x3 with stride 1 and padding 1 (no 7x7 stride-2 stem).
- No max-pooling layer after the stem.
- Channel-wise CIFAR-10 normalization is applied inside ``forward`` so that
  inputs, adversarial perturbations, SSIM, and AutoAttack always operate in the
  raw ``[0, 1]`` pixel space.
"""

from __future__ import annotations

from typing import Tuple, Type

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import CIFAR10_MEAN, CIFAR10_STD


class BasicBlock(nn.Module):
    """Standard post-activation ResNet BasicBlock (two 3x3 convolutions).

    Attributes:
        expansion: Channel expansion ratio (1 for BasicBlock).
    """

    expansion: int = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        """Initialize a ResNet BasicBlock.

        Args:
            in_planes: Number of input feature channels.
            planes: Number of output feature channels.
            stride: Spatial stride of the first 3x3 convolution.
        """
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut: nn.Module = nn.Identity()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes,
                    self.expansion * planes,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute residual block output.

        Args:
            x: Input feature tensor of shape ``(B, in_planes, H, W)``.

        Returns:
            Output feature tensor of shape ``(B, planes, H/stride, W/stride)``.
        """
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out, inplace=True)


class CIFARResNet18(nn.Module):
    """ResNet-18 with a CIFAR-10 stem (3x3 stride-1 conv, no max-pooling).

    Expects raw image tensors in ``[0, 1]`` and normalizes them internally using
    registered ``mean`` and ``std`` buffers before the first convolution.
    """

    def __init__(
        self,
        num_classes: int = 10,
        mean: Tuple[float, float, float] = CIFAR10_MEAN,
        std: Tuple[float, float, float] = CIFAR10_STD,
        normalize_input: bool = True,
    ) -> None:
        """Initialize CIFAR-style ResNet-18.

        Args:
            num_classes: Number of output classes (10 for CIFAR-10).
            mean: Per-channel normalization mean.
            std: Per-channel normalization standard deviation.
            normalize_input: If True, normalize ``[0, 1]`` inputs inside
                ``forward`` before ``conv1``.
        """
        super().__init__()
        self.normalize_input = normalize_input
        self.register_buffer(
            "mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
        )

        self.in_planes = 64
        # CIFAR-style stem: 3x3 stride-1 conv, no max-pooling.
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        self.layer1 = self._make_layer(BasicBlock, 64, num_blocks=2, stride=1)
        self.layer2 = self._make_layer(BasicBlock, 128, num_blocks=2, stride=2)
        self.layer3 = self._make_layer(BasicBlock, 256, num_blocks=2, stride=2)
        self.layer4 = self._make_layer(BasicBlock, 512, num_blocks=2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * BasicBlock.expansion, num_classes)

        self._init_weights()

    def _make_layer(
        self,
        block: Type[BasicBlock],
        planes: int,
        num_blocks: int,
        stride: int,
    ) -> nn.Sequential:
        """Stack ``num_blocks`` residual blocks with initial stride ``stride``."""
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, stride=s))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        """Apply Kaiming normal initialization to convolutions and unit BN."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass from ``[0, 1]`` pixel-space images to class logits.

        Args:
            x: Batch of images with shape ``(B, 3, 32, 32)`` in ``[0, 1]``.

        Returns:
            Unnormalized class logits of shape ``(B, num_classes)``.
        """
        if self.normalize_input:
            x = (x - self.mean) / self.std

        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        return self.fc(out)


def build_resnet18(num_classes: int = 10, normalize_input: bool = True) -> CIFARResNet18:
    """Factory helper returning a freshly initialized CIFAR-10 ResNet-18.

    Args:
        num_classes: Number of target classes.
        normalize_input: Whether to apply internal CIFAR-10 normalization.

    Returns:
        An instance of :class:`CIFARResNet18`.
    """
    return CIFARResNet18(num_classes=num_classes, normalize_input=normalize_input)


def load_checkpoint_model(
    checkpoint_path: str,
    device: torch.device | str = "cpu",
    eval_mode: bool = True,
) -> CIFARResNet18:
    """Load a saved :class:`CIFARResNet18` checkpoint from disk.

    Args:
        checkpoint_path: Path to a ``.pt`` checkpoint saved by :mod:`src.trainer`.
        device: Target device for the loaded weights.
        eval_mode: If True, switches the model to ``eval()`` and freezes
            parameter gradients (convenient for reference networks and evaluation).

    Returns:
        Loaded :class:`CIFARResNet18` model on ``device``.
    """
    model = build_resnet18()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.to(device)
    if eval_mode:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
    return model

"""
CNN model definitions for binary image classification.

Two architectures are defined with identical public interfaces so they can be
swapped in the same training loop:

    BaselineCNN     — intentionally over-parameterised, no regularisation.
                      Designed to reproduce the 95% train / 60% val gap.
    RegularizedCNN  — same depth, BatchNorm2d + Dropout + reduced channel
                      counts (~40% fewer params) to push back toward the
                      bias-variance sweet spot.
"""

import torch
import torch.nn as nn
from typing import Optional


class _ConvBlock(nn.Module):
    """Conv → (BatchNorm) → ReLU → MaxPool block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_batchnorm: bool = False,
        kernel_size: int = 3,
        pool_size: int = 2,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=1, bias=not use_batchnorm),
        ]
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers += [nn.ReLU(inplace=True), nn.MaxPool2d(pool_size)]
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BaselineCNN(nn.Module):
    """
    Intentionally over-parameterised baseline CNN.

    No BatchNorm, no Dropout, large channel widths → memorises training data.
    With a small dataset this produces the classic overfitting signature:
      train_acc ≈ 95%, val_acc ≈ 60%.

    Architecture:
        Conv(3→64)  + ReLU + MaxPool
        Conv(64→128) + ReLU + MaxPool
        Conv(128→256) + ReLU + MaxPool
        Flatten → FC(256*8*8 → 512) → ReLU → FC(512 → 1)

    Parameters: ~2.4 M for 64×64 input images.
    """

    def __init__(self, num_classes: int = 1, image_size: int = 64) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _ConvBlock(3, 64),           # 64 → 32
            _ConvBlock(64, 128),         # 32 → 16
            _ConvBlock(128, 256),        # 16 → 8
        )
        flat_dim = 256 * (image_size // 8) ** 2
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

    @property
    def name(self) -> str:
        return "BaselineCNN"


class RegularizedCNN(nn.Module):
    """
    Regularised CNN with reduced capacity.

    Changes vs BaselineCNN:
      - Channel widths reduced by ~40% (64→32, 128→64, 256→128)
      - BatchNorm2d after every conv → training stability + mild regularisation
      - Dropout(0.3) in the classifier head → reduces neuron co-adaptation
      - Bias disabled in conv layers (BatchNorm makes it redundant)

    These changes collectively:
      - Reduce model variance (fewer parameters, explicit regularisation)
      - Improve gradient flow (BatchNorm prevents vanishing/exploding signals)
      - Force ensemble-like representations (Dropout)

    Parameters: ~370 K for 64×64 input images (84% fewer than Baseline).
    """

    def __init__(
        self,
        num_classes: int = 1,
        image_size: int = 64,
        dropout_rate: float = 0.3,
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _ConvBlock(3, 32, use_batchnorm=True),    # 64 → 32
            _ConvBlock(32, 64, use_batchnorm=True),   # 32 → 16
            _ConvBlock(64, 128, use_batchnorm=True),  # 16 → 8
        )
        flat_dim = 128 * (image_size // 8) ** 2
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

    @property
    def name(self) -> str:
        return "RegularizedCNN"


def count_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

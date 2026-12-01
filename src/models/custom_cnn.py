"""Custom convolutional network designed and trained from scratch."""

from __future__ import annotations

import torch
from torch import nn

from .. import NUM_CLASSES


class CustomCNN(nn.Module):
    """A compact VGG-style CNN for 1x28x28 grayscale digits.

    Three double-convolution blocks (32/64/128 channels), batch normalization,
    max pooling, global average pooling, and a small classifier head. The model
    is intentionally modest: MADBase has 70k samples, so a very deep network
    would add cost without a clear benefit.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.30,
        in_channels: int = 1,
    ) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        self.num_classes = num_classes
        self.dropout = float(dropout)
        self.in_channels = in_channels

        def block(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
            )

        self.features = nn.Sequential(
            block(in_channels, 32),
            block(32, 64),
            block(64, 128),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 96),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout),
            nn.Linear(96, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"CustomCNN expects [N,{self.in_channels},28,28], got {tuple(x.shape)}"
            )
        return self.classifier(self.pool(self.features(x)))

    def model_config(self) -> dict:
        return {
            "num_classes": self.num_classes,
            "dropout": self.dropout,
            "in_channels": self.in_channels,
        }

    def count_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

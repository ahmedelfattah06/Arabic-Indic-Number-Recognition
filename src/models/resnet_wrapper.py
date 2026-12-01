"""ResNet18 transfer-learning wrapper with self-contained input adaptation.

The shared pipeline always produces 1x28x28 grayscale crops. This wrapper owns
every ResNet-specific transformation:
1. repeat the grayscale channel to three channels;
2. resize to a configurable resolution (112 by default on a 4 GB GPU);
3. apply ImageNet mean/std normalization.

Segmentation and the CustomCNN pipeline are never changed for ResNet.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from .. import NUM_CLASSES

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ResNet18DigitClassifier(nn.Module):
    """ImageNet-pretrained ResNet18 adapted to ten digit classes."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        input_size: int = 112,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        if input_size < 32:
            raise ValueError("input_size must be at least 32 for ResNet18.")
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Linear(in_features, num_classes)
        self.backbone = backbone
        self.num_classes = num_classes
        self.input_size = int(input_size)
        self.pretrained = bool(pretrained)
        self.register_buffer(
            "pixel_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=True
        )
        self.register_buffer(
            "pixel_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=True
        )
        if freeze_backbone:
            self.freeze_backbone()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError(f"ResNet wrapper expects [N,1,28,28], got {tuple(x.shape)}")
        x = x.repeat(1, 3, 1, 1)
        if x.shape[-2:] != (self.input_size, self.input_size):
            x = F.interpolate(
                x,
                size=(self.input_size, self.input_size),
                mode="bilinear",
                align_corners=False,
            )
        x = (x - self.pixel_mean) / self.pixel_std
        return self.backbone(x)

    # ------------------------------------------------------------------
    # Fine-tuning controls
    # ------------------------------------------------------------------
    def freeze_backbone(self) -> None:
        """Stage 1: train only the new 10-class head."""
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        for parameter in self.backbone.fc.parameters():
            parameter.requires_grad = True

    def unfreeze_layer4(self) -> None:
        """Stage 2: adapt the last residual stage plus the classifier."""
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        for parameter in self.backbone.layer4.parameters():
            parameter.requires_grad = True
        for parameter in self.backbone.fc.parameters():
            parameter.requires_grad = True

    def unfreeze_all(self) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad = True

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [parameter for parameter in self.parameters() if parameter.requires_grad]

    def model_config(self) -> dict:
        return {
            "num_classes": self.num_classes,
            "input_size": self.input_size,
            "pretrained": self.pretrained,
            "_pretrained_weights_note": "Build with pretrained=False when loading a checkpoint.",
        }

    def count_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

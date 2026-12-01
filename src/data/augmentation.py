"""Mild, label-preserving augmentation for handwritten digits.

The canonical representation is already normalized. Augmentation is limited to
geometric jitter, small blur, and occasional noise; aggressive color or crop
augmentation would not resemble handwriting and could damage thin strokes.
Arabic-Indic ٠ and ٥ are distinguished by a small mark, so rotations are kept
small and no cut-out/erasing is enabled by default.

Augmentation is applied to the in-memory tensor copy only; the prepared arrays
on disk are never altered, and validation/test loaders use no augmentation.

ResNet-specific resizing/normalization is intentionally absent here.
"""

from __future__ import annotations

from typing import Any

import torch
from torchvision.transforms import Compose, GaussianBlur, RandomAffine, RandomApply
from torchvision.transforms import InterpolationMode


def build_train_transform(
    degrees: float = 7.0,
    translate: float = 0.06,
    scale: tuple[float, float] = (0.92, 1.08),
    blur_probability: float = 0.15,
):
    """Return the training transform for a ``[1, 28, 28]`` tensor."""
    return Compose(
        [
            RandomAffine(
                degrees=degrees,
                translate=(translate, translate),
                scale=scale,
                interpolation=InterpolationMode.BILINEAR,
                fill=0,
            ),
            RandomApply(
                [GaussianBlur(kernel_size=3, sigma=(0.1, 0.7))],
                p=blur_probability,
            ),
        ]
    )


def build_eval_transform():
    """Validation/test inputs are used exactly as stored."""
    return None


def build_train_transform_from_config(config: dict[str, Any]):
    """Build the training transform from ``configs/data_config.yaml``.

    Returns ``None`` when ``dataloader.augmentation.enabled`` is false.
    """
    augmentation = config.get("dataloader", {}).get("augmentation", {})
    if not bool(augmentation.get("enabled", True)):
        return None
    return build_train_transform(
        degrees=float(augmentation.get("degrees", 7.0)),
        translate=float(augmentation.get("translate", 0.06)),
        scale=(
            float(augmentation.get("scale_min", 0.92)),
            float(augmentation.get("scale_max", 1.08)),
        ),
        blur_probability=float(augmentation.get("blur_probability", 0.15)),
    )


class AddGaussianNoise:
    """Optional tensor noise transform (kept separate for clarity)."""

    def __init__(self, std: float = 0.03, probability: float = 0.2):
        self.std = std
        self.probability = probability

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() >= self.probability:
            return tensor
        noisy = tensor + torch.randn_like(tensor) * self.std
        return torch.clamp(noisy, 0.0, 1.0)

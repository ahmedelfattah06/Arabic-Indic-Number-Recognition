"""Synthetic handwriting helpers for segmentation/pipeline tests.

Kept separate from ``conftest.py`` so test configuration remains minimal.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch


def make_page(
    digit_masks: list[np.ndarray],
    *,
    spacing: int = 10,
    height: int = 80,
    margin: int = 12,
) -> np.ndarray:
    """Place white digit masks on a white page with dark ink."""
    width = margin * 2 + sum(mask.shape[1] for mask in digit_masks) + spacing * (len(digit_masks) - 1)
    page = np.full((height, width), 255, dtype=np.uint8)
    x = margin
    for mask in digit_masks:
        mask = mask.astype(np.uint8)
        h, w = mask.shape
        y = (height - h) // 2
        region = page[y : y + h, x : x + w]
        page[y : y + h, x : x + w] = np.minimum(region, 255 - mask)
        x += w + spacing
    return page


def vertical_stroke(width: int = 8, height: int = 40) -> np.ndarray:
    """A solid vertical bar, wide enough to resemble an isolated digit."""
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[:, 1:-1] = 255
    return mask


def dot_mask(radius: int = 3) -> np.ndarray:
    size = radius * 2 + 3
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(mask, (size // 2, size // 2), radius, 255, -1)
    return mask


class ConstantModel(torch.nn.Module):
    """Returns a fixed class so pipeline tests do not depend on training."""

    def __init__(self, label: int = 3):
        super().__init__()
        self.label = int(label)
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros((x.shape[0], 10), dtype=torch.float32, device=x.device)
        logits[:, self.label] = 20.0
        return logits + self.anchor * 0.0

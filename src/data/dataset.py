"""PyTorch ``Dataset`` for canonical 28x28 Arabic-Indic digit images.

The stored representation is uint8 ``(N, 28, 28)`` (white ink on black). Items
are returned as ``(float32 tensor[1, 28, 28] in [0, 1], int label)``. Any
augmentation is applied to the tensor copy, never to the stored array, so the
prepared dataset on disk stays immutable.

Both the Custom CNN and ResNet18 consume this exact contract. Channel
repetition, resizing, and ImageNet normalization belong to the ResNet wrapper.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .. import ARABIC_DIGITS, NUM_CLASSES


class ArabicDigitDataset(Dataset):
    """In-memory dataset of canonical digit images and integer labels."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
        *,
        split: str | None = None,
        source_indices: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        images = np.asarray(images)
        labels = np.asarray(labels)
        if images.ndim != 3 or images.shape[1:] != (28, 28):
            raise ValueError(f"Expected images shaped (N, 28, 28), got {images.shape}")
        if images.dtype != np.uint8:
            raise ValueError(
                f"Prepared images must be uint8 in [0, 255], got {images.dtype}. "
                "Run the data preparation step instead of passing raw floats."
            )
        if labels.shape != (images.shape[0],):
            raise ValueError("Images and labels have inconsistent lengths.")
        if not np.issubdtype(labels.dtype, np.integer):
            raise ValueError(f"Labels must be integers, got {labels.dtype}")
        if labels.min() < 0 or labels.max() >= NUM_CLASSES:
            raise ValueError(f"Labels must be in [0, {NUM_CLASSES - 1}].")
        if source_indices is not None and len(source_indices) != images.shape[0]:
            raise ValueError("source_indices must have one entry per image.")

        self.images = images
        self.labels = labels.astype(np.int64, copy=False)
        self.transform = transform
        self.split = split
        self.source_indices = (
            None if source_indices is None else np.asarray(source_indices, dtype=np.int64)
        )

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image = torch.from_numpy(self.images[index]).float().div_(255.0).unsqueeze(0)
        if self.transform is not None:
            image = self.transform(image)
            if not torch.is_floating_point(image):  # pragma: no cover - defensive
                raise TypeError("Transform must return a floating-point tensor.")
        return image, int(self.labels[index])

    def __repr__(self) -> str:
        split = f", split={self.split!r}" if self.split else ""
        return f"ArabicDigitDataset(n={len(self)}, classes={NUM_CLASSES}{split})"

    @property
    def class_names(self) -> tuple[str, ...]:
        """Arabic-Indic display names indexed by integer label."""
        return ARABIC_DIGITS

    def class_counts(self) -> dict[str, int]:
        """Counts keyed by Arabic-Indic digit, suitable for reporting."""
        counts = np.bincount(self.labels, minlength=NUM_CLASSES)
        return {ARABIC_DIGITS[i]: int(counts[i]) for i in range(NUM_CLASSES)}

    def subset(self, indices: Sequence[int] | np.ndarray) -> "ArabicDigitDataset":
        """Return a dataset over selected rows (pixel arrays are not modified)."""
        indices = np.asarray(indices)
        source = None if self.source_indices is None else self.source_indices[indices]
        return ArabicDigitDataset(
            self.images[indices],
            self.labels[indices],
            transform=self.transform,
            split=self.split,
            source_indices=source,
        )


def load_processed_split(processed_dir: str | Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Load the ``images.npy`` / ``labels.npy`` pair for a prepared split."""
    split = split.lower()
    if split not in {"train", "validation", "test"}:
        raise ValueError("split must be train, validation, or test")
    directory = Path(processed_dir) / split
    images_path = directory / "images.npy"
    labels_path = directory / "labels.npy"
    if not images_path.is_file() or not labels_path.is_file():
        raise FileNotFoundError(
            f"Processed split not found in {directory}. "
            "Run `python scripts/prepare_data.py prepare` first."
        )
    images = np.load(images_path, allow_pickle=False)
    labels = np.load(labels_path, allow_pickle=False)
    if images.shape[0] != labels.shape[0]:
        raise ValueError(f"{directory}: {len(images)} images but {len(labels)} labels.")
    return images, labels


def class_distribution(labels: np.ndarray) -> dict[str, int]:
    """Counts keyed by Arabic-Indic digit, suitable for display/reporting."""
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=NUM_CLASSES)
    return {ARABIC_DIGITS[i]: int(counts[i]) for i in range(NUM_CLASSES)}


class SubsetWithTransform(Dataset):
    """Apply a transform to an existing dataset without copying arrays."""

    def __init__(self, dataset: Dataset, indices: np.ndarray | list[int], transform=None):
        self.dataset = dataset
        self.indices = np.asarray(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        image, label = self.dataset[int(self.indices[item])]
        if self.transform is not None:
            image = self.transform(image)
        return image, label

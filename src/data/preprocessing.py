"""Dataset-level preprocessing for MADBase digit images.

The *pixel* transform itself lives in :mod:`src.preprocessing` and is shared
with inference/segmentation, so training and deployment cannot drift apart.
This module only adds array-level helpers used by the data pipeline:

* polarity verification (MADBase is white ink on black);
* canonicalization of a whole ``uint8`` array to the 28x28 contract;
* supports (shape/dtype/blank checks) and stable hashing for duplicate audits.

Canonical contract (also used by :class:`ArabicDigitDataset`):

* ``(28, 28)`` grayscale, uint8 in the prepared arrays and float32 in ``[0, 1]``
  when handed to a model;
* white digit on a black background;
* the digit is cropped to its ink, scaled so its longest side is at most 20 px,
  and centered by center of mass. No rotation, shear, elastic warp, or
  contrast inversion is applied, because those can alter digit identity.

ResNet-specific channel repetition, resizing, and ImageNet normalization are
deliberately **not** performed here; ``ResNet18DigitClassifier`` owns them.
"""

from __future__ import annotations

import hashlib
from typing import Iterable, Sequence

import numpy as np

from ..preprocessing import (
    CANONICAL_SIZE,
    CONTENT_SIZE,
    ImageLoadError,
    border_median,
    load_image,
    prepare_digit_image,
    preprocess_training_digit,
    to_grayscale,
)

__all__ = [
    "CANONICAL_SIZE",
    "CONTENT_SIZE",
    "ImageLoadError",
    "border_median",
    "load_image",
    "prepare_digit_image",
    "preprocess_training_digit",
    "to_grayscale",
    "canonicalize_image",
    "canonicalize_to_uint8",
    "canonicalize_dataset",
    "foreground_is_bright",
    "ensure_foreground_bright",
    "image_sha1",
    "array_sha1",
    "is_blank",
    "is_constant",
    "validate_canonical_array",
    "pixel_statistics",
]

# A light border means the source uses dark ink on light paper and must be
# inverted. MADBase borders are near zero, so this is a no-op for the dataset.
LIGHT_BORDER_THRESHOLD = 110.0


def foreground_is_bright(image: np.ndarray, fraction: float = 0.03) -> bool:
    """Return True when the image border is dark (white ink on black)."""
    gray = to_grayscale(image)
    return border_median(gray, fraction) <= LIGHT_BORDER_THRESHOLD


def ensure_foreground_bright(image: np.ndarray) -> np.ndarray:
    """Return a uint8 grayscale image with bright ink on a dark background."""
    gray = to_grayscale(image)
    if not foreground_is_bright(gray):
        gray = 255 - gray
    return np.ascontiguousarray(gray)


def canonicalize_image(
    image: np.ndarray,
    *,
    size: int = CANONICAL_SIZE,
    content_size: int = CONTENT_SIZE,
) -> np.ndarray:
    """Canonicalize one grayscale digit crop to float32 ``size x size`` in [0, 1]."""
    canonical = prepare_digit_image(image, size=size, content_size=content_size)
    return np.ascontiguousarray(canonical, dtype=np.float32)


def canonicalize_to_uint8(
    image: np.ndarray,
    *,
    size: int = CANONICAL_SIZE,
    content_size: int = CONTENT_SIZE,
) -> np.ndarray:
    """Canonicalize one image to the uint8 storage representation.

    Rounding to nearest is used (rather than truncation) so a stored value is
    the closest 8-bit representation of the canonical float image.
    """
    canonical = canonicalize_image(image, size=size, content_size=content_size)
    return np.clip(np.rint(canonical * 255.0), 0, 255).astype(np.uint8)


def canonicalize_dataset(
    images: np.ndarray,
    *,
    size: int = CANONICAL_SIZE,
    content_size: int = CONTENT_SIZE,
    progress: bool = False,
) -> np.ndarray:
    """Apply :func:`canonicalize_to_uint8` to every image in an ``(N, H, W)`` array.

    The raw dataset is never modified in place: a new uint8 array is returned.
    """
    images = np.asarray(images)
    if images.ndim != 3:
        raise ValueError(f"Expected an (N, H, W) array, got {images.shape}")
    if images.dtype != np.uint8:
        raise ValueError(f"Expected raw uint8 images, got {images.dtype}")
    output = np.empty((images.shape[0], size, size), dtype=np.uint8)
    iterator: Iterable[int] = range(images.shape[0])
    if progress:
        try:
            from tqdm import tqdm

            iterator = tqdm(iterator, desc="canonicalize", unit="img")
        except ImportError:  # pragma: no cover - optional dependency
            pass
    for index in iterator:
        output[index] = canonicalize_to_uint8(
            images[index], size=size, content_size=content_size
        )
    return output


def image_sha1(image: np.ndarray) -> str:
    """Stable SHA-1 of pixel bytes, used for exact-duplicate detection."""
    array = np.ascontiguousarray(image)
    return hashlib.sha1(array.tobytes()).hexdigest()


def array_sha1(images: np.ndarray, *, sample: int | None = None) -> str:
    """SHA-1 of an image array (or of the first ``sample`` images)."""
    array = np.ascontiguousarray(images)
    payload = array if sample is None else array[:sample]
    return hashlib.sha1(payload.tobytes()).hexdigest()


def is_blank(image: np.ndarray, threshold: float = 0.0) -> bool:
    """True when an image contains no foreground signal above ``threshold``."""
    return bool(float(np.max(image)) <= threshold)


def is_constant(image: np.ndarray) -> bool:
    """True when every pixel has the same value (no usable stroke)."""
    return bool(float(np.max(image)) == float(np.min(image)))


def validate_canonical_array(
    images: np.ndarray,
    labels: Sequence[int] | np.ndarray | None = None,
    *,
    num_classes: int = 10,
    require_uint8: bool = True,
) -> dict[str, int]:
    """Validate a prepared split and return simple integrity counters.

    The checks are intentionally cheap enough to run in tests and at load time.
    A prepared split must be float-free uint8 ``(N, 28, 28)`` with no blank or
    constant rows and labels in ``[0, num_classes)``.
    """
    images = np.asarray(images)
    if images.ndim != 3 or images.shape[1:] != (28, 28):
        raise ValueError(f"Expected images shaped (N, 28, 28), got {images.shape}")
    if require_uint8 and images.dtype != np.uint8:
        raise ValueError(f"Prepared images must be uint8, got {images.dtype}")

    flat = images.reshape(images.shape[0], -1)
    blank = int(np.count_nonzero(flat.max(axis=1) == 0))
    constant = int(np.count_nonzero(flat.max(axis=1) == flat.min(axis=1)))
    if blank:
        raise ValueError(f"Prepared split contains {blank} blank image(s).")
    if constant:
        raise ValueError(f"Prepared split contains {constant} constant image(s).")

    counters = {
        "num_samples": int(images.shape[0]),
        "blank_images": blank,
        "constant_images": constant,
        "pixel_min": int(flat.min()),
        "pixel_max": int(flat.max()),
    }
    if labels is not None:
        labels_array = np.asarray(labels)
        if labels_array.shape != (images.shape[0],):
            raise ValueError("Labels and images have inconsistent lengths.")
        if not np.issubdtype(labels_array.dtype, np.integer):
            raise ValueError(f"Labels must be integers, got {labels_array.dtype}")
        if labels_array.min() < 0 or labels_array.max() >= num_classes:
            raise ValueError(f"Labels must be in [0, {num_classes - 1}].")
        counters["invalid_labels"] = 0
    return counters


def pixel_statistics(images: np.ndarray) -> dict[str, float]:
    """Pixel-level summary used by EDA and the data report."""
    images = np.asarray(images)
    flat = images.reshape(images.shape[0], -1).astype(np.float32)
    per_image_mean = flat.mean(axis=1)
    return {
        "min": float(flat.min()),
        "max": float(flat.max()),
        "mean": float(flat.mean()),
        "std": float(flat.std()),
        "p01": float(np.percentile(flat, 1)),
        "p50": float(np.percentile(flat, 50)),
        "p99": float(np.percentile(flat, 99)),
        "per_image_mean_min": float(per_image_mean.min()),
        "per_image_mean_max": float(per_image_mean.max()),
        "foreground_fraction": float(np.count_nonzero(flat > 32) / flat.size),
    }

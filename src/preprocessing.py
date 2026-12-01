"""Robust image preprocessing shared by training and inference.

Canonical model input contract
------------------------------
* 28 x 28 pixels
* one grayscale channel
* **white digit on a black background**
* float32 values in [0, 1]

The MADBase digits already satisfy the polarity convention (after the
column-major CSV is transposed during loading). Uploaded photographs may not,
so polarity is detected from the image border instead of assumed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

CANONICAL_SIZE = 28
CONTENT_SIZE = 20


class ImageLoadError(ValueError):
    """Raised when an uploaded image cannot be decoded."""


@dataclass(frozen=True)
class PreprocessedPage:
    """Intermediate page images used by segmentation and the UI."""

    original: np.ndarray
    gray: np.ndarray
    enhanced: np.ndarray  # ink bright, background dark
    binary: np.ndarray  # uint8 {0, 255}
    inverted: bool  # True when the source had a light background


def load_image(path: str | Path, color: bool = True) -> np.ndarray:
    """Load an image from an arbitrary (including non-ASCII) Windows path.

    ``cv2.imread`` does not reliably handle Unicode paths on Windows and returns
    ``None`` for corrupt files, so bytes are read first and decoded explicitly.
    """
    path = Path(path)
    if not path.is_file():
        raise ImageLoadError(f"Image not found: {path}")
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        raise ImageLoadError(f"Image file is empty: {path}")
    flags = cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE
    image = cv2.imdecode(data, flags)
    if image is None:
        raise ImageLoadError(f"Unsupported or corrupt image: {path}")
    return image


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert BGR/BGRA/gray input to a contiguous uint8 grayscale image."""
    if image is None or image.size == 0:
        raise ValueError("Cannot convert an empty image to grayscale.")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        # Composite transparency over white paper before converting.
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        bgr = image[:, :, :3].astype(np.float32)
        white = np.full_like(bgr, 255.0)
        composited = bgr * alpha + white * (1.0 - alpha)
        gray = cv2.cvtColor(composited.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")
    return np.ascontiguousarray(gray)


def border_median(gray: np.ndarray, fraction: float = 0.03) -> float:
    """Median intensity of a thin border, used for polarity detection."""
    h, w = gray.shape[:2]
    b = max(1, int(round(min(h, w) * fraction)))
    strips = np.concatenate(
        [
            gray[:b, :].ravel(),
            gray[-b:, :].ravel(),
            gray[:, :b].ravel(),
            gray[:, -b:].ravel(),
        ]
    )
    return float(np.median(strips))


def normalize_illumination_and_polarity(
    gray: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8
) -> tuple[np.ndarray, bool]:
    """Return an ink-bright image and whether the source was inverted.

    For light paper with dark ink we divide by a low-frequency background
    estimate (corrects uneven lighting), invert, then apply CLAHE. For dark
    backgrounds with bright ink the image is already in the desired polarity.
    """
    background_level = border_median(gray)
    light_background = background_level > 110

    if light_background:
        h, w = gray.shape[:2]
        sigma = max(9.0, min(h, w) / 18.0)
        background = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
        background = np.maximum(background, 1)
        normalized = cv2.divide(gray, background, scale=255)
        work = 255 - normalized
    else:
        work = gray.copy()

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    enhanced = clahe.apply(work)
    return enhanced, bool(light_background)


def binarize(
    enhanced: np.ndarray, method: str = "otsu", blur_kernel: int = 3
) -> np.ndarray:
    """Threshold an ink-bright image into a white-ink binary mask."""
    if method not in {"otsu", "adaptive"}:
        raise ValueError("threshold method must be 'otsu' or 'adaptive'")
    kernel = max(1, int(blur_kernel) | 1)  # odd kernel
    smoothed = cv2.medianBlur(enhanced, kernel)
    if method == "adaptive":
        binary = cv2.adaptiveThreshold(
            smoothed,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            7,
        )
    else:
        _, binary = cv2.threshold(
            smoothed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

    # Otsu can lock onto a dominant dark region for unusual photos. If almost
    # everything is foreground, invert; if almost nothing is, lower the cut.
    foreground_ratio = float(np.count_nonzero(binary)) / binary.size
    if foreground_ratio > 0.65:
        binary = cv2.bitwise_not(binary)
    elif foreground_ratio < 0.002:
        _, binary = cv2.threshold(smoothed, 20, 255, cv2.THRESH_BINARY)

    # Close single-pixel gaps without swallowing tiny zero dots.
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_kernel)
    return binary


def preprocess_page(
    image: np.ndarray,
    threshold_method: str = "otsu",
    denoise_kernel: int = 3,
    clahe_clip_limit: float = 2.0,
    clahe_tile_grid: int = 8,
    border_fraction: float = 0.03,
) -> PreprocessedPage:
    """Prepare a full page/photo for contour segmentation."""
    original = image.copy()
    gray = to_grayscale(image)
    kernel = max(1, int(denoise_kernel) | 1)
    if kernel > 1:
        gray = cv2.medianBlur(gray, kernel)
    enhanced, inverted = normalize_illumination_and_polarity(
        gray, clip_limit=clahe_clip_limit, tile_grid=clahe_tile_grid
    )
    binary = binarize(enhanced, method=threshold_method, blur_kernel=denoise_kernel)
    return PreprocessedPage(
        original=original,
        gray=gray,
        enhanced=enhanced,
        binary=binary,
        inverted=inverted,
    )


def _contrast_stretch(image: np.ndarray) -> np.ndarray:
    """Stretch low-contrast digit crops without changing background."""
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return np.zeros_like(image, dtype=np.float32)
    low, high = np.percentile(finite, (1.0, 99.0))
    if high <= low + 1e-6:
        return image.astype(np.float32)
    stretched = (image.astype(np.float32) - low) / (high - low)
    return np.clip(stretched, 0.0, 1.0)


def _content_bounds(image: np.ndarray) -> tuple[int, int, int, int] | None:
    """Tight bounding box of visible ink, or None for a blank image."""
    peak = float(image.max())
    if peak <= 1e-6:
        return None
    threshold = max(0.08 * peak, 0.02)
    ys, xs = np.nonzero(image > threshold)
    if xs.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def prepare_digit_image(
    image: np.ndarray,
    size: int = CANONICAL_SIZE,
    content_size: int = CONTENT_SIZE,
    invert_if_needed: bool = True,
) -> np.ndarray:
    """Convert one digit crop to the canonical 28x28 white-on-black tensor.

    The digit is cropped to its ink bounds, padded to a square, resized so its
    longest side is ``content_size``, and centered by center of mass on a black
    ``size`` x ``size`` canvas. Every model sees exactly this representation.
    """
    if image is None or image.size == 0:
        raise ValueError("Cannot prepare an empty digit crop.")

    gray = to_grayscale(image).astype(np.float32) / 255.0
    if invert_if_needed:
        # Digit crops normally have a dark border. A bright border means the
        # crop is dark ink on light paper.
        if border_median((gray * 255).astype(np.uint8), 0.12) > 127:
            gray = 1.0 - gray

    gray = _contrast_stretch(gray)
    bounds = _content_bounds(gray)
    if bounds is None:
        return np.zeros((size, size), dtype=np.float32)

    x0, y0, x1, y1 = bounds
    crop = gray[y0:y1, x0:x1]
    h, w = crop.shape
    scale = float(content_size) / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(crop, (new_w, new_h), interpolation=interpolation)
    resized = np.clip(resized, 0.0, 1.0)

    canvas = np.zeros((size, size), dtype=np.float32)
    total = float(resized.sum())
    if total > 1e-6:
        ys, xs = np.indices(resized.shape)
        com_x = float((resized * xs).sum() / total)
        com_y = float((resized * ys).sum() / total)
    else:
        com_x, com_y = (new_w - 1) / 2.0, (new_h - 1) / 2.0

    target_x = (size - 1) / 2.0
    target_y = (size - 1) / 2.0
    left = int(round(target_x - com_x))
    top = int(round(target_y - com_y))
    left = min(max(left, 0), size - new_w)
    top = min(max(top, 0), size - new_h)
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas.astype(np.float32)


def prepare_digit_from_path(path: str | Path) -> np.ndarray:
    """Load and canonicalize one isolated digit image."""
    return prepare_digit_image(load_image(path, color=False))


def preprocess_training_digit(image: np.ndarray) -> np.ndarray:
    """Canonicalization used when building the processed training arrays."""
    return prepare_digit_image(image, size=CANONICAL_SIZE, content_size=CONTENT_SIZE)


def preprocessing_stages(image: np.ndarray) -> dict[str, np.ndarray]:
    """Return intermediate images for the preprocessing visualization."""
    page = preprocess_page(image)
    cleaned = cv2.morphologyEx(
        page.binary, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8)
    )
    final = prepare_digit_image(page.enhanced)
    return {
        "original": page.original,
        "grayscale": page.gray,
        "enhanced": page.enhanced,
        "binary": page.binary,
        "cleaned": cleaned,
        "model_input": final,
    }


def draw_preprocessing_stages(
    image: np.ndarray,
    title: str = "Preprocessing stages",
    figsize: tuple[int, int] = (12, 3),
) -> Any:
    """Create a Matplotlib figure showing the preprocessing chain."""
    import matplotlib.pyplot as plt

    stages = preprocessing_stages(image)
    fig, axes = plt.subplots(1, 5, figsize=figsize)
    items = [
        ("Original", stages["original"], None),
        ("Grayscale", stages["grayscale"], "gray"),
        ("Illumination + polarity", stages["enhanced"], "gray"),
        ("Binary mask", stages["binary"], "gray"),
        ("Model input 28x28", stages["model_input"], "gray"),
    ]
    for ax, (label, panel, cmap) in zip(axes, items):
        if panel.ndim == 3:
            ax.imshow(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(panel, cmap=cmap, vmin=0, vmax=255)
        ax.set_title(label, fontsize=9)
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    return fig

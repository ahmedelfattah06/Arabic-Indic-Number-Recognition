"""Contour-based segmentation of a handwritten Arabic-Indic digit string.

Segmentation and classification are deliberately separate. A contour is not
automatically a digit: small components may be zero dots, one glyph may have
disconnected strokes, and touching digits may share a single contour. The
functions below filter noise, group plausibly related components, optionally
split wide components using a projection valley, and sort the result in a
configurable reading order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from .preprocessing import (
    PreprocessedPage,
    load_image,
    preprocess_page,
    prepare_digit_image,
)


class SegmentationError(RuntimeError):
    """Raised when segmentation cannot produce any usable digit."""


@dataclass(frozen=True)
class SegmentationConfig:
    """Tunable segmentation parameters, stored in config.yaml."""

    min_area: int = 6
    min_height: int = 3
    merge_gap_ratio: float = 0.18
    merge_vertical_overlap: float = 0.35
    padding_ratio: float = 0.12
    touching_width_ratio: float = 1.60
    projection_valley_ratio: float = 0.30
    split_touching: bool = False
    reading_order: str = "ltr"

    @classmethod
    def from_dict(cls, values: dict | None) -> "SegmentationConfig":
        values = values or {}
        allowed = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"Unknown segmentation options: {sorted(unknown)}")
        config = cls(**values)
        if config.reading_order not in {"ltr", "rtl"}:
            raise ValueError("reading_order must be 'ltr' or 'rtl'")
        return config


@dataclass
class _Component:
    bbox: tuple[int, int, int, int]
    area: float
    mask: np.ndarray  # full-page uint8 mask

    @property
    def x(self) -> int:
        return self.bbox[0]

    @property
    def y(self) -> int:
        return self.bbox[1]

    @property
    def w(self) -> int:
        return self.bbox[2]

    @property
    def h(self) -> int:
        return self.bbox[3]

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h


@dataclass
class SegmentedDigit:
    """One ordered digit region and its untransformed grayscale crop."""

    bbox: tuple[int, int, int, int]
    crop: np.ndarray
    mask_crop: np.ndarray
    order: int
    component_count: int = 1
    split_from_touching: bool = False

    def normalized(self) -> np.ndarray:
        """Canonical 28x28 white-on-black float image."""
        return prepare_digit_image(self.crop)


@dataclass
class SegmentationResult:
    """Ordered digits plus diagnostic information for visualizations."""

    page: PreprocessedPage
    digits: list[SegmentedDigit]
    debug_image: np.ndarray
    candidate_components: int
    kept_components: int
    merged_groups: int
    touched_components_split: int
    warnings: list[str] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.digits)

    def boxes(self) -> list[tuple[int, int, int, int]]:
        return [digit.bbox for digit in self.digits]

    def normalized_digits(self) -> list[np.ndarray]:
        return [digit.normalized() for digit in self.digits]


def _overlap_ratio(a0: int, a1: int, b0: int, b1: int) -> float:
    overlap = max(0, min(a1, b1) - max(a0, b0))
    shortest = max(1, min(a1 - a0, b1 - b0))
    return overlap / shortest


def _box_gap(a: _Component, b: _Component) -> int:
    """Horizontal gap; negative means horizontal overlap."""
    if a.x2 < b.x:
        return b.x - a.x2
    if b.x2 < a.x:
        return a.x - b.x2
    return 0


def _union_box(a: _Component, b: _Component) -> tuple[int, int, int, int]:
    x0, y0 = min(a.x, b.x), min(a.y, b.y)
    x1, y1 = max(a.x2, b.x2), max(a.y2, b.y2)
    return x0, y0, x1 - x0, y1 - y0


def _merge_components(
    components: list[_Component], config: SegmentationConfig
) -> tuple[list[_Component], int]:
    """Merge disconnected strokes that are too close to be separate digits."""
    if len(components) <= 1:
        return components, 0

    # Small detached fragments must not drag down the scale estimate.
    largest_area = max(c.area for c in components)
    reference = [c for c in components if c.area >= 0.25 * largest_area] or components
    median_h = float(np.median([c.h for c in reference]))
    median_w = float(np.median([c.w for c in reference]))
    gap_limit = max(2.0, config.merge_gap_ratio * median_h)
    union_width_limit = 1.55 * max(median_w, 1.0)
    union_height_limit = 1.55 * max(median_h, 1.0)

    merged = sorted(components, key=lambda c: (c.x, c.y))
    merge_count = 0
    changed = True
    while changed:
        changed = False
        for i in range(len(merged)):
            for j in range(i + 1, len(merged)):
                a, b = merged[i], merged[j]
                union = _union_box(a, b)
                vertical = _overlap_ratio(a.y, a.y2, b.y, b.y2)
                vertical_gap = max(0, max(a.y, b.y) - min(a.y2, b.y2))
                gap = _box_gap(a, b)
                if (
                    gap <= gap_limit
                    and union[2] <= union_width_limit
                    and union[3] <= union_height_limit
                    and (
                        vertical >= config.merge_vertical_overlap
                        or vertical_gap <= 0.35 * median_h
                    )
                ):
                    mask = cv2.bitwise_or(a.mask, b.mask)
                    merged[i] = _Component(union, a.area + b.area, mask)
                    del merged[j]
                    merge_count += 1
                    changed = True
                    break
            if changed:
                break
    merged.sort(key=lambda c: c.x)
    return merged, merge_count


def _projection_split(
    component: _Component,
    median_width: float,
    config: SegmentationConfig,
) -> list[_Component]:
    """Split a wide component at a deep vertical-projection valley.

    Only components much wider than the median are considered. The split is
    rejected when no sufficiently deep valley exists; this avoids chopping up
    wide but valid single glyphs.
    """
    if component.w <= config.touching_width_ratio * max(median_width, 1.0):
        return [component]

    x, y, w, h = component.bbox
    crop = component.mask[y : y + h, x : x + w]
    projection = crop.sum(axis=0).astype(np.float64) / 255.0
    mass = projection.sum()
    if mass <= 0:
        return [component]

    max_parts = max(2, int(round(w / max(median_width, 1.0))))
    max_parts = min(max_parts, 6)
    min_spacing = max(2, int(round(0.25 * median_width)))

    # Use the upper quantile of occupied columns as the "normal ink" level.
    # A low percentile would itself sit inside a wide valley and defeat the test.
    occupied = projection[projection > 0]
    if occupied.size == 0:
        return [component]
    reference = float(np.percentile(occupied, 90))
    if reference <= 0:
        return [component]
    threshold = config.projection_valley_ratio * reference
    valley_columns = np.flatnonzero(projection < threshold)
    inner_margin = max(2, int(round(0.15 * w)))
    valley_columns = valley_columns[
        (valley_columns >= inner_margin) & (valley_columns <= w - inner_margin - 1)
    ]
    if valley_columns.size == 0:
        return [component]

    # Group consecutive low-ink columns into valley regions. One contiguous
    # valley is one split point: a U-shaped glyph must become two digits, not
    # three pieces with an empty middle.
    groups: list[list[int]] = []
    for column in valley_columns:
        if groups and column <= groups[-1][-1] + 1:
            groups[-1].append(int(column))
        else:
            groups.append([int(column)])
    candidates = [int(group[int(np.argmin(projection[group]))]) for group in groups]
    candidates = sorted(candidates, key=lambda column: projection[column])
    points: list[int] = []
    for cut in candidates:
        if all(abs(cut - previous) >= min_spacing for previous in points):
            points.append(cut)
        if len(points) >= max_parts - 1:
            break
    if not points:
        return [component]
    points = sorted(points)
    boundaries = [0, *points, w]
    pieces: list[_Component] = []
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        if right - left < 2:
            continue
        sub_mask = np.zeros_like(component.mask)
        sub_mask[y : y + h, x + left : x + right] = component.mask[
            y : y + h, x + left : x + right
        ]
        ys, xs = np.nonzero(sub_mask)
        if xs.size == 0:
            continue
        bbox = (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
        pieces.append(_Component(bbox, float(np.count_nonzero(sub_mask)), sub_mask))
    return pieces if len(pieces) > 1 else [component]


def _split_wide_components(
    components: list[_Component], config: SegmentationConfig
) -> tuple[list[_Component], int]:
    if not components:
        return components, 0
    median_w = float(np.median([c.w for c in components]))
    output: list[_Component] = []
    split_count = 0
    for component in components:
        pieces = _projection_split(component, median_w, config)
        if len(pieces) > 1:
            split_count += len(pieces) - 1
        output.extend(pieces)
    output.sort(key=lambda c: c.x)
    return output, split_count


def _extract_components(binary: np.ndarray, config: SegmentationConfig) -> list[_Component]:
    """Find external contours, filter noise, and retain per-component masks."""
    if binary.ndim != 2:
        raise ValueError("Segmentation expects a single-channel binary image.")
    h, w = binary.shape
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    components: list[_Component] = []
    for contour in contours:
        x, y, cw, ch = cv2.boundingRect(contour)
        area = float(cv2.contourArea(contour))
        if area < config.min_area or ch < config.min_height or cw < 2:
            continue
        # A contour spanning almost the entire page is usually a border/shadow.
        if cw > 0.96 * w and ch > 0.96 * h:
            continue
        # Long horizontal rules/underlines and vertical scanner borders are not
        # digits even though they are valid contours with large area.
        if cw >= 0.55 * w and ch <= 0.10 * h:
            continue
        if ch >= 0.55 * h and cw <= 0.10 * w:
            continue
        if cw >= 0.25 * w and ch > 0 and cw / ch >= 9.0:
            continue
        mask = np.zeros_like(binary)
        cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
        components.append(_Component((x, y, cw, ch), area, mask))
    return components


def _crop_digit(
    page: PreprocessedPage,
    mask: np.ndarray,
    bbox: tuple[int, int, int, int],
    padding_ratio: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Crop enhanced grayscale (preserving anti-aliasing) using the mask."""
    h, w = page.enhanced.shape[:2]
    x, y, bw, bh = bbox
    padding = int(round(max(bw, bh) * padding_ratio))
    x0 = max(0, x - padding)
    y0 = max(0, y - padding)
    x1 = min(w, x + bw + padding)
    y1 = min(h, y + bh + padding)

    mask_crop = mask[y0:y1, x0:x1].copy()
    crop = page.enhanced[y0:y1, x0:x1].copy()
    crop[mask_crop == 0] = 0
    return crop, mask_crop


def segment_digits(
    image: np.ndarray,
    config: SegmentationConfig | None = None,
    preprocessed: PreprocessedPage | None = None,
) -> SegmentationResult:
    """Segment a complete handwritten number into ordered digit crops.

    Parameters
    ----------
    image:
        BGR, BGRA, or grayscale image containing the number.
    config:
        Segmentation parameters. Defaults preserve the project configuration.
    preprocessed:
        Optional already-preprocessed page (avoids duplicate work in the app).
    """
    config = config or SegmentationConfig()
    page = preprocessed or preprocess_page(image)
    candidates = _extract_components(page.binary, config)
    candidate_count = len(candidates)
    if not candidates:
        raise SegmentationError(
            "No digit-like regions were found. Check that the image contains "
            "handwriting with sufficient contrast."
        )

    merged, merge_count = _merge_components(candidates, config)
    if config.split_touching:
        pieces, split_count = _split_wide_components(merged, config)
    else:
        pieces, split_count = merged, 0

    warnings: list[str] = []
    if split_count:
        warnings.append(
            f"{split_count} touching/wide component(s) were split using a projection valley."
        )

    pieces = sorted(pieces, key=lambda c: (c.x, c.y))
    if config.reading_order == "rtl":
        pieces = list(reversed(pieces))

    digits: list[SegmentedDigit] = []
    for order, component in enumerate(pieces):
        crop, mask_crop = _crop_digit(
            page, component.mask, component.bbox, config.padding_ratio
        )
        if crop.size == 0 or np.count_nonzero(crop) == 0:
            continue
        digits.append(
            SegmentedDigit(
                bbox=component.bbox,
                crop=crop,
                mask_crop=mask_crop,
                order=order,
                split_from_touching=split_count > 0,
            )
        )

    if not digits:
        raise SegmentationError("Contours were found but no usable digit crop survived.")

    debug = cv2.cvtColor(page.enhanced, cv2.COLOR_GRAY2BGR)
    for digit in digits:
        x, y, bw, bh = digit.bbox
        cv2.rectangle(debug, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
        cv2.putText(
            debug,
            str(digit.order + 1),
            (x, max(15, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    if all(digit.bbox[2] < 0.12 * page.binary.shape[1] for digit in digits):
        warnings.append(
            "All detected components are very narrow; the image may contain a single dot."
        )

    return SegmentationResult(
        page=page,
        digits=digits,
        debug_image=debug,
        candidate_components=candidate_count,
        kept_components=len(pieces),
        merged_groups=merge_count,
        touched_components_split=split_count,
        warnings=warnings,
    )


def segment_image_file(
    path: str | Path, config: SegmentationConfig | None = None
) -> SegmentationResult:
    """Convenience wrapper for a file path."""
    return segment_digits(load_image(path), config=config)


def draw_segmentation(
    result: SegmentationResult, figsize: tuple[int, int] = (12, 4)
):
    """Matplotlib figure: detected boxes, ordered crops, debug overlay."""
    import matplotlib.pyplot as plt

    count = max(1, result.count)
    fig, axes = plt.subplots(1, count + 2, figsize=figsize)
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])
    axes[0].imshow(cv2.cvtColor(result.debug_image, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Detected order")
    axes[0].axis("off")
    for ax, digit in zip(axes[1:], result.digits):
        ax.imshow(digit.normalized(), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"#{digit.order + 1}", fontsize=9)
        ax.axis("off")
    axes[-1].imshow(result.page.binary, cmap="gray")
    axes[-1].set_title("Binary mask")
    axes[-1].axis("off")
    fig.tight_layout()
    return fig


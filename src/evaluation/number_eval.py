"""Synthetic complete-number evaluation assembled from locked test digits.

The MADBase release contains isolated digits, so a multi-digit number test does
not exist in the original benchmark. To test ordering, segmentation, and
sequence reconstruction end-to-end, pages are assembled from *locked test*
digits with realistic spacing, jitter, and page rotation. This is reported as a
derived number-level benchmark, not as an independent handwriting dataset.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..pipeline import RecognitionPipeline
from .metrics import full_number_accuracy


@dataclass
class NumberPage:
    image: np.ndarray  # white paper, dark ink, uint8
    labels: list[int]
    digit_images: list[np.ndarray]  # canonical 28x28 sources actually used


def _rotate_digit(image: np.ndarray, angle: float) -> np.ndarray:
    height, width = image.shape
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def generate_number_pages(
    images: np.ndarray,
    labels: np.ndarray,
    *,
    n_numbers: int = 500,
    min_length: int = 2,
    max_length: int = 6,
    digit_size: int = 56,
    seed: int = 42,
    touching: bool = False,
) -> list[NumberPage]:
    """Assemble deterministic multi-digit pages from canonical test digits."""
    rng = np.random.default_rng(seed)
    by_class = {digit: np.flatnonzero(labels == digit) for digit in range(10)}
    pages: list[NumberPage] = []
    for _ in range(n_numbers):
        length = int(rng.integers(min_length, max_length + 1))
        chosen_labels = [int(rng.integers(0, 10)) for _ in range(length)]
        chosen_indices = [int(rng.choice(by_class[label])) for label in chosen_labels]
        digit_sources = [images[index] for index in chosen_indices]
        prepared = []
        for source in digit_sources:
            large = cv2.resize(
                source, (digit_size, digit_size), interpolation=cv2.INTER_CUBIC
            )
            angle = float(rng.uniform(-4.0, 4.0))
            prepared.append(np.clip(_rotate_digit(large, angle), 0, 255).astype(np.uint8))

        gap_min, gap_max = (-4, 2) if touching else (5, 11)
        gaps = [int(rng.integers(gap_min, gap_max + 1)) for _ in range(length - 1)]
        margin = 16
        width = margin * 2 + digit_size * length + sum(gaps)
        height = digit_size + 40
        page = np.full((height, width), 255, dtype=np.uint8)
        x = margin
        for index, digit in enumerate(prepared):
            y = 20 + int(rng.integers(-4, 5))
            x_end = min(width, x + digit_size)
            y_end = min(height, y + digit_size)
            patch = digit[: y_end - y, : x_end - x]
            # Dark ink on white paper: min() preserves the paper and darkens ink.
            page[y:y_end, x:x_end] = np.minimum(page[y:y_end, x:x_end], 255 - patch)
            if index < len(gaps):
                x = x_end + gaps[index]

        # Mild sensor noise and a small page-level tilt for robustness testing.
        noise = rng.normal(0.0, 2.5, page.shape)
        page = np.clip(page.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        angle = float(rng.uniform(-1.5, 1.5))
        matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
        page = cv2.warpAffine(
            page,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255,
        )
        pages.append(NumberPage(page, chosen_labels, digit_sources))
    return pages


def evaluate_number_pipeline(
    pipeline: RecognitionPipeline,
    pages: list[NumberPage],
    *,
    save_failures: int = 20,
) -> dict:
    """Measure exact full-number accuracy, length accuracy, and latency."""
    targets: list[list[int]] = []
    predicted: list[list[int]] = []
    oracle: list[list[int]] = []
    failures: list[dict] = []
    times: list[float] = []
    segmentation_digit_counts: list[int] = []

    oracle_images = [image for page in pages for image in page.digit_images]
    oracle_probabilities = pipeline.predict_crops(oracle_images)
    cursor = 0

    for page in pages:
        targets.append(page.labels)
        segmentation_digit_counts.append(len(page.labels))
        probabilities = oracle_probabilities[cursor : cursor + len(page.labels)]
        cursor += len(page.labels)
        oracle.append([int(np.argmax(row)) for row in probabilities])
        try:
            result = pipeline.recognize(page.image)
            predicted.append(result.labels)
            times.append(result.processing_time_ms)
        except Exception as exc:  # noqa: BLE001 - failure is part of the metric
            predicted.append([])
            times.append(float("nan"))
            if len(failures) < save_failures:
                failures.append(
                    {
                        "target": "".join(map(str, page.labels)),
                        "error": type(exc).__name__,
                        "message": str(exc),
                    }
                )

    pipeline_metrics = full_number_accuracy(targets, predicted)
    oracle_metrics = full_number_accuracy(targets, oracle)
    pipeline_metrics.update(
        {
            "mode": "pipeline",
            "mean_inference_ms": float(np.nanmean(times)) if times else None,
            "median_inference_ms": float(np.nanmedian(times)) if times else None,
            "segmentation_failures": int(sum(not prediction for prediction in predicted)),
            "examples": failures,
            "note": (
                "Numbers were assembled from locked MADBase test digits with spacing, "
                "jitter, noise, and slight page rotation. This is derived, not an "
                "independent multi-digit dataset."
            ),
        }
    )
    oracle_metrics["mode"] = "oracle"
    return {"pipeline": pipeline_metrics, "oracle": oracle_metrics}

"""Dataset statistics and figures for the exploration notebook/report."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from .. import ARABIC_DIGITS
from ..config import load_config, resolve_path
from ..evaluation.confusion_matrix import configure_arabic_font
from ..utils import save_json
from .dataset import class_distribution


def _load_split(processed_dir: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    images = np.load(processed_dir / split / "images.npy")
    labels = np.load(processed_dir / split / "labels.npy")
    return images, labels


def _bbox_statistics(images: np.ndarray) -> dict[str, float]:
    widths, heights, areas, peaks = [], [], [], []
    for image in images:
        ys, xs = np.nonzero(image > 30)
        if xs.size:
            widths.append(xs.max() - xs.min() + 1)
            heights.append(ys.max() - ys.min() + 1)
            areas.append(xs.size)
        peaks.append(int(image.max()))
    return {
        "width_median": float(np.median(widths)),
        "height_median": float(np.median(heights)),
        "ink_pixels_median": float(np.median(areas)),
        "width_min": int(np.min(widths)),
        "width_max": int(np.max(widths)),
        "height_min": int(np.min(heights)),
        "height_max": int(np.max(heights)),
        "blank_or_near_blank": int(sum(peak < 10 for peak in peaks)),
        "pixel_min": int(images.min()),
        "pixel_max": int(images.max()),
        "pixel_mean": float(images.mean()),
    }


def generate_dataset_report(config: dict[str, Any] | None = None) -> dict[str, Any]:
    configure_arabic_font()
    config = config or load_config()
    processed = resolve_path(config["paths"]["processed_dir"])
    figures = resolve_path(config["paths"]["reports_dir"]) / "figures"
    tables = resolve_path(config["paths"]["reports_dir"]) / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    splits = {name: _load_split(processed, name) for name in ("train", "validation", "test")}
    summary: dict[str, Any] = {"splits": {}, "class_mapping": dict(enumerate(ARABIC_DIGITS))}
    for name, (images, labels) in splits.items():
        summary["splits"][name] = {
            "count": int(len(images)),
            "shape": list(images.shape),
            "dtype": str(images.dtype),
            "class_distribution": class_distribution(labels),
            "quality": _bbox_statistics(images),
        }
    summary["total"] = int(sum(len(labels) for _, labels in splits.values()))
    summary["balanced_within_class"] = bool(
        max(summary["splits"]["test"]["class_distribution"].values())
        - min(summary["splits"]["test"]["class_distribution"].values())
        <= 5
    )

    # Class distribution across all splits.
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    colors = {"train": "#0f766e", "validation": "#f59e0b", "test": "#2563eb"}
    for axis, (name, (_, labels)) in zip(axes, splits.items()):
        counts = [int((labels == digit).sum()) for digit in range(10)]
        labels_axis = [f"{i}\n{ARABIC_DIGITS[i]}" for i in range(10)]
        axis.bar(labels_axis, counts, color=colors[name])
        axis.set_title(f"{name.title()} · n={len(labels):,}")
        axis.set_ylim(0, max(counts) * 1.15)
        axis.tick_params(axis="x", labelsize=8)
        axis.grid(axis="y", alpha=0.25)
        for index, value in enumerate(counts):
            axis.text(index, value + max(counts) * 0.02, f"{value:,}", ha="center", fontsize=7)
    axes[0].set_ylabel("Images")
    figure.suptitle("Class distribution after canonicalization and leakage cleanup")
    figure.tight_layout()
    figure.savefig(figures / "dataset_class_distribution.png", dpi=160, bbox_inches="tight")
    plt.close(figure)

    # Random sample grid from the locked test set.
    test_images, test_labels = splits["test"]
    rng = np.random.default_rng(config["project"]["seed"])
    figure, axes = plt.subplots(4, 10, figsize=(12, 5.2))
    for digit in range(10):
        chosen = rng.choice(np.flatnonzero(test_labels == digit), size=4, replace=False)
        for row, index in enumerate(chosen):
            axes[row, digit].imshow(test_images[index], cmap="gray", vmin=0, vmax=255)
            axes[row, digit].axis("off")
            if row == 0:
                axes[row, digit].set_title(ARABIC_DIGITS[digit], fontsize=13)
    figure.suptitle("Locked test samples, four per class")
    figure.tight_layout()
    figure.savefig(figures / "dataset_test_samples.png", dpi=160, bbox_inches="tight")
    plt.close(figure)

    # Mean image per class, useful for spotting label/orientation mistakes.
    train_images, train_labels = splits["train"]
    figure, axes = plt.subplots(1, 10, figsize=(13, 1.8))
    for digit in range(10):
        mean = train_images[train_labels == digit].mean(axis=0)
        axes[digit].imshow(mean, cmap="gray")
        axes[digit].set_title(ARABIC_DIGITS[digit], fontsize=11)
        axes[digit].axis("off")
    figure.suptitle("Mean training image per class")
    figure.tight_layout()
    figure.savefig(figures / "dataset_class_means_processed.png", dpi=160, bbox_inches="tight")
    plt.close(figure)

    save_json(tables / "dataset_summary.json", summary)
    return summary


if __name__ == "__main__":
    import json

    print(json.dumps(generate_dataset_report(), indent=2, ensure_ascii=False))

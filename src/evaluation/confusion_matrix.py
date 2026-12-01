"""Confusion-matrix and training-curve figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib import font_manager

from .. import ARABIC_DIGITS


def configure_arabic_font() -> None:
    """Prefer a Windows Arabic-capable font; fall back silently elsewhere."""
    candidates = ["Segoe UI", "Tahoma", "Arial", "DejaVu Sans"]
    available = {font.name for font in font_manager.fontManager.ttflist}
    for candidate in candidates:
        if candidate in available:
            matplotlib.rcParams["font.family"] = candidate
            return


def plot_confusion_matrix(
    matrix: np.ndarray,
    output_path: str | Path,
    *,
    normalize: bool = True,
    title: str = "Confusion matrix",
) -> Path:
    configure_arabic_font()
    matrix = np.asarray(matrix, dtype=np.float64)
    if normalize:
        row_sums = matrix.sum(axis=1, keepdims=True)
        display = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums > 0)
        fmt = ".3f"
        vmax = 1.0
    else:
        display = matrix
        fmt = ".0f"
        vmax = display.max() if display.size else None

    figure, axis = plt.subplots(figsize=(8.5, 7.0))
    sns.heatmap(
        display,
        annot=True,
        fmt=fmt,
        cmap="YlGnBu",
        cbar=True,
        vmin=0,
        vmax=vmax,
        xticklabels=[f"{i} {ARABIC_DIGITS[i]}" for i in range(10)],
        yticklabels=[f"{i} {ARABIC_DIGITS[i]}" for i in range(10)],
        ax=axis,
        square=True,
    )
    axis.set_xlabel("Predicted digit")
    axis.set_ylabel("True digit")
    axis.set_title(title)
    figure.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return output_path


def plot_per_class_accuracy(metrics: dict, output_path: str | Path) -> Path:
    configure_arabic_font()
    per_class = metrics["per_class"]
    labels = [f"{i} {ARABIC_DIGITS[i]}" for i in range(10)]
    values = [per_class[ARABIC_DIGITS[i]]["accuracy"] * 100 for i in range(10)]
    figure, axis = plt.subplots(figsize=(9, 4.2))
    bars = axis.bar(labels, values, color="#0f766e")
    axis.set_ylim(0, 100)
    axis.set_ylabel("Accuracy (%)")
    axis.set_title("Per-class digit accuracy")
    axis.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        axis.text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value:.2f}", ha="center", fontsize=8)
    figure.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return output_path


def plot_history(history: dict, output_path: str | Path, title: str = "Training history") -> Path:
    records = history.get("epochs", [])
    if not records:
        raise ValueError("History contains no epochs.")
    epochs = np.arange(1, len(records) + 1)
    train_loss = [record["train_loss"] for record in records]
    val_loss = [record["val_loss"] for record in records]
    train_acc = [record["train_accuracy"] * 100 for record in records]
    val_acc = [record["val_accuracy"] * 100 for record in records]

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, train_loss, marker="o", label="Train")
    axes[0].plot(epochs, val_loss, marker="s", label="Validation")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].set_title("Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    axes[1].plot(epochs, train_acc, marker="o", label="Train")
    axes[1].plot(epochs, val_acc, marker="s", label="Validation")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("Accuracy")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    figure.suptitle(title)
    figure.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return output_path

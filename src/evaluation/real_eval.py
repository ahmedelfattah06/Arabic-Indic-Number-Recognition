"""Genuine out-of-distribution evaluation on an independently sourced set.

Source: https://github.com/moe-the-goat/Handwritten-Arabic-Numerals-Recognition-0-9-
9,350 handwritten Arabic-Indic digits (935 per class), white background, gray ink.
The repository states no license; it is used read-only for academic evaluation and
is never redistributed or used for training/model selection.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .. import ARABIC_DIGITS
from ..config import load_config, resolve_path
from ..data.data_loader import build_dataloader
from ..models.model_factory import load_model_from_checkpoint
from ..preprocessing import prepare_digit_image
from ..utils import device_description, get_device, save_json
from .confusion_matrix import plot_confusion_matrix
from .metrics import compute_digit_metrics

REAL_SOURCE = (
    "Handwritten Arabic Numerals (0-9), moe-the-goat GitHub repository, "
    "9,350 images, 935/class; no explicit license stated"
)


def _find_source_root(source_dir: Path) -> Path:
    candidates = list(source_dir.rglob("ANGKA ARAB"))
    if not candidates:
        raise FileNotFoundError(
            f"Could not find the 'ANGKA ARAB' class directory under {source_dir}."
        )
    return candidates[0]


def prepare_real_eval(source_dir: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Canonicalize the independent images into the same 28x28 contract."""
    source_root = _find_source_root(Path(source_dir))
    images: list[np.ndarray] = []
    labels: list[int] = []
    per_class: dict[str, int] = {}
    for digit in range(10):
        class_dir = source_root / str(digit)
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")
        files = sorted(
            path
            for path in class_dir.iterdir()
            if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
        )
        per_class[ARABIC_DIGITS[digit]] = len(files)
        for path in files:
            raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if raw is None:
                continue
            prepared = prepare_digit_image(raw)
            if prepared.sum() <= 1e-6:
                continue
            images.append((prepared * 255.0).astype(np.uint8))
            labels.append(digit)
    if not images:
        raise RuntimeError("No usable real-eval images were found.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "images.npy", np.stack(images))
    np.save(output_dir / "labels.npy", np.asarray(labels, dtype=np.int64))
    metadata = {
        "source": REAL_SOURCE,
        "n_images": len(images),
        "per_class": per_class,
        "labels": [ARABIC_DIGITS[i] for i in range(10)],
        "usage": "out-of-distribution evaluation only; never used for training or model selection",
    }
    save_json(output_dir / "metadata.json", metadata)
    return metadata


@torch.inference_mode()
def evaluate_real_digits(
    model_name: str,
    *,
    processed_real_dir: str | Path,
    checkpoint: str | Path,
    device: torch.device,
) -> dict[str, Any]:
    images = np.load(Path(processed_real_dir) / "images.npy")
    labels = np.load(Path(processed_real_dir) / "labels.npy")
    model, metadata = load_model_from_checkpoint(checkpoint, model_name=model_name, device=device)
    model.eval()
    loader = build_dataloader(
        images, labels, train=False, batch_size=128, num_workers=0, pin_memory=device.type == "cuda"
    )
    truths, predictions, probabilities = [], [], []
    for batch_images, batch_labels in loader:
        batch_images = batch_images.to(device)
        with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(batch_images)
        probs = F.softmax(logits.float(), dim=1)
        probabilities.append(probs.cpu().numpy())
        predictions.append(probs.argmax(1).cpu().numpy())
        truths.append(batch_labels.numpy())
    y_true = np.concatenate(truths)
    y_pred = np.concatenate(predictions)
    probs = np.concatenate(probabilities)
    metrics = compute_digit_metrics(y_true, y_pred, probs)
    metrics["source"] = REAL_SOURCE
    metrics["model"] = model_name
    metrics["checkpoint"] = str(checkpoint)
    metrics["input_size"] = metadata.get("model_config", {}).get("input_size", 28)
    metrics["device"] = device_description(device)
    return metrics


def run_real_eval(
    model_name: str,
    *,
    device_override: str | None = None,
    source_dir: str | Path | None = None,
) -> dict[str, Any]:
    config = load_config()
    source = source_dir or resolve_path("data/raw/real_eval_source/extracted_full")
    processed = resolve_path("data/processed/real_eval")
    prepare_real_eval(source, processed)
    device = get_device(device_override or "auto")
    checkpoint = resolve_path(f"saved_models/{model_name}.pth")
    metrics = evaluate_real_digits(
        model_name, processed_real_dir=processed, checkpoint=checkpoint, device=device
    )
    reports = resolve_path("reports")
    save_json(reports / "tables" / f"{model_name}_real_eval.json", metrics)
    plot_confusion_matrix(
        np.asarray(metrics["confusion_matrix"]),
        reports / "figures" / f"{model_name}_real_confusion_matrix.png",
        title=f"{model_name} · independent real handwriting",
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["custom_cnn", "resnet18"], required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    parser.add_argument("--source", default=None)
    args = parser.parse_args()
    metrics = run_real_eval(args.model, device_override=args.device, source_dir=args.source)
    print(
        f"{args.model}: real-image digit accuracy="
        f"{metrics['accuracy'] * 100:.2f}% on {metrics['n_samples']} images"
    )


if __name__ == "__main__":
    main()

"""Evaluate one trained model on the locked test set and number-level pages."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .. import ARABIC_DIGITS
from ..config import load_config, load_training_config, resolve_path
from ..data.data_loader import build_dataloader, load_processed_splits
from ..models.model_factory import load_model_from_checkpoint
from ..pipeline import RecognitionPipeline
from ..segmentation import SegmentationConfig
from ..utils import device_description, get_device, load_json, save_json
from .confusion_matrix import plot_confusion_matrix, plot_history, plot_per_class_accuracy
from .metrics import compute_digit_metrics
from .number_eval import evaluate_number_pipeline, generate_number_pages


@torch.inference_mode()
def predict_loader(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return true labels, predicted labels, and softmax probabilities."""
    model.eval()
    truths: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(images)
        probs = F.softmax(logits.float(), dim=1)
        probabilities.append(probs.cpu().numpy())
        predictions.append(probs.argmax(dim=1).cpu().numpy())
        truths.append(labels.numpy())
    return (
        np.concatenate(truths),
        np.concatenate(predictions),
        np.concatenate(probabilities),
    )


def _single_digit_latency(
    pipeline: RecognitionPipeline, images: np.ndarray, repeats: int = 120
) -> dict[str, float]:
    for image in images[:10]:
        pipeline.predict_crops([image])
    if pipeline.device.type == "cuda":
        torch.cuda.synchronize()
    times = []
    for index in range(repeats):
        image = images[index % len(images)]
        start = time.perf_counter()
        pipeline.predict_crops([image])
        if pipeline.device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000.0)
    values = np.asarray(times)
    return {
        "mean_ms": float(values.mean()),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "samples": repeats,
    }


def evaluate_model(
    model_name: str,
    *,
    checkpoint: str | Path | None = None,
    device_override: str | None = None,
    number_pages: int = 500,
    limit_test: int | None = None,
    config: dict[str, Any] | None = None,
    training_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    config = config or load_config()
    training_config = training_config or load_training_config()
    device = get_device(device_override or training_config.get("runtime", {}).get("device", "auto"))
    checkpoint_path = Path(
        checkpoint or resolve_path(f"saved_models/{model_name}.pth")
    )
    model, metadata = load_model_from_checkpoint(checkpoint_path, model_name=model_name, device=device)
    model.eval()

    splits = load_processed_splits(resolve_path(config["paths"]["processed_dir"]))
    test_images, test_labels = splits["test"]
    if limit_test:
        test_images = test_images[:limit_test]
        test_labels = test_labels[:limit_test]
    test_loader = build_dataloader(
        test_images,
        test_labels,
        train=False,
        batch_size=256,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    y_true, y_pred, probabilities = predict_loader(model, test_loader, device)
    metrics = compute_digit_metrics(y_true, y_pred, probabilities)

    output_dir = resolve_path("reports")
    figures_dir = output_dir / "figures"
    tables_dir = output_dir / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(
        np.asarray(metrics["confusion_matrix"]),
        figures_dir / f"{model_name}_confusion_matrix.png",
        title=f"{model_name} · locked test set confusion matrix",
    )
    plot_per_class_accuracy(metrics, figures_dir / f"{model_name}_per_class_accuracy.png")
    pd.DataFrame(
        {
            "true_label": y_true,
            "predicted_label": y_pred,
            "confidence": probabilities.max(axis=1),
            "correct": y_true == y_pred,
        }
    ).to_csv(tables_dir / f"{model_name}_test_predictions.csv", index=False)

    history_path = resolve_path(f"reports/tables/{model_name}_history.json")
    if history_path.is_file():
        plot_history(load_json(history_path), figures_dir / f"{model_name}_training_curves.png")

    segmentation_config = SegmentationConfig.from_dict(config.get("segmentation", {}))
    pipeline = RecognitionPipeline(
        model,
        model_name,
        device,
        segmentation_config=segmentation_config,
        reading_order=config.get("reading_order", "ltr"),
    )
    latency = _single_digit_latency(pipeline, test_images)

    pages = generate_number_pages(
        test_images,
        test_labels,
        n_numbers=number_pages,
        seed=int(config["project"]["seed"]),
    )
    number_results = evaluate_number_pipeline(pipeline, pages)
    demo_dir = figures_dir / "demo_numbers"
    demo_dir.mkdir(parents=True, exist_ok=True)
    for index, page in enumerate(pages[:4]):
        filename = f"demo_{index + 1}_{''.join(map(str, page.labels))}.png"
        cv2.imwrite(str(demo_dir / filename), page.image)
    example = pipeline.recognize(pages[0].image)
    # Both models share the same segmentation; keep one canonical example.
    cv2.imwrite(
        str(figures_dir / "number_example.png"),
        example.segmentation.debug_image,
    )

    training_summary_path = tables_dir / f"{model_name}_training_summary.json"
    training_summary = load_json(training_summary_path) if training_summary_path.is_file() else {}
    checkpoint_size = checkpoint_path.stat().st_size

    result = {
        "model": model_name,
        "checkpoint": str(checkpoint_path),
        "device": device_description(device),
        "input_size": metadata.get("model_config", {}).get("input_size", 28),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "checkpoint_size_bytes": checkpoint_size,
        "training_seconds": training_summary.get("training_seconds"),
        "best_val_accuracy": training_summary.get("best_val_accuracy"),
        "best_epoch": training_summary.get("best_epoch"),
        "test": metrics,
        "single_digit_latency": latency,
        "number_level": number_results,
        "evaluation_conditions": {
            "device": device_description(device),
            "test_samples": int(len(y_true)),
            "number_pages": int(len(pages)),
            "batch_size": 256,
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
    }
    save_json(tables_dir / f"{model_name}_evaluation.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["custom_cnn", "resnet18"], required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    parser.add_argument("--number-pages", type=int, default=500)
    parser.add_argument("--limit-test", type=int, default=None)
    args = parser.parse_args()
    result = evaluate_model(
        args.model,
        checkpoint=args.checkpoint,
        device_override=args.device,
        number_pages=args.number_pages,
        limit_test=args.limit_test,
    )
    print(
        f"{args.model}: test digit accuracy={result['test']['accuracy'] * 100:.4f}% "
        f"full-number accuracy={result['number_level']['pipeline']['exact_accuracy'] * 100:.2f}%"
    )


if __name__ == "__main__":
    main()

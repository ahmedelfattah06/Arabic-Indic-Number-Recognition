"""Evaluate the full segmentation+classification pipeline on real single digits."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.evaluation.metrics import compute_digit_metrics  # noqa: E402
from src.pipeline import RecognitionPipeline, load_pipeline  # noqa: E402
from src.utils import get_device, save_json  # noqa: E402

SOURCE = (
    ROOT
    / "data/raw/real_eval_source/extracted_full/Handwritten-Arabic-Numerals-Recognition-0-9--main"
    / "Handwritten Arabic Numerals (0-9)/ANGKA ARAB"
)


def run(model_name: str, limit_per_class: int | None = None) -> dict:
    config = load_config()
    pipeline: RecognitionPipeline = load_pipeline(model_name, device=get_device("auto"), config=config)
    truths, preds, probs, times = [], [], [], []
    for digit in range(10):
        files = sorted((SOURCE / str(digit)).glob("*.png"))
        if limit_per_class:
            files = files[:limit_per_class]
        for path in files:
            raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if raw is None:
                continue
            start = time.perf_counter()
            try:
                result = pipeline.recognize(raw)
                single_component = len(result.labels) == 1
                label = result.labels[0] if single_component else -1
                probability = result.digits[0].probabilities if single_component else np.zeros(10)
            except Exception:
                single_component = False
                label = -1
                probability = np.zeros(10)
            times.append((time.perf_counter() - start) * 1000)
            truths.append(digit)
            preds.append(label)
            probs.append(probability)
    metrics = compute_digit_metrics(truths, preds, np.asarray(probs))
    metrics.update(
        {
            "model": model_name,
            "source": str(SOURCE.relative_to(ROOT)),
            "mode": "full pipeline (preprocess + segment + classify), single-digit images",
            "mean_pipeline_ms": float(np.mean(times)),
            "single_component_rate": float(np.mean(np.asarray(preds) >= 0)),
        }
    )
    save_json(ROOT / "reports/tables" / f"{model_name}_real_pipeline_eval.json", metrics)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["custom_cnn", "resnet18"], required=True)
    parser.add_argument("--limit-per-class", type=int, default=None)
    args = parser.parse_args()
    m = run(args.model, args.limit_per_class)
    print(json.dumps({k: m[k] for k in ("model", "n_samples", "accuracy", "single_component_rate", "mean_pipeline_ms")}, indent=2))

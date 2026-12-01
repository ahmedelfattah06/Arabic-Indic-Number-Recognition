"""Command-line inference for a single image or a directory of images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import load_config, resolve_path
from .pipeline import NoDigitsDetected, RecognitionPipeline, draw_result_overlay, load_pipeline
from .preprocessing import load_image
from .utils import get_device, save_json


def recognize_file(
    image_path: str | Path,
    *,
    model_name: str = "custom_cnn",
    checkpoint: str | Path | None = None,
    pipeline: RecognitionPipeline | None = None,
    save_overlay: str | Path | None = None,
    save_crops: str | Path | None = None,
) -> dict[str, Any]:
    """Recognize one image and return a JSON-serializable result."""
    if pipeline is None:
        pipeline = load_pipeline(model_name, checkpoint, device=get_device("auto"))
    result = pipeline.recognize(image_path)
    payload = result.to_dict()
    if save_overlay:
        overlay = draw_result_overlay(result)
        Path(save_overlay).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_overlay), overlay)
        payload["overlay"] = str(save_overlay)
    if save_crops:
        directory = Path(save_crops)
        directory.mkdir(parents=True, exist_ok=True)
        for index, digit in enumerate(result.segmentation.digits):
            crop = np.clip(digit.normalized() * 255.0, 0, 255).astype(np.uint8)
            cv2.imwrite(str(directory / f"digit_{index:02d}.png"), crop)
        payload["crops"] = str(directory)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="Path to an image containing a handwritten number.")
    parser.add_argument("--model", choices=["custom_cnn", "resnet18"], default="custom_cnn")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--reading-order", choices=["ltr", "rtl"], default=None)
    parser.add_argument("--save-overlay", default=None)
    parser.add_argument("--save-crops", default=None)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    config = load_config()
    pipeline = load_pipeline(
        args.model,
        args.checkpoint,
        device=get_device("auto"),
        config=config,
        reading_order=args.reading_order,
    )
    try:
        payload = recognize_file(
            args.image,
            pipeline=pipeline,
            save_overlay=args.save_overlay,
            save_crops=args.save_crops,
        )
    except NoDigitsDetected as exc:
        raise SystemExit(f"No digits detected: {exc}") from exc
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    print(text)
    if args.json_out:
        save_json(resolve_path(args.json_out), payload)


if __name__ == "__main__":
    main()

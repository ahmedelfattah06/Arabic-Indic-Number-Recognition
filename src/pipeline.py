"""Shared end-to-end recognition pipeline used by evaluation and the app.

Both models receive the exact same digit crops and the same 28x28 canonical
tensors. ResNet-specific resizing/normalization lives inside its wrapper.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import ARABIC_DIGITS, to_arabic_digits
from .config import load_config, resolve_path
from .models.model_factory import load_model_from_checkpoint
from .preprocessing import PreprocessedPage, load_image, prepare_digit_image, preprocess_page
from .segmentation import (
    SegmentationConfig,
    SegmentationResult,
    segment_digits,
)


class PipelineError(RuntimeError):
    """Base class for recoverable recognition failures."""


class NoDigitsDetected(PipelineError):
    """Raised when preprocessing/segmentation finds no digit."""


@dataclass
class DigitPrediction:
    label: int
    arabic: str
    confidence: float
    probabilities: np.ndarray
    bbox: tuple[int, int, int, int]

    def top_k(self, k: int = 3) -> list[tuple[int, str, float]]:
        order = np.argsort(self.probabilities)[::-1][:k]
        return [(int(i), ARABIC_DIGITS[int(i)], float(self.probabilities[i])) for i in order]


@dataclass
class RecognitionResult:
    model_name: str
    digits: list[DigitPrediction]
    number: str
    ascii_number: str
    overall_confidence: float
    min_confidence: float
    processing_time_ms: float
    segmentation: SegmentationResult
    reading_order: str
    warnings: list[str] = field(default_factory=list)

    @property
    def labels(self) -> list[int]:
        return [digit.label for digit in self.digits]

    @property
    def integer_value(self) -> int:
        """Numeric value; leading zeros are not represented (use ``number``)."""
        return int(self.ascii_number)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model_name,
            "number": self.number,
            "ascii_number": self.ascii_number,
            "integer_value": self.integer_value,
            "overall_confidence": self.overall_confidence,
            "min_confidence": self.min_confidence,
            "processing_time_ms": self.processing_time_ms,
            "reading_order": self.reading_order,
            "digit_count": len(self.digits),
            "warnings": self.warnings,
            "digits": [
                {
                    "label": digit.label,
                    "arabic": digit.arabic,
                    "confidence": digit.confidence,
                    "bbox": list(digit.bbox),
                    "top3": [
                        {"label": label, "arabic": arabic, "probability": probability}
                        for label, arabic, probability in digit.top_k(3)
                    ],
                }
                for digit in self.digits
            ],
        }


class RecognitionPipeline:
    """Segment a complete number, classify each digit, and reconstruct it."""

    def __init__(
        self,
        model: torch.nn.Module,
        model_name: str,
        device: torch.device | str = "cpu",
        *,
        segmentation_config: SegmentationConfig | None = None,
        reading_order: str = "ltr",
        batch_size: int = 64,
        model_metadata: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.model_name = model_name
        self.model_metadata = model_metadata or {}
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()
        self.segmentation_config = segmentation_config or SegmentationConfig(
            reading_order=reading_order
        )
        if self.segmentation_config.reading_order != reading_order:
            self.segmentation_config = SegmentationConfig(
                **{
                    **self.segmentation_config.__dict__,
                    "reading_order": reading_order,
                }
            )
        self.reading_order = reading_order
        self.batch_size = batch_size

    @torch.no_grad()
    def predict_crops(self, crops: list[np.ndarray]) -> np.ndarray:
        """Return an (N, 10) softmax matrix for raw digit crops."""
        if not crops:
            raise NoDigitsDetected("No crops were supplied for classification.")
        tensors = [
            torch.from_numpy(prepare_digit_image(crop)).unsqueeze(0) for crop in crops
        ]
        outputs: list[torch.Tensor] = []
        for start in range(0, len(tensors), self.batch_size):
            batch = torch.stack(tensors[start : start + self.batch_size]).to(self.device)
            with torch.amp.autocast(
                device_type=self.device.type, enabled=self.device.type == "cuda"
            ):
                logits = self.model(batch)
            outputs.append(F.softmax(logits.float(), dim=1).cpu())
        return torch.cat(outputs, dim=0).numpy()

    def recognize(
        self,
        image: np.ndarray | str | Path,
        *,
        reading_order: str | None = None,
    ) -> RecognitionResult:
        """Recognize a complete handwritten number from an image/path."""
        started = time.perf_counter()
        order = reading_order or self.reading_order
        if order not in {"ltr", "rtl"}:
            raise ValueError("reading_order must be 'ltr' or 'rtl'")

        if isinstance(image, (str, Path)):
            image = load_image(image)
        if image is None or np.size(image) == 0:
            raise PipelineError("The input image is empty.")
        if image.ndim not in (2, 3):
            raise PipelineError(f"Unsupported image shape: {image.shape}")

        page: PreprocessedPage = preprocess_page(image)
        try:
            segmentation = segment_digits(
                image,
                config=SegmentationConfig(
                    **{
                        **self.segmentation_config.__dict__,
                        "reading_order": order,
                    }
                ),
                preprocessed=page,
            )
        except Exception as exc:
            raise NoDigitsDetected(str(exc)) from exc

        probabilities = self.predict_crops([digit.crop for digit in segmentation.digits])
        digits: list[DigitPrediction] = []
        for segment, probs in zip(segmentation.digits, probabilities):
            label = int(np.argmax(probs))
            digits.append(
                DigitPrediction(
                    label=label,
                    arabic=ARABIC_DIGITS[label],
                    confidence=float(probs[label]),
                    probabilities=probs,
                    bbox=segment.bbox,
                )
            )

        confidences = np.array([digit.confidence for digit in digits], dtype=np.float64)
        overall = float(np.exp(np.mean(np.log(np.clip(confidences, 1e-9, 1.0)))))
        labels = [digit.label for digit in digits]
        warnings = list(segmentation.warnings)
        if min(confidences) < 0.60:
            warnings.append(
                "At least one digit has low confidence (< 60%); verify the image and crops."
            )

        return RecognitionResult(
            model_name=self.model_name,
            digits=digits,
            number=to_arabic_digits(labels),
            ascii_number="".join(str(label) for label in labels),
            overall_confidence=overall,
            min_confidence=float(confidences.min()),
            processing_time_ms=(time.perf_counter() - started) * 1000.0,
            segmentation=segmentation,
            reading_order=order,
            warnings=warnings,
        )


def load_pipeline(
    model_name: str = "custom_cnn",
    checkpoint: str | Path | None = None,
    *,
    device: torch.device | str = "cpu",
    config: dict[str, Any] | None = None,
    reading_order: str | None = None,
) -> RecognitionPipeline:
    """Load a model checkpoint and construct the shared pipeline."""
    config = config or load_config()
    seg_cfg = dict(config.get("segmentation", {}))
    order = reading_order or config.get("reading_order", "ltr")
    seg_cfg["reading_order"] = order
    segmentation_config = SegmentationConfig.from_dict(seg_cfg)

    if checkpoint is None:
        checkpoint = resolve_path(f"saved_models/{model_name}.pth")
    model, metadata = load_model_from_checkpoint(
        checkpoint, model_name=model_name, device=device
    )
    batch_size = int(config.get("app", {}).get("batch_size", 64))
    return RecognitionPipeline(
        model,
        model_name,
        device,
        segmentation_config=segmentation_config,
        reading_order=order,
        batch_size=batch_size,
        model_metadata=metadata,
    )


def draw_result_overlay(result: RecognitionResult) -> np.ndarray:
    """BGR page image with boxes and confidence labels for the UI."""
    debug = result.segmentation.debug_image.copy()
    for index, digit in enumerate(result.digits):
        x, y, w, h = digit.bbox
        cv2.rectangle(debug, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            debug,
            f"{index + 1}:{digit.confidence:.2f}",
            (x, max(14, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return debug

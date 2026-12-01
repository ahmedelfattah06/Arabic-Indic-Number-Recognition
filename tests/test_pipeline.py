from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src import ARABIC_DIGITS, to_arabic_digits
from src.pipeline import NoDigitsDetected, RecognitionPipeline, draw_result_overlay
from src.segmentation import SegmentationConfig
from tests.synthetic import ConstantModel, make_page, vertical_stroke


def test_class_mapping() -> None:
    assert to_arabic_digits([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]) == "٠١٢٣٤٥٦٧٨٩"
    assert ARABIC_DIGITS[5] == "٥"
    with pytest.raises(ValueError):
        to_arabic_digits([10])


def test_pipeline_reconstructs_sequence() -> None:
    constant_model = ConstantModel()
    page = make_page([vertical_stroke(), vertical_stroke(), vertical_stroke()], spacing=12)
    pipeline = RecognitionPipeline(constant_model, "test_model", device="cpu")
    result = pipeline.recognize(page)
    assert result.labels == [3, 3, 3]
    assert result.number == "٣٣٣"
    assert result.ascii_number == "333"
    assert result.integer_value == 333
    assert result.overall_confidence > 0.99
    assert result.processing_time_ms > 0


def test_pipeline_rtl_order() -> None:
    constant_model = ConstantModel()
    page = make_page([vertical_stroke(), vertical_stroke()], spacing=14)
    pipeline = RecognitionPipeline(
        constant_model,
        "test_model",
        device="cpu",
        segmentation_config=SegmentationConfig(reading_order="rtl"),
        reading_order="rtl",
    )
    result = pipeline.recognize(page)
    left_to_right = RecognitionPipeline(constant_model, "test_model").recognize(page)
    assert result.digits[0].bbox[0] > result.digits[-1].bbox[0]
    assert left_to_right.digits[0].bbox[0] < left_to_right.digits[-1].bbox[0]


def test_pipeline_model_interchangeability() -> None:
    page = make_page([vertical_stroke(), vertical_stroke()], spacing=12)
    first = RecognitionPipeline(ConstantModel(2), "a").recognize(page)
    second = RecognitionPipeline(ConstantModel(9), "b").recognize(page)
    assert first.labels == [2, 2]
    assert second.labels == [9, 9]


def test_pipeline_rejects_empty_image() -> None:
    constant_model = ConstantModel()
    pipeline = RecognitionPipeline(constant_model, "test_model")
    with pytest.raises(Exception):
        pipeline.recognize(np.array([], dtype=np.uint8))


def test_pipeline_no_digits() -> None:
    constant_model = ConstantModel()
    pipeline = RecognitionPipeline(constant_model, "test_model")
    with pytest.raises(NoDigitsDetected):
        pipeline.recognize(np.full((100, 100), 255, dtype=np.uint8))


def test_pipeline_file_input_and_overlay(tmp_path: Path) -> None:
    constant_model = ConstantModel()
    page = make_page([vertical_stroke(), vertical_stroke()], spacing=12)
    path = tmp_path / "page.png"
    cv2.imwrite(str(path), page)
    pipeline = RecognitionPipeline(constant_model, "test_model")
    result = pipeline.recognize(path)
    overlay = draw_result_overlay(result)
    assert overlay.ndim == 3
    payload = result.to_dict()
    assert payload["digit_count"] == 2
    assert payload["number"] == "٣٣"


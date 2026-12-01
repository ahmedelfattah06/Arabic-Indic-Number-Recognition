from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.segmentation import SegmentationConfig, SegmentationError, segment_digits
from tests.synthetic import dot_mask, make_page, vertical_stroke


def test_counts_three_separate_digits() -> None:
    page = make_page([vertical_stroke(), vertical_stroke(), vertical_stroke()], spacing=12)
    result = segment_digits(page)
    assert result.count == 3
    assert result.candidate_components >= 3
    assert all(digit.crop.size > 0 for digit in result.digits)


def test_reading_order_ltr_and_rtl() -> None:
    page = make_page([vertical_stroke(), vertical_stroke(), vertical_stroke()], spacing=12)
    ltr = segment_digits(page, SegmentationConfig(reading_order="ltr"))
    rtl = segment_digits(page, SegmentationConfig(reading_order="rtl"))
    ltr_x = [digit.bbox[0] for digit in ltr.digits]
    rtl_x = [digit.bbox[0] for digit in rtl.digits]
    assert ltr_x == sorted(ltr_x)
    assert rtl_x == sorted(rtl_x, reverse=True)


def test_small_noise_specks_are_filtered() -> None:
    page = make_page([vertical_stroke(), vertical_stroke()], spacing=12)
    page[5:7, 5:7] = 0
    page[70:72, 60:61] = 0
    result = segment_digits(page)
    assert result.count == 2
    assert all(digit.bbox[2] >= 2 and digit.bbox[3] >= 3 for digit in result.digits)


def test_zero_dot_is_kept_as_a_digit() -> None:
    page = make_page([dot_mask(3), vertical_stroke()], spacing=14)
    result = segment_digits(page)
    assert result.count == 2
    assert min(digit.bbox[2] for digit in result.digits) <= 9


def test_touching_component_with_projection_valley_is_split() -> None:
    # U-shape: two strokes connected only at the baseline. A raw contour sees
    # one component, but the projection profile exposes the valley.
    u_shape = np.zeros((40, 20), dtype=np.uint8)
    u_shape[:, 2:5] = 255
    u_shape[:, 15:18] = 255
    u_shape[35:40, :] = 255
    page = make_page([vertical_stroke(), u_shape, vertical_stroke()], spacing=10)
    result = segment_digits(page, SegmentationConfig(split_touching=True))
    assert result.touched_components_split >= 1
    assert result.count >= 4


def test_no_digits_raises() -> None:
    with pytest.raises(SegmentationError):
        segment_digits(np.full((100, 100), 255, dtype=np.uint8))


def test_empty_binary_raises() -> None:
    with pytest.raises(SegmentationError):
        segment_digits(np.zeros((50, 50), dtype=np.uint8))


def test_normalized_crop_contract() -> None:
    page = make_page([vertical_stroke()], spacing=0)
    result = segment_digits(page)
    normalized = result.digits[0].normalized()
    assert normalized.shape == (28, 28)
    assert normalized.dtype == np.float32
    assert 0.0 <= normalized.min() <= normalized.max() <= 1.0

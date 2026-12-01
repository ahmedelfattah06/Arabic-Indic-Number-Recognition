from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.preprocessing import (
    ImageLoadError,
    load_image,
    prepare_digit_image,
    preprocess_page,
    preprocessing_stages,
)


def test_prepare_digit_shape_range_and_type() -> None:
    image = np.zeros((50, 40), dtype=np.uint8)
    cv2.line(image, (20, 5), (20, 44), 255, 3)
    prepared = prepare_digit_image(image)
    assert prepared.shape == (28, 28)
    assert prepared.dtype == np.float32
    assert 0.0 <= prepared.min() <= prepared.max() <= 1.0
    assert prepared.sum() > 0


def test_prepare_digit_inverts_dark_on_light() -> None:
    image = np.full((40, 40), 255, dtype=np.uint8)
    cv2.line(image, (20, 5), (20, 35), 0, 3)
    prepared = prepare_digit_image(image)
    # After canonicalization ink is bright in the center.
    assert prepared[10:25, 11:17].mean() > 0.2
    assert prepared[0, 0] == 0


def test_blank_digit_is_zero() -> None:
    prepared = prepare_digit_image(np.zeros((28, 28), dtype=np.uint8))
    assert prepared.shape == (28, 28)
    assert np.count_nonzero(prepared) == 0


def test_page_polarity_and_binary() -> None:
    paper = np.full((120, 200), 230, dtype=np.uint8)
    cv2.putText(paper, "12", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 20, 5)
    page = preprocess_page(paper)
    assert page.inverted is True
    assert page.binary.shape == paper.shape
    assert 0 < np.count_nonzero(page.binary) < page.binary.size


def test_dark_background_light_ink_is_not_inverted() -> None:
    dark = np.full((100, 100), 20, dtype=np.uint8)
    cv2.line(dark, (30, 20), (30, 80), 240, 4)
    page = preprocess_page(dark)
    assert page.inverted is False
    assert np.count_nonzero(page.binary) > 0


def test_unicode_path_and_invalid_file(tmp_path: Path) -> None:
    path = tmp_path / "مثال_صورة.png"
    image = np.zeros((30, 30), dtype=np.uint8)
    image[10:20, 10:20] = 255
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    path.write_bytes(encoded.tobytes())
    loaded = load_image(path, color=False)
    assert loaded.shape == (30, 30)
    corrupt = tmp_path / "bad.png"
    corrupt.write_bytes(b"not an image")
    with pytest.raises(ImageLoadError):
        load_image(corrupt)


def test_preprocessing_stages_contract() -> None:
    image = np.full((80, 80), 240, dtype=np.uint8)
    cv2.line(image, (40, 10), (40, 70), 10, 3)
    stages = preprocessing_stages(image)
    assert set(stages) == {
        "original",
        "grayscale",
        "enhanced",
        "binary",
        "cleaned",
        "model_input",
    }
    assert stages["model_input"].shape == (28, 28)

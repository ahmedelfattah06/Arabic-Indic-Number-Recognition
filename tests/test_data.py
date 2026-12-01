from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.data.dataset import ArabicDigitDataset, class_distribution

ROOT = Path(__file__).resolve().parents[1]


def _test_arrays():
    images = np.load(ROOT / "data/processed/test/images.npy")
    labels = np.load(ROOT / "data/processed/test/labels.npy")
    return images, labels


def test_processed_test_orientation_and_balance() -> None:
    images, labels = _test_arrays()
    assert images.shape[1:] == (28, 28)
    assert labels.shape == (images.shape[0],)
    assert set(np.unique(labels)) == set(range(10))
    counts = class_distribution(labels)
    assert len(counts) == 10
    assert all(count > 0 for count in counts.values())

    # In the canonical orientation the Arabic-Indic ١ is a narrow vertical
    # stroke. If the MADBase column-major fix were missing, it would be wide.
    one = images[labels == 1][:200]
    ratios = []
    for image in one:
        ys, xs = np.nonzero(image > 40)
        if len(xs):
            ratios.append((ys.max() - ys.min() + 1) / (xs.max() - xs.min() + 1))
    assert np.median(ratios) > 2.0


def test_digit_dataset_contract() -> None:
    images, labels = _test_arrays()
    dataset = ArabicDigitDataset(images[:8], labels[:8])
    image, label = dataset[0]
    assert image.shape == (1, 28, 28)
    assert image.dtype == torch.float32
    assert 0.0 <= float(image.min()) <= float(image.max()) <= 1.0
    assert 0 <= label < 10
    assert len(dataset) == 8


def test_dataset_rejects_bad_labels() -> None:
    images, _ = _test_arrays()
    try:
        ArabicDigitDataset(images[:2], np.array([0, 10]))
    except ValueError:
        pass
    else:
        raise AssertionError("Expected invalid label to raise ValueError")

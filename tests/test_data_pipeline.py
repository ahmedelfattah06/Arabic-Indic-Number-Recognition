"""Tests for the complete MADBase data pipeline.

Coverage
--------
* dataset loading and prepared-split discovery;
* label validity and class coverage;
* image dimensions, polarity, and pixel normalization;
* preprocessing determinism and polarity handling;
* PyTorch Dataset item contract;
* DataLoader batch shapes/dtypes, determinism, and split behaviour;
* split integrity, stratified proportions, and duplicate leakage;
* official test preservation against the materialized Hugging Face arrays;
* source provenance and the HF-vs-CSV verification report.

Integration tests are skipped automatically when the prepared dataset has not
been generated yet (``python scripts/prepare_data.py all``).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src import ARABIC_DIGITS, NUM_CLASSES
from src.config import PROJECT_ROOT, load_data_config, resolve_path
from src.data.data_loader import (
    build_dataloader,
    build_dataloaders,
    describe_loaders,
    load_processed_splits,
)
from src.data.dataset import ArabicDigitDataset, load_processed_split
from src.data.hf_source import load_materialized_dataset
from src.data.preprocessing import (
    canonicalize_dataset,
    canonicalize_image,
    canonicalize_to_uint8,
    image_sha1,
    validate_canonical_array,
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
METADATA_PATH = PROCESSED_DIR / "dataset_metadata.json"
MANIFEST_PATH = PROCESSED_DIR / "split_manifest.csv"
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "hf_madbase"

requires_processed = pytest.mark.skipif(
    not (METADATA_PATH.is_file() and MANIFEST_PATH.is_file()),
    reason="prepared dataset missing; run `python scripts/prepare_data.py prepare`",
)
requires_raw = pytest.mark.skipif(
    not (RAW_DIR / "provenance.json").is_file(),
    reason="materialized HF arrays missing; run `python scripts/prepare_data.py download`",
)


@pytest.fixture(scope="session")
def metadata() -> dict:
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def splits() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return load_processed_splits(PROCESSED_DIR)


@pytest.fixture(scope="session")
def manifest() -> pd.DataFrame:
    return pd.read_csv(MANIFEST_PATH)


def _synthetic_digit() -> np.ndarray:
    """A white vertical stroke on a black 28x28 canvas."""
    image = np.zeros((28, 28), dtype=np.uint8)
    image[6:22, 10:18] = 255
    return image


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------


def test_canonicalize_shape_dtype_and_range():
    canonical = canonicalize_image(_synthetic_digit())
    assert canonical.shape == (28, 28)
    assert canonical.dtype == np.float32
    assert 0.0 <= float(canonical.min())
    assert float(canonical.max()) <= 1.0
    assert canonical[0].max() == 0.0, "canonical padding must stay black"


def test_canonicalize_inverts_light_background():
    dark_ink = _synthetic_digit()
    light_paper = 255 - dark_ink
    canonical = canonicalize_image(light_paper)
    assert canonical[0].max() == 0.0
    assert float(canonical[8:20, 10:18].mean()) > 0.3
    np.testing.assert_allclose(canonical, canonicalize_image(dark_ink), atol=1e-6)


def test_canonicalize_is_deterministic():
    first = canonicalize_to_uint8(_synthetic_digit())
    second = canonicalize_to_uint8(_synthetic_digit())
    np.testing.assert_array_equal(first, second)
    assert image_sha1(first) == image_sha1(second)


def test_canonicalize_blank_is_black():
    blank = np.zeros((28, 28), dtype=np.uint8)
    canonical = canonicalize_image(blank)
    assert canonical.shape == (28, 28)
    assert float(canonical.max()) == 0.0


def test_validate_rejects_blank_images():
    images = np.zeros((2, 28, 28), dtype=np.uint8)
    labels = np.array([0, 1])
    with pytest.raises(ValueError, match="blank"):
        validate_canonical_array(images, labels)


# ---------------------------------------------------------------------------
# Dataset loading and contract
# ---------------------------------------------------------------------------


def test_dataset_item_is_normalized_channel_first_tensor():
    images = np.stack([_synthetic_digit(), _synthetic_digit()])
    labels = np.array([3, 3])
    dataset = ArabicDigitDataset(images, labels, split="unit")
    tensor, label = dataset[0]
    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (1, 28, 28)
    assert tensor.dtype == torch.float32
    assert float(tensor.min()) >= 0.0 and float(tensor.max()) <= 1.0
    np.testing.assert_allclose(tensor.squeeze(0).numpy(), images[0] / 255.0, rtol=0, atol=0)
    assert isinstance(label, int) and label == 3
    assert dataset.class_counts()[ARABIC_DIGITS[3]] == 2
    assert dataset.class_names == ARABIC_DIGITS


def test_dataset_rejects_invalid_inputs():
    good = np.zeros((1, 28, 28), dtype=np.uint8)
    good[6:22, 10:18] = 255
    with pytest.raises(ValueError, match="uint8"):
        ArabicDigitDataset(good.astype(np.float32) / 255.0, np.array([0]))
    with pytest.raises(ValueError, match="shaped"):
        ArabicDigitDataset(np.zeros((1, 32, 32), dtype=np.uint8), np.array([0]))
    with pytest.raises(ValueError, match="Labels"):
        ArabicDigitDataset(good, np.array([10]))
    with pytest.raises(ValueError, match="inconsistent"):
        ArabicDigitDataset(good, np.array([0, 1]))


def test_load_processed_split_validates_split_name():
    with pytest.raises(ValueError, match="train, validation, or test"):
        load_processed_split(PROCESSED_DIR, "dev")


# ---------------------------------------------------------------------------
# DataLoader
# ---------------------------------------------------------------------------


def test_dataloader_batch_shapes_and_types():
    images = np.stack([_synthetic_digit()] * 6)
    labels = np.array([0, 1, 2, 3, 4, 5])
    loader = build_dataloader(
        images,
        labels,
        train=True,
        batch_size=4,
        num_workers=0,
        augment=False,
        seed=11,
        split="unit",
    )
    batch_images, batch_labels = next(iter(loader))
    assert batch_images.shape == (4, 1, 28, 28)
    assert batch_images.dtype == torch.float32
    assert batch_labels.shape == (4,)
    assert batch_labels.dtype == torch.int64
    assert float(batch_images.min()) >= 0.0
    assert float(batch_images.max()) <= 1.0


def test_dataloader_shuffle_is_seeded_and_reproducible():
    images = np.stack([_synthetic_digit()] * 12)
    labels = np.arange(12) % NUM_CLASSES
    loaders = [
        build_dataloader(
            images,
            labels,
            train=True,
            batch_size=3,
            num_workers=0,
            augment=False,
            seed=123,
        )
        for _ in range(2)
    ]
    order_a = [int(label) for _, batch in loaders[0] for label in batch]
    order_b = [int(label) for _, batch in loaders[1] for label in batch]
    assert order_a == order_b
    assert sorted(order_a) == sorted(labels.tolist())


def test_dataloader_eval_mode_has_no_augmentation():
    images = np.stack([_synthetic_digit()] * 4)
    labels = np.array([0, 1, 2, 3])
    loader = build_dataloader(
        images,
        labels,
        train=False,
        batch_size=4,
        num_workers=0,
        seed=5,
    )
    assert loader.dataset.transform is None
    batch_images, _ = next(iter(loader))
    np.testing.assert_allclose(
        batch_images.squeeze(1).numpy(), images / 255.0, rtol=0, atol=0
    )


# ---------------------------------------------------------------------------
# Prepared split integrity
# ---------------------------------------------------------------------------


@requires_processed
def test_prepared_split_shapes_labels_and_classes(metadata, splits):
    counts = metadata["audit"]["final_counts"]
    for split, (images, labels) in splits.items():
        assert images.shape == (counts[split], 28, 28)
        assert images.dtype == np.uint8
        assert labels.shape == (counts[split],)
        assert labels.dtype == np.int64
        assert labels.min() == 0 and labels.max() == NUM_CLASSES - 1
        assert set(np.unique(labels).tolist()) == set(range(NUM_CLASSES))
        validate_canonical_array(images, labels)
        assert set(metadata["audit"]["class_distribution"][split]) == set(ARABIC_DIGITS)


@requires_processed
def test_prepared_polarity_and_intensity(metadata, splits):
    for images, _labels in splits.values():
        flat = images.reshape(len(images), -1)
        assert int(flat.min()) == 0
        assert int(flat.max()) == 255
        # White ink on black: the outer border is almost entirely dark.
        border = np.concatenate(
            [
                images[:, :2, :].reshape(len(images), -1),
                images[:, -2:, :].reshape(len(images), -1),
                images[:, :, :2].reshape(len(images), -1),
                images[:, :, -2:].reshape(len(images), -1),
            ],
            axis=1,
        )
        assert float((border < 16).mean()) > 0.95
        assert float((flat > 32).mean()) < 0.25


@requires_processed
def test_manifest_matches_arrays(metadata, splits, manifest):
    assert len(manifest) == int(metadata["audit"]["final_counts"]["total"])
    assert set(manifest["split"]) == {"train", "validation", "test"}
    assert not manifest.duplicated(["split", "local_index"]).any()

    for split, (images, labels) in splits.items():
        rows = manifest[manifest["split"] == split].sort_values("local_index")
        assert rows["local_index"].tolist() == list(range(len(images)))
        assert rows["label"].to_numpy().tolist() == labels.tolist()
        assert rows["arabic_digit"].tolist() == [ARABIC_DIGITS[int(y)] for y in labels]
        # Spot-check stored hashes against the arrays.
        for row in rows.iloc[:: max(1, len(rows) // 25)].itertuples():
            assert row.image_sha1 == image_sha1(images[int(row.local_index)])


@requires_processed
def test_split_sizes_and_source_index_disjointness(metadata, splits, manifest):
    counts = metadata["audit"]["final_counts"]
    assert counts["test"] == 9_999
    assert counts["validation"] + counts["train"] < 59_999
    train_rows = manifest[manifest["split"] == "train"]
    val_rows = manifest[manifest["split"] == "validation"]
    test_rows = manifest[manifest["split"] == "test"]
    assert test_rows["source_index"].tolist() == list(range(9_999))
    assert set(test_rows["source_partition"]) == {"official_test"}
    assert set(train_rows["source_partition"]).issubset({"official_train", "collected_my_images"})
    assert "official_train" in set(train_rows["source_partition"])
    assert set(val_rows["source_partition"]) == {"official_train"}
    train_sources = set(train_rows["source_index"].tolist())
    val_sources = set(val_rows["source_index"].tolist())
    assert not (train_sources & val_sources)


@requires_processed
def test_no_exact_duplicate_leakage_between_splits(splits):
    hashes = {
        split: {image_sha1(image) for image in images}
        for split, (images, _labels) in splits.items()
    }
    assert not (hashes["train"] & hashes["validation"])
    assert not (hashes["train"] & hashes["test"])
    assert not (hashes["validation"] & hashes["test"])


@requires_processed
def test_stratified_class_proportions(metadata):
    distribution = metadata["audit"]["class_distribution"]
    for split_name in ("train", "validation"):
        values = np.array(list(distribution[split_name].values()), dtype=np.float64)
        proportions = values / values.sum()
        assert np.all(np.abs(proportions - 0.1) < 0.005), (split_name, proportions)


@requires_processed
def test_test_split_is_the_locked_official_split(splits, manifest):
    rows = manifest[manifest["split"] == "test"].sort_values("local_index")
    assert rows["label"].to_numpy().tolist() == splits["test"][1].tolist()
    assert rows["source_index"].tolist() == list(range(len(splits["test"][0])))


@requires_raw
def test_locked_test_matches_materialized_hf_arrays(splits):
    """Membership and order are untouched; only shared preprocessing is applied."""
    raw = load_materialized_dataset(RAW_DIR)
    raw_test_images, raw_test_labels = raw["official_test"]
    np.testing.assert_array_equal(splits["test"][1], raw_test_labels)
    sample = raw_test_images[:1000]
    np.testing.assert_array_equal(
        splits["test"][0][:1000], canonicalize_dataset(sample, progress=False)
    )


@requires_raw
@requires_processed
def test_metadata_provenance(metadata):
    provenance = metadata.get("source_provenance", {})
    assert provenance.get("hf_id") == "MagedSaeed/MADBase"
    assert provenance.get("revision") == "3dbcb4263fd63a96d6659c7ad6b86af622e66828"
    assert provenance.get("counts") == {"train": 59_999, "test": 9_999}
    assert provenance.get("raw_array_sha256")


# ---------------------------------------------------------------------------
# Config and DataLoader integration
# ---------------------------------------------------------------------------


@requires_processed
def test_config_matches_prepared_data(metadata):
    config = load_data_config()
    dataset_cfg = config["dataset"]
    assert dataset_cfg["hf_id"] == "MagedSaeed/MADBase"
    assert dataset_cfg["expected_counts"] == {"train": 59_999, "test": 9_999}
    assert int(dataset_cfg["num_classes"]) == NUM_CLASSES
    assert int(dataset_cfg["image_size"]) == 28
    processed_dir = resolve_path(config["paths"]["processed_dir"])
    assert processed_dir == PROCESSED_DIR
    assert metadata["audit"]["official_partition"] == {"train": 59_999, "test": 9_999}


@requires_processed
def test_config_dataloaders_sizes_and_batches(metadata):
    loaders = build_dataloaders(num_workers=0, device="cpu")
    assert set(loaders) == {"train", "validation", "test"}
    counts = metadata["audit"]["final_counts"]
    assert len(loaders["train"].dataset) == counts["train"]
    assert len(loaders["validation"].dataset) == counts["validation"]
    assert len(loaders["test"].dataset) == counts["test"]
    for name, loader in loaders.items():
        images, labels = next(iter(loader))
        assert images.shape[1:] == (1, 28, 28)
        assert images.dtype == torch.float32
        assert labels.dtype == torch.int64
        assert images.shape[0] == labels.shape[0]
    summary = describe_loaders(loaders)
    assert summary["train"]["augmentation"] is True
    assert summary["validation"]["augmentation"] is False
    assert summary["test"]["augmentation"] is False


@requires_processed
def test_dataloaders_cover_every_sample_once():
    loaders = build_dataloaders(num_workers=0, device="cpu")
    for name in ("train", "validation", "test"):
        seen = sum(int(labels.numel()) for _images, labels in loaders[name])
        assert seen == len(loaders[name].dataset), name


# ---------------------------------------------------------------------------
# Provenance report
# ---------------------------------------------------------------------------


def test_hf_source_verification_report():
    report_path = PROJECT_ROOT / "reports" / "tables" / "hf_source_verification.json"
    if not report_path.is_file():
        pytest.skip("verification report not generated")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["splits"]["train"]["passed"] is True
    assert report["splits"]["test"]["passed"] is True
    assert report["splits"]["train"]["hf_rows"] == 59_999
    assert report["splits"]["test"]["hf_rows"] == 9_999
    for split in ("train", "test"):
        item = report["splits"][split]
        assert item["hf_missing_from_csv"] == []
        assert item["label_agreement"] == item["hf_rows"]
        assert item["hf_pixel_matches_transposed_csv"] == item["hf_rows"]

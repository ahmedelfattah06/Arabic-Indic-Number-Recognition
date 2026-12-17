from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.data.collected import build_my_images_inventory, import_my_images_training


def _digit_image(shape: int = 0) -> np.ndarray:
    image = np.zeros((40, 30), dtype=np.uint8)
    if shape == 0:
        cv2.circle(image, (15, 20), 11, 220, -1)
    elif shape == 1:
        cv2.rectangle(image, (12, 4), (18, 36), 220, -1)
    else:
        cv2.line(image, (7, 34), (23, 6), 220, 4)
        cv2.line(image, (7, 6), (23, 34), 220, 4)
    return image


def _write_variant(path: Path, shape: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", _digit_image(shape))
    assert ok
    path.write_bytes(encoded.tobytes())


def _prepared_arrays(root: Path) -> None:
    rng = np.random.default_rng(42)
    train_x = rng.integers(0, 256, (4, 28, 28), dtype=np.uint8)
    train_y = np.array([0, 1, 2, 3], dtype=np.int64)
    val_x = rng.integers(0, 256, (2, 28, 28), dtype=np.uint8)
    val_y = np.array([4, 5], dtype=np.int64)
    test_x = rng.integers(0, 256, (2, 28, 28), dtype=np.uint8)
    test_y = np.array([6, 7], dtype=np.int64)
    for split, x, y in (
        ("train", train_x, train_y),
        ("validation", val_x, val_y),
        ("test", test_x, test_y),
    ):
        directory = root / split
        directory.mkdir(parents=True)
        np.save(directory / "images.npy", x)
        np.save(directory / "labels.npy", y)
    rows = []
    for split, x, y in (
        ("train", train_x, train_y),
        ("validation", val_x, val_y),
        ("test", test_x, test_y),
    ):
        for index, (image, label) in enumerate(zip(x, y)):
            rows.append(
                {
                    "split": split,
                    "local_index": index,
                    "source_index": index,
                    "label": int(label),
                    "arabic_digit": "٠١٢٣٤٥٦٧٨٩"[int(label)],
                    "source_partition": "official_train" if split != "test" else "official_test",
                    "image_sha1": hashlib.sha1(image.tobytes()).hexdigest(),
                }
            )
    pd.DataFrame(rows).to_csv(root / "split_manifest.csv", index=False, encoding="utf-8")
    metadata = {
        "audit": {
            "final_counts": {"train": 4, "validation": 2, "test": 2, "total": 8},
            "class_distribution": {
                "train": {digit: 1 for digit in "٠١٢٣٤٥٦٧٨٩"},
                "validation": {digit: 1 for digit in "٠١٢٣٤٥٦٧٨٩"},
                "test": {digit: 1 for digit in "٠١٢٣٤٥٦٧٨٩"},
            },
        }
    }
    (root / "dataset_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False), encoding="utf-8"
    )


def test_inventory_and_training_import(tmp_path: Path) -> None:
    source = tmp_path / "my-images"
    _write_variant(source / "0" / "digit_0_01.png", 0)
    _write_variant(source / "1" / "digit_1_abc123_01.png", 1)
    _write_variant(source / "2" / "digit_2_abc123_01.png", 2)
    processed = tmp_path / "processed"
    reports = tmp_path / "reports"
    collected = tmp_path / "collected"
    _prepared_arrays(processed)

    inventory = build_my_images_inventory(
        source,
        collected_dir=collected,
        reports_dir=reports,
        make_contact_sheets=False,
    )
    assert inventory["total_files"] == 3
    assert inventory["confirmed"] == 3
    assert inventory["corrupted"] == 0
    assert inventory["duplicates"] == 0
    manifest = pd.read_csv(collected / "my_images_manifest.csv")
    assert set(manifest["writer_id"]) == {"writer_001", "writer_002"}
    assert manifest["confirmed"].all()

    summary = import_my_images_training(
        collected / "my_images_manifest.csv",
        source_dir=source,
        processed_dir=processed,
        reports_dir=reports,
        apply=True,
    )
    assert summary["accepted"] == 3
    assert summary["test_unchanged"] is True
    assert summary["train_after"] == 7
    train_x = np.load(processed / "train" / "images.npy")
    assert train_x.shape == (7, 28, 28)
    assert train_x.dtype == np.uint8
    assert np.load(processed / "test" / "images.npy").shape == (2, 28, 28)
    metadata = json.loads((processed / "dataset_metadata.json").read_text(encoding="utf-8"))
    assert metadata["audit"]["final_counts"]["train"] == 7

    repeated = import_my_images_training(
        collected / "my_images_manifest.csv",
        source_dir=source,
        processed_dir=processed,
        reports_dir=reports,
        apply=True,
    )
    assert repeated["accepted"] == 0
    assert repeated["accepted_total"] == 3
    assert np.load(processed / "train" / "images.npy").shape == (7, 28, 28)


def test_duplicate_and_conflicting_label_are_reported(tmp_path: Path) -> None:
    source = tmp_path / "my-images"
    _write_variant(source / "1" / "digit_1_aaa111_01.png", 1)
    _write_variant(source / "2" / "digit_2_aaa111_01.png", 1)  # same pixels, wrong-other label
    processed = tmp_path / "processed"
    reports = tmp_path / "reports"
    collected = tmp_path / "collected"
    _prepared_arrays(processed)
    build_my_images_inventory(
        source,
        collected_dir=collected,
        reports_dir=reports,
        make_contact_sheets=False,
    )
    summary = import_my_images_training(
        collected / "my_images_manifest.csv",
        source_dir=source,
        processed_dir=processed,
        reports_dir=reports,
        apply=True,
    )
    assert summary["accepted"] == 1
    assert summary["status_counts_this_run"]["label_conflict"] == 1
    assert summary["accepted_total"] == 1


def test_blank_image_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "my-images"
    path = source / "3" / "digit_3_bbb222_01.png"
    path.parent.mkdir(parents=True)
    cv2.imwrite(str(path), np.zeros((28, 28), dtype=np.uint8))
    processed = tmp_path / "processed"
    reports = tmp_path / "reports"
    collected = tmp_path / "collected"
    _prepared_arrays(processed)
    build_my_images_inventory(
        source,
        collected_dir=collected,
        reports_dir=reports,
        make_contact_sheets=False,
    )
    summary = import_my_images_training(
        collected / "my_images_manifest.csv",
        source_dir=source,
        processed_dir=processed,
        reports_dir=reports,
        apply=True,
    )
    assert summary["accepted"] == 0
    assert summary["status_counts_this_run"]["blank"] == 1

def test_unknown_label_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "my-images"
    _write_variant(source / "3" / "digit_3_ccc333_01.png", 1)
    processed = tmp_path / "processed"
    reports = tmp_path / "reports"
    collected = tmp_path / "collected"
    _prepared_arrays(processed)
    build_my_images_inventory(
        source,
        collected_dir=collected,
        reports_dir=reports,
        make_contact_sheets=False,
    )
    manifest_path = collected / "my_images_manifest.csv"
    manifest = pd.read_csv(manifest_path)
    manifest["label"] = manifest["label"].astype(object)
    manifest.loc[0, "label"] = ""
    manifest.to_csv(manifest_path, index=False, encoding="utf-8")
    summary = import_my_images_training(
        manifest_path,
        source_dir=source,
        processed_dir=processed,
        reports_dir=reports,
        apply=True,
    )
    assert summary["accepted"] == 0
    assert summary["status_counts_this_run"]["invalid_label"] == 1

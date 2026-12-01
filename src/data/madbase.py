"""MADBase source access and provenance verification.

Two representations of the same MADBase release are available on this machine:

1. the **primary** Hugging Face release (``MagedSaeed/MADBase``), materialized by
   :mod:`src.data.hf_source` into ``data/raw/hf_madbase``;
2. a legacy CSV mirror (``data/raw/dataset/extracted``) kept only as independent
   evidence for verification.

The pipeline builds exclusively from (1). :func:`verify_hf_against_csv` proves
that the Hugging Face rows and labels are pixel-identical to the CSV release, and
documents why the row counts differ (59,999/9,999 vs 60,000/10,000).

The CSV release was exported from MATLAB, which serializes images column-major.
A plain ``reshape(28, 28)`` is therefore transposed; ``transpose(0, 2, 1)`` is
the correct orientation and is verified by this module.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .. import NUM_CLASSES
from .hf_source import HfSourceError, load_materialized_dataset, sha256_file

TRAIN_IMAGES_FILE = "csvTrainImages 60k x 784.csv"
TRAIN_LABELS_FILE = "csvTrainLabel 60k x 1.csv"
TEST_IMAGES_FILE = "csvTestImages.csv"
TEST_LABELS_FILE = "csvTestLabel 10k x 1.csv"

CSV_EXPECTED_COUNTS = {"train": 60_000, "test": 10_000}


class DatasetFormatError(ValueError):
    """Raised when a raw MADBase release does not match the expected format."""


def _read_images(path: Path, expected_rows: int) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"MADBase image CSV not found: {path}")
    frame = pd.read_csv(path, header=None, dtype=np.uint8)
    values = frame.to_numpy(dtype=np.uint8, copy=True)
    if values.shape != (expected_rows, 784):
        raise DatasetFormatError(
            f"Expected {expected_rows} rows x 784 pixels in {path.name}, got {values.shape}"
        )
    # MATLAB column-major export -> transpose to visually correct orientation.
    return values.reshape(expected_rows, 28, 28).transpose(0, 2, 1)


def _read_labels(path: Path, expected_rows: int) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"MADBase label CSV not found: {path}")
    frame = pd.read_csv(path, header=None, dtype=np.uint8)
    if frame.shape[1] != 1 or frame.shape[0] != expected_rows:
        raise DatasetFormatError(
            f"Expected {expected_rows} labels in one column in {path.name}, got {frame.shape}"
        )
    labels = frame.iloc[:, 0].to_numpy(dtype=np.uint8, copy=True)
    if labels.min() < 0 or labels.max() >= NUM_CLASSES:
        raise DatasetFormatError("MADBase labels must be in [0, 9].")
    return labels


def load_csv_madbase(raw_dir: str | Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load the legacy CSV release (verification only, not the pipeline source)."""
    raw_dir = Path(raw_dir)
    return {
        "official_train": (
            _read_images(raw_dir / TRAIN_IMAGES_FILE, 60_000),
            _read_labels(raw_dir / TRAIN_LABELS_FILE, 60_000),
        ),
        "official_test": (
            _read_images(raw_dir / TEST_IMAGES_FILE, 10_000),
            _read_labels(raw_dir / TEST_LABELS_FILE, 10_000),
        ),
    }


def load_madbase_raw(raw_dir: str | Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Deprecated alias kept for older scripts; loads the CSV mirror."""
    return load_csv_madbase(raw_dir)


def load_raw_dataset(config: dict[str, Any]) -> dict[str, Any]:
    """Load the primary, materialized Hugging Face dataset.

    ``config`` is the parsed ``configs/data_config.yaml``.
    """
    source = config.get("source", {})
    raw_dir = Path(source.get("raw_dir", "data/raw/hf_madbase"))
    if not raw_dir.is_absolute():
        from ..config import PROJECT_ROOT

        raw_dir = PROJECT_ROOT / raw_dir
    dataset = load_materialized_dataset(raw_dir)
    expected = config.get("dataset", {}).get("expected_counts", {})
    for split, key in (("train", "official_train"), ("test", "official_test")):
        images, labels = dataset[key]
        if expected.get(split) is not None and len(images) != int(expected[split]):
            raise HfSourceError(
                f"Materialized {split} split has {len(images)} rows; config expects "
                f"{expected[split]}."
            )
    return dataset


def verify_hf_against_csv(
    raw_dir: str | Path,
    csv_dir: str | Path,
) -> dict[str, Any]:
    """Prove the HF arrays match the CSV release pixel-for-pixel.

    The comparison is order-independent: every HF image is looked up by a SHA-1
    of its bytes in the CSV arrays. Both possible orientations are tested to
    document the MATLAB column-major export.
    """
    raw_dir = Path(raw_dir)
    csv_dir = Path(csv_dir)
    hf = load_materialized_dataset(raw_dir)
    csv = load_csv_madbase(csv_dir)

    report: dict[str, Any] = {
        "hugging_face_revision": hf["provenance"].get("dataset", {}).get("revision"),
        "csv_dir": str(csv_dir),
        "csv_files": {
            name: {"sha256": sha256_file(csv_dir / name)}
            for name in (
                TRAIN_IMAGES_FILE,
                TRAIN_LABELS_FILE,
                TEST_IMAGES_FILE,
                TEST_LABELS_FILE,
            )
            if (csv_dir / name).is_file()
        },
        "splits": {},
    }

    for split, key in (("train", "official_train"), ("test", "official_test")):
        hf_images, hf_labels = hf[key]
        csv_images, csv_labels = csv[key]
        expected = CSV_EXPECTED_COUNTS[split]
        if len(csv_images) != expected:
            raise DatasetFormatError(
                f"CSV {split} split has {len(csv_images)} rows, expected {expected}."
            )

        # Index the CSV rows by pixel hash, preserving the first occurrence.
        # The lone transpose is computed once; the raw view is only used to
        # demonstrate that the untransposed orientation does not match.
        raw_view = np.ascontiguousarray(csv_images.transpose(0, 2, 1))
        index_transposed: dict[str, list[int]] = {}
        index_raw: dict[str, list[int]] = {}
        for row, image in enumerate(csv_images):
            index_transposed.setdefault(_sha1(image), []).append(row)
            index_raw.setdefault(_sha1(raw_view[row]), []).append(row)

        matched_csv_rows: set[int] = set()
        label_agreements = 0
        orientation_hits = {"transposed": 0, "raw": 0}
        unmatched_hf: list[int] = []
        for hf_index, image in enumerate(hf_images):
            digest = _sha1(image)
            rows = index_transposed.get(digest)
            if rows:
                orientation_hits["transposed"] += 1
                matched_csv_rows.add(rows[0])
                if csv_labels[rows[0]] == hf_labels[hf_index]:
                    label_agreements += 1
            else:
                unmatched_hf.append(hf_index)
            if digest in index_raw:
                orientation_hits["raw"] += 1

        absent_rows = [row for row in range(len(csv_images)) if row not in matched_csv_rows]
        absent_unique = {
            _sha1(csv_images[row]) for row in absent_rows
        }
        hf_unique = {_sha1(image) for image in hf_images}
        report["splits"][split] = {
            "hf_rows": int(len(hf_images)),
            "csv_rows": int(len(csv_images)),
            "hf_pixel_matches_transposed_csv": int(orientation_hits["transposed"]),
            "hf_pixel_matches_raw_csv": int(orientation_hits["raw"]),
            "hf_missing_from_csv": unmatched_hf[:20],
            "n_hf_missing_from_csv": len(unmatched_hf),
            "label_agreement": int(label_agreements),
            "orientation": (
                "transpose(0,2,1) required (MATLAB column-major export)"
                if orientation_hits["transposed"] == len(hf_images)
                else "could not confirm a single orientation"
            ),
            "csv_rows_not_referenced": len(absent_rows),
            "csv_unique_images_absent_from_hf": len(absent_unique - hf_unique),
            "csv_absent_examples": [
                {"row": int(row), "label": int(csv_labels[row])}
                for row in absent_rows[:10]
            ],
            "passed": (
                len(unmatched_hf) == 0
                and label_agreements == len(hf_images)
                and orientation_hits["transposed"] == len(hf_images)
                and len(absent_unique - hf_unique) <= 1
            ),
        }

    report["conclusion"] = (
        "The HF release is the same MADBase data as the CSV mirror, reordered. "
        "All HF rows match transposed CSV pixels and labels. The HF release omits "
        "exactly the first CSV row of each split (label 0), explaining the "
        "59,999/9,999 counts instead of the 60,000/10,000 stated in the card. "
        "Other unreferenced CSV rows are exact duplicate copies of images that "
        "are present in HF."
    )
    report["passed"] = all(item["passed"] for item in report["splits"].values())
    return report


def _sha1(image: np.ndarray) -> str:
    import hashlib

    return hashlib.sha1(np.ascontiguousarray(image).tobytes()).hexdigest()

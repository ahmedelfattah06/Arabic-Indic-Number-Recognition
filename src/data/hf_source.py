"""Primary data source: the official Hugging Face MADBase release.

The data part uses ``MagedSaeed/MADBase`` as its only source of truth. This
module downloads the pinned revision once, converts every row to a uint8
``(N, 28, 28)`` array, records provenance/checksums, and lets the rest of the
pipeline run offline from the materialized arrays.

No CSV mirror is read here. The legacy CSV files are used exclusively by
``verify_against_csv`` in :mod:`src.data.madbase` as independent evidence that
the Hugging Face release really is MADBase.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HF_DATASET_ID = "MagedSaeed/MADBase"
# Commit inspected on 2026-12-01. Pinning prevents silent dataset changes.
HF_DATASET_REVISION = "3dbcb4263fd63a96d6659c7ad6b86af622e66828"
RAW_FORMAT_VERSION = 1

EXPECTED_SPLITS = ("train", "test")
EXPECTED_FEATURES = ("image", "label")


class HfSourceError(RuntimeError):
    """Raised when the Hugging Face dataset cannot be used as expected."""


@dataclass(frozen=True)
class SplitArrays:
    images: np.ndarray
    labels: np.ndarray

    def __len__(self) -> int:
        return int(self.images.shape[0])


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def label_counts(labels: np.ndarray, num_classes: int = 10) -> dict[str, int]:
    """Counts keyed by the integer class index as a string (JSON friendly)."""
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes)
    return {str(index): int(counts[index]) for index in range(num_classes)}


def load_hf_dataset(
    dataset_id: str = HF_DATASET_ID,
    revision: str | None = HF_DATASET_REVISION,
    cache_dir: str | Path | None = None,
):
    """Load the Hugging Face ``DatasetDict`` and validate its schema."""
    try:
        from datasets import Image, Value, load_dataset
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise HfSourceError(
            "The 'datasets' package is required. Install it with "
            "`pip install datasets`."
        ) from exc

    try:
        dataset = load_dataset(dataset_id, revision=revision, cache_dir=cache_dir)
    except Exception as exc:  # noqa: BLE001 - network/API failures must be clear
        raise HfSourceError(
            f"Could not load Hugging Face dataset {dataset_id!r} at revision "
            f"{revision!r}: {exc}"
        ) from exc

    missing = [split for split in EXPECTED_SPLITS if split not in dataset]
    if missing:
        raise HfSourceError(
            f"{dataset_id} is missing expected splits {missing}; found {list(dataset)}"
        )
    for split in EXPECTED_SPLITS:
        features = dataset[split].features
        names = list(features)
        if names != list(EXPECTED_FEATURES):
            raise HfSourceError(
                f"Unexpected features for split {split!r}: {names}; "
                f"expected {list(EXPECTED_FEATURES)}"
            )
        image_feature = features["image"]
        if not isinstance(image_feature, Image):
            raise HfSourceError(f"Feature 'image' in {split!r} is not an Image feature.")
        label_feature = features["label"]
        if not isinstance(label_feature, Value) or label_feature.dtype != "int64":
            raise HfSourceError(f"Feature 'label' in {split!r} is not int64.")
    return dataset


def extract_split_arrays(
    split,
    *,
    split_name: str,
    num_classes: int = 10,
    image_size: int = 28,
    progress: bool = True,
) -> SplitArrays:
    """Decode one HF split into uint8 images and int64 labels.

    The Hugging Face schema stores 28x28 grayscale PNG bytes. Each row is decoded
    exactly once and validated so a corrupt/mis-sized row fails loudly instead
    of silently entering the pipeline.
    """
    total = len(split)
    if total == 0:
        raise HfSourceError(f"Split {split_name!r} is empty.")

    images = np.empty((total, image_size, image_size), dtype=np.uint8)
    labels = np.empty(total, dtype=np.int64)

    iterator = range(total)
    if progress:
        try:
            from tqdm import tqdm

            iterator = tqdm(iterator, desc=f"extract {split_name}", unit="img")
        except ImportError:  # pragma: no cover - tqdm is optional
            pass

    for index in iterator:
        row = split[int(index)]
        image = row["image"]
        if image.mode != "L":
            image = image.convert("L")
        if image.size != (image_size, image_size):
            raise HfSourceError(
                f"Row {index} of {split_name!r} is {image.size}, expected "
                f"{(image_size, image_size)}."
            )
        array = np.asarray(image, dtype=np.uint8)
        if array.shape != (image_size, image_size):
            raise HfSourceError(
                f"Row {index} of {split_name!r} decoded to {array.shape}."
            )
        images[index] = array
        label = int(row["label"])
        if not 0 <= label < num_classes:
            raise HfSourceError(
                f"Row {index} of {split_name!r} has out-of-range label {label}."
            )
        labels[index] = label

    return SplitArrays(images=images, labels=labels)


def split_statistics(arrays: SplitArrays, num_classes: int = 10) -> dict[str, Any]:
    """Descriptive statistics used in provenance and the data report."""
    images, labels = arrays.images, arrays.labels
    flat = images.reshape(len(images), -1)
    per_image_min = flat.min(axis=1)
    per_image_max = flat.max(axis=1)
    hashes = [hashlib.sha1(np.ascontiguousarray(image).tobytes()).hexdigest() for image in images]
    unique_hashes = len(set(hashes))
    blank = int(np.count_nonzero(per_image_max == 0))
    constant = int(np.count_nonzero(per_image_max == per_image_min))
    return {
        "num_samples": int(len(images)),
        "shape": [int(images.shape[0]), int(images.shape[1]), int(images.shape[2])],
        "dtype": str(images.dtype),
        "channels": 1,
        "image_mode": "L",
        "pixel_min": int(flat.min()),
        "pixel_max": int(flat.max()),
        "pixel_mean": round(float(flat.mean()), 6),
        "pixel_std": round(float(flat.std()), 6),
        "per_image_min_mean": round(float(per_image_min.mean()), 6),
        "per_image_max_mean": round(float(per_image_max.mean()), 6),
        "foreground_fraction_gt_32": round(
            float(np.count_nonzero(flat > 32)) / float(flat.size), 6
        ),
        "labels": {
            "min": int(labels.min()),
            "max": int(labels.max()),
            "unique": sorted(int(value) for value in np.unique(labels)),
            "counts": label_counts(labels, num_classes),
        },
        "exact_unique_images": int(unique_hashes),
        "duplicate_rows": int(len(images) - unique_hashes),
        "blank_images": blank,
        "constant_images": constant,
        "label_histogram": np.bincount(labels, minlength=num_classes).tolist(),
    }


def _materialize_split(
    arrays: SplitArrays,
    directory: Path,
    *,
    split_name: str,
    num_classes: int,
) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    images_path = directory / "images.npy"
    labels_path = directory / "labels.npy"
    np.save(images_path, arrays.images)
    np.save(labels_path, arrays.labels)
    return {
        "files": {
            f"{split_name}/images.npy": {
                "sha256": sha256_file(images_path),
                "bytes": images_path.stat().st_size,
                "shape": list(arrays.images.shape),
                "dtype": str(arrays.images.dtype),
            },
            f"{split_name}/labels.npy": {
                "sha256": sha256_file(labels_path),
                "bytes": labels_path.stat().st_size,
                "shape": list(arrays.labels.shape),
                "dtype": str(arrays.labels.dtype),
            },
        },
        "statistics": split_statistics(arrays, num_classes=num_classes),
    }


def materialize_hf_dataset(
    raw_dir: str | Path,
    *,
    hf_id: str = HF_DATASET_ID,
    revision: str | None = HF_DATASET_REVISION,
    download_dir: str | Path | None = None,
    num_classes: int = 10,
    image_size: int = 28,
    expected_counts: dict[str, int] | None = None,
    force: bool = False,
    progress: bool = True,
) -> dict[str, Any]:
    """Download the pinned HF revision and persist raw arrays + provenance.

    The original Parquet shards and dataset card are also copied under
    ``source/`` so the raw dataset can be audited after the fact. Re-running is
    a no-op unless ``force=True`` (or the materialized counts are wrong).
    """
    raw_dir = Path(raw_dir)
    provenance_path = raw_dir / "provenance.json"
    expected_counts = expected_counts or {"train": 59_999, "test": 9_999}

    if provenance_path.is_file() and not force:
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        counts = {
            split: int(provenance.get("splits", {}).get(split, {}).get("statistics", {}).get("num_samples", -1))
            for split in EXPECTED_SPLITS
        }
        revision_matches = revision is None or provenance.get("dataset", {}).get("revision") == revision
        if revision_matches and counts == expected_counts:
            if progress:
                print(f"[data] Reusing materialized HF dataset in {raw_dir}")
            return provenance

    raw_dir.mkdir(parents=True, exist_ok=True)
    download_dir = Path(download_dir) if download_dir else raw_dir / "source"

    # Preserve the exact Parquet bytes + card used for the arrays.
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=hf_id,
            repo_type="dataset",
            revision=revision,
            local_dir=download_dir,
            allow_patterns=["*.parquet", "README.md", ".gitattributes"],
        )
    except Exception as exc:  # noqa: BLE001 - offline runs can use materialized arrays
        if progress:
            print(f"[data] Warning: could not download original shards: {exc}")

    dataset = load_hf_dataset(hf_id, revision=revision)
    provenance: dict[str, Any] = {
        "format_version": RAW_FORMAT_VERSION,
        "dataset": {
            "name": "MADBase",
            "hf_id": hf_id,
            "revision": revision,
            "homepage": "https://datacenter.aucegypt.edu/shazeem/",
            "license_note": (
                "Publicly available for research; the dataset card asks users to "
                "cite El-Sherif & Abdelazeem (2007). No OSI license is declared."
            ),
            "citation": (
                "El-Sherif, E. A., & Abdelazeem, S. (2007). A Two-Stage System for "
                "Arabic Handwritten Digit Recognition Tested on a New Large Database. "
                "Artificial Intelligence and Pattern Recognition, 237-242."
            ),
        },
        "extraction": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "feature_schema": {
                "image": "PIL Image, mode L, 28x28 PNG",
                "label": "int64 in [0, 9]",
            },
        },
        "splits": {},
        "files": {},
        "notes": [
            "Counts in the Hugging Face card (60,000/10,000) do not match the "
            "actual pinned revision (59,999/9,999); the materialized counts are "
            "the verified truth.",
            "Images are white ink on a black background, verified from pixel "
            "statistics and border medians.",
            "Official split boundaries are preserved; no row is reordered here.",
        ],
    }

    for split_name in EXPECTED_SPLITS:
        arrays = extract_split_arrays(
            dataset[split_name],
            split_name=split_name,
            num_classes=num_classes,
            image_size=image_size,
            progress=progress,
        )
        stats = split_statistics(arrays, num_classes=num_classes)
        if expected_counts.get(split_name) is not None and stats["num_samples"] != expected_counts[split_name]:
            raise HfSourceError(
                f"Split {split_name!r} has {stats['num_samples']} rows; expected "
                f"{expected_counts[split_name]}. The HF revision may have changed."
            )
        materialized = _materialize_split(
            arrays, raw_dir / split_name, split_name=split_name, num_classes=num_classes
        )
        provenance["splits"][split_name] = {
            "statistics": materialized["statistics"],
            "source_feature": "image,label",
        }
        provenance["files"].update(materialized["files"])

    provenance_path.write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return provenance


def load_materialized_dataset(raw_dir: str | Path) -> dict[str, Any]:
    """Load materialized arrays; never touches the network."""
    raw_dir = Path(raw_dir)
    provenance_path = raw_dir / "provenance.json"
    if not provenance_path.is_file():
        raise HfSourceError(
            f"No materialized Hugging Face dataset at {raw_dir}. Run "
            "`python scripts/prepare_data.py download` first."
        )
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    result: dict[str, Any] = {"provenance": provenance}
    for split_name, key in (("train", "official_train"), ("test", "official_test")):
        images_path = raw_dir / split_name / "images.npy"
        labels_path = raw_dir / split_name / "labels.npy"
        if not images_path.is_file() or not labels_path.is_file():
            raise HfSourceError(f"Missing materialized arrays for split {split_name!r}.")
        images = np.load(images_path, allow_pickle=False)
        labels = np.load(labels_path, allow_pickle=False)
        if images.ndim != 3 or images.shape[1:] != (28, 28):
            raise HfSourceError(f"Unexpected image shape for {split_name!r}: {images.shape}")
        if labels.shape != (images.shape[0],):
            raise HfSourceError(f"Label/image length mismatch for {split_name!r}.")
        result[key] = (images, labels)
    return result

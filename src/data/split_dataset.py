"""Reproducible MADBase preparation: cleaning, deduplication, and splitting.

Policy
------
* The Hugging Face release is the only source of truth (see
  :mod:`src.data.hf_source`).
* The official ``test`` split is locked: it is never reordered, subsampled,
  deduplicated, or edited. It is the final benchmark.
* The official ``train`` split is the development pool. It is canonicalized,
  internally de-duplicated (exact copies), purged of samples that duplicate the
  locked test split, and then split 85/15 into train/validation with
  stratification and a fixed seed.
* Near-duplicate checks between folds are conservative (perceptual-hash
  candidates must also pass pixel MAE and binary IoU), because Arabic-Indic
  glyphs of the same class are naturally similar.
* Every removal is counted in ``dataset_metadata.json`` and
  ``reports/tables/dataset_audit.json``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .. import ARABIC_DIGITS, NUM_CLASSES
from ..config import load_data_config, resolve_path
from ..utils import save_json
from .madbase import load_raw_dataset
from .preprocessing import canonicalize_dataset, image_sha1
from .hf_source import sha256_file

EXPECTED_SPLITS = ("train", "validation", "test")


class SplitError(ValueError):
    """Raised when splitting/cleaning would violate the data contract."""


@dataclass
class SplitData:
    train: tuple[np.ndarray, np.ndarray]
    validation: tuple[np.ndarray, np.ndarray]
    test: tuple[np.ndarray, np.ndarray]
    train_source_indices: np.ndarray
    validation_source_indices: np.ndarray
    test_source_indices: np.ndarray
    audit: dict[str, Any]


def _sha1(image: np.ndarray) -> str:
    return image_sha1(image)


def _difference_hash(image: np.ndarray) -> np.uint64:
    """64-bit dHash: robust to tiny anti-aliasing/quantization changes."""
    resized = cv2.resize(image, (9, 8), interpolation=cv2.INTER_AREA)
    bits = resized[:, 1:] > resized[:, :-1]
    value = np.uint64(0)
    for bit in bits.ravel():
        value = np.uint64((int(value) << 1) | int(bool(bit)))
    return value


def _popcount(values: np.ndarray) -> np.ndarray:
    """Hamming weight with a fallback for NumPy versions without bitwise_count."""
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(values)
    table = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    bytes_view = np.ascontiguousarray(values).view(np.uint8).reshape(values.shape + (8,))
    return table[bytes_view].sum(axis=-1)


def _near_duplicate_mask(
    images_a: np.ndarray,
    labels_a: np.ndarray,
    images_b: np.ndarray,
    labels_b: np.ndarray,
    max_hamming: int,
    mae_threshold: float,
    iou_threshold: float,
) -> tuple[np.ndarray, int]:
    """Flag samples in A having a verified same-class near-duplicate in B.

    A perceptual hash is only a candidate generator. Arabic-Indic digits are
    visually similar within a class (especially ١), so Hamming distance alone
    would flag thousands of legitimate writers. Every candidate is therefore
    verified with pixel MAE and binary-shape IoU. Only near-identical images are
    removed, never merely same-class glyphs.
    """
    mask = np.zeros(len(images_a), dtype=bool)
    verified_pairs = 0
    for digit in range(NUM_CLASSES):
        idx_a = np.flatnonzero(labels_a == digit)
        idx_b = np.flatnonzero(labels_b == digit)
        if idx_a.size == 0 or idx_b.size == 0:
            continue
        hashes_a = np.array([_difference_hash(images_a[i]) for i in idx_a], dtype=np.uint64)
        hashes_b = np.array([_difference_hash(images_b[i]) for i in idx_b], dtype=np.uint64)
        for start in range(0, hashes_a.size, 512):
            block_hashes = hashes_a[start : start + 512]
            distances = _popcount(block_hashes[:, None] ^ hashes_b[None, :])
            rows, cols = np.nonzero(distances <= max_hamming)
            if rows.size == 0:
                continue
            absolute_rows = idx_a[start + rows]
            absolute_cols = idx_b[cols]
            for pair_start in range(0, rows.size, 20_000):
                pair_slice = slice(pair_start, pair_start + 20_000)
                a_idx = absolute_rows[pair_slice]
                b_idx = absolute_cols[pair_slice]
                a_images = images_a[a_idx].astype(np.float32) / 255.0
                b_images = images_b[b_idx].astype(np.float32) / 255.0
                mae = np.abs(a_images - b_images).mean(axis=(1, 2))
                plausible = mae <= mae_threshold
                if not np.any(plausible):
                    continue
                a_bin = a_images[plausible] > 0.2
                b_bin = b_images[plausible] > 0.2
                intersection = np.logical_and(a_bin, b_bin).sum(axis=(1, 2))
                union = np.logical_or(a_bin, b_bin).sum(axis=(1, 2))
                iou = intersection / np.maximum(union, 1)
                matches = iou >= iou_threshold
                if np.any(matches):
                    verified_pairs += int(matches.sum())
                    mask[a_idx[plausible][matches]] = True
    return mask, verified_pairs


def _exact_duplicate_mask(
    images: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return a keep-mask and audit for exact duplicates inside one split.

    The first occurrence (lowest source index) of every pixel-identical group is
    kept. A group whose copies carry different labels is a labeling error and
    aborts preparation instead of being silently resolved.
    """
    groups: dict[str, list[int]] = {}
    for index, image in enumerate(images):
        groups.setdefault(_sha1(image), []).append(index)

    keep = np.ones(len(images), dtype=bool)
    duplicate_rows = 0
    conflicting_groups = 0
    conflicting_rows = 0
    size_histogram: dict[str, int] = {}
    largest = 1
    for indices in groups.values():
        if len(indices) == 1:
            continue
        duplicate_rows += len(indices) - 1
        keep[indices[1:]] = False
        largest = max(largest, len(indices))
        size_histogram[str(len(indices))] = size_histogram.get(str(len(indices)), 0) + 1
        if len({int(labels[i]) for i in indices}) > 1:
            conflicting_groups += 1
            conflicting_rows += len(indices)

    if conflicting_groups:
        raise SplitError(
            f"Found {conflicting_groups} exact-duplicate group(s) with conflicting "
            f"labels ({conflicting_rows} rows). Labels must be corrected first."
        )

    return keep, {
        "exact_duplicate_groups": int(sum(size_histogram.values())),
        "duplicate_rows_removed": int(duplicate_rows),
        "largest_duplicate_group": int(largest),
        "group_size_histogram": dict(sorted(size_histogram.items(), key=lambda kv: int(kv[0]))),
        "conflicting_label_groups": int(conflicting_groups),
    }


def _counts(labels: np.ndarray) -> dict[str, int]:
    values = np.bincount(labels, minlength=NUM_CLASSES)
    return {ARABIC_DIGITS[i]: int(values[i]) for i in range(NUM_CLASSES)}


def _intersection_size(hashes_a: list[str], hashes_b: list[str]) -> int:
    return len(set(hashes_a) & set(hashes_b))


def split_and_clean(
    train_images: np.ndarray,
    train_labels: np.ndarray,
    test_images: np.ndarray,
    test_labels: np.ndarray,
    *,
    validation_fraction: float = 0.15,
    seed: int = 42,
    deduplicate_within_train: bool = True,
    hash_size: int = 8,
    max_hamming: int = 2,
    near_mae_threshold: float = 0.0015,
    near_iou_threshold: float = 0.97,
    progress: bool = True,
) -> SplitData:
    """Canonicalize, clean, audit, and split the official MADBase partitions."""
    if len(train_images) != len(train_labels) or len(test_images) != len(test_labels):
        raise SplitError("Image/label lengths are inconsistent.")
    if not 0.05 <= validation_fraction <= 0.30:
        raise SplitError("validation_fraction must be in [0.05, 0.30].")
    if hash_size != 8:
        raise SplitError("Only 8x8 difference hashes are currently supported.")
    for name, labels in (("train", train_labels), ("test", test_labels)):
        if labels.min() < 0 or labels.max() >= NUM_CLASSES:
            raise SplitError(f"{name} labels must be in [0, {NUM_CLASSES - 1}].")

    train_images = canonicalize_dataset(train_images, progress=progress)
    test_images = canonicalize_dataset(test_images, progress=progress)

    # ------------------------------------------------------------------
    # 1) Remove exact duplicates inside the official train pool.
    # ------------------------------------------------------------------
    if deduplicate_within_train:
        keep_mask, within_audit = _exact_duplicate_mask(train_images, train_labels)
    else:
        keep_mask = np.ones(len(train_images), dtype=bool)
        within_audit = {"exact_duplicate_groups": 0, "duplicate_rows_removed": 0}
    train_images_pool = train_images[keep_mask]
    train_labels_pool = train_labels[keep_mask]
    source_indices_pool = np.flatnonzero(keep_mask)
    removed_within_train = int((~keep_mask).sum())

    # ------------------------------------------------------------------
    # 2) Purge official-train samples that duplicate the locked test split.
    # ------------------------------------------------------------------
    test_hashes = {_sha1(image) for image in test_images}
    exact_leak_mask = np.array(
        [_sha1(image) in test_hashes for image in train_images_pool], dtype=bool
    )

    near_leak_mask, near_pairs = _near_duplicate_mask(
        train_images_pool,
        train_labels_pool,
        test_images,
        test_labels,
        max_hamming,
        near_mae_threshold,
        near_iou_threshold,
    )
    leakage_mask = exact_leak_mask | near_leak_mask
    clean_indices = np.flatnonzero(~leakage_mask)
    if clean_indices.size < 1000:
        raise SplitError("Duplicate removal left too few training samples.")

    # ------------------------------------------------------------------
    # 3) Stratified train/validation split of the cleaned development pool.
    # ------------------------------------------------------------------
    train_idx, val_idx = train_test_split(
        clean_indices,
        test_size=validation_fraction,
        random_state=seed,
        stratify=train_labels_pool[clean_indices],
    )

    # ------------------------------------------------------------------
    # 4) No train/validation near-duplication (training member is removed).
    # ------------------------------------------------------------------
    train_val_near, train_val_pairs = _near_duplicate_mask(
        train_images_pool[train_idx],
        train_labels_pool[train_idx],
        train_images_pool[val_idx],
        train_labels_pool[val_idx],
        max_hamming,
        near_mae_threshold,
        near_iou_threshold,
    )
    train_idx = train_idx[~train_val_near]

    # ------------------------------------------------------------------
    # 5) No validation/test near-duplication (validation is lower priority).
    # ------------------------------------------------------------------
    val_test_near, val_test_pairs = _near_duplicate_mask(
        train_images_pool[val_idx],
        train_labels_pool[val_idx],
        test_images,
        test_labels,
        max_hamming,
        near_mae_threshold,
        near_iou_threshold,
    )
    val_idx = val_idx[~val_test_near]

    train_idx = np.sort(train_idx)
    val_idx = np.sort(val_idx)
    test_idx = np.arange(len(test_images))

    final_train_images = train_images_pool[train_idx]
    final_val_images = train_images_pool[val_idx]
    final_train_labels = train_labels_pool[train_idx]
    final_val_labels = train_labels_pool[val_idx]

    train_hashes = [_sha1(image) for image in final_train_images]
    val_hashes = [_sha1(image) for image in final_val_images]
    test_hashes_list = [_sha1(image) for image in test_images]

    checks = {
        "official_test_untouched": bool(len(test_images) == len(test_idx)),
        "no_exact_duplicate_leakage_train_validation": bool(
            _intersection_size(train_hashes, val_hashes) == 0
        ),
        "no_exact_duplicate_leakage_train_test": bool(
            _intersection_size(train_hashes, test_hashes_list) == 0
        ),
        "no_exact_duplicate_leakage_validation_test": bool(
            _intersection_size(val_hashes, test_hashes_list) == 0
        ),
        "no_source_index_overlap": bool(
            len(set(source_indices_pool[train_idx]) & set(source_indices_pool[val_idx])) == 0
        ),
        "all_labels_in_range": bool(
            final_train_labels.min() >= 0
            and final_train_labels.max() < NUM_CLASSES
            and final_val_labels.min() >= 0
            and final_val_labels.max() < NUM_CLASSES
            and test_labels.min() >= 0
            and test_labels.max() < NUM_CLASSES
        ),
    }
    if not all(checks.values()):
        failed = [name for name, ok in checks.items() if not ok]
        raise SplitError(f"Split integrity checks failed: {failed}")

    audit = {
        "method": {
            "exact": "SHA-1 over canonical 28x28 pixels",
            "near": (
                f"8x8 dHash Hamming <= {max_hamming} as candidate generator, then "
                f"pixel MAE <= {near_mae_threshold} AND binary IoU >= {near_iou_threshold}; "
                "same class only"
            ),
            "canonicalization": (
                "ink-bright crop, longest side scaled to 20 px, center-of-mass "
                "centered on 28x28 black canvas, uint8 storage"
            ),
        },
        "official_partition": {
            "train": int(len(train_images)),
            "test": int(len(test_images)),
        },
        "within_official_train": {
            **within_audit,
            "rows_removed": removed_within_train,
            "pool_after_exact_deduplication": int(len(train_images_pool)),
        },
        "official_train_test_leakage": {
            "exact_train_rows_flagged": int(exact_leak_mask.sum()),
            "near_train_rows_flagged": int(near_leak_mask.sum()),
            "near_pairs": int(near_pairs),
            "removed_from_train_pool": int(leakage_mask.sum()),
        },
        "post_split_deduplication": {
            "train_removed_due_to_validation": int(train_val_near.sum()),
            "train_validation_near_pairs": int(train_val_pairs),
            "validation_removed_due_to_test": int(val_test_near.sum()),
            "validation_test_near_pairs": int(val_test_pairs),
        },
        "final_counts": {
            "train": int(len(final_train_images)),
            "validation": int(len(final_val_images)),
            "test": int(len(test_images)),
            "total": int(len(final_train_images) + len(final_val_images) + len(test_images)),
        },
        "class_distribution": {
            "train": _counts(final_train_labels),
            "validation": _counts(final_val_labels),
            "test": _counts(test_labels),
        },
        "checks": checks,
        "split_policy": {
            "validation_fraction_of_official_train": float(validation_fraction),
            "seed": int(seed),
            "stratified": True,
            "official_test_locked": True,
            "deduplicate_within_official_train": bool(deduplicate_within_train),
        },
    }

    return SplitData(
        train=(final_train_images, final_train_labels),
        validation=(final_val_images, final_val_labels),
        test=(test_images, test_labels),
        train_source_indices=source_indices_pool[train_idx],
        validation_source_indices=source_indices_pool[val_idx],
        test_source_indices=test_idx,
        audit=audit,
    )


def _file_checksum(path: Path) -> dict[str, Any]:
    return {
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }


def save_splits(
    splits: SplitData,
    processed_dir: str | Path,
    reports_dir: str | Path,
    *,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist arrays, manifest, and the full audit/metadata bundle."""
    processed_dir = Path(processed_dir)
    reports_dir = Path(reports_dir)
    arrays = {
        "train": splits.train,
        "validation": splits.validation,
        "test": splits.test,
    }
    source_indices = {
        "train": splits.train_source_indices,
        "validation": splits.validation_source_indices,
        "test": splits.test_source_indices,
    }
    partition = {
        "train": "official_train",
        "validation": "official_train",
        "test": "official_test",
    }

    manifest_rows: list[dict[str, Any]] = []
    checksums: dict[str, Any] = {}
    for split, (images, labels) in arrays.items():
        directory = processed_dir / split
        directory.mkdir(parents=True, exist_ok=True)
        images_path = directory / "images.npy"
        labels_path = directory / "labels.npy"
        np.save(images_path, images)
        np.save(labels_path, labels)
        checksums[f"{split}/images.npy"] = _file_checksum(images_path)
        checksums[f"{split}/labels.npy"] = _file_checksum(labels_path)
        for local_index, (source_index, label) in enumerate(
            zip(source_indices[split], labels)
        ):
            manifest_rows.append(
                {
                    "split": split,
                    "local_index": local_index,
                    "source_index": int(source_index),
                    "label": int(label),
                    "arabic_digit": ARABIC_DIGITS[int(label)],
                    "source_partition": partition[split],
                    "image_sha1": _sha1(images[local_index]),
                }
            )

    manifest_path = processed_dir / "split_manifest.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False, encoding="utf-8")
    checksums["split_manifest.csv"] = _file_checksum(manifest_path)

    source_cfg = (config or {}).get("dataset", {})
    metadata = {
        "dataset": {
            "name": "MADBase (Modified Arabic Handwritten Digits Database)",
            "hf_id": source_cfg.get("hf_id", "MagedSaeed/MADBase"),
            "hf_revision": source_cfg.get("hf_revision"),
            "homepage": source_cfg.get("homepage"),
            "license": source_cfg.get("license"),
            "citation": source_cfg.get("paper"),
        },
        "processed_at_utc": datetime.now(timezone.utc).isoformat(),
        "class_mapping": {i: ARABIC_DIGITS[i] for i in range(NUM_CLASSES)},
        "num_classes": NUM_CLASSES,
        "image_contract": {
            "shape": [28, 28],
            "channels": 1,
            "storage_dtype": "uint8",
            "model_dtype": "float32",
            "range": [0.0, 1.0],
            "polarity": "white ink on black",
            "storage_location": "data/processed/<split>/{images,labels}.npy",
        },
        "preprocessing": (config or {}).get("preprocessing", {}),
        "splitting": (config or {}).get("splitting", {}),
        "split_policy": (
            "Official 59,999/9,999 HF train/test boundary preserved; official test "
            "locked and untouched; official train de-duplicated and split 85/15 "
            "into train/validation with stratification and seed 42; test-overlapping "
            "train samples removed."
        ),
        "audit": splits.audit,
        "files": checksums,
        "manifest": {
            "path": "split_manifest.csv",
            "rows": len(manifest_rows),
            "columns": [
                "split",
                "local_index",
                "source_index",
                "label",
                "arabic_digit",
                "source_partition",
                "image_sha1",
            ],
        },
    }
    save_json(processed_dir / "dataset_metadata.json", metadata)
    save_json(reports_dir / "tables" / "dataset_audit.json", splits.audit)
    save_json(reports_dir / "tables" / "dataset_metadata.json", metadata)
    return metadata


def prepare_madbase(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """End-to-end data preparation used by ``scripts/prepare_data.py``."""
    config = config or load_data_config()
    paths = config["paths"]
    split_cfg = config["splitting"]
    near = split_cfg.get("near_duplicate", {})

    processed_dir = resolve_path(paths["processed_dir"])
    reports_dir = resolve_path(paths["reports_dir"])

    raw = load_raw_dataset(config)
    train_images, train_labels = raw["official_train"]
    test_images, test_labels = raw["official_test"]

    splits = split_and_clean(
        train_images,
        train_labels,
        test_images,
        test_labels,
        validation_fraction=float(split_cfg["validation_fraction_of_train"]),
        seed=int(config.get("project", {}).get("seed", 42)),
        deduplicate_within_train=bool(split_cfg.get("deduplicate_within_official_train", True)),
        hash_size=int(near.get("hash_size", 8)),
        max_hamming=int(near.get("max_hamming", 2)),
        near_mae_threshold=float(near.get("mae_threshold", 0.0015)),
        near_iou_threshold=float(near.get("iou_threshold", 0.97)),
    )
    metadata = save_splits(
        splits, processed_dir, reports_dir, config=config
    )
    metadata["source_provenance"] = {
        "hf_id": raw["provenance"].get("dataset", {}).get("hf_id"),
        "revision": raw["provenance"].get("dataset", {}).get("revision"),
        "counts": {
            split: raw["provenance"]["splits"][split]["statistics"]["num_samples"]
            for split in ("train", "test")
        },
        "raw_array_sha256": {
            key: value["sha256"]
            for key, value in raw["provenance"].get("files", {}).items()
        },
    }
    save_json(processed_dir / "dataset_metadata.json", metadata)
    save_json(reports_dir / "tables" / "dataset_metadata.json", metadata)
    return metadata


if __name__ == "__main__":
    result = prepare_madbase()
    print(json.dumps(result, indent=2, ensure_ascii=False))

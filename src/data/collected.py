"""Validate and merge volunteer handwriting samples.

Folder contract::

    data/raw/collected_samples/<0..9>/<writerID>_<anything>.png

The filename prefix before the first underscore is the writer/source ID. These
samples are never added to the locked MADBase test partition. Use ``--split
train`` to append to training, or ``--split heldout`` to create
``data/processed/collected_holdout`` for an honest real-image evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .. import ARABIC_DIGITS
from ..config import load_config, resolve_path
from ..preprocessing import load_image, prepare_digit_image
from ..utils import save_json

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass
class CollectedSample:
    path: Path
    label: int
    writer: str
    image: np.ndarray


def _writer_id(path: Path) -> str:
    prefix = path.stem.split("_", 1)[0].strip()
    return prefix or path.stem


def discover_samples(source_dir: str | Path) -> tuple[list[CollectedSample], list[str]]:
    source_dir = Path(source_dir)
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Collected-sample directory not found: {source_dir}")
    samples: list[CollectedSample] = []
    warnings: list[str] = []
    for digit in range(10):
        class_dir = source_dir / str(digit)
        if not class_dir.is_dir():
            warnings.append(f"Missing class folder: {class_dir}")
            continue
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() not in EXTENSIONS:
                continue
            try:
                image = prepare_digit_image(load_image(path, color=False))
            except Exception as exc:  # noqa: BLE001 - report bad volunteer files
                warnings.append(f"Skipped {path.name}: {exc}")
                continue
            if float(image.sum()) <= 1e-6:
                warnings.append(f"Skipped blank image: {path.name}")
                continue
            samples.append(CollectedSample(path, digit, _writer_id(path), image))
    return samples, warnings


def merge_collected(
    source_dir: str | Path,
    *,
    split: str = "train",
    processed_dir: str | Path | None = None,
) -> dict:
    if split not in {"train", "heldout"}:
        raise ValueError("split must be 'train' or 'heldout'")
    processed = Path(processed_dir) if processed_dir else resolve_path("data/processed")
    destination = processed / ("train" if split == "train" else "collected_holdout")
    samples, warnings = discover_samples(source_dir)
    if not samples:
        raise RuntimeError("No valid collected samples were found.")

    if (destination / "images.npy").is_file():
        images = np.load(destination / "images.npy")
        labels = np.load(destination / "labels.npy")
        existing = {hashlib.sha1(image.tobytes()).hexdigest() for image in images}
    else:
        images = np.empty((0, 28, 28), dtype=np.uint8)
        labels = np.empty((0,), dtype=np.int64)
        existing = set()

    test_path = processed / "test" / "images.npy"
    if test_path.is_file():
        test_images = np.load(test_path)
        test_hashes = {hashlib.sha1(image.tobytes()).hexdigest() for image in test_images}
    else:
        test_hashes = set()

    new_images, new_labels, rows = [], [], []
    for sample in samples:
        canonical = np.clip(sample.image * 255.0, 0, 255).astype(np.uint8)
        digest = hashlib.sha1(canonical.tobytes()).hexdigest()
        if digest in existing or digest in test_hashes:
            warnings.append(f"Skipped duplicate: {sample.path.name}")
            continue
        existing.add(digest)
        new_images.append(canonical)
        new_labels.append(sample.label)
        rows.append(
            {
                "file": sample.path.name,
                "writer": sample.writer,
                "label": sample.label,
                "arabic_digit": ARABIC_DIGITS[sample.label],
                "destination": split,
            }
        )

    if not new_images:
        raise RuntimeError("All collected samples were duplicates; nothing was added.")
    destination.mkdir(parents=True, exist_ok=True)
    np.save(destination / "images.npy", np.concatenate([images, np.stack(new_images)]))
    np.save(destination / "labels.npy", np.concatenate([labels, np.asarray(new_labels)]))
    manifest = pd.DataFrame(rows)
    manifest.to_csv(processed / "collected_manifest.csv", index=False, encoding="utf-8")
    summary = {
        "source": str(source_dir),
        "destination": str(destination),
        "added": len(new_images),
        "skipped": len(warnings),
        "writers": sorted({row["writer"] for row in rows}),
        "class_distribution": manifest["arabic_digit"].value_counts().to_dict(),
        "warnings": warnings,
        "note": "The locked MADBase test partition is never modified.",
    }
    save_json(processed / "collected_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=None)
    parser.add_argument("--split", choices=["train", "heldout"], default="train")
    args = parser.parse_args()
    config = load_config()
    source = args.source or resolve_path(config["paths"]["collected_dir"])
    print(merge_collected(source, split=args.split))


if __name__ == "__main__":
    main()

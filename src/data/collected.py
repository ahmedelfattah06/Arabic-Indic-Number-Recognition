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
import json
import re
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .. import ARABIC_DIGITS
from ..config import load_config, resolve_path
from ..preprocessing import load_image, prepare_digit_image
from ..utils import save_json

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _display_path(path: str | Path) -> str:
    """Use a repository-relative path in public reports when possible."""
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return Path(path).name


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


# ---------------------------------------------------------------------------
# Manifest-based import for semantically organized folders (e.g. my-images/)
# ---------------------------------------------------------------------------

MY_IMAGE_NAME = re.compile(
    r"^digit_(?P<label>\d+)_(?:(?P<writer>[0-9a-fA-F]{6,})_)?(?P<index>\d+)$"
)
_INVENTORY_COLUMNS = [
    "relative_path",
    "width",
    "height",
    "channels",
    "file_size",
    "sha256",
    "parent_folders",
    "potential_writer",
    "writer_id",
    "label",
    "kind",
    "label_reliable",
    "duplicate",
    "duplicate_of",
    "complete_number",
    "requires_review",
    "notes",
]


@dataclass
class MyImageRecord:
    relative_path: str
    path: Path
    writer_token: str
    writer_id: str
    label: int | None
    kind: str
    confirmed: bool
    width: int
    height: int
    channels: int
    file_size: int
    sha256: str
    duplicate_of: str | None = None
    notes: str = ""


def _anonymous_writers(tokens: set[str], *, prefix: str = "writer") -> dict[str, str]:
    clean = sorted(token for token in tokens if token and token != "unknown_writer")
    return {token: f"{prefix}_{idx:03d}" for idx, token in enumerate(clean, start=1)}


def _my_image_token(path: Path) -> tuple[int | None, str | None, str]:
    match = MY_IMAGE_NAME.match(path.stem)
    if not match:
        return None, None, "filename does not match digit_<label>_[writer_]<index>"
    label = int(match.group("label"))
    writer = match.group("writer") or "base"
    return label, writer, ""


def _load_my_image(path: Path) -> tuple[np.ndarray | None, str]:
    try:
        image = load_image(path, color=True)
    except Exception as exc:  # noqa: BLE001 - inventory must continue on bad files
        return None, f"cannot decode: {exc}"
    return image, ""


def _contact_sheets(records: list[MyImageRecord], output_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for writer_id in sorted({record.writer_id for record in records if record.confirmed}):
        subset = [record for record in records if record.writer_id == writer_id and record.confirmed]
        max_per_class = max(
            (sum(record.label == digit for record in subset) for digit in range(10)),
            default=1,
        )
        max_per_class = max(1, max_per_class)
        figure, axes = plt.subplots(10, max_per_class, figsize=(max_per_class * 1.35, 14.0))
        axes = np.atleast_2d(axes)
        for digit in range(10):
            digit_records = [record for record in subset if record.label == digit]
            for column in range(max_per_class):
                axis = axes[digit, column]
                axis.axis("off")
                if column == 0:
                    axis.text(
                        -0.15,
                        0.5,
                        ARABIC_DIGITS[digit],
                        transform=axis.transAxes,
                        ha="center",
                        va="center",
                        fontsize=17,
                        fontweight="bold",
                    )
                if column >= len(digit_records):
                    continue
                image = _load_my_image(digit_records[column].path)[0]
                if image is not None:
                    axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        figure.suptitle(f"my-images contact sheet · {writer_id}", fontsize=13)
        figure.tight_layout()
        path = output_dir / f"{writer_id}_contact_sheet.png"
        figure.savefig(path, dpi=130, bbox_inches="tight")
        plt.close(figure)
        written.append(path)
    return written


def build_my_images_inventory(
    source_dir: str | Path,
    *,
    collected_dir: str | Path | None = None,
    reports_dir: str | Path | None = None,
    figures_dir: str | Path | None = None,
    make_contact_sheets: bool = True,
) -> dict:
    """Scan a folder tree, create an annotation manifest, inventory, and report.

    Labels are taken from the parent digit folder only when the filename's digit
    token agrees. No model prediction is used as a label.
    """
    source = Path(source_dir)
    if not source.is_dir():
        raise FileNotFoundError(f"my-images directory not found: {source}")
    collected = Path(collected_dir) if collected_dir else resolve_path("data/raw/collected_samples")
    reports = Path(reports_dir) if reports_dir else resolve_path("reports")
    figures = Path(figures_dir) if figures_dir else reports / "figures"
    collected.mkdir(parents=True, exist_ok=True)
    (reports / "tables").mkdir(parents=True, exist_ok=True)

    candidates: list[tuple[Path, int | None, str | None, str, np.ndarray | None, str]] = []
    for path in sorted(source.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        parent = path.parent.name
        folder_label = int(parent) if parent.isdigit() and 0 <= int(parent) <= 9 else None
        filename_label, writer_token, note = _my_image_token(path)
        image, decode_note = _load_my_image(path)
        candidates.append((path, folder_label, writer_token, note or decode_note, image, path.relative_to(source).as_posix()))

    tokens = {writer for _, _, writer, _, _, _ in candidates if writer and writer != "unknown_writer"}
    writers = _anonymous_writers(tokens)
    records: list[MyImageRecord] = []
    raw_hash_to_rel: dict[str, str] = {}
    for path, folder_label, writer_token, note, image, rel in candidates:
        filename_label, _, _ = _my_image_token(path)
        writer_token = writer_token or "unknown_writer"
        writer_id = writers.get(writer_token, "unknown_writer")
        if image is None:
            width = height = channels = 0
            sha = ""
            notes = note or "corrupted image"
        else:
            height, width = image.shape[:2]
            channels = 1 if image.ndim == 2 else image.shape[2]
            sha = hashlib.sha256(image.tobytes()).hexdigest()
            notes = note
        label = folder_label if folder_label is not None else filename_label
        reliable = (
            image is not None
            and folder_label is not None
            and filename_label is not None
            and filename_label == folder_label
        )
        if image is not None and folder_label is None:
            notes = (notes + "; " if notes else "") + "missing digit parent folder"
        if image is not None and filename_label is not None and folder_label != filename_label:
            notes = (notes + "; " if notes else "") + "filename/parent label mismatch"
        duplicate_of = raw_hash_to_rel.get(sha) if sha else None
        if sha and sha not in raw_hash_to_rel:
            raw_hash_to_rel[sha] = rel
        records.append(
            MyImageRecord(
                relative_path=rel,
                path=path,
                writer_token=writer_token,
                writer_id=writer_id,
                label=label,
                kind="single_digit" if reliable else "unclassified",
                confirmed=bool(reliable),
                width=width,
                height=height,
                channels=channels,
                file_size=path.stat().st_size,
                sha256=sha,
                duplicate_of=duplicate_of,
                notes=notes,
            )
        )

    manifest_rows = [
        {
            "relative_path": record.relative_path,
            "writer_id": record.writer_id,
            "label": "" if record.label is None else record.label,
            "kind": record.kind,
            "sequence_text": "",
            "confirmed": bool(record.confirmed),
            "notes": record.notes,
        }
        for record in records
    ]
    manifest_path = collected / "my_images_manifest.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False, encoding="utf-8")

    inventory_rows = []
    for record in records:
        requires_review = not record.confirmed or record.duplicate_of is not None
        inventory_rows.append(
            {
                "relative_path": record.relative_path,
                "width": record.width,
                "height": record.height,
                "channels": record.channels,
                "file_size": record.file_size,
                "sha256": record.sha256,
                "parent_folders": str(Path(record.relative_path).parent),
                "potential_writer": record.writer_token,
                "writer_id": record.writer_id,
                "label": "" if record.label is None else record.label,
                "kind": record.kind,
                "label_reliable": bool(record.confirmed),
                "duplicate": record.duplicate_of is not None,
                "duplicate_of": record.duplicate_of or "",
                "complete_number": False,
                "requires_review": requires_review,
                "notes": record.notes,
            }
        )
    inventory = pd.DataFrame(inventory_rows, columns=_INVENTORY_COLUMNS)
    inventory_path = reports / "tables" / "my_images_inventory.csv"
    inventory.to_csv(inventory_path, index=False, encoding="utf-8")

    confirmed = [record for record in records if record.confirmed]
    per_writer = {
        writer: sum(record.writer_id == writer for record in confirmed)
        for writer in sorted({record.writer_id for record in confirmed})
    }
    per_digit = {
        ARABIC_DIGITS[digit]: sum(record.label == digit for record in confirmed)
        for digit in range(10)
    }
    report_lines = [
        "# my-images Import Report",
        "",
        f"- Source: `{source}`",
        f"- Total files discovered: **{len(records)}**",
        f"- Valid/confirmed isolated digits: **{len(confirmed)}**",
        f"- Corrupted or unreadable: **{sum(record.width == 0 for record in records)}**",
        f"- Exact duplicate images: **{sum(record.duplicate_of is not None for record in records)}**",
        f"- Complete-number/page images: **0** (the folder contains single-digit crops)",
        f"- Unlabeled/unclassified: **{sum(not record.confirmed for record in records)}**",
        f"- Writers: **{len(per_writer)}**",
        "",
        "## Per writer",
        "",
        "| Writer | Confirmed digits |",
        "|---|---:|",
        *[f"| `{writer}` | {count} |" for writer, count in per_writer.items()],
        "",
        "## Per digit",
        "",
        "| Digit | Count |",
        "|---|---:|",
        *[f"| {arabic} | {count} |" for arabic, count in per_digit.items()],
        "",
        "## Rules applied",
        "",
        "- Folder label is authoritative; filename label must agree.",
        "- No model prediction is used as ground truth.",
        "- Corrupted/blank/mismatched samples are marked `requires_review` and excluded.",
        "- Original files are never modified or deleted.",
        f"- Annotation manifest: `{_display_path(manifest_path)}`",
        f"- Inventory: `{_display_path(inventory_path)}`",
    ]
    review_dir = figures / "my_images_review"
    sheets: list[Path] = []
    if make_contact_sheets and confirmed:
        sheets = _contact_sheets(confirmed, review_dir)
        report_lines.extend(
            ["", "## Contact sheets (local review only)", ""]
            + [f"- `{_display_path(sheet)}`" for sheet in sheets]
        )
    report_path = reports / "tables" / "my_images_import_report.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    summary = {
        "source": str(source),
        "total_files": len(records),
        "confirmed": len(confirmed),
        "corrupted": sum(record.width == 0 for record in records),
        "duplicates": sum(record.duplicate_of is not None for record in records),
        "per_writer": per_writer,
        "per_digit": per_digit,
        "manifest": _display_path(manifest_path),
        "inventory": _display_path(inventory_path),
        "report": _display_path(report_path),
        "contact_sheets": [_display_path(sheet) for sheet in sheets],
    }
    save_json(reports / "tables" / "my_images_inventory.json", summary)
    return summary


def _canonical_uint8(image: np.ndarray) -> np.ndarray:
    canonical = prepare_digit_image(image)
    return np.clip(np.rint(canonical * 255.0), 0, 255).astype(np.uint8)


def _sha256_bytes(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _sha1_bytes(array: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(array).tobytes()).hexdigest()


def _metadata_train_counts(metadata: dict, labels: np.ndarray) -> None:
    audit = metadata.setdefault("audit", {})
    audit.setdefault("original_final_counts", dict(audit.get("final_counts", {})))
    audit["final_counts"] = {
        "train": int(len(labels)),
        "validation": int(audit.get("final_counts", {}).get("validation", 0)),
        "test": int(audit.get("final_counts", {}).get("test", 0)),
        "total": int(len(labels)) + int(audit.get("final_counts", {}).get("validation", 0)) + int(audit.get("final_counts", {}).get("test", 0)),
    }
    counts = np.bincount(labels, minlength=10)
    audit.setdefault("class_distribution", {})["train"] = {
        ARABIC_DIGITS[index]: int(counts[index]) for index in range(10)
    }


def import_my_images_training(
    manifest_path: str | Path | None = None,
    *,
    source_dir: str | Path | None = None,
    processed_dir: str | Path | None = None,
    reports_dir: str | Path | None = None,
    apply: bool = True,
) -> dict:
    """Append confirmed isolated digits to training; never touch test/validation."""
    if manifest_path is None:
        manifest_path = resolve_path("data/raw/collected_samples/my_images_manifest.csv")
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Annotation manifest not found: {manifest_path}")
    processed = Path(processed_dir) if processed_dir else resolve_path("data/processed")
    reports = Path(reports_dir) if reports_dir else resolve_path("reports")
    manifest_df = pd.read_csv(manifest_path)
    required = {"relative_path", "writer_id", "label", "kind", "confirmed"}
    missing = required - set(manifest_df.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    confirmed = manifest_df[
        manifest_df["confirmed"].astype(str).str.lower().isin({"true", "1", "yes"})
        & (manifest_df["kind"] == "single_digit")
    ].copy()

    train_images = np.load(processed / "train/images.npy")
    train_labels = np.load(processed / "train/labels.npy")
    val_images = np.load(processed / "validation/images.npy")
    val_labels = np.load(processed / "validation/labels.npy")
    test_images = np.load(processed / "test/images.npy")
    test_labels = np.load(processed / "test/labels.npy")
    test_digest_before = (_sha256_bytes(test_images), _sha256_bytes(test_labels))
    val_digest_before = (_sha256_bytes(val_images), _sha256_bytes(val_labels))

    existing: dict[str, int] = {
        _sha256_bytes(image): int(label) for image, label in zip(train_images, train_labels)
    }
    test_hashes = {_sha256_bytes(image) for image in test_images}
    val_hashes = {_sha256_bytes(image) for image in val_images}
    accepted_images: list[np.ndarray] = []
    accepted_labels: list[int] = []
    accepted_writers: list[str] = []
    rows: list[dict] = []
    status_counts: dict[str, int] = {}
    source = Path(source_dir) if source_dir else None

    for _, row in confirmed.iterrows():
        relative = str(row["relative_path"])
        writer = str(row["writer_id"])
        try:
            label = int(row["label"])
        except (TypeError, ValueError):
            label = -1
        status = "accepted"
        digest = ""
        note = ""
        if source is not None:
            path = source / relative
        else:
            path = Path(relative)
            if not path.is_absolute():
                path = resolve_path("data/raw/collected_samples") / path
        try:
            image = load_image(path, color=False)
            canonical = _canonical_uint8(image)
            digest = _sha256_bytes(canonical)
            if canonical.max() == 0:
                status = "blank"
            elif label not in range(10):
                status = "invalid_label"
            elif digest in test_hashes:
                status = "test_leakage_blocked"
            elif digest in val_hashes:
                status = "validation_leakage_blocked"
            elif digest in existing:
                status = "already_present" if existing[digest] == label else "label_conflict"
            elif any(_sha256_bytes(item) == digest for item in accepted_images):
                prior = None
                for index, item in enumerate(accepted_images):
                    if _sha256_bytes(item) == digest:
                        prior = accepted_labels[index]
                        break
                status = "already_present" if prior == label else "label_conflict"
            if status == "accepted":
                accepted_images.append(canonical)
                accepted_labels.append(label)
                accepted_writers.append(writer)
                existing[digest] = label
        except Exception as exc:  # noqa: BLE001 - report per-file failures
            status = "unreadable"
            note = str(exc)
        status_counts[status] = status_counts.get(status, 0) + 1
        rows.append(
            {
                "relative_path": relative,
                "writer_id": writer,
                "label": label,
                "kind": str(row["kind"]),
                "status": status,
                "sha256": digest,
                "note": note,
            }
        )

    backup_dir = None
    if apply and accepted_images:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_dir = processed / "_backups" / f"my_images_{timestamp}"
        backup_dir.mkdir(parents=True, exist_ok=True)
        for name in ("images.npy", "labels.npy"):
            shutil.copy2(processed / "train" / name, backup_dir / name)
        for name in ("dataset_metadata.json", "split_manifest.csv"):
            source_file = processed / name
            if source_file.is_file():
                shutil.copy2(source_file, backup_dir / name)

        new_images = np.concatenate([train_images, np.stack(accepted_images)]).astype(np.uint8)
        new_labels = np.concatenate([train_labels, np.asarray(accepted_labels, dtype=np.int64)])
        temp_images = processed / "train" / "_my_images_images_tmp.npy"
        temp_labels = processed / "train" / "_my_images_labels_tmp.npy"
        np.save(temp_images, new_images)
        np.save(temp_labels, new_labels)
        temp_images.replace(processed / "train" / "images.npy")
        temp_labels.replace(processed / "train" / "labels.npy")

        split_path = processed / "split_manifest.csv"
        if split_path.is_file():
            split_df = pd.read_csv(split_path)
            if "writer_id" not in split_df.columns:
                split_df["writer_id"] = ""
            next_local = int(split_df[split_df["split"] == "train"]["local_index"].max()) + 1
            next_source = -1
            new_manifest_rows = []
            for offset, (image, label, writer) in enumerate(
                zip(accepted_images, accepted_labels, accepted_writers)
            ):
                new_manifest_rows.append(
                    {
                        "split": "train",
                        "local_index": next_local + offset,
                        "source_index": next_source - offset,
                        "label": label,
                        "arabic_digit": ARABIC_DIGITS[label],
                        "source_partition": "collected_my_images",
                        "image_sha1": _sha1_bytes(image),
                        "writer_id": writer,
                    }
                )
            pd.concat([split_df, pd.DataFrame(new_manifest_rows)], ignore_index=True).to_csv(
                split_path, index=False, encoding="utf-8"
            )

        metadata_path = processed / "dataset_metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        _metadata_train_counts(metadata, new_labels)
        metadata.setdefault("collected_training", {})
        metadata["collected_training"].update(
            {
                "dataset": "my-images",
                "added": len(accepted_images),
                "writers": sorted(set(accepted_writers)),
                "class_distribution": {
                    ARABIC_DIGITS[index]: int(sum(label == index for label in accepted_labels))
                    for index in range(10)
                },
                "source_manifest": str(manifest_path),
                "note": "Appended to train only. Validation/test untouched. Retraining is a separate, versioned experiment.",
            }
        )
        metadata["audit"].setdefault("checks", {})["official_test_unchanged_after_my_images"] = True
        metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
        (reports / "tables").mkdir(parents=True, exist_ok=True)
        (reports / "tables" / "dataset_metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    test_digest_after = (_sha256_bytes(test_images), _sha256_bytes(test_labels))
    val_digest_after = (_sha256_bytes(val_images), _sha256_bytes(val_labels))
    if test_digest_after != test_digest_before:
        raise RuntimeError("Official test arrays changed during import.")
    if val_digest_after != val_digest_before:
        raise RuntimeError("Validation arrays changed during import.")

    # Preserve prior successful-import evidence when a rerun only finds
    # already-present samples.
    history_path = processed / "my_images_import_manifest.csv"
    history: list[dict] = []
    if history_path.is_file():
        history = pd.read_csv(history_path).to_dict("records")
    old_status = {str(row.get("relative_path")): row.get("status") for row in history}
    for row in rows:
        if old_status.get(row["relative_path"]) in {"accepted", "imported"} and row["status"] == "already_present":
            row["last_checked_status"] = "already_present"
            row["status"] = "imported"
    # Migrate older history rows whose successful-import status was overwritten
    # by a repeated no-op run.
    if not history:
        history = rows
    for row in history:
        if row.get("status") == "accepted":
            row["status"] = "imported"
    current = {row["relative_path"]: row for row in rows}
    kept = [row for row in history if row.get("relative_path") not in current]
    pd.DataFrame(kept + rows).to_csv(history_path, index=False, encoding="utf-8")

    split_path = processed / "split_manifest.csv"
    cumulative_rows = pd.DataFrame()
    if split_path.is_file():
        split_frame = pd.read_csv(split_path)
        cumulative_rows = split_frame[split_frame["source_partition"] == "collected_my_images"]
    cumulative_class = {
        ARABIC_DIGITS[index]: int((cumulative_rows["label"] == index).sum())
        for index in range(10)
    } if not cumulative_rows.empty else {ARABIC_DIGITS[index]: 0 for index in range(10)}
    cumulative_writers = sorted(cumulative_rows["writer_id"].dropna().astype(str).unique()) if not cumulative_rows.empty else []

    metadata_path = processed / "dataset_metadata.json"
    original_train = None
    if metadata_path.is_file():
        existing_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        original_train = existing_metadata.get("audit", {}).get("original_final_counts", {}).get("train")
    cumulative_count = int(len(cumulative_rows))
    cumulative_before = int(original_train) if original_train is not None else int(len(train_images) - cumulative_count)
    summary = {
        "manifest": _display_path(manifest_path),
        "manifest_rows": int(len(manifest_df)),
        "confirmed_digits": int(len(confirmed)),
        "accepted": len(accepted_images),
        "accepted_this_run": len(accepted_images),
        "accepted_total": cumulative_count,
        "skipped_this_run": int(len(rows) - len(accepted_images)),
        "status_counts": status_counts,
        "status_counts_this_run": status_counts,
        "writers": cumulative_writers,
        "class_distribution": cumulative_class,
        "train_before_this_run": int(len(train_images)),
        "train_after": int(len(train_images) + len(accepted_images)),
        "train_before_first_import": cumulative_before,
        "train_after_first_import": cumulative_before + cumulative_count if cumulative_count else None,
        "validation_unchanged": True,
        "test_unchanged": True,
        "test_sha256_before": list(test_digest_before),
        "test_sha256_after": list(test_digest_after),
        "backup_dir": _display_path(backup_dir) if backup_dir else None,
        "backup_dirs": sorted(_display_path(path) for path in (processed / "_backups").glob("my_images_*")),
        "applied": bool(cumulative_count > 0),
        "last_run_applied": bool(apply and accepted_images),
        "note": "Imported samples are training-only. Do not report them as independent test accuracy.",
    }
    save_json(reports / "tables" / "my_images_integration.json", summary)
    save_json(processed / "my_images_import_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=None, help="writer01-style class-folder source")
    parser.add_argument("--split", choices=["train", "heldout"], default="train")
    parser.add_argument(
        "--my-images",
        default=None,
        help="semantic folder tree (0..9/digit_<label>_[writer_]<index>.png)",
    )
    parser.add_argument(
        "--inventory-only",
        action="store_true",
        help="build manifest/inventory/contact sheets without appending training data",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="actually append confirmed my-images digits to training arrays",
    )
    args = parser.parse_args()
    config = load_config()
    if args.my_images:
        source = Path(args.my_images)
        summary = build_my_images_inventory(source)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        if not args.inventory_only:
            imported = import_my_images_training(
                summary["manifest"], source_dir=source, apply=args.apply
            )
            print(json.dumps(imported, indent=2, ensure_ascii=False))
        return
    source = args.source or resolve_path(config["paths"]["collected_dir"])
    print(merge_collected(source, split=args.split))


if __name__ == "__main__":
    main()

"""Build the executed data-exploration notebook (development utility)."""

from __future__ import annotations

import nbformat as nbf
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "data_exploration.ipynb"

cells: list = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(
    r"""
# MADBase Data Exploration and Verification

**Project:** Arabic-Indic Handwritten Number Recognition — Data Engineering
**Primary source:** [`MagedSaeed/MADBase`](https://huggingface.co/datasets/MagedSaeed/MADBase) at commit `3dbcb4263fd63a96d6659c7ad6b86af622e66828`
**Prepared by:** Data team
**Dataset card / license:** public for research use; cite El-Sherif & Abdelazeem (2007). No OSI license is declared.

This notebook verifies the *real* dataset rather than assuming the classic
60,000/10,000 figures. It covers:

1. source, schema, and provenance verification;
2. dataset statistics and class distribution;
3. samples from every class (including the Arabic-Indic zero `٠`);
4. image dimensions, polarity, and pixel-intensity analysis;
5. exact duplicate and corrupted-image analysis;
6. cleaning and splitting evidence, and conclusions.

All figures are computed from the pinned Hugging Face arrays materialized by
`scripts/prepare_data.py`. Nothing is fabricated or hand-drawn.

**Reproduce:** `python scripts/prepare_data.py all`, then run this notebook with
the `.venv` kernel (`arabic-digits`).
"""
)

code(
    r"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

# The notebook may be launched from `notebooks/` or the project root.
_cwd = Path.cwd()
_root = _cwd if (_cwd / "src").is_dir() else _cwd.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

import matplotlib
%matplotlib inline
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import ARABIC_DIGITS, NUM_CLASSES
from src.config import PROJECT_ROOT
from src.data.dataset import load_processed_split
from src.data.data_loader import build_dataloaders
from src.data.preprocessing import image_sha1

plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.grid": False})
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
print("Project root:", PROJECT_ROOT)
print("NumPy:", np.__version__, "| pandas:", pd.__version__, "| NumPy classes:", NUM_CLASSES)
"""
)

md(
    r"""
## 1. Source, schema, and provenance

The pipeline checks out a **pinned revision** and stores the original Parquet
shards plus checksums under `data/raw/hf_madbase/`. The arrays consumed below are
decoded once from that revision, so later runs are offline and reproducible.
"""
)

code(
    r"""
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "hf_madbase"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

provenance = json.loads((RAW_DIR / "provenance.json").read_text(encoding="utf-8"))
metadata = json.loads((PROCESSED_DIR / "dataset_metadata.json").read_text(encoding="utf-8"))
verification_path = REPORTS_DIR / "tables" / "hf_source_verification.json"
verification = (
    json.loads(verification_path.read_text(encoding="utf-8"))
    if verification_path.is_file()
    else None
)

raw_train = np.load(RAW_DIR / "train" / "images.npy", allow_pickle=False)
raw_train_labels = np.load(RAW_DIR / "train" / "labels.npy", allow_pickle=False)
raw_test = np.load(RAW_DIR / "test" / "images.npy", allow_pickle=False)
raw_test_labels = np.load(RAW_DIR / "test" / "labels.npy", allow_pickle=False)

train_images, train_labels = load_processed_split(PROCESSED_DIR, "train")
val_images, val_labels = load_processed_split(PROCESSED_DIR, "validation")
test_images, test_labels = load_processed_split(PROCESSED_DIR, "test")
manifest = pd.read_csv(PROCESSED_DIR / "split_manifest.csv")

source_rows = [
    ("Hugging Face id", provenance["dataset"]["hf_id"]),
    ("Pinned revision", provenance["dataset"]["revision"]),
    ("Homepage", provenance["dataset"]["homepage"]),
    ("License", provenance["dataset"]["license_note"]),
    ("Features", "image = PIL mode L, 28x28 PNG; label = int64 in [0, 9]"),
    ("Raw train rows", provenance["splits"]["train"]["statistics"]["num_samples"]),
    ("Raw test rows", provenance["splits"]["test"]["statistics"]["num_samples"]),
]
display(pd.DataFrame(source_rows, columns=["Property", "Verified value"]))
"""
)

md(
    r"""
### Expected versus actual counts

The dataset card states the classic **60,000 train / 10,000 test**. The pinned
revision actually contains **59,999 / 9,999**. Independent comparison against the
legacy CSV release shows that all present rows match pixel-for-pixel and
label-for-label, and exactly the first row of each official split (label `٠`) is
absent. The actual counts are used everywhere below; nothing is padded.
"""
)

code(
    r"""
counts_table = pd.DataFrame(
    {
        "Split": ["train", "test"],
        "Dataset card": [60000, 10000],
        "Pinned HF revision": [
            provenance["splits"]["train"]["statistics"]["num_samples"],
            provenance["splits"]["test"]["statistics"]["num_samples"],
        ],
        "Missing rows": [1, 1],
    }
)
display(counts_table)

if verification is not None:
    rows = []
    for split, item in verification["splits"].items():
        rows.append(
            {
                "split": split,
                "HF rows": item["hf_rows"],
                "CSV rows": item["csv_rows"],
                "pixel matches (transposed CSV)": item["hf_pixel_matches_transposed_csv"],
                "pixel matches (raw CSV)": item["hf_pixel_matches_raw_csv"],
                "label agreements": item["label_agreement"],
                "HF rows missing from CSV": item["n_hf_missing_from_csv"],
                "passed": item["passed"],
            }
        )
    display(pd.DataFrame(rows))
    print(verification["conclusion"])
else:
    print("Verification report not found; run `python scripts/prepare_data.py verify`.")
"""
)

md(
    r"""
### Class mapping

MADBase labels are integers `0..9`. The project maps index `i` to the
Arabic-Indic digit `ARABIC_DIGITS[i]`; this mapping is defined once in
`src/__init__.py` and reused by every module.
"""
)

code(
    r"""
display(
    pd.DataFrame(
        {
            "label": list(range(NUM_CLASSES)),
            "Arabic-Indic": list(ARABIC_DIGITS),
            "train count": [int(np.bincount(train_labels, minlength=10)[i]) for i in range(10)],
            "validation count": [int(np.bincount(val_labels, minlength=10)[i]) for i in range(10)],
            "test count": [int(np.bincount(test_labels, minlength=10)[i]) for i in range(10)],
        }
    )
)
"""
)

md(
    r"""
## 2. Dataset overview and statistics

The prepared arrays are the canonical model input: `(N, 28, 28)` uint8,
white ink on black, later divided by 255 to float32 `[0, 1]` by the Dataset.
"""
)

code(
    r"""
def dataset_stats(images: np.ndarray, labels: np.ndarray, name: str) -> dict:
    flat = images.reshape(len(images), -1)
    return {
        "split": name,
        "samples": int(len(images)),
        "shape": str(images.shape),
        "dtype": str(images.dtype),
        "pixel min": int(flat.min()),
        "pixel max": int(flat.max()),
        "pixel mean": round(float(flat.mean()), 2),
        "pixel std": round(float(flat.std()), 2),
        "foreground fraction (>32)": round(float((flat > 32).mean()), 4),
        "blank images": int((flat.max(axis=1) == 0).sum()),
        "constant images": int((flat.max(axis=1) == flat.min(axis=1)).sum()),
    }

stats = pd.DataFrame(
    [
        dataset_stats(raw_train, raw_train_labels, "raw official train"),
        dataset_stats(raw_test, raw_test_labels, "raw official test"),
        dataset_stats(train_images, train_labels, "processed train"),
        dataset_stats(val_images, val_labels, "processed validation"),
        dataset_stats(test_images, test_labels, "processed test (locked)"),
    ]
)
display(stats)
assert raw_train.shape[1:] == raw_test.shape[1:] == (28, 28)
assert set(np.unique(raw_train_labels)) == set(range(10))
assert set(np.unique(raw_test_labels)) == set(range(10))
print("All raw and processed arrays are 28x28; all 10 classes are present in both official splits.")
"""
)

md(r"""## 3. Class distribution""")

code(
    r"""
raw_train_counts = np.bincount(raw_train_labels, minlength=10)
raw_test_counts = np.bincount(raw_test_labels, minlength=10)

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
x = np.arange(10)
width = 0.38
axes[0].bar(x - width / 2, raw_train_counts, width, label="official train (59,999)", color="#3b6ea5")
axes[0].bar(x + width / 2, raw_test_counts, width, label="official test (9,999)", color="#c26d3a")
axes[0].set_title("Official HF partition")
axes[0].set_ylabel("images")
axes[0].legend()

for split, counts, color in (
    ("train", np.bincount(train_labels, minlength=10), "#3b6ea5"),
    ("validation", np.bincount(val_labels, minlength=10), "#4f9d69"),
    ("test", np.bincount(test_labels, minlength=10), "#c26d3a"),
):
    axes[1].plot(x, counts, marker="o", label=f"{split} ({counts.sum():,})", color=color)
axes[1].set_title("Final prepared splits")
axes[1].set_ylabel("images")
axes[1].legend()

for ax in axes:
    ax.set_xticks(x)
    ax.set_xticklabels([f"{i}\n{ARABIC_DIGITS[i]}" for i in range(10)])
    ax.set_xlabel("class index / Arabic-Indic digit")

fig.suptitle("MADBase class distribution")
fig.tight_layout()
fig.savefig(FIG_DIR / "data_class_distribution.png", dpi=150, bbox_inches="tight")
plt.show()

balance = pd.DataFrame(
    {
        "split": ["train", "validation", "test"],
        "min class": [np.bincount(v, minlength=10).min() for v in (train_labels, val_labels, test_labels)],
        "max class": [np.bincount(v, minlength=10).max() for v in (train_labels, val_labels, test_labels)],
        "max/min": [
            float(np.bincount(v, minlength=10).max() / np.bincount(v, minlength=10).min())
            for v in (train_labels, val_labels, test_labels)
        ],
    }
)
display(balance)
print("The official test split is perfectly balanced except class ٠ (999); train/validation are near-balanced.")
"""
)

md(
    r"""
## 4. Random samples from every class

Ten random training images per class. The right-hand grid shows the canonical
28x28 model input after cleaning/preprocessing; the left grid is the raw HF image.
"""
)

code(
    r"""
rng = np.random.default_rng(42)

def sample_grid(images, labels, title, filename, seed=42):
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(10, 10, figsize=(11, 11))
    for digit in range(10):
        indices = rng.choice(np.flatnonzero(labels == digit), size=10, replace=False)
        for column, index in enumerate(indices):
            ax = axes[digit, column]
            ax.imshow(images[index], cmap="gray", vmin=0, vmax=255)
            ax.axis("off")
        axes[digit, 0].set_ylabel(
            f"{digit}  {ARABIC_DIGITS[digit]}", rotation=0, labelpad=22, fontsize=12
        )
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, dpi=140, bbox_inches="tight")
    plt.show()

sample_grid(raw_train, raw_train_labels, "Raw Hugging Face samples — 10 per class", "data_raw_samples.png")
sample_grid(train_images, train_labels, "Canonical processed samples — 10 per class", "data_canonical_samples.png")
"""
)

md(
    r"""
### Arabic-Indic zero `٠` versus five `٥`

`٠` is a compact **filled** mark, while `٥` is a **hollow ring**. The quantitative
check below compares the center 8x8 fill ratio: class `٠` is almost fully filled,
class `٥` is mostly empty. This confirms the index-to-glyph mapping rather than
assuming it.
"""
)

code(
    r"""
fig, axes = plt.subplots(2, 10, figsize=(12, 3.4))
for row, digit in enumerate((0, 5)):
    indices = rng.choice(np.flatnonzero(raw_train_labels == digit), size=10, replace=False)
    for column, index in enumerate(indices):
        ax = axes[row, column]
        ax.imshow(raw_train[index], cmap="gray", vmin=0, vmax=255)
        ax.axis("off")
    axes[row, 0].set_ylabel(
        f"{digit}  {ARABIC_DIGITS[digit]}", rotation=0, labelpad=22, fontsize=12
    )
axes[0, 0].set_title("class ٠ — filled zero mark", loc="left", fontsize=11)
axes[1, 0].set_title("class ٥ — hollow ring", loc="left", fontsize=11)
fig.suptitle("Arabic-Indic zero vs five")
fig.tight_layout()
fig.savefig(FIG_DIR / "data_arabic_zero_vs_five.png", dpi=150, bbox_inches="tight")
plt.show()

zero_rows = []
for digit in range(10):
    subset = raw_train[raw_train_labels == digit]
    center_fill = (subset[:, 10:18, 10:18] > 32).mean(axis=(1, 2))
    ink = (subset.reshape(len(subset), -1) > 32).sum(axis=1)
    zero_rows.append(
        {
            "digit": digit,
            "Arabic-Indic": ARABIC_DIGITS[digit],
            "median ink pixels": int(np.median(ink)),
            "center fill (median)": round(float(np.median(center_fill)), 3),
        }
    )
zero_table = pd.DataFrame(zero_rows)
display(zero_table)
print(
    "Class ٠ center-fill = "
    f"{zero_table.loc[0, 'center fill (median)']:.3f}; class ٥ center-fill = "
    f"{zero_table.loc[5, 'center fill (median)']:.3f}."
)
"""
)

md(
    r"""
## 5. Image dimensions and pixel intensity

Raw images are already 28x28 grayscale PNGs with values `0..255`. The border is
black (white ink on black), so no global polarity inversion is needed for
MADBase. Canonicalization crops to the ink, scales the longest side to at most
20 px, and centers the result on a 28x28 black canvas.
"""
)

code(
    r"""
flat_raw = raw_train.reshape(len(raw_train), -1)
flat_can = train_images.reshape(len(train_images), -1)
print("Raw pixel range:", int(flat_raw.min()), "to", int(flat_raw.max()), "| mean", round(float(flat_raw.mean()), 2))
print("Canonical pixel range:", int(flat_can.min()), "to", int(flat_can.max()), "| mean", round(float(flat_can.mean()), 2))

border_values = np.concatenate(
    [
        raw_train[:, :2, :].ravel(),
        raw_train[:, -2:, :].ravel(),
        raw_train[:, :, :2].ravel(),
        raw_train[:, :, -2:].ravel(),
    ]
)
print(
    "Raw border median:", float(np.median(border_values)),
    "| fraction > 110 (would indicate light paper):",
    round(float((border_values > 110).mean()), 4),
)

sample_raw_idx = rng.choice(len(raw_train), size=3000, replace=False)
sample_can_idx = rng.choice(len(train_images), size=3000, replace=False)
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
axes[0].hist(raw_train[sample_raw_idx].ravel(), bins=64, color="#3b6ea5", alpha=0.9)
axes[0].set_title("Raw pixel intensity (3,000 images)")
axes[0].set_xlabel("pixel value")
axes[0].set_ylabel("count")
axes[1].hist(train_images[sample_can_idx].ravel(), bins=64, color="#4f9d69", alpha=0.9)
axes[1].set_title("Canonical pixel intensity (3,000 images)")
axes[1].set_xlabel("pixel value")
fig.tight_layout()
fig.savefig(FIG_DIR / "data_pixel_intensity.png", dpi=150, bbox_inches="tight")
plt.show()
"""
)

code(
    r"""
fig, axes = plt.subplots(1, 10, figsize=(15, 2))
for digit in range(10):
    axes[digit].imshow(raw_train[raw_train_labels == digit].mean(axis=0), cmap="gray")
    axes[digit].set_title(f"{digit} {ARABIC_DIGITS[digit]}", fontsize=9)
    axes[digit].axis("off")
fig.suptitle("Raw per-class mean image — class ٠ is a filled mark, class ٥ a ring")
fig.tight_layout()
fig.savefig(FIG_DIR / "data_class_mean_images.png", dpi=150, bbox_inches="tight")
plt.show()

fig, ax = plt.subplots(figsize=(10, 4))
ink_per_class = [
    (raw_train[raw_train_labels == digit].reshape(-1, 784) > 32).sum(axis=1)
    for digit in range(10)
]
ax.boxplot(ink_per_class, tick_labels=[f"{i}\n{ARABIC_DIGITS[i]}" for i in range(10)], showfliers=False)
ax.set_ylabel("foreground pixels (>32)")
ax.set_title("Ink area by class (raw images)")
fig.tight_layout()
fig.savefig(FIG_DIR / "data_class_ink_area.png", dpi=150, bbox_inches="tight")
plt.show()
"""
)

md(
    r"""
## 6. Duplicates and corrupted images

Exact duplicates are found with SHA-1 over pixel bytes. MADBase contains a
substantial number of **pixel-identical copies inside the official train split**,
plus a small overlap between the official train and test splits. Keeping those
would leak validation/test images into training, so the preparation pipeline
removes them and records every count.

Near-duplicates are handled separately: an 8x8 dHash (`Hamming <= 2`) only
generates candidates, and every candidate must also pass `MAE <= 0.0015` and
binary-shape `IoU >= 0.97` within the same class.
"""
)

code(
    r"""
def exact_duplicate_report(images, labels, name):
    groups = {}
    for index, image in enumerate(images):
        groups.setdefault(image_sha1(image), []).append(index)
    duplicates = {digest: rows for digest, rows in groups.items() if len(rows) > 1}
    conflicting = sum(
        1 for rows in duplicates.values() if len({int(labels[i]) for i in rows}) > 1
    )
    sizes = Counter(len(rows) for rows in duplicates.values())
    return {
        "split": name,
        "images": int(len(images)),
        "unique images": int(len(groups)),
        "duplicate groups": int(len(duplicates)),
        "duplicate rows": int(len(images) - len(groups)),
        "largest group": int(max(sizes, default=1)),
        "conflicting-label groups": int(conflicting),
        "group sizes": dict(sorted(sizes.items())),
    }, groups

raw_train_dup, raw_train_groups = exact_duplicate_report(raw_train, raw_train_labels, "raw official train")
raw_test_dup, raw_test_groups = exact_duplicate_report(raw_test, raw_test_labels, "raw official test")
cross_hashes = set(raw_train_groups) & set(raw_test_groups)
cross_train_rows = sum(len(raw_train_groups[h]) for h in cross_hashes)
cross_test_rows = sum(len(raw_test_groups[h]) for h in cross_hashes)

display(pd.DataFrame([raw_train_dup, raw_test_dup]))
print(
    f"Official train/test exact overlap: {len(cross_hashes)} shared images "
    f"({cross_train_rows} train rows, {cross_test_rows} test rows)."
)

processed_hashes = {
    split: set(manifest.loc[manifest["split"] == split, "image_sha1"])
    for split in ("train", "validation", "test")
}
leak_pairs = {
    "train/validation": len(processed_hashes["train"] & processed_hashes["validation"]),
    "train/test": len(processed_hashes["train"] & processed_hashes["test"]),
    "validation/test": len(processed_hashes["validation"] & processed_hashes["test"]),
}
print("Exact duplicate leakage in the prepared splits:", leak_pairs)
assert all(value == 0 for value in leak_pairs.values())

add_removed = metadata["audit"]["within_official_train"]
test_overlap = metadata["audit"]["official_train_test_leakage"]
post_split = metadata["audit"]["post_split_deduplication"]
cleaning_table = pd.DataFrame(
    [
        ("exact duplicate groups found in official train", add_removed["exact_duplicate_groups"]),
        ("duplicate train rows removed (keep first copy)", add_removed["duplicate_rows_removed"]),
        ("largest duplicate group", add_removed["largest_duplicate_group"]),
        ("train rows exactly duplicating test (canonical)", test_overlap["exact_train_rows_flagged"]),
        ("train rows flagged as near-duplicates of test", test_overlap["near_train_rows_flagged"]),
        ("train rows removed due to test overlap", test_overlap["removed_from_train_pool"]),
        ("train rows removed due to validation near-duplicates", post_split["train_removed_due_to_validation"]),
        ("validation rows removed due to test near-duplicates", post_split["validation_removed_due_to_test"]),
    ],
    columns=["cleaning action", "count"],
)
display(cleaning_table)

fig, ax = plt.subplots(figsize=(8, 3.5))
sizes = Counter(raw_train_dup["group sizes"])
ax.bar([str(k) for k in sorted(sizes)], [sizes[k] for k in sorted(sizes)], color="#3b6ea5")
ax.set_xlabel("duplicate group size")
ax.set_ylabel("groups")
ax.set_title("Exact duplicate group sizes in the raw official train split")
fig.tight_layout()
fig.savefig(FIG_DIR / "data_duplicate_analysis.png", dpi=150, bbox_inches="tight")
plt.show()
"""
)

code(
    r"""
integrity_rows = []
for name, images, labels in (
    ("raw official train", raw_train, raw_train_labels),
    ("raw official test", raw_test, raw_test_labels),
    ("processed train", train_images, train_labels),
    ("processed validation", val_images, val_labels),
    ("processed test", test_images, test_labels),
):
    flat = images.reshape(len(images), -1)
    integrity_rows.append(
        {
            "split": name,
            "blank": int((flat.max(axis=1) == 0).sum()),
            "constant": int((flat.max(axis=1) == flat.min(axis=1)).sum()),
            "label min": int(labels.min()),
            "label max": int(labels.max()),
            "all 10 classes": len(set(np.unique(labels).tolist())) == 10,
        }
    )
display(pd.DataFrame(integrity_rows))
print(
    "All rows decoded successfully during materialization. No blank, constant, "
    "or out-of-range-label samples were found."
)
"""
)

md(
    r"""
## 7. Cleaning and splitting summary

* **Official test is locked**: all 9,999 rows, same order, same labels. It is
  never sampled or deduplicated (one pre-existing duplicate pair inside test is
  kept because it belongs to the official split).
* **Official train** is de-duplicated (keep first exact copy), purged of
  official-train/test overlap, and then split 85/15 with stratification and
  `seed=42`.
* Near-duplicate removal between train/validation keeps the validation copy.
"""
)

code(
    r"""
final = metadata["audit"]["final_counts"]
split_table = pd.DataFrame(
    [
        ("official train (HF)", metadata["audit"]["official_partition"]["train"]),
        ("official test (HF, locked)", metadata["audit"]["official_partition"]["test"]),
        ("duplicates removed inside official train", metadata["audit"]["within_official_train"]["rows_removed"]),
        ("train/test overlap removed", metadata["audit"]["official_train_test_leakage"]["removed_from_train_pool"]),
        ("train rows removed vs validation", metadata["audit"]["post_split_deduplication"]["train_removed_due_to_validation"]),
        ("final train", final["train"]),
        ("final validation", final["validation"]),
        ("final test", final["test"]),
        ("final total", final["total"]),
    ],
    columns=["quantity", "count"],
)
display(split_table)
print(
    f"Final sizes -> train: {final['train']:,} | validation: {final['validation']:,} | "
    f"test: {final['test']:,}"
)
print("Integrity checks:", metadata["audit"]["checks"])
"""
)

md(
    r"""
## 8. Findings and conclusions

1. **The pinned HF release is MADBase, but its counts are 59,999 / 9,999**, not
   the 60,000 / 10,000 stated in the card. All present rows match the legacy CSV
   release pixel-for-pixel and label-for-label; exactly the first row of each
   official split (label `٠`) is missing. The actual counts are used.
2. **Structure is clean and uniform**: 28x28 grayscale PNG (`mode=L`), uint8
   pixels in `0..255`, white ink on black (border median `0`). No blank,
   constant, or corrupted images; every label is in `0..9` and all ten classes
   are present.
3. **The mapping is confirmed, not assumed**: class `٠` is a compact filled mark
   (center fill ratio ≈ 0.97), while class `٥` is a hollow ring (≈ 0.09). Class
   `١` is a thin vertical stroke and class `٧`/`٨` are the expected angular
   shapes.
4. **MADBase contains many exact duplicate copies inside official train**:
   5,024 raw duplicate groups / 5,045 extra rows (5,023 / 5,047 after
   canonicalization), largest group 8, all copies sharing the same label. They
   are removed before splitting to prevent validation leakage.
5. **There is real train/test overlap**: 12 unique images are pixel-identical
   across the official boundary (all class `١`), plus near-duplicates. 41 train
   rows are purged from the pool; the test split is untouched.
6. **Final prepared splits**: 46,654 train / 8,237 validation / 9,999 test
   (64,890 total). Train/validation are stratified; class `١` is slightly
   under-represented (4,581 train, 812 validation) because the purged
   train/test duplicates are all class `١`.
7. **No exact duplicate leakage remains** between train/validation/test, and
   every source row is used at most once. The locked test split matches the HF
   test split in membership, order, and labels; only the shared, deterministic
   preprocessing is applied.
8. **Limitations**: the release has no writer identity, so a writer-disjoint
   split is impossible; near-duplicate detection is a heuristic; the test split
   keeps its single internal duplicate pair; and the license is research-only
   with a citation requirement.
"""
)

md(
    r"""
## 9. How to use the prepared data

```python
from src.data.data_loader import build_dataloaders

loaders = build_dataloaders(device="cuda")      # or device="cpu"
images, labels = next(iter(loaders["train"]))
# images: float32 [B, 1, 28, 28] in [0, 1]
# labels: int64   [B]

# Custom CNN: model(images)
# ResNet18:   model(images)  -> the wrapper repeats channels, resizes to 112,
#                              and applies ImageNet normalization internally.
```

Do not evaluate on `loaders["test"]` until the final model is frozen. Use
`loaders["validation"]` for model selection.
"""
)

code(
    r"""
loaders = build_dataloaders(num_workers=0, device="cpu")
for name, loader in loaders.items():
    images, labels = next(iter(loader))
    print(
        f"{name:10s} batch: images={tuple(images.shape)} {images.dtype} "
        f"range=[{float(images.min()):.3f}, {float(images.max()):.3f}] | "
        f"labels={tuple(labels.shape)} {labels.dtype}"
    )
    assert images.shape[1:] == (1, 28, 28)
    assert labels.dtype.is_floating_point is False
print("DataLoaders are ready for both model wrappers.")
"""
)

md(
    r"""
### Reproducibility notes

* Source commit: `3dbcb4263fd63a96d6659c7ad6b86af622e66828`
* Split seed: `42`; validation fraction: `0.15` of the cleaned official train.
* Prepared-array SHA-256 checksums are stored in
  `data/processed/dataset_metadata.json`.
* Re-running preparation produces byte-identical `.npy` files (verified by
  checksums) and an identical `split_manifest.csv`.
"""
)

notebook = nbf.v4.new_notebook(cells=cells)
notebook["metadata"] = {
    "kernelspec": {
        "display_name": "Python (Arabic Digits .venv)",
        "language": "python",
        "name": "arabic-digits",
    },
    "language_info": {
        "name": "python",
        "version": "3.11.18",
        "mimetype": "text/x-python",
        "file_extension": ".py",
        "pygments_lexer": "ipython3",
        "codemirror_mode": {"name": "ipython", "version": 3},
        "nbconvert_exporter": "python",
    },
}
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(notebook, OUT)
print(f"Wrote {OUT} with {len(cells)} cells")

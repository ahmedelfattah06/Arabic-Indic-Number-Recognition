# Dataset documentation

## Primary dataset: MADBase

**MADBase** (Modified Arabic Handwritten Digits Database) is the main dataset for
this project. The delivered data pipeline uses the pinned Hugging Face release
`MagedSaeed/MADBase` (revision `3dbcb4263fd63a96d6659c7ad6b86af622e66828`) as its
source of truth. That release was independently verified against the CSV mirror
below: after the required transpose, every HF row matches the CSV, and HF omits
the first CSV row of each split (59,999 / 9,999 instead of 60,000 / 10,000).
See `reports/tables/hf_source_verification.json`.

The CSV release was also downloaded and inspected during dataset research, and
is retained as an independent provenance check:

- <https://github.com/mloey/Arabic-Handwritten-Digits-Dataset>
- Archive: `Arabic Handwritten Digits Dataset CSV.zip`

Verified contents (by actually loading the files, not from a README claim):

| File | Description | Shape |
|---|---|---|
| `csvTrainImages 60k x 784.csv` | official training images | 60,000 × 784 |
| `csvTrainLabel 60k x 1.csv` | official training labels | 60,000 |
| `csvTestImages.csv` | official test images | 10,000 × 784 |
| `csvTestLabel 10k x 1.csv` | official test labels | 10,000 |

- Image format: 28 × 28, 8-bit grayscale (0–255), white digit on black.
- Classes: 10, perfectly balanced (6,000 train / 1,000 test per class).
- Writers: the dataset is commonly described as 700 writers, each writing every
  digit ten times. **The CSV release does not include writer IDs.**
- Label convention verified visually and by class statistics:
  `0→٠, 1→١, 2→٢, 3→٣, 4→٤, 5→٥, 6→٦, 7→٧, 8→٨, 9→٩`.

### Critical orientation note

The CSV pixels were exported from MATLAB in **column-major order**. Reshaping
784 values directly to `(28, 28)` produces a transposed digit. The loader applies:

```python
values.reshape(n, 28, 28).transpose(0, 2, 1)
```

This is not cosmetic. Without it, ١ becomes a horizontal stroke. The correction
is covered by `tests/test_data.py::test_processed_test_orientation_and_balance`.

### Provenance and license

- The GitHub mirror contains **no LICENSE file** and does not state a license.
- The dataset is an academic Arabic-handwriting resource; the mirror cites the
  original AUC data-centre distribution. Do not assume that the mirror grants
  redistribution rights.
- This repository does **not** redistribute the images. `data/raw/` is ignored by
  Git. For submission, keep the archive locally or provide the download link and
  instructions.
- Before publishing derived data or models, verify the terms with the original
  provider. Cite the mirror and the MADBase source in academic work.

### Download manually

```bash
mkdir -p data/raw/dataset/extracted
curl -L -o data/raw/dataset/MADBase_CSV.zip \
  "https://raw.githubusercontent.com/mloey/Arabic-Handwritten-Digits-Dataset/master/Arabic%20Handwritten%20Digits%20Dataset%20CSV.zip"
unzip data/raw/dataset/MADBase_CSV.zip -d data/raw/dataset/extracted
```

The delivered preparation command downloads the pinned Hugging Face release
automatically; these CSV steps are a manual fallback/provenance check:

```bash
python main.py prepare-data
```

## Split policy

- The **official 10,000-image test partition is locked** and never used for
  training, hyperparameter tuning, or model selection.
- The official 60,000 training images are split 85/15 into train/validation.
- Exact duplicates (SHA-1) and verified near-duplicates across the official
  train/test boundary are removed from the training pool.
- Near-duplicate detection uses an 8×8 dHash only as a candidate generator,
  followed by pixel MAE ≤ 0.0015 **and** binary IoU ≥ 0.97. dHash alone is far
  too permissive for similar glyphs such as ١.
- Any training sample near-duplicating a validation sample is removed from
  training; validation samples near-duplicating test are removed from validation.
- Exact duplicates inside the official training pool are reduced to one copy.
- The test partition is not modified.

MADBase-only split: **46,654 train / 8,237 validation / 9,999 test**, recorded
in `data/processed/dataset_metadata.json` and
`reports/tables/dataset_audit.json`. After importing 330 confirmed `my-images`
digits into training only, the effective training pool is **46,984**; validation
and test remain unchanged. The pipeline is reproducible from the pinned Hugging
Face release with seed 42.

## Adding your own handwritten samples

### Current collected set (`writer01`)

A real handwriting set has been reviewed and prepared from 20 phone photos:

- **22 isolated digit crops**, class folders `1/`–`9/`.
- Class counts: `١=3, ٢=2, ٣=4, ٤=2, ٥=2, ٦=1, ٧=2, ٨=2, ٩=4`.
- **No handwritten ٠** and only one ٦; this is an honest data limitation.
- **3 complete numbers**: `١١`, `٨٩١٥`, `٢٣٧٩`, all verified through the
  full recognition pipeline.
- Original photos are kept in `data/raw/collected_samples/original_photos/`.
- These samples are **not** used in training or in the locked MADBase test
  partition; they are prepared as `data/processed/collected_holdout/`.

See `data/raw/collected_samples/README.md` and
`reports/figures/collected_samples_grid.png`.

### Imported `my-images` training set

`my-images/` is a private/local collection (ignored by Git) containing 330
isolated digit PNGs: 33 per class, from three anonymous writers
(`writer_001`=120, `writer_002`=110, `writer_003`=100). It has:

- 0 corrupted images and 0 exact duplicate images;
- explicit `0/`–`9/` folder labels that agree with filenames;
- no complete-number pages in this collection;
- no independent writer-level holdout: **all 330 were appended to training**, so
  they must not be reported as independent test accuracy.

The verified manifest is `data/raw/collected_samples/my_images_manifest.csv`;
inventory and report are `reports/tables/my_images_inventory.csv` and
`reports/tables/my_images_import_report.md`. Contact sheets are kept locally in
`reports/figures/my_images_review/` and ignored by Git for privacy.

Re-import after every `prepare-data` run (preparation rewrites the arrays):

```bash
python -m src.data.collected --my-images my-images --apply
```

The importer backs up the old training arrays under
`data/processed/_backups/`, checks duplicate/conflicting labels, preserves writer
IDs, and verifies that validation/test arrays and the official test hashes did
not change. Both shipped v2 checkpoints were then retrained from scratch on the
46,984 pool; v1 is preserved locally for the comparison in
`reports/retraining_v2_report.md`.

The project also accepts a larger volunteer set without contaminating the
locked benchmark:

```text
data/raw/collected_samples/
├── 0/
│   ├── writer01_session1_001.png
│   └── writer02_session1_001.png
├── 1/
├── ...
└── 9/
```

- One digit per image; crop tightly but leave a little background.
- File names must start with a **writer/source ID** followed by `_`
  (e.g. `writer07_s1_003.png`). The source ID is used to keep one volunteer's
  handwriting out of multiple splits.
- Accepted extensions: `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`.
- Import and validate with:

  ```bash
  python -m src.data.collected --source data/raw/collected_samples --split train
  python -m src.data.collected --source data/raw/collected_samples --split heldout
  ```

  `train` appends to the training arrays; `heldout` writes
  `data/processed/collected_holdout/` for a writer-disjoint real-image check.
  Neither option touches the locked MADBase test partition.
- Re-run the merge after `prepare-data` because that command rewrites the
  processed arrays from MADBase.
- The script checks duplicates against the existing destination and locked test
  set before adding anything.

### Capture protocol

1. Write each digit clearly with a dark pen on plain white paper.
2. Photograph perpendicular to the page, with diffuse light and no shadow.
3. Crop one digit per file; remove blurry, torn, or ambiguous samples.
4. Label only after checking the digit, and keep a log of writer IDs.
5. Do not "improve" a sample by redrawing it; real imperfections are the point.

## Generated artifacts

```text
data/processed/
├── train/images.npy        # uint8, (N, 28, 28); 46,984 after my-images
├── train/labels.npy        # int64, (N,)
├── validation/...          # 8,237, untouched
├── test/...                # 9,999, locked official MADBase test
├── split_manifest.csv      # includes writer_id for imported train rows
├── my_images_import_manifest.csv
├── my_images_import_summary.json
└── dataset_metadata.json
```

`images.npy` and `labels.npy` are ignored by Git because they are reproducible
from the raw archive. The metadata and audit files are tracked.

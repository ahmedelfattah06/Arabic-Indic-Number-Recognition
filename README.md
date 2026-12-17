# Arabic-Indic Handwritten Number Recognition

An end-to-end Computer Vision system that reads a **complete multi-digit
handwritten number** written with Arabic-Indic digits:

> ٠ ١ ٢ ٣ ٤ ٥ ٦ ٧ ٨ ٩

The project implements the full path — acquisition, preprocessing, segmentation,
ordering, classification, sequence reconstruction, visualization — and compares
two PyTorch models on the same locked test data:

1. a **Custom CNN** trained from scratch;
2. **ResNet18** transfer learning with a two-stage fine-tune.

A Streamlit application exposes the shared pipeline, and a scientific comparison
report records only measured results.

- [Technical documentation (English)](reports/PROJECT_TECHNICAL_DOCUMENTATION.md)
- [الشرح التقني (العربية)](reports/PROJECT_EXPLANATION_AR.md)
- [Model comparison report](reports/comparison_report.md)

---

## 1. Problem and objectives

Handwritten Arabic-Indic numbers are common in IDs, phone numbers, forms, and
school work. Recognizing a complete number is not the same as classifying an
isolated digit: the system must also find the digits, handle disconnected
strokes and zero dots, preserve order, and reconstruct the sequence.

Objectives:

- build a reproducible, modular CV/DL project rather than a single notebook;
- train and compare a scratch CNN and an ImageNet-pretrained ResNet18 fairly;
- measure **digit-level** and **full-number** accuracy separately;
- test preprocessing, segmentation, models, pipeline, and application;
- report real limitations, including domain shift and hardware constraints.

## 2. System architecture

```text
uploaded image / scan / camera frame
        │
        ▼
preprocess_page()
  grayscale → denoise → illumination/polarity → CLAHE → Otsu mask
        │
        ▼
segment_digits()
  contours → noise/rule filtering → component grouping
  → optional touching split → configurable LTR/RTL ordering
        │
        ▼
prepare_digit_image()  (one shared contract for BOTH models)
  28×28, grayscale, white ink on black, float [0,1]
        │
        ├── CustomCNN(1,28,28)
        └── ResNet18 wrapper:
              1→3 channels → resize 64 → ImageNet normalization
        │
        ▼
ordered integer sequence → Arabic-Indic string → UI
```

**Fairness:** segmentation and the 28×28 crop contract are identical for both
models. All ResNet-specific work is inside `ResNet18DigitClassifier`; the pipeline
is not duplicated or modified.

## 3. Repository structure

```text
Arabic-Indic-Number-Recognition/
├── app/                      Streamlit UI + view components
├── configs/                  config.yaml, data_config.yaml, training_config.yaml
├── data/                     README, raw inputs, processed .npy splits (ignored)
├── notebooks/                five assignment notebooks + supplementary EDA
├── reports/                  figures, tables, technical + comparison reports
├── saved_models/             README + local .pth checkpoints (ignored)
├── scripts/                  data prep, real-image eval, notebook generation
├── src/
│   ├── data/                 source access, preprocessing, splits, loaders
│   ├── models/               custom_cnn.py, resnet_wrapper.py, model_factory.py
│   ├── training/             trainer.py, callbacks.py, train_cnn.py, train_resnet.py
│   ├── evaluation/           metrics, confusion matrices, comparison, real eval
│   ├── preprocessing.py
│   ├── segmentation.py
│   ├── pipeline.py
│   └── inference.py
├── tests/                    pytest suite (64 tests)
├── main.py                   CLI
├── requirements.txt
├── pytest.ini
├── LICENSE                   MIT for source code only
└── README.md
```

## 4. Dataset

**MADBase** (Modified Arabic Handwritten Digits Database), 10 classes, 28×28
grayscale, 700 writers (per the dataset documentation), perfectly balanced
before cleaning.

- Primary pinned source used by the code:
  **`MagedSaeed/MADBase`** on Hugging Face, revision
  `3dbcb4263fd63a96d6659c7ad6b86af622e66828`.
- Independent verification: the CSV mirror
  `mloey/Arabic-Handwritten-Digits-Dataset` contains the same pixels. After the
  required column-major transpose, HF rows match the CSV rows exactly; the HF
  card omits the first row of each split (59,999 / 9,999 vs 60,000 / 10,000).
  The verification is stored in `reports/tables/hf_source_verification.json`.
- Dataset card / paper:
  El-Sherif & Abdelazeem, *A Two-Stage System for Arabic Handwritten Digit
  Recognition Tested on a New Large Database*, 2007.
- **License:** research use; the card requires citing the paper and declares no
  OSI license. The data is not redistributed in this repository.

### Critical orientation finding

The CSV is flattened column-major (MATLAB). A plain `reshape(28,28)` produces a
**transposed digit** (١ becomes horizontal). The loader applies:

```python
values.reshape(n, 28, 28).transpose(0, 2, 1)
```

`tests/test_data.py` asserts that class ١ has median height/width > 2, which
fails if the transpose is removed.

### Split and leakage policy

- The official **test partition is locked** and never used for training,
  hyperparameter tuning, or checkpoint selection.
- The official training pool is cleaned of exact duplicates and verified
  near-duplicates (8×8 dHash **candidate** + pixel MAE ≤ 0.0015 + IoU ≥ 0.97).
  dHash alone is too permissive for similar glyphs such as ١.
- The cleaned pool is split 85/15 into train/validation, stratified, seed 42.
- Original MADBase-only split: **46,654 train / 8,237 validation / 9,999 test**
  (test class ٠ has 999 because the HF release omits one image).
- After integrating 330 confirmed `my-images` digits, the **effective training
  pool is 46,984**; validation and test remain byte-for-byte unchanged.
- Full audit: `data/processed/dataset_metadata.json`,
  `reports/tables/dataset_audit.json`, and
  `reports/tables/my_images_integration.json`.

### Adding volunteer samples

A real prepared set is included: **22 reviewed digit crops** from `writer01`
(class folders `1/`–`9/`) and **3 complete numbers** — `١١`, `٨٩١٥`, `٢٣٧٩`.
There is no handwritten ٠ and only one ٦; this limitation is documented. The
original 20 phone photos are retained under
`data/raw/collected_samples/original_photos/`. The crops are kept separate in
`data/processed/collected_holdout/` and were **not** used for training or in the
locked MADBase test set.

Review images: `reports/figures/collected_samples_grid.png` and
`reports/figures/collected_numbers_grid.png`.

### Additional multi-writer `my-images` set

The confirmed subset of `my-images/` contains **330 isolated digits**, exactly
33 per class, from **three anonymous writers**:

| Writer | Images |
|---|---:|
| `writer_001` | 120 |
| `writer_002` | 110 |
| `writer_003` | 100 |

All 330 were canonicalized to 28×28 and appended to **training only**. No
validation or test sample was added, removed, or reordered. The source photos
are kept locally and are intentionally excluded from Git for privacy. The
annotation manifest is `data/raw/collected_samples/my_images_manifest.csv`; the
inventory and import report are under `reports/tables/`.

To add more samples, put one cropped digit per image under
`data/raw/collected_samples/<0..9>/writerID_*.png`. Keep writer IDs so splits are
group-aware. See `data/raw/collected_samples/README.md` for the full workflow.

## 5. Preprocessing

`src/preprocessing.py` implements:

1. Unicode-safe image loading (`np.fromfile` + `cv2.imdecode`).
2. Grayscale conversion, including alpha compositing.
3. Median denoising.
4. Illumination correction on light paper; polarity detection from the border.
5. CLAHE and Otsu/adaptive thresholding.
6. Content cropping, aspect-preserving resize to 20 px, center-of-mass centering
   on a 28×28 black canvas.
7. Normalization to float `[0,1]`.

Canonical contract: **28×28, 1 channel, white ink on black, [0,1]**. It is used
for training arrays and every inference crop.

## 6. Segmentation

`src/segmentation.py`:

- `cv2.findContours` + bounding boxes `(x,y,w,h)`;
- filters noise, page-spanning borders, horizontal rules/underlines;
- groups disconnected strokes using gap, union-width/height, and vertical
  overlap constraints;
- optional projection-valley splitting for touching digits
  (`split_touching`; **off by default** because false splits reduce real
  multi-digit accuracy — it is covered by a synthetic test and can be enabled);
- preserves the dot form of ٠ as a valid component;
- supports configurable `ltr`/`rtl` reading order. Default is **LTR** because
  Arabic-Indic digits inside a number are displayed left-to-right; RTL is
  available for right-to-left sheet layouts.

Known failure mode: a glyph made of widely separated strokes can still be split
into two components. See Limitations.

## 7. Models

### Custom CNN (`src/models/custom_cnn.py`)

- three double-conv blocks: 32 → 64 → 128 channels;
- BatchNorm + ReLU + 2×2 max pooling after each block;
- global average pooling, 128→96→10 classifier, dropout 0.30;
- **300,234 parameters**;
- CrossEntropy with label smoothing 0.03, AdamW, cosine schedule, early stopping,
  best-validation checkpoint.

### ResNet18 (`src/models/resnet_wrapper.py`)

- torchvision `ResNet18_Weights.IMAGENET1K_V1`;
- `fc = Linear(512, 10)`;
- internally repeats 1→3 channels, resizes 28→**64** (CPU constraint), applies
  ImageNet mean/std;
- Stage 1: frozen backbone, head only, 2 epochs, LR 1e-3;
- Stage 2: unfreeze `layer4` + head, 5 epochs, LR 1e-4;
- validation-selected checkpoint.

ResNet was intended for 112/224 px. The available CUDA wheel could not be
downloaded in this environment (CDN throttling), so the run used the CPU
fallback at 64 px. This is a documented hardware limitation, not a silent choice.

## 8. Training

```bash
python main.py train --model custom_cnn
python main.py train --model resnet18
```

or directly:

```bash
python -m src.training.train_cnn
python -m src.training.train_resnet
```

Both scripts use a fixed seed, deterministic cuDNN where available, automatic
CPU/GPU selection, validation-only model selection, and JSON histories in
`reports/tables/`.

## 9. Evaluation

```bash
python main.py evaluate --model custom_cnn
python main.py evaluate --model resnet18
python main.py compare
```

Digit metrics: accuracy, macro/weighted F1, per-class precision/recall/F1,
confusion matrix, top-3 accuracy, loss.

Full-number metric: a number is correct only when **every digit and the order**
match. Because MADBase contains isolated digits, 500 multi-digit pages are
assembled deterministically from **locked test** digits with spacing, jitter,
noise, and ±1.5° page rotation. This is a derived sequence benchmark, not an
independent handwriting dataset. Oracle-grouping accuracy (known crops/order)
is reported separately from pipeline accuracy.

An independent real-handwriting set of **9,350 Arabic-Indic digits**
(935/class, non-MADBase) is used read-only for domain-shift evaluation. Source:
`moe-the-goat/Handwritten-Arabic-Numerals-Recognition-0-9-` (no explicit license
stated; not redistributed, never used for training or model selection).

## 10. Measured results

All numbers below were produced by the scripts in this repository on
2026-12-01, CPU-only (`torch 2.14.1+cpu`), using the locked 9,999-image test
partition. No metric is hand-entered or estimated.

| Metric | Custom CNN | ResNet18 |
|---|---:|---:|
| Digit accuracy | **99.21%** | 99.13% |
| Macro F1 | **99.21%** | 99.13% |
| Locked-test loss | **0.0470** | 0.0567 |
| Full-number accuracy (pipeline) | 92.8% | **94.6%** |
| Full-number accuracy (oracle grouping) | **97.0%** | 95.8% |
| Number length accuracy | 98.4% | **98.4%** |
| Training time (CPU) | **19.2 min** | 31.5 min |
| Checkpoint size | **1.16 MiB** | 42.74 MiB |
| Parameters | **300,234** | 11,181,642 |
| Single-digit inference | **1.61 ms** | 5.45 ms |
| Full-number inference (5-digit avg.) | **6.91 ms** | 16.86 ms |
| Real-image digit accuracy (direct, 9,350) | 56.89% | **62.76%** |
| Real-image digit accuracy (full pipeline) | 65.89% | **66.02%** |

**Interpretation.** Both models are essentially tied on isolated digits. The
Custom CNN is ~10× smaller and ~2.4× faster. ResNet18 has the best measured
pipeline full-number accuracy in this run (94.6%), while the CNN has the better
oracle-grouping accuracy (97.0%); the difference is driven by how each classifier
handles the few segmentation/grouping errors, not by segmentation (which is
shared). The much lower independent real-image accuracy exposes a substantial
domain gap in stroke thickness and scan quality; neither model should be claimed
as production-ready without fine-tuning on the target writers.

Detailed report: [`reports/comparison_report.md`](reports/comparison_report.md).
Tables and charts: `reports/tables/`, `reports/figures/`.

## 11. Streamlit application

```bash
python main.py app
# or
streamlit run app/app.py
```

Features:

- Arabic/English interface switch, with Arabic as the default and RTL layout;
- light/dark appearance switch with consistent, readable text in both modes;
- collapsible sidebar that can always be reopened;
- PNG/JPG/JPEG upload;
- model selection (Custom CNN / ResNet18);
- configurable LTR/RTL reading order;
- original image, preprocessing stages, binary mask, detected order overlay;
- every digit crop with Arabic label, confidence, and top-3 probabilities;
- reconstructed Arabic-Indic number and ASCII sequence;
- inference time, checkpoint size, best validation accuracy;
- demo selector containing generated pages + the three real `writer01` numbers;
- clear errors for missing checkpoints, invalid images, no digits, and failures.

The UI calls the same `RecognitionPipeline` used by evaluation; there is no
separate inference logic.

## 12. Reproduce

```bash
# 1. environment
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. data (pinned HF release; download + verify + split)
python main.py prepare-data

# 2b. after every MADBase preparation, re-import confirmed my-images digits
python -m src.data.collected --my-images my-images --apply

# 3. tests
python -m pytest -q

# 4. training
python main.py train --model custom_cnn
python main.py train --model resnet18

# 5. locked evaluation + comparison
python main.py evaluate --model custom_cnn
python main.py evaluate --model resnet18
python main.py compare

# 6. independent real-image evaluation
python -m src.evaluation.real_eval --model custom_cnn
python -m src.evaluation.real_eval --model resnet18
python scripts/eval_real_pipeline.py --model custom_cnn
python scripts/eval_real_pipeline.py --model resnet18

# 7. app
python main.py app
```

Notebooks are executable with the same project root. `03`/`04` load experiment
artifacts and do not start training automatically.

## 13. Limitations (honest list)

1. **Writer-independent test cannot be fully proven** from the HF/CSV release:
   writer IDs are absent. The official split is preserved and duplicate leakage
   is removed, but this is not a verified writer-disjoint benchmark.
2. **Training-data version drift:** the delivered MADBase-only split is
   46,654 / 8,237 / 9,999, and 330 confirmed `my-images` digits were appended to
   training, making the current effective train pool 46,984. The two existing
   checkpoints were trained before both the final duplicate cleanup and this
   import; their loaders reported 49,590 / 8,991 / 10,000. The locked test set is
   unchanged, so the published metrics still describe the shipped checkpoints,
   but the models have **not** been retrained on the new training pool. This is a
   documented reproducibility caveat.
3. **ResNet resolution is 64×64**, not 112/224, because only CPU PyTorch was
   available after CUDA wheel download failures. Results should be re-run on GPU
   at higher resolution for a definitive comparison.
4. **Touching-digit splitting is disabled by default.** Projection splitting is
   implemented and tested, but false positives on clean pages reduced number
   accuracy. It should be enabled only for pages known to contain touching digits.
5. **Real-image domain gap is large** (56.9–65.9% direct/pipeline for CNN,
   62.8% direct for ResNet). The independent set contains thin gray strokes and
   scan rules/artifacts unlike MADBase. This is a genuine limitation.
6. **No complete-number real handwriting benchmark** was available; the
   multi-digit test is assembled from locked test digits.
7. **Arabic zero is a dot**, and disconnected-stroke grouping remains heuristic.
8. The app is single-image; video/camera capture is not implemented (Option A).
9. **New handwriting is training-only.** The 330 `my-images` samples are not an
   independent test set; no writer-disjoint holdout was created for them.
10. **Checkpoints are not in Git.** A clean clone can start the app and show the
    upload interface, but inference requires the separate `.pth` files. See
    `saved_models/README.md`.

## 14. Future improvements

- collect a consented, writer-disjoint real multi-digit set (phone numbers, IDs)
  with several phone cameras and scanners;
- train at 112/224 px on a GPU and repeat the comparison;
- add a learned segmentation/grouping stage or a CTC/sequence model;
- calibrate confidence and reject low-quality images;
- add camera capture and batch upload;
- use ONNX Runtime / TorchScript for deployment;
- evaluate writer-independent generalization explicitly.

## 15. References

1. MADBase, Hugging Face dataset `MagedSaeed/MADBase`, revision
   `3dbcb4263fd63a96d6659c7ad6b86af622e66828`.
2. MADBase CSV mirror: <https://github.com/mloey/Arabic-Handwritten-Digits-Dataset>.
3. El-Sherif, E. A. and Abdelazeem, S. *A Two-Stage System for Arabic
   Handwritten Digit Recognition Tested on a New Large Database*, 2007.
4. He, K., Zhang, X., Ren, S., Sun, J. *Deep Residual Learning for Image
   Recognition*, CVPR 2016.
5. torchvision ResNet18 ImageNet weights:
   `ResNet18_Weights.IMAGENET1K_V1`.
6. Independent real-image set:
   <https://github.com/moe-the-goat/Handwritten-Arabic-Numerals-Recognition-0-9->.
7. Streamlit documentation: <https://docs.streamlit.io>.
8. OpenCV documentation: <https://docs.opencv.org>.

## 16. License

Source code: MIT (`LICENSE`). MADBase, ImageNet weights, and the independent
real-image set are third-party materials and are **not** covered by the MIT
license. Check their terms before redistribution.

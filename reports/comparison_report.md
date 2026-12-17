# Model Comparison Report

**Project:** Arabic-Indic Handwritten Number Recognition  
**Date:** 1 December 2026  
**Hardware:** CPU-only, Intel Core i5-12450H (8C/12T), 16 GB RAM; `torch 2.14.1+cpu`, `torchvision 0.29.1+cpu`  
**Locked test set:** 9,999 MADBase digits (official test partition; class ٠ has 999 images)  
**Random seed:** 42

---

## 1. What was implemented

A single recognition pipeline serves both models:

1. robust image loading and grayscale conversion;
2. illumination correction, polarity detection, denoising, and Otsu thresholding;
3. contour extraction with filtering of noise, page borders, and horizontal rules;
4. grouping of disconnected strokes, optional projection-valley splitting for
   touching digits, and LTR/RTL ordering;
5. canonical 28×28 white-on-black digit crops;
6. classification by either the Custom CNN or ResNet18;
7. ordered sequence reconstruction into Arabic-Indic digits;
8. confidence, timing, and visualization in a Streamlit UI.

ResNet-specific adaptation (1→3 channels, upsampling, ImageNet mean/std) is
contained inside `src/models/resnet_wrapper.py`. Segmentation and the 28×28 crop
contract are identical for both models.

## 2. Dataset and fairness

**MADBase** is the primary dataset: 70,000 28×28 handwritten Arabic-Indic digit
images, 10 classes, 700 writers, with an official 60,000/10,000 train/test split.

- The official **test partition is locked** and was not used for training,
  hyperparameter tuning, early stopping, or model selection.
- The training pool was cleaned of exact duplicates and verified near-duplicates
  and split 85/15 into train/validation with stratification and seed 42.
- MADBase-only split: **46,654 train / 8,237 validation / 9,999 test**.
- 330 confirmed multi-writer `my-images` digits were later appended to **training
  only**, making the current effective training pool **46,984**. Validation and
  test remain byte-for-byte unchanged (`reports/tables/my_images_integration.json`).
- Both models used the same training pool, the same augmentation, the same
  validation logic, and the same test samples.

### Reproducibility caveat

The two training runs were launched while the final MADBase exact-duplicate
cleanup was still being completed; their loaders reported **49,590 train / 8,991
validation**, while the MADBase-only split is 46,654 / 8,237. Later, 330 confirmed
`my-images` digits from three writers were appended to training (46,984 effective).
The removed MADBase rows were duplicates, and no validation/test row was edited or
added. The **locked test partition is byte-for-byte identical**. The shipped
checkpoints were not retrained on the new pool, so the metrics below still describe
the shipped checkpoints. A strict reproduction on the current arrays requires
retraining both models.

### Orientation correction

The MADBase CSV is column-major (MATLAB export). The loader applies
`transpose(0,2,1)`. Without it, ١ is horizontal. This was verified visually and by
a unit test that checks the median height/width ratio of class ١.

## 3. Models

| | Custom CNN | ResNet18 |
|---|---|---|
| Initialization | random | ImageNet `IMAGENET1K_V1` |
| Input to wrapper | 1×28×28 | 1×28×28 → 3×64×64 + ImageNet norm |
| Architecture | 3 double-conv blocks 32/64/128, BN, ReLU, max-pool, GAP, 128→96→10 | ResNet18, fc 512→10 |
| Parameters | 300,234 | 11,181,642 |
| Stage 1 | — | frozen backbone, head only, 2 epochs, LR 1e-3 |
| Stage 2 | — | layer4 + head, 5 epochs, LR 1e-4 |
| Optimizer | AdamW | AdamW |
| Regularization | dropout 0.30, label smoothing 0.03 | label smoothing 0.03 |
| Selection | best validation accuracy | best validation accuracy |

ResNet was intended for 112/224 px. CUDA wheel downloads repeatedly timed out in
this environment, so the CPU fallback used 64×64. This is a hardware limitation
and reduces ResNet's potential.

## 4. Experimental methodology

- **Digit accuracy:** top-1 accuracy over the locked 9,999 test images.
- **Full-number accuracy:** exact match of the complete predicted sequence, not
  per-digit average. 500 multi-digit pages (2–6 digits) were assembled
  deterministically from locked test digits with 5–11 px spacing, ±4° per-digit
  rotation, ±1.5° page rotation, and Gaussian sensor noise.
- **Oracle grouping:** the same target test digits are classified in the known
  order, bypassing segmentation. This separates classifier errors from
  segmentation errors.
- **Timing:** 120 single-digit calls after 10 warm-ups; full-number timing is the
  mean over 500 pipeline calls on the same CPU.
- **Model size:** checkpoint file size including metadata.
- **Real-image evaluation:** 9,350 Arabic-Indic handwritten digits (935/class)
  from an independent repository, never used for training or model selection.
  Two measurements are reported: direct canonicalization of each image, and the
  full pipeline (preprocess → segment → classify). The source contains thin gray
  strokes and scanner rules, so it is a genuine domain-shift test.

## 5. Results

| Metric | Custom CNN | ResNet18 | Better |
|---|---:|---:|---|
| Digit accuracy | **99.21%** | 99.13% | CNN (by 0.08 pp) |
| Macro F1 | **99.21%** | 99.13% | CNN |
| Weighted F1 | **99.21%** | 99.13% | CNN |
| Top-3 accuracy | **99.93%** | 99.91% | CNN |
| Test loss | **0.0470** | 0.0567 | CNN |
| Full-number accuracy (pipeline) | 92.80% | **94.60%** | ResNet |
| Full-number accuracy (oracle grouping) | **97.00%** | 95.80% | CNN |
| Number length accuracy | 98.40% | **98.40%** | tie |
| Training time (CPU) | **1,152 s (19.2 min)** | 1,887 s (31.5 min) | CNN |
| Checkpoint size | **1.16 MiB** | 42.73 MiB | CNN |
| Single-digit inference | **1.61 ms** | 5.45 ms | CNN |
| Full-number inference | **6.91 ms** | 16.86 ms | CNN |
| Real-image accuracy, direct | 56.89% | **62.76%** | ResNet |
| Real-image accuracy, full pipeline | 65.89% | **66.02%** | ResNet |

Per-class digit recall (locked test):

| Digit | ٠ | ١ | ٢ | ٣ | ٤ | ٥ | ٦ | ٧ | ٨ | ٩ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Custom CNN | 97.10 | 99.20 | 99.80 | 99.50 | 99.10 | 99.10 | 99.50 | 99.80 | 99.40 | 99.60 |
| ResNet18 | 99.20 | 99.00 | 98.80 | 99.60 | 99.40 | 96.90 | 99.20 | 99.90 | 99.70 | 99.60 |

### Analysis

- **Digit classification is effectively saturated** on MADBase. The 0.08 pp
  difference (8 images out of 9,999) is not practically meaningful. The dominant
  remaining error is **٠ ↔ ٥** (both loops/dots) and occasional ٣/٤/٩ confusion.
- **Full-number accuracy is much lower than digit accuracy** as expected: a
  5-digit number at 99.2% per-digit accuracy has a theoretical exact-sequence
  ceiling of ~96%, before segmentation errors. The measured 92.8–94.6% reflects
  both classification and grouping failures.
- **ResNet wins pipeline full-number accuracy by 1.8 pp**, but the CNN wins
  oracle-grouping accuracy by 1.2 pp. Since segmentation is shared, this is an
  interaction between each classifier's errors and the few grouping mistakes; it
  should not be over-interpreted as a stable architectural advantage.
- **CNN is far more efficient:** 37× fewer parameters, 37× smaller checkpoint,
  3.4× faster per digit, and 39% shorter training time on CPU. For this dataset
  and resolution, transfer learning does not justify its cost.
- **The independent real-image results are low (56.9–66.0%)**. This is the most
  important finding: both models overfit the clean MADBase stroke style. The
  independent images have very thin gray strokes, large white margins, and
  scanner rules; even after rule filtering, only ~77.6% of images yield a single
  component. A production system would need target-domain fine-tuning or a
  stronger segmentation stage. This result is reported honestly rather than
  hiding it behind the 99% benchmark number.

## 6. Which model performed better?

- For **the benchmark digit task**: statistically tied; the Custom CNN is
  marginally ahead and vastly cheaper.
- For **complete-number recognition in this run**: ResNet18 (94.6% vs 92.8%).
- For **deployment under CPU constraints**: Custom CNN, by a large margin.
- For **real-world robustness**: neither is acceptable without domain adaptation;
  ResNet is slightly better (66.0% vs 65.9% pipeline).

**Recommendation:** ship the Custom CNN as the default application model because
it matches ResNet on digit accuracy at a fraction of the size and latency. Use
ResNet18 only when GPU inference and slightly better complete-number accuracy are
priorities.

## 7. Limitations

1. Writer IDs are not released, so writer-independent evaluation cannot be
   proven; duplicate leakage was removed but writer groups remain unverified.
2. Training/validation arrays changed slightly during final duplicate cleanup
   (see caveat above).
3. ResNet used 64×64 on CPU, not 112/224 on GPU.
4. Touching-digit splitting is implemented but off by default; false positives
   hurt clean pages. It is covered by a synthetic U-shape test.
5. The multi-digit benchmark is assembled from isolated test digits, not an
   independent multi-digit dataset.
6. The independent real-image set has scan artifacts and no explicit license;
   it is used read-only and is not redistributed.
7. No camera/video mode; only image upload.

## 8. Future work

- collect a consented, writer-disjoint real multi-digit dataset and re-evaluate;
- retrain both models on the final cleaned arrays and on a GPU at 112/224;
- replace contour grouping with a learned detector/CTC sequence model;
- calibrate confidence and reject low-quality inputs;
- export to ONNX/TorchScript for deployment;
- evaluate on phone-camera images with perspective and shadow.

## 9. References

1. MADBase on Hugging Face: `MagedSaeed/MADBase`, revision
   `3dbcb4263fd63a96d6659c7ad6b86af622e66828`.
2. MADBase CSV mirror:
   <https://github.com/mloey/Arabic-Handwritten-Digits-Dataset>.
3. El-Sherif, E. A., Abdelazeem, S. *A Two-Stage System for Arabic Handwritten
   Digit Recognition Tested on a New Large Database*, 2007.
4. He, K. et al. *Deep Residual Learning for Image Recognition*, CVPR 2016.
5. torchvision `ResNet18_Weights.IMAGENET1K_V1`.
6. Independent real set:
   <https://github.com/moe-the-goat/Handwritten-Arabic-Numerals-Recognition-0-9->.

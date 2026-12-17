# v1 → v2 Retraining Report

Date: 2026-12-17
Training pool: **46,984** (MADBase + 330 confirmed `my-images`)
Validation: **8,237**
Locked test: **9,999** (unchanged)
Seed: **42**

## Metrics

| Metric | CNN v1 | CNN v2 | Δ | ResNet v1 | ResNet v2 | Δ |
|---|---:|---:|---:|---:|---:|---:|
| Digit accuracy | 99.21% | 99.43% | +0.22 pp | 99.13% | 99.18% | +0.05 pp |
| Full number (pipeline) | 92.80% | 95.20% | +2.40 pp | 94.60% | 93.80% | -0.80 pp |
| Oracle grouping | 97.00% | 98.80% | +1.80 pp | 95.80% | 96.20% | +0.40 pp |
| Real image (direct) | 56.89% | 68.58% | +11.69 pp | 62.76% | 62.17% | -0.59 pp |
| Real image (pipeline) | 65.89% | 66.77% | +0.88 pp | 66.02% | 66.40% | +0.37 pp |

## Interpretation

- The CNN improved on all five measured views; the largest gain is real-image direct accuracy (+11.69 pp).
- ResNet18 improved digit accuracy and oracle grouping, but full-number pipeline and real-image direct accuracy decreased slightly.
- The locked test set and its order are unchanged; no test sample was used for training.
- This is a single-seed experiment, so the small CNN digit gain (+0.22 pp) is not a statistical claim.

## Checkpoints

v2 files are the current `saved_models/*.pth`; v1 files are preserved locally under `saved_models/backups/v1_20261217/` (ignored by Git).

```text
custom_cnn.pth  9e6b6050e00b2ba4564450931d8d367307d6d07dae74f744e65d561fa5e19f0e
resnet18.pth    bc9c130735ffbe5cd895bf9eb16f286faca2158562ded83d039cc20e15e45a9a
```

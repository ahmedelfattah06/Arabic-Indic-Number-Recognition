# Model checkpoints

The trained files are **not committed to Git** because each is a binary artifact.
They are kept locally in this directory and loaded automatically by the app,
evaluation scripts, and inference CLI.

## Required files

| File | Architecture | Parameters | Input | Size |
|---|---|---:|---|---:|
| `custom_cnn.pth` | Custom CNN (from scratch) | 300,234 | 1×28×28 grayscale | 1.16 MiB |
| `resnet18.pth` | ImageNet ResNet18 + 10-class head | 11,181,642 | 1×28×28 → wrapper 3×64×64 | 42.7 MiB |

Both were retrained from scratch on 2026-12-17 (v2) on the final 46,984-image
training pool (MADBase + 330 confirmed `my-images` digits). The official
9,999-image test partition was not used for training or model selection. The v1
weights are preserved locally under `saved_models/backups/v1_20261217/`.

## Input contract

- 28×28, one channel, white ink on black.
- `float32` in `[0,1]` when passed to the model.
- `uint8` in `[0,255]` in the prepared `.npy` arrays.
- ResNet-specific repeat/resize/ImageNet normalization is inside
  `ResNet18DigitClassifier`, not in the shared pipeline.

## Loading

`src/models/model_factory.py` loads a self-describing dictionary checkpoint:

```python
from src.models.model_factory import load_model_from_checkpoint

model, metadata = load_model_from_checkpoint(
    "saved_models/custom_cnn.pth", model_name="custom_cnn", device="cpu"
)
```

The checkpoint includes the state dict, model config, class names, validation
metrics, epoch, and training history. Do not replace these files with arbitrary
weights: inference checks the architecture and input contract.

The Streamlit app reads checkpoints from `saved_models/` by default. For a
separate deployment directory (and for checkpoint-availability tests), set:

```bash
$env:RAQM_MODEL_DIR = "D:\models\raqm"
```

If the selected checkpoint is absent, the app still renders the upload interface
and shows a clear warning; it does not run inference without weights.

## Availability

There is no public download URL for these checkpoints in this repository. They
must be supplied separately (for example from the project archive) or reproduced
with:

```bash
python main.py train --model custom_cnn
python main.py train --model resnet18
```

Retraining after importing new handwriting produces a **new experiment** and may
change metrics. Keep the original checkpoints backed up before retraining.

## Integrity

Record the checksum when transferring the files:

```bash
Get-FileHash saved_models/custom_cnn.pth -Algorithm SHA256
Get-FileHash saved_models/resnet18.pth -Algorithm SHA256
```

Current v2 local checksums (17 December 2026):

```text
custom_cnn.pth  9E6B6050E00B2BA4564450931D8D367307D6D07DAE74F744E65D561FA5E19F0E
resnet18.pth    BC9C130735FFBE5CD895BF9EB16F286FACA2158562DED83D039CC20E15E45A9A
```

Current v2 locked-test metrics: CNN 99.43% digits / 95.20% full-number pipeline;
ResNet18 99.18% / 93.80%. The v1 → v2 comparison is in
`reports/retraining_v2_report.md`.

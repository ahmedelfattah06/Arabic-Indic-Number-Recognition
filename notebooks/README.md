# Notebook guide

The five numbered notebooks are the main assignment narrative:

1. `01_dataset_exploration.ipynb` — source, counts, orientation, samples.
2. `02_preprocessing_experiments.ipynb` — polarity, thresholding, canonical crops.
3. `03_custom_cnn_training.ipynb` — CNN design, training history, test metrics.
4. `04_resnet18_training.ipynb` — transfer learning and two-stage fine-tuning.
5. `05_model_comparison.ipynb` — measured comparison and discussion.

`data_exploration.ipynb` is a **supplementary** deeper analysis notebook. It
contains unique provenance, duplicate, zero-vs-five, and quality charts that are
not repeated in notebook 01. It is intentionally kept, but it is not part of the
five-notebook assignment sequence.

The notebooks read experiment artifacts; they do not retrain models
automatically. Re-run training scripts from the repository root when needed.

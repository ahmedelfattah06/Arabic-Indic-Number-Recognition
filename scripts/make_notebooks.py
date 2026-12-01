"""Generate the five project notebooks with executable, artifact-backed cells."""

from __future__ import annotations

import nbformat as nbf
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
NOTEBOOKS.mkdir(exist_ok=True)


def notebook(cells: list[tuple[str, str]], kernel: str = "python3"):
    document = nbf.v4.new_notebook()
    document.cells = [
        nbf.v4.new_markdown_cell(source) if kind == "markdown" else nbf.v4.new_code_cell(source)
        for kind, source in cells
    ]
    document.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": kernel},
        "language_info": {"name": "python", "version": "3.11"},
    }
    return document


BOOTSTRAP = """\
from pathlib import Path
import sys
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Image, display
"""

nb1 = notebook([
    ("markdown", "# 01 · Dataset exploration\n\n"
     "This notebook verifies the MADBase release before modeling: class balance, "
     "image dimensions, label mapping, and the column-major orientation fix. "
     "It reads the processed arrays produced by `python main.py prepare-data`."),
    ("code", BOOTSTRAP + "\nfrom src.config import load_config\nfrom src.data.analysis import generate_dataset_report\nconfig = load_config()\nsummary = generate_dataset_report(config)\nprint('Total images:', summary['total'])\nfor split, info in summary['splits'].items():\n    print(split, info['count'], info['shape'][1:])\n"),
    ("markdown", "## Class balance\n\nMADBase is balanced per class. The official test set is preserved as the locked benchmark."),
    ("code", "display(Image(filename=str(ROOT/'reports/figures/dataset_class_distribution.png')))"),
    ("markdown", "## Samples and class means\n\nThe samples below come from the locked test set and are **not** used for training."),
    ("code", "display(Image(filename=str(ROOT/'reports/figures/dataset_test_samples.png')))\ndisplay(Image(filename=str(ROOT/'reports/figures/dataset_class_means_processed.png')))"),
    ("markdown", "## Quality statistics\n\nWidth/height medians are computed on ink bounding boxes after canonicalization."),
    ("code", "pd.DataFrame({split: info['quality'] for split, info in summary['splits'].items()}).T"),
    ("markdown", "## Key finding: orientation\n\n"
     "The CSV is column-major (MATLAB export). The loader transposes it. The test "
     "`tests/test_data.py` asserts that class ١ has a median height/width ratio > 2, "
     "which fails if the transpose is removed."),
])

nb2 = notebook([
    ("markdown", "# 02 · Preprocessing experiments\n\n"
     "The contract is fixed: 28×28, one channel, white ink on black, float [0,1]. "
     "Polarity is detected from the border; it is never assumed."),
    ("code", BOOTSTRAP + "\nimport cv2\nfrom src.preprocessing import preprocess_page, prepare_digit_image, preprocessing_stages\nfrom src.evaluation.number_eval import generate_number_pages\nimages = np.load(ROOT/'data/processed/test/images.npy')\nlabels = np.load(ROOT/'data/processed/test/labels.npy')\npages = generate_number_pages(images, labels, n_numbers=3, seed=42)\npage = pages[0].image\nprint('page', page.shape, page.min(), page.max())\n"),
    ("markdown", "## Preprocessing chain"),
    ("code", "stages = preprocessing_stages(page)\nfig, axes = plt.subplots(1, 5, figsize=(14,3))\nfor ax, (name, img) in zip(axes, [('original', stages['original']), ('gray', stages['grayscale']), ('enhanced', stages['enhanced']), ('binary', stages['binary']), ('model input', stages['model_input'])]):\n    ax.imshow(img, cmap='gray'); ax.set_title(name); ax.axis('off')\nplt.tight_layout(); plt.show()\n"),
    ("markdown", "## Polarity tests"),
    ("code", "dark_on_light = page\nlight_on_dark = 255 - page\nfor name, img in [('dark ink / light paper', dark_on_light), ('light ink / dark paper', light_on_dark)]:\n    p = preprocess_page(img)\n    print(name, 'inverted=', p.inverted, 'ink fraction=', round(np.count_nonzero(p.binary)/p.binary.size, 4))\n"),
    ("markdown", "## Canonical crop"),
    ("code", "crop = images[labels==5][0]\ncanonical = prepare_digit_image(crop)\nprint(canonical.shape, canonical.dtype, canonical.min(), canonical.max())\nplt.imshow(canonical, cmap='gray', vmin=0, vmax=1); plt.axis('off'); plt.show()\n"),
    ("markdown", "The same `prepare_digit_image` is called for training-loading and for every pipeline crop. ResNet adapts channels/resolution internally; this function does not change."),
])

nb3 = notebook([
    ("markdown", "# 03 · Custom CNN training\n\n"
     "Architecture: three double-convolution blocks (32/64/128), batch norm, ReLU, "
     "max pooling, global average pooling, dropout, and a 10-class head. "
     "Training uses AdamW, cosine LR, label smoothing 0.03, early stopping on "
     "validation accuracy, and best-checkpoint saving."),
    ("code", BOOTSTRAP + "\nfrom src.utils import load_json\nfrom src.evaluation.confusion_matrix import plot_history\nhistory = load_json(ROOT/'reports/tables/custom_cnn_history.json')\nsummary = load_json(ROOT/'reports/tables/custom_cnn_training_summary.json')\nprint({k: summary[k] for k in ['device','epochs_completed','training_seconds','best_val_accuracy','best_epoch','parameters']})\n"),
    ("code", "display(Image(filename=str(ROOT/'reports/figures/custom_cnn_training_curves.png')))"),
    ("markdown", "## Locked-test results\n\nThe test set was not used for training, early stopping, or checkpoint selection."),
    ("code", "evaluation = load_json(ROOT/'reports/tables/custom_cnn_evaluation.json')\nprint('digit accuracy', evaluation['test']['accuracy'])\nprint('macro F1', evaluation['test']['macro_f1'])\nprint('full-number accuracy', evaluation['number_level']['pipeline']['exact_accuracy'])\nprint('oracle full-number accuracy', evaluation['number_level']['oracle']['exact_accuracy'])\n"),
    ("code", "display(Image(filename=str(ROOT/'reports/figures/custom_cnn_confusion_matrix.png')))"),
    ("markdown", "## Reproduce training\n\n"
     "Run the following outside the notebook (it is intentionally not executed here, "
     "so opening the notebook never starts a long CPU/GPU job):\n\n"
     "```bash\npython main.py train --model custom_cnn\n```"),
])

nb4 = notebook([
    ("markdown", "# 04 · ResNet18 transfer learning\n\n"
     "ImageNet-pretrained ResNet18 with a new 10-class head. Stage 1 freezes the "
     "backbone and trains only the head (2 epochs, LR 1e-3). Stage 2 unfreezes "
     "`layer4` and fine-tunes at LR 1e-4 (5 epochs). Input adaptation "
     "(1→3 channels, 28→64, ImageNet normalization) is inside the wrapper."),
    ("code", BOOTSTRAP + "\nfrom src.utils import load_json\nhistory = load_json(ROOT/'reports/tables/resnet18_history.json')\nsummary = load_json(ROOT/'reports/tables/resnet18_training_summary.json')\nprint({k: summary[k] for k in ['device','input_size','epochs_completed','training_seconds','best_val_accuracy','best_epoch']})\n"),
    ("code", "display(Image(filename=str(ROOT/'reports/figures/resnet18_training_curves.png')))"),
    ("markdown", "## Why 64×64?\n\nThe intended resolution is 224 (or at least 112). GPU training was blocked by an "
     "unavailable CUDA wheel download in this environment, so the CPU fallback used 64×64. "
     "This is recorded in the comparison report and is a limitation, not a hidden choice."),
    ("code", "evaluation = load_json(ROOT/'reports/tables/resnet18_evaluation.json')\nprint('digit accuracy', evaluation['test']['accuracy'])\nprint('macro F1', evaluation['test']['macro_f1'])\nprint('full-number accuracy', evaluation['number_level']['pipeline']['exact_accuracy'])\nprint('oracle full-number accuracy', evaluation['number_level']['oracle']['exact_accuracy'])\n"),
    ("code", "display(Image(filename=str(ROOT/'reports/figures/resnet18_confusion_matrix.png')))"),
    ("markdown", "## Reproduce training\n\n```bash\npython main.py train --model resnet18\n```"),
])

nb5 = notebook([
    ("markdown", "# 05 · Model comparison\n\n"
     "Both models use the same locked test digits, the same segmentation, and the "
     "same 28×28 crops. Only the model-internal ResNet adaptation differs."),
    ("code", BOOTSTRAP + "\nfrom src.evaluation.comparison import compare_models\nsummary = compare_models()\nprint(summary['table_markdown'])\n"),
    ("code", "display(Image(filename=str(ROOT/'reports/figures/model_comparison.png')))"),
    ("markdown", "## Interpretation\n\n"
     "- Digit accuracy measures isolated classification only.\n"
     "- Full-number accuracy requires every digit and the complete sequence to be correct.\n"
     "- The number-level pages are assembled from locked test digits, not an independent "
     "multi-digit dataset; the report labels this explicitly.\n"
     "- Training time and inference time were measured on the same CPU."),
    ("code", "import json\nfor model in ['custom_cnn','resnet18']:\n    e=json.load(open(ROOT/f'reports/tables/{model}_evaluation.json', encoding='utf-8'))\n    print(model, 'single-digit ms=', e['single_digit_latency']['mean_ms'], 'full-number ms=', e['number_level']['pipeline']['mean_inference_ms'], 'size MB=', round(e['checkpoint_size_bytes']/1024**2,2))\n"),
])

for name, document in [
    ("01_dataset_exploration.ipynb", nb1),
    ("02_preprocessing_experiments.ipynb", nb2),
    ("03_custom_cnn_training.ipynb", nb3),
    ("04_resnet18_training.ipynb", nb4),
    ("05_model_comparison.ipynb", nb5),
]:
    nbf.write(document, NOTEBOOKS / name)
    print("wrote", name)

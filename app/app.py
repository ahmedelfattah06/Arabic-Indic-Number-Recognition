"""Arabic-Indic Handwritten Number Recognition — Streamlit application."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = Path(__file__).resolve().parent
for _path in (str(PROJECT_ROOT), str(APP_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

# Import as top-level modules because Streamlit executes this file directly;
# "app.app" can otherwise resolve to app.py instead of the package.
from components.result_view import (  # noqa: E402
    render_diagnostics,
    render_digit_cards,
    render_number_card,
)
from utils import (  # noqa: E402
    decode_upload,
    format_mb,
    inject_css,
    to_rgb,
)
from src.config import load_config, resolve_path  # noqa: E402
from src.pipeline import NoDigitsDetected, load_pipeline  # noqa: E402
from src.preprocessing import ImageLoadError  # noqa: E402
from src.utils import get_device  # noqa: E402

st.set_page_config(
    page_title="Arabic-Indic Number Recognition",
    page_icon="٠",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()
CONFIG = load_config()
MODEL_LABELS = {"custom_cnn": "Custom CNN (from scratch)", "resnet18": "ResNet18 (transfer learning)"}
MODEL_FILES = {
    "custom_cnn": resolve_path("saved_models/custom_cnn.pth"),
    "resnet18": resolve_path("saved_models/resnet18.pth"),
}


@st.cache_resource(show_spinner="Loading the recognition model…")
def get_pipeline(model_name: str, reading_order: str):
    return load_pipeline(
        model_name,
        MODEL_FILES[model_name],
        device=get_device("auto"),
        config=CONFIG,
        reading_order=reading_order,
    )


def _demo_images() -> list[Path]:
    directory = resolve_path("reports/figures/demo_numbers")
    if not directory.is_dir():
        return []
    return sorted(
        path for path in directory.iterdir() if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )


def main() -> None:
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">Computer Vision · Deep Learning</div>
          <h1>Arabic-Indic Handwritten Number Recognition</h1>
          <p>Upload a handwritten number, inspect the segmentation, and read the full
          reconstructed value in Arabic-Indic digits: ٠ ١ ٢ ٣ ٤ ٥ ٦ ٧ ٨ ٩</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Recognition settings")
        model_name = st.selectbox(
            "Model",
            options=list(MODEL_LABELS),
            format_func=lambda key: MODEL_LABELS[key],
            index=0,
            help="Both models use the exact same preprocessing and segmentation.",
        )
        reading_order = st.radio(
            "Reading order",
            options=["ltr", "rtl"],
            index=0,
            help=(
                "LTR takes the visually leftmost digit first (normal for Arabic-Indic "
                "numeric strings). RTL is provided for right-to-left sheet layouts."
            ),
        )
        st.divider()
        checkpoint = MODEL_FILES[model_name]
        if checkpoint.is_file():
            st.success(f"Checkpoint ready · {format_mb(checkpoint.stat().st_size)}")
        else:
            st.error("Checkpoint missing. Run the training command below.")
            st.code(
                "python -m src.training.train_cnn\n"
                "python -m src.training.train_resnet",
                language="bash",
            )
        st.caption(
            "Tip: use a high-contrast crop with one line of digits. "
            "The image may be a photo, scan, or screenshot."
        )
        st.divider()
        st.markdown("**Dataset**")
        st.caption("MADBase · 70,000 handwritten digits · 700 writers")
        st.markdown("**Pipeline**")
        st.caption("preprocess → contours → order → 28×28 crop → model → sequence")

    if not checkpoint.is_file():
        st.info(
            "Train at least one model to enable recognition. The application still "
            "shows the complete interface and error handling."
        )
        return

    uploaded = st.file_uploader(
        "Upload a handwritten number",
        type=["png", "jpg", "jpeg"],
        help=f"Maximum recommended size: {CONFIG['app']['max_upload_mb']} MB",
    )

    image = None
    source_name = ""
    demos = _demo_images()
    if uploaded is not None:
        image = decode_upload(uploaded)
        source_name = uploaded.name
        if image is None:
            st.error("The uploaded file is empty or is not a valid PNG/JPEG image.")
            return
    elif demos:
        with st.expander("No image handy? Try a generated demo page"):
            demo_choice = st.selectbox("Demo", ["—"] + [path.name for path in demos])
            if demo_choice != "—":
                image = cv2.imread(str(resolve_path("reports/figures/demo_numbers") / demo_choice))
                source_name = demo_choice

    if image is None:
        left, right = st.columns([1.15, 1])
        with left:
            st.markdown("### How it works")
            st.markdown(
                """
                1. **Preprocess** the photo: grayscale, illumination correction,
                   polarity detection, denoising, thresholding.
                2. **Segment** connected components, filter noise, group disconnected
                   strokes, and optionally split touching digits.
                3. **Order** the boxes using the selected reading direction.
                4. **Classify** each crop with the selected network.
                5. **Reconstruct** the full number and report per-digit confidence.
                """
            )
        with right:
            st.markdown("### What you will see")
            st.markdown(
                """
                - the original image and the cleaned binary mask;
                - every detected digit crop in order;
                - predicted Arabic-Indic digit, confidence, and top-3 alternatives;
                - the reconstructed number and processing time.
                """
            )
            st.info(
                "Training and evaluation use the locked MADBase test set; no uploaded "
                "image is ever used to update the model."
            )
        st.stop()

    assert image is not None
    try:
        with st.spinner("Recognizing the number…"):
            pipeline = get_pipeline(model_name, reading_order)
            result = pipeline.recognize(image)
    except FileNotFoundError as exc:
        st.error(f"Model checkpoint not found: {exc}")
        return
    except NoDigitsDetected as exc:
        st.error(
            "No usable digits were detected. Try a tighter crop, stronger contrast, "
            f"or a cleaner background.\n\nDetails: {exc}"
        )
        return
    except ImageLoadError as exc:
        st.error(f"Image could not be loaded: {exc}")
        return
    except Exception as exc:  # noqa: BLE001 - surface any unexpected failure in UI
        st.exception(exc)
        return

    st.markdown("---")
    left, right = st.columns([1, 1.25])
    with left:
        st.image(to_rgb(image), caption=f"Input · {source_name}", use_container_width=True)
        st.caption(f"Model: {MODEL_LABELS[model_name]} · device: {get_device('auto')}")
    with right:
        render_number_card(result)

    render_digit_cards(result)
    st.markdown("---")
    render_diagnostics(result)

    with st.expander("Model and pipeline information"):
        metadata = getattr(pipeline, "model_metadata", {})
        metrics = metadata.get("metrics", {})
        columns = st.columns(3)
        with columns[0]:
            st.metric("Model", MODEL_LABELS[model_name].split(" (")[0])
            st.metric("Checkpoint size", format_mb(checkpoint.stat().st_size))
        with columns[1]:
            st.metric("Best validation accuracy", f"{metrics.get('val_accuracy', 0) * 100:.2f}%")
            st.metric("Inference (total)", f"{result.processing_time_ms:.0f} ms")
        with columns[2]:
            st.metric("Input contract", "1 × 28 × 28")
            st.metric("Classes", "10")
        if metadata.get("training_config"):
            st.caption(
                "ResNet wrapper performs its own 3-channel repeat, upsampling, and "
                "ImageNet normalization; the shared 28×28 crop is unchanged."
            )
    st.caption(
        "Arabic-Indic digits are displayed left-to-right as a numeric string. "
        "A dot (٠) is treated as a valid digit, not punctuation."
    )


if __name__ == "__main__":
    main()

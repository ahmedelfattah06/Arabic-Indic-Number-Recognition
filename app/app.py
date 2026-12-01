"""Arabic-Indic Handwritten Number Recognition — Streamlit application.

The interface is a presentation layer over the existing recognition pipeline.
Model loading, preprocessing, segmentation, prediction, and confidence
calculation are unchanged.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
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
    page_title="Raqm · Arabic-Indic Number Recognition",
    page_icon="٠",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()
CONFIG = load_config()
MODEL_LABELS = {
    "custom_cnn": "Custom CNN · from scratch",
    "resnet18": "ResNet18 · transfer learning",
}
MODEL_SHORT = {"custom_cnn": "Custom CNN", "resnet18": "ResNet18"}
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
        path
        for path in directory.iterdir()
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )


def _topbar() -> None:
    st.markdown(
        """
        <div class="topbar">
          <div class="brand">
            <div class="brand-mark" aria-hidden="true">ر</div>
            <div>
              <div class="brand-name">Raqm</div>
              <span class="brand-sub">Handwriting intelligence</span>
            </div>
          </div>
          <div class="topbar-meta">
            <span class="status-dot" aria-hidden="true"></span>
            Local inference · no upload leaves this machine
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _hero() -> None:
    st.markdown(
        """
        <section class="hero" aria-labelledby="hero-title">
          <div class="hero-copy">
            <div class="hero-kicker">Arabic-Indic · computer vision</div>
            <h1 id="hero-title">Numbers read as<br/>a complete sequence.</h1>
            <p>
              Turn a photo, scan, or screenshot of handwritten Arabic-Indic
              digits into a clean, ordered readout — with the segmentation and
              per-digit evidence shown alongside the result.
            </p>
            <div class="hero-badges">
              <span class="hero-badge">99.2% locked-test digit accuracy</span>
              <span class="hero-badge">2 models · 1 shared pipeline</span>
              <span class="hero-badge">CPU-first, local</span>
            </div>
          </div>
          <div class="hero-art" aria-hidden="true">
            <div class="glyph-card"><span>٠</span></div>
            <div class="glyph-card"><span>١</span></div>
            <div class="glyph-card"><span>٢</span></div>
            <div class="glyph-card"><span>٣</span></div>
            <div class="hero-art-note">10 classes · one reading order</div>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def _section(kicker: str, title: str, copy: str = "") -> None:
    st.markdown(
        f"""
        <div class="section-head">
          <div class="section-kicker">{kicker}</div>
          <h2 class="section-title">{title}</h2>
          <div class="section-copy">{copy}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _sidebar_controls():
    with st.sidebar:
        st.markdown(
            """
            <div class="side-brand">
              <div class="brand-mark" aria-hidden="true">ر</div>
              <div>
                <div class="side-brand-name">Raqm workspace</div>
                <span class="side-brand-sub">Recognition controls</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        model_name = st.selectbox(
            "Model",
            options=list(MODEL_LABELS),
            format_func=lambda key: MODEL_LABELS[key],
            index=0,
            help="Both models receive the exact same crops and segmentation.",
        )
        reading_order = st.radio(
            "Reading order",
            options=["ltr", "rtl"],
            index=0,
            horizontal=True,
            help=(
                "LTR takes the visually leftmost digit first, the normal order for "
                "Arabic-Indic numeric strings. RTL is for right-to-left sheet layouts."
            ),
        )
        st.markdown('<div class="side-label">Runtime</div>', unsafe_allow_html=True)
        checkpoint = MODEL_FILES[model_name]
        if checkpoint.is_file():
            st.markdown(
                f"""
                <div class="side-status">
                  <span class="status-dot" aria-hidden="true"></span>
                  Checkpoint ready · {format_mb(checkpoint.stat().st_size)}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.error("Checkpoint missing.")
            st.code(
                "python -m src.training.train_cnn\n"
                "python -m src.training.train_resnet",
                language="bash",
            )
        st.caption(f"Device: {get_device('auto')}")
        st.divider()
        st.markdown('<div class="side-label">Dataset</div>', unsafe_allow_html=True)
        st.caption("MADBase · 70,000 digits · 700 writers")
        st.markdown(
            '<div class="side-label">Pipeline</div>', unsafe_allow_html=True
        )
        st.caption("preprocess → segment → order → 28×28 → model → sequence")
        st.divider()
        st.caption(
            "Tip: use a tight, high-contrast crop with one line of digits. "
            "A dot (٠) is treated as a valid digit."
        )
    return model_name, reading_order, checkpoint


def _empty_state() -> None:
    _section(
        "Start here",
        "Drop in a handwritten number",
        "PNG, JPG, or JPEG · one line of digits · clear contrast works best.",
    )
    st.markdown(
        """
        <div class="step-grid">
          <article class="step-card">
            <div class="step-num">01 · CAPTURE</div>
            <h3>One line, clear ink</h3>
            <p>Photograph flat paper or crop a screenshot. Keep the full number in frame.</p>
          </article>
          <article class="step-card">
            <div class="step-num">02 · SEGMENT</div>
            <h3>Contours, not guesses</h3>
            <p>Noise is filtered, detached strokes are grouped, and zero dots are kept.</p>
          </article>
          <article class="step-card">
            <div class="step-num">03 · READ</div>
            <h3>Sequence and evidence</h3>
            <p>Every crop is classified and shown with confidence and top-3 alternatives.</p>
          </article>
        </div>
        <div class="flow-strip" aria-label="Recognition pipeline">
          <span class="flow-step">Image</span><span class="flow-arrow">→</span>
          <span class="flow-step">Preprocess</span><span class="flow-arrow">→</span>
          <span class="flow-step">Segment</span><span class="flow-arrow">→</span>
          <span class="flow-step">Order</span><span class="flow-arrow">→</span>
          <span class="flow-step">Classify</span><span class="flow-arrow">→</span>
          <span class="flow-step">Reconstruct</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info(
        "The locked MADBase test set is never updated by uploads. Images are "
        "processed in memory and are not written to disk."
    )


def main() -> None:
    _topbar()
    _hero()
    model_name, reading_order, checkpoint = _sidebar_controls()

    if not checkpoint.is_file():
        st.warning(
            "Train at least one model to enable recognition. The interface and "
            "error handling remain available."
        )
        return

    _section(
        "Input",
        "Upload a handwritten number",
        "The image may be a photo, scan, or screenshot. The model reads the full sequence.",
    )
    uploaded = st.file_uploader(
        "Drop a handwritten number",
        type=["png", "jpg", "jpeg"],
        help=f"Recommended maximum size: {CONFIG['app']['max_upload_mb']} MB",
    )
    st.markdown(
        """
        <div class="upload-hint">
          <span>PNG · JPG · JPEG</span>
          <span>One line of digits</span>
          <span>No account, no cloud upload</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    image = None
    source_name = ""
    demos = _demo_images()
    if uploaded is not None:
        image = decode_upload(uploaded)
        source_name = uploaded.name
        if image is None:
            st.error(
                "That file is empty or is not a valid PNG/JPEG. Try another image."
            )
            return
    elif demos:
        with st.expander("No image handy? Try a generated demo page"):
            demo_choice = st.selectbox(
                "Demo number",
                ["Choose a sample…"] + [path.name for path in demos],
                label_visibility="collapsed",
            )
            if demo_choice != "Choose a sample…":
                image = cv2.imread(
                    str(resolve_path("reports/figures/demo_numbers") / demo_choice)
                )
                source_name = demo_choice

    if image is None:
        _empty_state()
        return

    try:
        with st.spinner("Preprocessing, segmenting, and reading…"):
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

    _section(
        "Output",
        "Recognition",
        "The reconstructed number and the evidence behind every digit.",
    )
    left, right = st.columns([0.92, 1.28], gap="large")
    with left:
        st.image(
            to_rgb(image),
            caption=f"Input · {source_name}",
            width="stretch",
        )
        st.caption(
            f"{MODEL_SHORT[model_name]} · {get_device('auto')} · "
            f"{result.processing_time_ms:.0f} ms end-to-end"
        )
    with right:
        render_number_card(result)

    _section(
        "Sequence",
        "Digit-by-digit readout",
        "Crops are shown in the selected reading order. Open a tile for alternatives.",
    )
    render_digit_cards(result)

    _section(
        "Explainability",
        "Inside the pipeline",
        "Inspect exactly what the preprocessing and segmentation stages produced.",
    )
    render_diagnostics(result)

    with st.expander("Model and run details"):
        metadata = getattr(pipeline, "model_metadata", {})
        metrics = metadata.get("metrics", {})
        columns = st.columns(4)
        with columns[0]:
            st.metric("Model", MODEL_SHORT[model_name])
        with columns[1]:
            st.metric("Checkpoint", format_mb(checkpoint.stat().st_size))
        with columns[2]:
            st.metric(
                "Best validation",
                f"{metrics.get('val_accuracy', 0) * 100:.2f}%",
            )
        with columns[3]:
            st.metric("End-to-end", f"{result.processing_time_ms:.0f} ms")
        st.caption(
            "Shared crop contract: 1 × 28 × 28 grayscale, white ink on black. "
            "ResNet performs its own 1→3 channel repeat, upsampling, and ImageNet "
            "normalization inside the model wrapper."
        )
        st.caption(
            "Arabic-Indic digits are displayed as a numeric string. The zero dot "
            "is classified as a digit, not punctuation."
        )

    st.markdown(
        """
        <div class="footer">
          <span><b>Raqm</b> · Arabic-Indic handwritten number recognition</span>
          <span>MADBase · locked test set · 57 tests</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()

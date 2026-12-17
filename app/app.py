"""Arabic-Indic Handwritten Number Recognition — Streamlit application.

The interface is a presentation layer over the existing recognition pipeline.
Model loading, preprocessing, segmentation, prediction, and confidence
calculation are unchanged.
"""

from __future__ import annotations

import os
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
from i18n import t  # noqa: E402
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
    page_title="Raqm · Arabic-Indic Numbers",
    page_icon="٠",
    layout="wide",
    initial_sidebar_state="expanded",
)

LANG_OPTIONS = ("ar", "en")
THEME_OPTIONS = ("light", "dark")


def _initial_pref(name: str, default: str, allowed: tuple[str, ...]) -> str:
    """Restore a UI preference from session state or a query string."""
    if name not in st.session_state:
        value = st.query_params.get(name, default)
        st.session_state[name] = value if value in allowed else default
    value = st.session_state[name]
    return value if value in allowed else default


LANG = _initial_pref("lang", "ar", LANG_OPTIONS)
THEME = _initial_pref("theme", "light", THEME_OPTIONS)
CONFIG = load_config()
MODEL_SHORT = {"custom_cnn": "Custom CNN", "resnet18": "ResNet18"}
# Optional override used by deployment/tests. Checkpoints are intentionally
# excluded from Git, so a clean clone must still render the upload UI.
MODEL_DIR = Path(os.environ.get("RAQM_MODEL_DIR", resolve_path("saved_models")))
MODEL_FILES = {
    "custom_cnn": MODEL_DIR / "custom_cnn.pth",
    "resnet18": MODEL_DIR / "resnet18.pth",
}


def _model_label(lang: str, key: str) -> str:
    return t(lang, "model_cnn" if key == "custom_cnn" else "model_resnet")


@st.cache_resource(show_spinner=False)
def get_pipeline(model_name: str, reading_order: str):
    return load_pipeline(
        model_name,
        MODEL_FILES[model_name],
        device=get_device("auto"),
        config=CONFIG,
        reading_order=reading_order,
    )


def _demo_images() -> list[Path]:
    directories = [
        resolve_path("reports/figures/demo_numbers"),
        resolve_path("data/raw/collected_samples/numbers"),
    ]
    images: list[Path] = []
    for directory in directories:
        if not directory.is_dir():
            continue
        images.extend(
            path
            for path in directory.iterdir()
            if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
    return sorted(images, key=lambda path: path.name)


def _topbar(lang: str) -> None:
    st.markdown(
        f"""
        <div class="topbar">
          <div class="brand">
            <div class="brand-mark" aria-hidden="true">ر</div>
            <div>
              <div class="brand-name">Raqm</div>
              <span class="brand-sub">{t(lang, "brand_sub")}</span>
            </div>
          </div>
          <div class="topbar-meta">
            <span class="status-dot" aria-hidden="true"></span>
            {t(lang, "local")}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _hero(lang: str) -> None:
    st.markdown(
        f"""
        <section class="hero" aria-labelledby="hero-title">
          <div class="hero-copy">
            <div class="hero-kicker">{t(lang, "hero_kicker")}</div>
            <h1 id="hero-title">{t(lang, "hero_title")}</h1>
            <p>{t(lang, "hero_body")}</p>
            <div class="hero-badges">
              <span class="hero-badge">{t(lang, "badge_accuracy")}</span>
              <span class="hero-badge">{t(lang, "badge_pipeline")}</span>
              <span class="hero-badge">{t(lang, "badge_local")}</span>
            </div>
          </div>
          <div class="hero-art" aria-hidden="true">
            <div class="glyph-card"><span>٠</span></div>
            <div class="glyph-card"><span>١</span></div>
            <div class="glyph-card"><span>٢</span></div>
            <div class="glyph-card"><span>٣</span></div>
            <div class="hero-art-note">{t(lang, "art_note")}</div>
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


def _sidebar_controls(lang: str):
    with st.sidebar:
        st.markdown(
            f"""
            <div class="side-brand">
              <div class="brand-mark" aria-hidden="true">ر</div>
              <div>
                <div class="side-brand-name">{t(lang, "side_workspace")}</div>
                <span class="side-brand-sub">{t(lang, "controls")}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.radio(
            t(lang, "language"),
            options=list(LANG_OPTIONS),
            format_func=lambda key: t(lang, "lang_ar" if key == "ar" else "lang_en"),
            horizontal=True,
            key="lang",
        )
        st.radio(
            t(lang, "theme"),
            options=list(THEME_OPTIONS),
            format_func=lambda key: t(
                lang, "theme_light" if key == "light" else "theme_dark"
            ),
            horizontal=True,
            key="theme",
        )
        st.divider()
        model_name = st.selectbox(
            t(lang, "model"),
            options=list(MODEL_SHORT),
            format_func=lambda key: _model_label(lang, key),
            help=t(lang, "model_help"),
        )
        reading_order = st.radio(
            t(lang, "reading_order"),
            options=["ltr", "rtl"],
            format_func=lambda key: t(lang, key),
            horizontal=True,
            help=t(lang, "reading_help"),
        )
        st.markdown(
            f'<div class="side-label">{t(lang, "runtime")}</div>',
            unsafe_allow_html=True,
        )
        checkpoint = MODEL_FILES[model_name]
        if checkpoint.is_file():
            st.markdown(
                f"""
                <div class="side-status">
                  <span class="status-dot" aria-hidden="true"></span>
                  {t(lang, "checkpoint_ready", size=format_mb(checkpoint.stat().st_size))}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.error(t(lang, "checkpoint_missing"))
            st.code(
                "python -m src.training.train_cnn\n"
                "python -m src.training.train_resnet",
                language="bash",
            )
        st.caption(t(lang, "device", device=get_device("auto")))
        st.divider()
        st.markdown(
            f'<div class="side-label">{t(lang, "dataset")}</div>',
            unsafe_allow_html=True,
        )
        st.caption(t(lang, "dataset_value"))
        st.markdown(
            f'<div class="side-label">{t(lang, "pipeline")}</div>',
            unsafe_allow_html=True,
        )
        st.caption(t(lang, "pipeline_value"))
        st.divider()
        st.caption(t(lang, "tip"))
    return model_name, reading_order, checkpoint


def _empty_state(lang: str) -> None:
    _section(
        t(lang, "empty_kicker"),
        t(lang, "empty_title"),
        t(lang, "empty_copy"),
    )
    st.markdown(
        f"""
        <div class="step-grid">
          <article class="step-card">
            <div class="step-num">{t(lang, "step1_num")}</div>
            <h3>{t(lang, "step1_title")}</h3>
            <p>{t(lang, "step1_copy")}</p>
          </article>
          <article class="step-card">
            <div class="step-num">{t(lang, "step2_num")}</div>
            <h3>{t(lang, "step2_title")}</h3>
            <p>{t(lang, "step2_copy")}</p>
          </article>
          <article class="step-card">
            <div class="step-num">{t(lang, "step3_num")}</div>
            <h3>{t(lang, "step3_title")}</h3>
            <p>{t(lang, "step3_copy")}</p>
          </article>
        </div>
        <div class="flow-strip" aria-label="Recognition pipeline">
          <span class="flow-step">{t(lang, "flow_image")}</span><span class="flow-arrow">→</span>
          <span class="flow-step">{t(lang, "flow_preprocess")}</span><span class="flow-arrow">→</span>
          <span class="flow-step">{t(lang, "flow_segment")}</span><span class="flow-arrow">→</span>
          <span class="flow-step">{t(lang, "flow_order")}</span><span class="flow-arrow">→</span>
          <span class="flow-step">{t(lang, "flow_classify")}</span><span class="flow-arrow">→</span>
          <span class="flow-step">{t(lang, "flow_reconstruct")}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info(t(lang, "privacy_info"))


def main() -> None:
    # A widget can change the language/theme on this rerun; read the values set
    # by the sidebar on the previous run before rendering the page.
    lang = st.session_state.get("lang", LANG)
    theme = st.session_state.get("theme", THEME)
    inject_css(lang, theme)

    _topbar(lang)
    _hero(lang)
    model_name, reading_order, checkpoint = _sidebar_controls(lang)

    _section(
        t(lang, "input_kicker"),
        t(lang, "input_title"),
        t(lang, "input_copy"),
    )
    if not checkpoint.is_file():
        st.warning(t(lang, "no_checkpoint"))
    uploaded = st.file_uploader(
        t(lang, "uploader"),
        type=["png", "jpg", "jpeg"],
        help=t(lang, "uploader_help", size=CONFIG["app"]["max_upload_mb"]),
    )
    st.markdown(
        f"""
        <div class="upload-hint">
          <span>{t(lang, "hint_png")}</span>
          <span>{t(lang, "hint_line")}</span>
          <span>{t(lang, "hint_privacy")}</span>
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
            st.error(t(lang, "invalid_file"))
            return
    elif demos:
        with st.expander(t(lang, "demo_expander")):
            placeholder = t(lang, "demo_placeholder")
            demo_choice = st.selectbox(
                t(lang, "demo_label"),
                [placeholder] + [path.name for path in demos],
                label_visibility="collapsed",
            )
            if demo_choice != placeholder:
                selected = next(path for path in demos if path.name == demo_choice)
                image = cv2.imread(str(selected))
                source_name = demo_choice

    if image is None:
        _empty_state(lang)
        return

    if not checkpoint.is_file():
        st.info(t(lang, "recognition_disabled"))
        return

    try:
        with st.spinner(t(lang, "spinner")):
            pipeline = get_pipeline(model_name, reading_order)
            result = pipeline.recognize(image)
    except FileNotFoundError as exc:
        st.error(t(lang, "error_checkpoint", error=exc))
        return
    except NoDigitsDetected as exc:
        st.error(t(lang, "error_no_digits", error=exc))
        return
    except ImageLoadError as exc:
        st.error(t(lang, "error_image", error=exc))
        return
    except Exception as exc:  # noqa: BLE001 - surface any unexpected failure in UI
        st.exception(exc)
        return

    _section(
        t(lang, "output_kicker"),
        t(lang, "output_title"),
        t(lang, "output_copy"),
    )
    left, right = st.columns([0.92, 1.28], gap="large")
    with left:
        st.image(
            to_rgb(image),
            caption=t(lang, "input_caption", name=source_name),
            width="stretch",
        )
        st.caption(
            t(
                lang,
                "model_caption",
                model=MODEL_SHORT[model_name],
                device=get_device("auto"),
                ms=result.processing_time_ms,
            )
        )
    with right:
        render_number_card(result, lang)

    _section(
        t(lang, "sequence_kicker"),
        t(lang, "sequence_title"),
        t(lang, "sequence_copy"),
    )
    render_digit_cards(result, lang)

    _section(
        t(lang, "explain_kicker"),
        t(lang, "explain_title"),
        t(lang, "explain_copy"),
    )
    render_diagnostics(result, lang)

    with st.expander(t(lang, "model_details")):
        metadata = getattr(pipeline, "model_metadata", {})
        metrics = metadata.get("metrics", {})
        columns = st.columns(4)
        with columns[0]:
            st.metric(t(lang, "metric_model"), MODEL_SHORT[model_name])
        with columns[1]:
            st.metric(t(lang, "metric_checkpoint"), format_mb(checkpoint.stat().st_size))
        with columns[2]:
            st.metric(
                t(lang, "metric_val"),
                f"{metrics.get('val_accuracy', 0) * 100:.2f}%",
            )
        with columns[3]:
            st.metric(
                t(lang, "metric_e2e"),
                t(lang, "ms_value", ms=result.processing_time_ms),
            )
        st.caption(t(lang, "details_note1"))
        st.caption(t(lang, "details_note2"))

    st.markdown(
        f"""
        <div class="footer">
          <span>{t(lang, "footer_left")}</span>
          <span>{t(lang, "footer_right")}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()

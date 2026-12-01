"""Presentation-only rendering of recognition results.

No model, preprocessing, segmentation, or prediction logic lives here. The
functions receive the existing ``RecognitionResult`` and display it using the
application's visual system.
"""

from __future__ import annotations

import cv2
import numpy as np
import streamlit as st

from i18n import t
from src.pipeline import RecognitionResult, draw_result_overlay
from utils import png_data_uri


def render_number_card(result: RecognitionResult, lang: str = "en") -> None:
    """Large Arabic-Indic number, confidence ring, and run metadata."""
    pct = max(0.0, min(100.0, result.overall_confidence * 100.0))
    low = result.min_confidence < 0.60
    low_class = " low" if low else ""
    warnings = "".join(
        f'<div class="result-warning">{warning}</div>' for warning in result.warnings
    )
    count = len(result.digits)
    suffix = "" if count == 1 else "s"
    st.markdown(
        f"""
        <section class="result-card" role="status" aria-live="polite"
                 aria-label="{t(lang, 'recognized_sequence')}: {result.number}">
          <div>
            <div class="result-eyebrow">{t(lang, "recognized_sequence")}</div>
            <div class="arabic-number" lang="ar" dir="ltr">{result.number}</div>
            <div class="result-meta">
              <span class="confidence-pill{low_class}">
                {t(lang, "aggregate_confidence", pct=result.overall_confidence * 100)}
              </span>
              <span>{t(lang, "ms_value", ms=result.processing_time_ms)}</span>
              <span>·</span>
              <span>{t(lang, "digit_count", count=count, suffix=suffix)}</span>
              <span>·</span>
              <span>{t(lang, "order", order=result.reading_order.upper())}</span>
            </div>
            <div class="muted" style="color:#9fbcb1;margin-top:12px;font-size:.76rem">
              {t(lang, "ascii")} <code style="color:#e8ddbf">{result.ascii_number}</code>
              &nbsp;·&nbsp; {t(lang, "min_conf", pct=result.min_confidence * 100)}
            </div>
            {warnings}
          </div>
          <div class="confidence-ring" style="--pct:{pct:.1f}%"
               role="img"
               aria-label="{t(lang, 'aggregate_confidence', pct=pct)}">
            <div class="ring-label">
              <span class="ring-value">{pct:.0f}%</span>
              <span class="ring-caption">{t(lang, "confidence_tab")}</span>
            </div>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_digit_cards(
    result: RecognitionResult, lang: str = "en", per_row: int = 6
) -> None:
    """Render each crop, label, confidence, and top-3 alternatives.

    The responsive CSS grid chooses its own column count; ``per_row`` is kept
    for compatibility with older callers.
    """
    cards: list[str] = []
    for index, (digit, segment) in enumerate(
        zip(result.digits, result.segmentation.digits), start=1
    ):
        crop = np.clip(segment.normalized() * 255.0, 0, 255).astype(np.uint8)
        uri = png_data_uri(crop)
        pct = max(0.0, min(100.0, digit.confidence * 100.0))
        top3 = "".join(
            f"<li><b>{arabic}</b><span>{probability * 100:.2f}%</span></li>"
            for _, arabic, probability in digit.top_k(3)
        )
        # Keep each tile on ONE line. Indented multi-line HTML after a closed
        # article is interpreted by Markdown as an indented code block.
        cards.append(
            f'<article class="digit-tile">'
            f'<img src="{uri}" width="78" height="78" '
            f'alt="{t(lang, "digit_alt", index=index, arabic=digit.arabic, label=digit.label)}" />'
            f'<div class="digit-label" lang="ar">{digit.arabic}</div>'
            f'<div class="digit-caption">'
            f'{t(lang, "class_conf", label=digit.label, pct=pct)}</div>'
            f'<div class="confidence-bar" aria-hidden="true">'
            f'<span style="width:{pct:.1f}%"></span></div>'
            f'<details><summary>{t(lang, "top3")}</summary>'
            f'<ul class="top3">{top3}</ul></details>'
            f'</article>'
        )
    st.markdown(
        f'<div class="digit-grid">{"".join(cards)}</div>',
        unsafe_allow_html=True,
    )


def render_diagnostics(result: RecognitionResult, lang: str = "en") -> None:
    """Preprocessing, segmentation, and probability diagnostics in tabs."""
    page = result.segmentation.page
    original_tab, stage_tab, seg_tab, probabilities_tab = st.tabs(
        [
            t(lang, "input_tab"),
            t(lang, "preprocessing_tab"),
            t(lang, "segmentation_tab"),
            t(lang, "confidence_tab"),
        ]
    )
    with original_tab:
        st.image(
            cv2.cvtColor(page.original, cv2.COLOR_BGR2RGB),
            caption=t(lang, "original_caption"),
            width="stretch",
        )
        st.caption(t(lang, "original_note"))
    with stage_tab:
        columns = st.columns(4)
        with columns[0]:
            st.image(
                page.gray,
                caption=t(lang, "grayscale"),
                width="stretch",
                clamp=True,
            )
        with columns[1]:
            st.image(
                page.enhanced,
                caption=t(lang, "enhanced"),
                width="stretch",
                clamp=True,
            )
        with columns[2]:
            st.image(
                page.binary,
                caption=t(lang, "binary"),
                width="stretch",
                clamp=True,
            )
        with columns[3]:
            st.image(
                result.segmentation.digits[0].normalized(),
                caption=t(lang, "canonical"),
                width="stretch",
                clamp=True,
            )
        st.caption(t(lang, "preprocess_note"))
    with seg_tab:
        st.image(
            cv2.cvtColor(draw_result_overlay(result), cv2.COLOR_BGR2RGB),
            caption=t(lang, "seg_caption"),
            width="stretch",
        )
        st.caption(
            t(
                lang,
                "seg_note",
                candidates=result.segmentation.candidate_components,
                kept=result.segmentation.kept_components,
                merged=result.segmentation.merged_groups,
                splits=result.segmentation.touched_components_split,
                order=result.reading_order.upper(),
            )
        )
    with probabilities_tab:
        st.caption(t(lang, "confidence_note"))
        for index, digit in enumerate(result.digits):
            rows = "".join(
                f'<div class="prob-row">'
                f'<span class="prob-name">{i} {chr(0x660 + i)}</span>'
                f'<span class="prob-track" aria-hidden="true">'
                f'<span class="prob-fill" style="width:{probability * 100:.2f}%"></span>'
                f'</span>'
                f'<span class="prob-value">{probability * 100:.2f}%</span>'
                f'</div>'
                for i, probability in enumerate(digit.probabilities)
            )
            st.markdown(
                f'<div class="prob-card">'
                f'<div class="prob-title">{t(lang, "digit_row", index=index + 1)}'
                f'<span class="glyph" lang="ar">{digit.arabic}</span>'
                f'· {digit.confidence * 100:.1f}%</div>{rows}</div>',
                unsafe_allow_html=True,
            )

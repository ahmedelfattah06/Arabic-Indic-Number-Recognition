"""Presentation-only rendering of recognition results.

No model, preprocessing, segmentation, or prediction logic lives here. The
functions receive the existing ``RecognitionResult`` and display it using the
application's visual system.
"""

from __future__ import annotations

import cv2
import numpy as np
import streamlit as st

from src.pipeline import RecognitionResult, draw_result_overlay
from utils import png_data_uri


def render_number_card(result: RecognitionResult) -> None:
    """Large Arabic-Indic number, confidence ring, and run metadata."""
    pct = max(0.0, min(100.0, result.overall_confidence * 100.0))
    low = result.min_confidence < 0.60
    low_class = " low" if low else ""
    warnings = "".join(
        f'<div class="result-warning">{warning}</div>' for warning in result.warnings
    )
    st.markdown(
        f"""
        <section class="result-card" role="status" aria-live="polite"
                 aria-label="Recognition result: {result.number}">
          <div>
            <div class="result-eyebrow">Recognized sequence</div>
            <div class="arabic-number" lang="ar" dir="ltr">{result.number}</div>
            <div class="result-meta">
              <span class="confidence-pill{low_class}">
                {result.overall_confidence * 100:.1f}% aggregate confidence
              </span>
              <span>{result.processing_time_ms:.0f} ms</span>
              <span>·</span>
              <span>{len(result.digits)} digit{'s' if len(result.digits) != 1 else ''}</span>
              <span>·</span>
              <span>{result.reading_order.upper()} order</span>
            </div>
            <div class="muted" style="color:#9fbcb1;margin-top:12px;font-size:.76rem">
              ASCII: <code style="color:#e8ddbf">{result.ascii_number}</code>
              &nbsp;·&nbsp; minimum digit confidence:
              {result.min_confidence * 100:.1f}%
            </div>
            {warnings}
          </div>
          <div class="confidence-ring" style="--pct:{pct:.1f}%"
               role="img" aria-label="Aggregate confidence {pct:.1f} percent">
            <div class="ring-label">
              <span class="ring-value">{pct:.0f}%</span>
              <span class="ring-caption">Confidence</span>
            </div>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_digit_cards(result: RecognitionResult, per_row: int = 6) -> None:
    """Render each crop, label, confidence, and top-3 alternatives.

    ``per_row`` is accepted for backward compatibility; the new CSS grid is
    responsive and decides its own column count.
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
            f'alt="Detected digit {index}: Arabic-Indic {digit.arabic}, class {digit.label}" />'
            f'<div class="digit-label" lang="ar">{digit.arabic}</div>'
            f'<div class="digit-caption">class {digit.label} · {pct:.1f}%</div>'
            f'<div class="confidence-bar" aria-hidden="true">'
            f'<span style="width:{pct:.1f}%"></span></div>'
            f'<details><summary>Top 3 alternatives</summary>'
            f'<ul class="top3">{top3}</ul></details>'
            f'</article>'
        )
    st.markdown(
        f'<div class="digit-grid">{"".join(cards)}</div>',
        unsafe_allow_html=True,
    )


def render_diagnostics(result: RecognitionResult) -> None:
    """Preprocessing, segmentation, and probability diagnostics in tabs."""
    page = result.segmentation.page
    original_tab, stage_tab, seg_tab, probabilities_tab = st.tabs(
        ["Input", "Preprocessing", "Segmentation", "Confidence"]
    )
    with original_tab:
        st.image(
            cv2.cvtColor(page.original, cv2.COLOR_BGR2RGB),
            caption="Uploaded image, unmodified",
            width="stretch",
        )
        st.caption(
            "The pipeline never trains on uploaded data. This image is processed "
            "in memory only."
        )
    with stage_tab:
        columns = st.columns(4)
        with columns[0]:
            st.image(
                page.gray,
                caption="Grayscale",
                width="stretch",
                clamp=True,
            )
        with columns[1]:
            st.image(
                page.enhanced,
                caption="Ink-bright / illumination corrected",
                width="stretch",
                clamp=True,
            )
        with columns[2]:
            st.image(
                page.binary,
                caption="Otsu binary mask",
                width="stretch",
                clamp=True,
            )
        with columns[3]:
            st.image(
                result.segmentation.digits[0].normalized(),
                caption="First canonical 28×28 input",
                width="stretch",
                clamp=True,
            )
        st.caption(
            "Canonical contract: 28×28 grayscale, white ink on black, float [0,1]. "
            "The same crop representation is used by both models."
        )
    with seg_tab:
        st.image(
            cv2.cvtColor(draw_result_overlay(result), cv2.COLOR_BGR2RGB),
            caption="Detected boxes in reading order",
            width="stretch",
        )
        st.caption(
            f"Candidate contours: {result.segmentation.candidate_components} · "
            f"kept groups: {result.segmentation.kept_components} · "
            f"merged: {result.segmentation.merged_groups} · "
            f"touching splits: {result.segmentation.touched_components_split} · "
            f"reading order: {result.reading_order.upper()}"
        )
    with probabilities_tab:
        st.caption(
            "Softmax output for every detected crop. Hover or tap a bar to inspect "
            "the exact value."
        )
        for index, digit in enumerate(result.digits):
            st.markdown(
                f"**Digit {index + 1}** · <span lang='ar' style='font-size:1.3rem'>"
                f"{digit.arabic}</span> · {digit.confidence * 100:.1f}%",
                unsafe_allow_html=True,
            )
            probabilities = digit.probabilities
            st.bar_chart(
                {
                    "digit": [f"{i} {chr(0x660 + i)}" for i in range(10)],
                    "probability": probabilities.tolist(),
                },
                x="digit",
                y="probability",
                height=180,
                color="#0c6b57",
            )

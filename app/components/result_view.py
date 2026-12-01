"""Rendering of recognition results and diagnostic panels."""

from __future__ import annotations

import cv2
import numpy as np
import streamlit as st

from src.pipeline import RecognitionResult, draw_result_overlay


def render_number_card(result: RecognitionResult) -> None:
    """Large Arabic-Indic number plus aggregate confidence."""
    low = result.min_confidence < 0.60
    color = "#b45309" if low else "#0f766e"
    st.markdown(
        f"""
        <div class="number-card">
          <div class="eyebrow">Recognized number</div>
          <div class="arabic-number">{result.number}</div>
          <div style="margin-top:10px">
            <span class="confidence-pill" style="color:{color}">
              confidence {result.overall_confidence * 100:.1f}%
            </span>
            <span class="muted">&nbsp; {result.processing_time_ms:.0f} ms</span>
          </div>
          <div class="muted" style="margin-top:8px">
            ASCII sequence: <code>{result.ascii_number}</code> ·
            {len(result.digits)} digit(s) · order: {result.reading_order.upper()}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    for warning in result.warnings:
        st.warning(warning)


def render_digit_cards(result: RecognitionResult, per_row: int = 6) -> None:
    """Show crops, labels, and per-digit confidence in a responsive grid."""
    st.markdown("#### Digit-by-digit output")
    digits = result.digits
    segments = result.segmentation.digits
    for start in range(0, len(digits), per_row):
        columns = st.columns(per_row)
        for offset, column in enumerate(columns):
            index = start + offset
            if index >= len(digits):
                continue
            digit = digits[index]
            segment = segments[index]
            with column:
                st.image(
                    np.clip(segment.normalized() * 255, 0, 255).astype(np.uint8),
                    width=88,
                    clamp=True,
                )
                st.markdown(
                    f"<div style='text-align:center;font-size:1.5rem;font-weight:700'>"
                    f"{digit.arabic}</div>"
                    f"<div class='digit-caption'>class {digit.label} · "
                    f"{digit.confidence * 100:.1f}%</div>",
                    unsafe_allow_html=True,
                )
                st.progress(min(1.0, max(0.0, digit.confidence)))
                with st.expander("Top 3"):
                    for label, arabic, probability in digit.top_k(3):
                        st.write(f"{arabic} ({label}) · {probability * 100:.2f}%")


def render_diagnostics(result: RecognitionResult) -> None:
    """Preprocessing, segmentation, and probability diagnostics in tabs."""
    page = result.segmentation.page
    original_tab, stage_tab, seg_tab, probabilities_tab = st.tabs(
        ["Original", "Preprocessing", "Segmentation", "Probabilities"]
    )
    with original_tab:
        st.image(
            cv2.cvtColor(page.original, cv2.COLOR_BGR2RGB),
            caption="Uploaded image",
            use_container_width=True,
        )
    with stage_tab:
        columns = st.columns(4)
        with columns[0]:
            st.image(page.gray, caption="Grayscale", use_container_width=True, clamp=True)
        with columns[1]:
            st.image(
                page.enhanced,
                caption="Illumination-corrected / ink bright",
                use_container_width=True,
                clamp=True,
            )
        with columns[2]:
            st.image(page.binary, caption="Binary mask", use_container_width=True, clamp=True)
        with columns[3]:
            st.image(
                result.segmentation.digits[0].normalized(),
                caption="First model input (28×28)",
                use_container_width=True,
                clamp=True,
            )
    with seg_tab:
        st.image(
            cv2.cvtColor(draw_result_overlay(result), cv2.COLOR_BGR2RGB),
            caption="Detected digit boxes (in reading order)",
            use_container_width=True,
        )
        st.caption(
            f"Candidate contours: {result.segmentation.candidate_components} · "
            f"kept groups: {result.segmentation.kept_components} · "
            f"merged: {result.segmentation.merged_groups} · "
            f"touching splits: {result.segmentation.touched_components_split}"
        )
    with probabilities_tab:
        for index, digit in enumerate(result.digits):
            st.write(f"Digit {index + 1}: {digit.arabic}")
            probabilities = digit.probabilities
            st.bar_chart(
                {
                    "digit": [f"{i} {chr(0x660 + i)}" for i in range(10)],
                    "probability": probabilities.tolist(),
                },
                x="digit",
                y="probability",
                height=180,
            )

"""Streamlit-specific helpers kept separate from recognition logic."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def inject_css() -> None:
    st.markdown(
        """
        <style>
        :root {
          --ink: #14212b;
          --muted: #5e7180;
          --accent: #0f766e;
          --accent-soft: #e6f4f1;
          --line: #dbe5e8;
          --card: #ffffff;
        }
        .stApp { background: #f6f8f9; }
        .block-container { max-width: 1180px; padding-top: 1.4rem; }
        .hero {
          background: linear-gradient(120deg, #103b4a 0%, #0f766e 100%);
          color: #fff; border-radius: 18px; padding: 26px 30px;
          box-shadow: 0 12px 30px rgba(16, 59, 74, .18);
          margin-bottom: 18px;
        }
        .hero h1 { font-size: 2.0rem; margin: 0 0 4px 0; letter-spacing: -.5px; }
        .hero p { margin: 0; color: #d7ebe8; font-size: .98rem; }
        .eyebrow { text-transform: uppercase; letter-spacing: 1.8px;
          font-size: .7rem; font-weight: 700; color: #9ed8cf; margin-bottom: 8px; }
        .number-card {
          background: var(--card); border: 1px solid var(--line);
          border-radius: 16px; padding: 22px 24px; text-align: center;
          box-shadow: 0 8px 20px rgba(20, 33, 43, .06);
        }
        .arabic-number {
          direction: ltr; unicode-bidi: isolate; font-family: "Segoe UI", "Tahoma", "Arial", sans-serif;
          font-size: 3.2rem; line-height: 1.35; font-weight: 700; color: #103b4a;
          letter-spacing: .12em;
        }
        .confidence-pill {
          display: inline-block; background: var(--accent-soft); color: var(--accent);
          border-radius: 999px; padding: 5px 12px; font-weight: 600; font-size: .82rem;
        }
        .muted { color: var(--muted); font-size: .85rem; }
        .digit-caption { text-align: center; font-size: .78rem; color: var(--muted); }
        .stButton>button { border-radius: 10px; }
        div[data-testid="stFileUploader"] { background: #fff; padding: 10px;
          border-radius: 14px; border: 1px dashed var(--line); }
        div[data-testid="stMetricValue"] { color: #103b4a; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def decode_upload(uploaded_file) -> np.ndarray | None:
    """Decode an uploaded file safely; return None for empty/corrupt input."""
    if uploaded_file is None:
        return None
    raw = uploaded_file.read()
    if not raw:
        return None
    buffer = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


def to_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def format_seconds(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes = seconds / 60.0
    if minutes < 60:
        return f"{minutes:.1f} min"
    return f"{minutes / 60:.1f} h"


def format_mb(size_bytes: int | None) -> str:
    if not size_bytes:
        return "—"
    return f"{size_bytes / 1024**2:.1f} MB"

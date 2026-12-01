"""Streamlit-specific presentation helpers.

This module contains ONLY visual helpers and safe image decoding. It must not
change recognition logic, preprocessing, segmentation, or model behaviour.
"""

from __future__ import annotations

import base64
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def inject_css(lang: str = "en", theme: str = "light") -> None:
    """Inject the visual design system for the Streamlit application.

    The palette is warm paper + deep ink + burnished gold, with emerald as the
    single action colour. ``theme`` selects a complete light/dark variable set;
    ``lang`` flips the reading direction for Arabic. All selectors are
    presentation-only.
    """
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Noto+Naskh+Arabic:wght@500;600;700&display=swap');

        :root {
          color-scheme: light;
          --paper: #f3efe6;
          --paper-deep: #e9e2d5;
          --surface: #fffdf8;
          --surface-2: #faf6ed;
          --ink: #14211d;
          --ink-soft: #243832;
          --muted: #5f6d66;
          --line: #e1d9cb;
          --line-strong: #cfc4b2;
          --emerald: #0c6b57;
          --emerald-deep: #0a4a3f;
          --emerald-soft: #e4f1ec;
          --gold: #c79a4b;
          --gold-soft: #f4e7cc;
          --danger: #a84538;
          --danger-soft: #f8e7e2;
          --shadow-sm: 0 1px 2px rgba(20, 33, 29, .05), 0 8px 24px rgba(20, 33, 29, .05);
          --shadow-lg: 0 24px 60px rgba(20, 33, 29, .14);
          --radius: 18px;
          --radius-sm: 12px;
          --font-ui: "DM Sans", "Segoe UI Variable", "Segoe UI", system-ui, sans-serif;
          --font-ar: "Noto Naskh Arabic", "Segoe UI", "Tahoma", serif;
        }

        html, body, [class*="css"] { font-family: var(--font-ui); }
        html, body { background: var(--paper); }
        .stApp {
          color: var(--ink);
          background:
            radial-gradient(1100px 560px at 7% -12%, #e2eee8 0%, rgba(226,238,232,0) 58%),
            radial-gradient(900px 520px at 104% 0%, #f4e7cc 0%, rgba(244,231,204,0) 56%),
            var(--paper);
        }
        .block-container {
          max-width: 1220px;
          padding-top: 3.6rem;
          padding-bottom: 3rem;
        }
        #MainMenu, footer { visibility: hidden; }
        header[data-testid="stHeader"] { background: transparent; }
        [data-testid="stAppDeployButton"],
        [data-testid="stStatusWidget"],
        [data-testid="stToolbarActions"] { display: none !important; }
        [data-testid="stToolbar"] { background: transparent !important; }
        /* Keep the reopen control reachable after the sidebar is collapsed. */
        [data-testid="stExpandSidebarButton"] {
          display: flex !important; visibility: visible !important;
          opacity: 1 !important; z-index: 1000000;
          margin: 8px 0 0 12px;
          border: 1px solid var(--line) !important;
          border-radius: 10px !important;
          background: var(--surface) !important;
          color: var(--ink) !important;
          box-shadow: var(--shadow-sm);
        }
        [data-testid="stExpandSidebarButton"]:hover {
          border-color: var(--emerald) !important;
          background: var(--surface-2) !important;
        }
        [data-testid="stSidebarCollapseButton"] { visibility: visible !important; }
        [data-testid="stSidebarCollapseButton"] button {
          visibility: visible !important;
          color: #e8e1d4 !important;
          background: rgba(255,255,255,.06) !important;
          border: 1px solid rgba(255,255,255,.12) !important;
          border-radius: 9px !important;
        }

        ::selection { background: var(--gold-soft); color: var(--ink); }
        a { color: var(--emerald); text-underline-offset: 3px; }
        a:hover { color: var(--emerald-deep); }
        :focus-visible {
          outline: 3px solid rgba(199, 154, 75, .7);
          outline-offset: 3px;
          border-radius: 6px;
        }

        /* ---------- top brand bar ---------- */
        .topbar {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 18px;
          padding: 2px 2px 18px 2px;
        }
        .brand { display: flex; align-items: center; gap: 12px; min-width: 0; }
        .brand-mark {
          width: 42px; height: 42px; flex: 0 0 42px;
          display: grid; place-items: center;
          border-radius: 13px;
          background: linear-gradient(145deg, var(--ink) 0%, var(--emerald-deep) 100%);
          color: #f8f1e3;
          font-family: var(--font-ar); font-size: 1.45rem; font-weight: 700;
          box-shadow: inset 0 1px 0 rgba(255,255,255,.18), var(--shadow-sm);
        }
        .brand-name {
          font-size: 1.02rem; font-weight: 700; letter-spacing: -.01em;
          color: var(--ink); line-height: 1.1;
        }
        .brand-sub {
          display: block; font-size: .70rem; font-weight: 500;
          letter-spacing: .14em; text-transform: uppercase; color: var(--muted);
          margin-top: 3px;
        }
        .topbar-meta {
          display: inline-flex; align-items: center; gap: 8px;
          color: var(--muted); font-size: .78rem; white-space: nowrap;
          padding: 7px 12px; border: 1px solid var(--line);
          border-radius: 999px; background: rgba(255,253,248,.72);
          backdrop-filter: blur(8px);
        }
        .status-dot {
          width: 7px; height: 7px; border-radius: 50%;
          background: #1a9a76; box-shadow: 0 0 0 4px rgba(26,154,118,.12);
        }

        /* ---------- hero ---------- */
        .hero {
          position: relative; overflow: hidden;
          display: grid; grid-template-columns: minmax(0, 1.45fr) minmax(260px, .75fr);
          gap: 30px; align-items: center;
          padding: 40px 44px;
          border-radius: 26px;
          background:
            radial-gradient(700px 300px at 86% 8%, rgba(199,154,75,.22) 0%, rgba(199,154,75,0) 60%),
            linear-gradient(125deg, #0d211c 0%, #103a30 58%, #0a4a3f 100%);
          color: #fbf7ef;
          box-shadow: var(--shadow-lg);
          border: 1px solid rgba(199,154,75,.28);
        }
        .hero::after {
          content: "";
          position: absolute; inset: 0; pointer-events: none;
          background-image:
            linear-gradient(rgba(255,255,255,.045) 1px, transparent 1px),
            linear-gradient(90deg, rgba(255,255,255,.045) 1px, transparent 1px);
          background-size: 44px 44px;
          mask-image: linear-gradient(90deg, transparent 30%, #000 100%);
          opacity: .5;
        }
        .hero-copy { position: relative; z-index: 1; min-width: 0; }
        .hero-kicker {
          display: inline-flex; align-items: center; gap: 8px;
          font-size: .70rem; letter-spacing: .17em; text-transform: uppercase;
          color: #d7c28f; font-weight: 700; margin-bottom: 16px;
        }
        .hero-kicker::before {
          content: ""; width: 22px; height: 1px; background: var(--gold);
        }
        .hero h1 {
          margin: 0; font-size: clamp(2.0rem, 3.2vw, 3.15rem);
          line-height: 1.04; letter-spacing: -.045em; font-weight: 700;
          color: #fffaf0; text-wrap: balance;
        }
        .hero p {
          margin: 18px 0 0 0; max-width: 57ch;
          color: #c9d8d1; font-size: 1.0rem; line-height: 1.65;
        }
        .hero-badges { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 24px; }
        .hero-badge {
          font-size: .74rem; color: #e8ddbf;
          border: 1px solid rgba(232,221,191,.24);
          background: rgba(255,255,255,.055);
          border-radius: 999px; padding: 6px 11px;
        }
        .hero-art {
          position: relative; z-index: 1;
          display: grid; grid-template-columns: 1fr 1fr; gap: 10px;
          justify-self: end; width: min(100%, 260px);
        }
        .glyph-card {
          aspect-ratio: 1; display: grid; place-items: center;
          border-radius: 16px; border: 1px solid rgba(255,255,255,.16);
          background: linear-gradient(145deg, rgba(255,255,255,.10), rgba(255,255,255,.035));
          box-shadow: inset 0 1px 0 rgba(255,255,255,.16);
        }
        .glyph-card span {
          font-family: var(--font-ar); font-size: 2.25rem; color: #f7e9ca;
          line-height: 1; transform: translateY(2px);
        }
        .glyph-card:nth-child(2) { transform: translateY(14px); }
        .glyph-card:nth-child(3) { transform: translateY(-6px); }
        .hero-art-note {
          grid-column: 1 / -1; text-align: right; color: #9fbcb1;
          font-size: .66rem; letter-spacing: .14em; text-transform: uppercase;
          margin-top: 8px;
        }

        /* ---------- typography / sections ---------- */
        h1, h2, h3, h4 { color: var(--ink); letter-spacing: -.025em; }
        h2 { font-size: 1.45rem !important; }
        h3 { font-size: 1.10rem !important; }
        p, li { color: var(--ink-soft); line-height: 1.65; }
        .section-head { margin: 30px 0 14px 0; }
        .section-kicker {
          color: var(--emerald); font-size: .70rem; font-weight: 700;
          letter-spacing: .16em; text-transform: uppercase; margin-bottom: 6px;
        }
        .section-title {
          font-size: 1.28rem; font-weight: 700; color: var(--ink);
          letter-spacing: -.025em; margin: 0;
        }
        .section-copy { color: var(--muted); font-size: .90rem; margin-top: 5px; }
        .muted { color: var(--muted); font-size: .84rem; }

        /* ---------- upload ---------- */
        .upload-panel {
          background: rgba(255,253,248,.72);
          border: 1px solid var(--line);
          border-radius: var(--radius);
          padding: 20px 22px 16px 22px;
          box-shadow: var(--shadow-sm);
        }
        div[data-testid="stFileUploader"] { background: transparent; }
        [data-testid="stFileUploaderDropzone"] {
          background: var(--surface-2);
          border: 1.5px dashed var(--line-strong);
          border-radius: 15px;
          padding: 14px 16px;
          transition: border-color .18s ease, background-color .18s ease;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
          border-color: var(--emerald);
          background: #f6f2e7;
        }
        [data-testid="stFileUploaderDropzone"] button {
          background: var(--emerald) !important;
          color: #fff !important;
          border: 0 !important;
          border-radius: 10px !important;
          font-weight: 600 !important;
        }
        [data-testid="stFileUploaderDropzone"] button:hover {
          background: var(--emerald-deep) !important;
        }
        div[data-testid="stFileUploaderDropzoneInstructions"] div {
          color: var(--ink-soft) !important;
        }
        .upload-hint {
          display: flex; flex-wrap: wrap; gap: 14px;
          color: var(--muted); font-size: .76rem; margin: 6px 2px 0 2px;
        }

        /* ---------- empty state ---------- */
        .step-grid {
          display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 14px; margin-top: 6px;
        }
        .step-card {
          background: rgba(255,253,248,.80);
          border: 1px solid var(--line);
          border-radius: var(--radius);
          padding: 20px;
          box-shadow: var(--shadow-sm);
        }
        .step-num {
          font-family: var(--font-ui); color: var(--gold);
          font-size: .70rem; font-weight: 700; letter-spacing: .14em;
        }
        .step-card h3 { margin: 9px 0 7px 0; font-size: .98rem; letter-spacing: -.015em; }
        .step-card p { margin: 0; color: var(--muted); font-size: .83rem; line-height: 1.55; }
        .flow-strip {
          display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
          background: rgba(255,253,248,.62);
          border: 1px solid var(--line);
          border-radius: 14px; padding: 13px 16px; margin-top: 18px;
        }
        .flow-step { color: var(--ink-soft); font-size: .78rem; font-weight: 600; }
        .flow-arrow { color: var(--gold); font-size: .9rem; }

        /* ---------- result card ---------- */
        .result-card {
          position: relative; overflow: hidden;
          border-radius: 22px;
          padding: 30px 32px;
          min-height: 100%;
          background:
            radial-gradient(520px 220px at 100% 0%, rgba(199,154,75,.23) 0%, transparent 65%),
            linear-gradient(135deg, #0d211c 0%, #103b30 62%, #0a4a3f 100%);
          color: #fbf7ef;
          border: 1px solid rgba(199,154,75,.35);
          box-shadow: var(--shadow-lg);
          display: grid; grid-template-columns: minmax(0, 1fr) auto;
          gap: 22px; align-items: center;
        }
        .result-card::after {
          content: ""; position: absolute; width: 220px; height: 220px;
          right: -90px; bottom: -120px; border-radius: 50%;
          background: radial-gradient(circle, rgba(199,154,75,.16), transparent 68%);
        }
        .result-eyebrow {
          color: #d6bd8a; font-size: .68rem; font-weight: 700;
          letter-spacing: .18em; text-transform: uppercase;
        }
        .arabic-number {
          direction: ltr; unicode-bidi: isolate;
          font-family: var(--font-ar);
          font-size: clamp(2.9rem, 6vw, 4.7rem);
          line-height: 1.25; font-weight: 700; color: #fff7e5;
          letter-spacing: .10em; margin: 8px 0 10px 0;
          overflow-wrap: anywhere; font-variant-numeric: tabular-nums;
        }
        .result-meta {
          display: flex; flex-wrap: wrap; gap: 8px 10px; align-items: center;
          color: #a9c4ba; font-size: .78rem;
        }
        .confidence-pill {
          display: inline-flex; align-items: center; gap: 6px;
          background: rgba(255,255,255,.08);
          border: 1px solid rgba(255,255,255,.16);
          color: #f0ddb5; border-radius: 999px;
          padding: 5px 11px; font-weight: 600; font-size: .76rem;
          font-variant-numeric: tabular-nums;
        }
        .confidence-pill.low {
          color: #ffd8cb; border-color: rgba(255,148,122,.35);
          background: rgba(168,69,56,.24);
        }
        .confidence-ring {
          --pct: 92;
          width: 110px; height: 110px; border-radius: 50%;
          display: grid; place-items: center; position: relative;
          background: conic-gradient(var(--gold) var(--pct), rgba(255,255,255,.11) 0);
        }
        .confidence-ring::before {
          content: ""; position: absolute; inset: 8px; border-radius: 50%;
          background: #0c2b23;
          box-shadow: inset 0 0 0 1px rgba(255,255,255,.08);
        }
        .ring-label {
          position: relative; z-index: 1; text-align: center; line-height: 1.1;
        }
        .ring-value {
          display: block; font-size: 1.35rem; font-weight: 700; color: #fff7e5;
          font-variant-numeric: tabular-nums; letter-spacing: -.03em;
        }
        .ring-caption {
          display: block; font-size: .58rem; letter-spacing: .13em;
          text-transform: uppercase; color: #a7c0b6; margin-top: 3px;
        }
        .result-warning {
          grid-column: 1 / -1; margin-top: 4px; padding: 10px 12px;
          border-radius: 10px; background: rgba(168,69,56,.18);
          border: 1px solid rgba(255,148,122,.25);
          color: #ffd8cb; font-size: .80rem; line-height: 1.5;
        }

        /* ---------- digit tiles ---------- */
        .digit-grid {
          display: grid; grid-template-columns: repeat(auto-fit, minmax(132px, 1fr));
          gap: 12px;
        }
        .digit-tile {
          background: rgba(255,253,248,.86);
          border: 1px solid var(--line);
          border-radius: 15px; padding: 14px 12px 12px 12px;
          text-align: center; box-shadow: var(--shadow-sm);
          min-width: 0;
        }
        .digit-tile img {
          width: 78px; height: 78px; object-fit: contain;
          background: #0b1713; border-radius: 11px; padding: 6px;
          border: 1px solid rgba(20,33,29,.18);
        }
        .digit-label {
          font-family: var(--font-ar); font-size: 1.65rem;
          font-weight: 700; color: var(--ink); line-height: 1.2;
          margin-top: 9px;
        }
        .digit-caption {
          color: var(--muted); font-size: .72rem; margin-top: 1px;
          font-variant-numeric: tabular-nums;
        }
        .confidence-bar {
          height: 4px; border-radius: 99px; background: var(--paper-deep);
          margin: 9px 0 2px 0; overflow: hidden;
        }
        .confidence-bar > span {
          display: block; height: 100%; border-radius: 99px;
          background: linear-gradient(90deg, var(--emerald), #2f9f80);
        }
        .digit-tile details { margin-top: 6px; text-align: left; }
        .digit-tile summary {
          cursor: pointer; color: var(--muted); font-size: .68rem;
          list-style: none; padding: 3px 0;
        }
        .digit-tile summary::-webkit-details-marker { display: none; }
        .digit-tile summary::after { content: " +"; color: var(--gold); }
        .digit-tile details[open] summary::after { content: " −"; }
        .top3 { margin: 4px 0 0 0; padding: 0; list-style: none; }
        .top3 li {
          display: flex; justify-content: space-between; gap: 8px;
          color: var(--muted); font-size: .68rem; padding: 2px 0;
          font-variant-numeric: tabular-nums;
        }
        .top3 b { color: var(--ink-soft); font-weight: 600; }

        .prob-card {
          background: var(--surface); border: 1px solid var(--line);
          border-radius: 14px; padding: 15px 16px; margin: 10px 0;
        }
        .prob-title {
          color: var(--ink); font-size: .84rem; font-weight: 600;
          margin-bottom: 9px; font-variant-numeric: tabular-nums;
        }
        .prob-title .glyph {
          font-family: var(--font-ar); font-size: 1.25rem;
          margin: 0 4px; color: var(--emerald);
        }
        .prob-row {
          display: grid; grid-template-columns: 54px minmax(0, 1fr) 58px;
          gap: 9px; align-items: center; margin: 4px 0;
          font-variant-numeric: tabular-nums;
        }
        .prob-name { color: var(--muted); font-size: .70rem; white-space: nowrap; }
        .prob-track {
          height: 7px; border-radius: 99px; overflow: hidden;
          background: var(--paper-deep);
        }
        .prob-fill {
          display: block; height: 100%; border-radius: 99px;
          background: linear-gradient(90deg, var(--emerald), #55c5a5);
        }
        .prob-value {
          color: var(--ink-soft); font-size: .70rem; text-align: right;
        }

        /* ---------- panels, tabs, metrics ---------- */
        .panel {
          background: rgba(255,253,248,.76);
          border: 1px solid var(--line);
          border-radius: var(--radius);
          padding: 18px 20px;
          box-shadow: var(--shadow-sm);
        }
        div[data-testid="stTabs"] [data-baseweb="tab-list"] {
          gap: 4px; border-bottom: 1px solid var(--line);
        }
        div[data-testid="stTabs"] [data-baseweb="tab"] {
          height: auto; padding: 10px 14px; border-radius: 10px 10px 0 0;
          color: var(--muted); font-size: .84rem; font-weight: 600;
        }
        div[data-testid="stTabs"] [aria-selected="true"] {
          color: var(--emerald); background: rgba(12,107,87,.07);
        }
        div[data-testid="stImage"] img { border-radius: 12px; }
        div[data-testid="stMetric"] {
          background: var(--surface); border: 1px solid var(--line);
          border-radius: 14px; padding: 12px 14px; box-shadow: var(--shadow-sm);
        }
        div[data-testid="stMetricValue"] {
          color: var(--ink); font-variant-numeric: tabular-nums;
        }
        div[data-testid="stExpander"] {
          background: rgba(255,253,248,.66);
          border: 1px solid var(--line); border-radius: 14px;
        }
        .stAlert { border-radius: 12px; }
        div[data-testid="stCaptionContainer"], .stCaption { color: var(--muted); }
        hr { border-color: var(--line) !important; }

        /* ---------- sidebar ---------- */
        div[data-testid="stSidebar"] {
          background:
            radial-gradient(420px 260px at 100% 0%, rgba(199,154,75,.15), transparent 62%),
            linear-gradient(180deg, #0d211c 0%, #0a1d19 100%);
          border-right: 1px solid rgba(199,154,75,.18);
        }
        div[data-testid="stSidebar"] > div { padding-top: 3.6rem; }
        div[data-testid="stSidebar"] h2,
        div[data-testid="stSidebar"] h3,
        div[data-testid="stSidebar"] p,
        div[data-testid="stSidebar"] label,
        div[data-testid="stSidebar"] span { color: #e8e1d4 !important; }
        div[data-testid="stSidebar"] .stCaption,
        div[data-testid="stSidebar"] div[data-testid="stCaptionContainer"] { color: #92a99f !important; }
        div[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.12) !important; }
        div[data-testid="stSidebar"] div[data-baseweb="select"] > div {
          background: rgba(255,255,255,.07) !important;
          border-color: rgba(255,255,255,.15) !important;
          color: #fff8e9 !important;
          border-radius: 10px !important;
        }
        div[data-testid="stSidebar"] div[data-baseweb="select"] svg { fill: #cbbf9f; }
        div[data-testid="stSidebar"] [role="radiogroup"] label {
          background: rgba(255,255,255,.045);
          border: 1px solid rgba(255,255,255,.10);
          border-radius: 10px; padding: 8px 10px; margin-bottom: 6px;
        }
        div[data-testid="stSidebar"] [role="radiogroup"] label:hover {
          background: rgba(255,255,255,.08);
          border-color: rgba(199,154,75,.4);
        }
        div[data-testid="stSidebar"] .stAlert {
          background: rgba(255,255,255,.06) !important;
          border: 1px solid rgba(255,255,255,.13) !important;
        }
        .side-brand {
          display: flex; align-items: center; gap: 10px;
          padding: 4px 0 2px 0; margin-bottom: 14px;
        }
        .side-brand .brand-mark { width: 36px; height: 36px; flex-basis: 36px; font-size: 1.2rem; }
        .side-brand-name {
          color: #fff8e9; font-size: .94rem; font-weight: 700; line-height: 1.1;
        }
        .side-brand-sub {
          display: block; color: #93ab9f; font-size: .62rem;
          letter-spacing: .15em; text-transform: uppercase; margin-top: 3px;
        }
        .side-status {
          display: flex; align-items: center; gap: 8px;
          border: 1px solid rgba(255,255,255,.12);
          background: rgba(255,255,255,.045);
          border-radius: 11px; padding: 9px 11px;
          color: #d9e4dc; font-size: .74rem; margin: 4px 0 12px 0;
        }
        .side-label {
          color: #cbbf9f !important; font-size: .64rem;
          letter-spacing: .15em; text-transform: uppercase; font-weight: 700;
          margin: 14px 0 6px 0;
        }

        /* ---------- footer ---------- */
        .footer {
          margin-top: 42px; padding-top: 16px;
          border-top: 1px solid var(--line);
          display: flex; flex-wrap: wrap; justify-content: space-between;
          gap: 10px; color: var(--muted); font-size: .72rem;
        }
        .footer b { color: var(--ink-soft); font-weight: 600; }

        @media (max-width: 860px) {
          .hero { grid-template-columns: 1fr; padding: 30px 24px; }
          .hero-art { display: none; }
          .step-grid { grid-template-columns: 1fr; }
          .result-card { grid-template-columns: 1fr; }
          .confidence-ring { display: none; }
          .topbar-meta { display: none; }
          .block-container { padding-left: .9rem; padding-right: .9rem; }
        }
        @media (prefers-reduced-motion: reduce) {
          *, *::before, *::after {
            animation-duration: .001ms !important;
            animation-iteration-count: 1 !important;
            transition-duration: .001ms !important;
          }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if theme == "dark":
        st.markdown(
            """
            <style>
            :root {
              color-scheme: dark;
              --paper: #0a1512;
              --paper-deep: #1a2b24;
              --surface: #12211c;
              --surface-2: #0e1b17;
              --ink: #f2ede3;
              --ink-soft: #d3ddd7;
              --muted: #a2b4ab;
              --line: #2a4037;
              --line-strong: #3c574b;
              --emerald: #5ac9aa;
              --emerald-deep: #0c6b57;
              --emerald-soft: #17362d;
              --gold: #d8b56f;
              --gold-soft: #3b2f1d;
              --danger: #ff9a83;
              --danger-soft: #3a211e;
              --shadow-sm: 0 1px 2px rgba(0,0,0,.25), 0 10px 28px rgba(0,0,0,.18);
              --shadow-lg: 0 28px 70px rgba(0,0,0,.45);
            }
            html, body { background: var(--paper); color: var(--ink); }
            .stApp {
              color: var(--ink);
              background:
                radial-gradient(1100px 560px at 7% -12%, #123027 0%, rgba(18,48,39,0) 58%),
                radial-gradient(900px 520px at 104% 0%, #3b2f1d 0%, rgba(59,47,29,0) 56%),
                var(--paper);
            }
            .brand-name, .section-title, .step-card h3, .digit-label, .footer b,
            h1, h2, h3, h4, label,
            div[data-testid="stWidgetLabel"] label { color: var(--ink) !important; }
            .brand-sub, .topbar-meta, .section-copy, .step-card p, .digit-caption,
            .muted, .upload-hint, .footer, .stCaption,
            div[data-testid="stCaptionContainer"] { color: var(--muted) !important; }
            div[data-testid="stAppViewContainer"] p,
            div[data-testid="stAppViewContainer"] li,
            .stMarkdown p, .stMarkdown li { color: var(--ink-soft); }
            .topbar-meta { background: rgba(18,33,28,.78); border-color: var(--line); }
            .upload-panel { background: rgba(18,33,28,.72); border-color: var(--line); }
            .step-card, .flow-strip, .digit-tile, .panel, .prob-card,
            div[data-testid="stMetric"], div[data-testid="stExpander"] {
              background: rgba(18,33,28,.82);
              border-color: var(--line);
            }
            .flow-step { color: var(--ink-soft); }
            .digit-label { color: var(--ink); }
            .confidence-bar { background: var(--paper-deep); }
            [data-testid="stFileUploaderDropzone"] {
              background: var(--surface-2) !important;
              border-color: var(--line-strong) !important;
            }
            div[data-testid="stFileUploaderDropzoneInstructions"] div {
              color: var(--ink-soft) !important;
            }
            [data-testid="stFileUploaderDropzone"] button {
              background: var(--emerald) !important; color: #08201a !important;
            }
            div[data-testid="stTabs"] [data-baseweb="tab"] {
              color: var(--muted); background: transparent;
            }
            div[data-testid="stTabs"] [aria-selected="true"] {
              color: #8ee1c8; background: rgba(90,201,170,.10);
            }
            div[data-testid="stMetricLabel"] { color: var(--muted) !important; }
            div[data-testid="stMetricValue"] { color: var(--ink) !important; }
            div[data-testid="stExpander"] summary { color: var(--ink); }
            .stAlert { background: var(--surface-2) !important; color: var(--ink) !important; }
            .stAlert p { color: var(--ink) !important; }
            code, pre { background: #0d1a16 !important; color: #f0e5cf !important; }
            hr { border-color: var(--line) !important; }
            [data-testid="stExpandSidebarButton"] {
              background: var(--surface) !important;
              color: var(--ink) !important;
              border-color: var(--line) !important;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )

    if lang == "ar":
        st.markdown(
            """
            <style>
            .stApp, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {
              direction: rtl;
            }
            .topbar, .hero, .section-head, .step-card, .footer,
            .upload-hint { text-align: right; }
            .hero-copy { text-align: right; }
            .hero-art { direction: ltr; }
            .flow-strip { direction: rtl; }
            .flow-arrow { display: inline-block; transform: scaleX(-1); }
            .arabic-number, code, pre, .confidence-ring,
            .digit-tile img { direction: ltr; }
            .digit-tile { text-align: center; }
            [data-testid="stFileUploaderDropzone"] { text-align: right; }
            /* Streamlit's internal uploader copy is English-only. In Arabic mode
               hide that copy and keep a clearly labelled Arabic action button. */
            [data-testid="stFileUploaderDropzoneInstructions"] { display: none; }
            [data-testid="stFileUploaderDropzone"] button p { display: none; }
            [data-testid="stFileUploaderDropzone"] button { direction: rtl; }
            [data-testid="stFileUploaderDropzone"] button::after {
              content: "اختر ملفًا"; font-family: var(--font-ui);
              font-weight: 600; font-size: .86rem;
            }
            div[data-testid="stTabs"] [data-baseweb="tab-list"] { direction: rtl; }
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


def png_data_uri(image: np.ndarray) -> str:
    """Encode a uint8 grayscale/RGB image as a data URI for styled HTML tiles."""
    array = np.clip(image, 0, 255).astype(np.uint8)
    ok, encoded = cv2.imencode(".png", array)
    if not ok:
        return ""
    payload = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/png;base64,{payload}"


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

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

    Palette: warm paper + deep ink + burnished gold, with the original green
    family (deep forest surfaces, emerald as the single action colour). Every colour is a design token: ``theme="dark"`` only redefines
    the tokens, so no component needs a dark-specific rule. ``lang="ar"`` flips
    the reading direction and removes letter-spacing (tracking breaks Arabic
    letter joining). Selectors are presentation-only.
    """
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        :root {
          color-scheme: light;
          /* neutrals: warm paper + deep ink (unchanged greens) */
          --bg: #f2f5f1;
          --glow-1: #dcebe4;
          --glow-2: #f1e8d2;
          --surface: #ffffff;
          --surface-2: #f6f9f6;
          --surface-glass: rgba(255, 255, 255, .86);
          --track: #e2e9e3;
          --ink: #0f1f1a;
          --ink-soft: #2a3d36;
          --muted: #566860;
          --line: #dde5de;
          --line-strong: #c5d1c8;
          /* green family: emerald is the single action colour */
          --accent: #0c6b57;
          --accent-deep: #0a4a3f;
          --accent-soft: #e4f1ec;
          --accent-bright: #55c5a5;
          --on-accent: #ffffff;
          --gold: #c79a4b;
          --gold-ink: #8c6420;
          /* deep green surfaces (hero, result card, sidebar, brand mark) */
          --navy-1: #0d211c;
          --navy-2: #103a30;
          --navy-3: #0a4a3f;
          --on-navy: #fbf7ef;
          --on-navy-soft: #c9d8d1;
          --on-navy-muted: #a9c4ba;
          --on-navy-kicker: #d7c28f;
          /* semantic */
          --ok: #1a9a76;
          --warn: #b45309;
          --warn-soft: #fef3c7;
          --danger: #a84538;
          --danger-soft: #f8e7e2;
          --shadow-sm: 0 1px 2px rgba(13, 33, 28, .05), 0 10px 28px rgba(13, 33, 28, .06);
          --shadow-lg: 0 28px 64px rgba(13, 33, 28, .20);
          --radius: 16px;
          --radius-sm: 11px;
          --font-main: var(--font-ui);
          --font-ui: "Plus Jakarta Sans", "IBM Plex Sans Arabic", "Segoe UI Variable", "Segoe UI", system-ui, sans-serif;
          --font-ar: "IBM Plex Sans Arabic", "Plus Jakarta Sans", "Segoe UI", Tahoma, sans-serif;
        }

        html, body, [class*="css"] { font-family: var(--font-main); }
        [data-testid="stMarkdownContainer"], [data-testid="stTab"], h1, h2, h3, h4, h5, h6,
        .hero h1, .section-head .section-title, .step-card h3 { font-family: var(--font-main) !important; }
        html, body { background: var(--bg); }
        .stApp {
          color: var(--ink);
          background:
            radial-gradient(1000px 520px at 6% -10%, var(--glow-1) 0%, transparent 60%),
            radial-gradient(900px 480px at 104% 0%, var(--glow-2) 0%, transparent 58%),
            var(--bg);
        }
        .block-container { max-width: 1220px; padding-top: 3.6rem; padding-bottom: 3rem; }
        #MainMenu, footer { visibility: hidden; }
        header[data-testid="stHeader"] { background: transparent; }
        [data-testid="stAppDeployButton"],
        [data-testid="stStatusWidget"],
        [data-testid="stToolbarActions"] { display: none !important; }
        [data-testid="stToolbar"] { background: transparent !important; }

        /* Keep the sidebar controls reachable after it is collapsed. */
        [data-testid="stExpandSidebarButton"] {
          display: flex !important; visibility: visible !important;
          opacity: 1 !important; z-index: 1000000; margin: 8px 0 0 12px;
          border: 1px solid var(--line) !important; border-radius: 10px !important;
          background: var(--surface) !important; color: var(--ink) !important;
          box-shadow: var(--shadow-sm);
        }
        [data-testid="stExpandSidebarButton"]:hover { border-color: var(--accent) !important; }
        [data-testid="stSidebarCollapseButton"] { visibility: visible !important; }
        [data-testid="stSidebarCollapseButton"] button {
          visibility: visible !important; color: #e8e1d4 !important;
          background: rgba(255,255,255,.06) !important;
          border: 1px solid rgba(255,255,255,.12) !important; border-radius: 9px !important;
        }

        ::selection { background: var(--glow-2); color: var(--ink); }
        a { color: var(--accent); text-underline-offset: 3px; }
        a:hover { color: var(--accent-deep); }
        :focus-visible {
          outline: 3px solid color-mix(in srgb, var(--accent) 55%, transparent);
          outline-offset: 3px; border-radius: 6px;
        }

        /* ---------- top brand bar ---------- */
        .topbar {
          display: flex; align-items: center; justify-content: space-between;
          gap: 18px; padding: 2px 2px 18px 2px;
        }
        .brand { display: flex; align-items: center; gap: 12px; min-width: 0; }
        .brand-mark {
          width: 42px; height: 42px; flex: 0 0 42px; display: grid; place-items: center;
          border-radius: 12px;
          background: linear-gradient(145deg, var(--navy-1) 0%, var(--navy-3) 100%);
          color: #f8f1e3;
          font-family: var(--font-ar); font-size: 1.35rem; font-weight: 700;
          box-shadow: inset 0 1px 0 rgba(255,255,255,.18), var(--shadow-sm);
        }
        .brand-name { font-size: 1.02rem; font-weight: 700; letter-spacing: -.01em; color: var(--ink); line-height: 1.1; }
        .brand-sub {
          display: block; font-size: .70rem; font-weight: 500; letter-spacing: .14em;
          text-transform: uppercase; color: var(--muted); margin-top: 3px;
        }
        .topbar-meta {
          display: inline-flex; align-items: center; gap: 8px; color: var(--muted);
          font-size: .78rem; white-space: nowrap; padding: 7px 12px;
          border: 1px solid var(--line); border-radius: 999px;
          background: var(--surface-glass); backdrop-filter: blur(8px);
        }
        .status-dot {
          width: 7px; height: 7px; border-radius: 50%; background: var(--ok);
          box-shadow: 0 0 0 4px color-mix(in srgb, var(--ok) 18%, transparent);
        }

        /* ---------- hero ---------- */
        .hero {
          position: relative; overflow: hidden; display: grid;
          grid-template-columns: minmax(0, 1.45fr) minmax(260px, .75fr);
          gap: 30px; align-items: center; padding: 40px 44px; border-radius: 24px;
          background:
            radial-gradient(700px 300px at 86% 8%, rgba(199,154,75,.22) 0%, transparent 60%),
            linear-gradient(125deg, var(--navy-1) 0%, var(--navy-2) 60%, var(--navy-3) 100%);
          color: var(--on-navy);
          box-shadow: var(--shadow-lg);
          border: 1px solid rgba(199,154,75,.28);
        }
        .hero::after {
          content: ""; position: absolute; inset: 0; pointer-events: none;
          background-image:
            linear-gradient(rgba(255,255,255,.05) 1px, transparent 1px),
            linear-gradient(90deg, rgba(255,255,255,.05) 1px, transparent 1px);
          background-size: 44px 44px;
          mask-image: linear-gradient(90deg, transparent 30%, #000 100%);
          opacity: .45;
        }
        .hero-copy { position: relative; z-index: 1; min-width: 0; }
        .hero-kicker {
          display: inline-flex; align-items: center; gap: 8px; font-size: .70rem;
          letter-spacing: .17em; text-transform: uppercase; font-weight: 700;
          color: var(--on-navy-kicker); margin-bottom: 16px;
        }
        .hero-kicker::before { content: ""; width: 22px; height: 1px; background: var(--on-navy-kicker); }
        .hero h1 {
          margin: 0; font-size: clamp(2.0rem, 3.2vw, 3.1rem); line-height: 1.08;
          letter-spacing: -.035em; font-weight: 800; color: #fffaf0; text-wrap: balance;
        }
        .hero p { margin: 18px 0 0 0; max-width: 57ch; color: var(--on-navy-soft); font-size: 1rem; line-height: 1.65; }
        .hero-badges { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 24px; }
        .hero-badge {
          font-size: .74rem; color: var(--on-navy-soft);
          border: 1px solid rgba(255,255,255,.18); background: rgba(255,255,255,.06);
          border-radius: 999px; padding: 6px 11px;
        }
        .hero-art {
          position: relative; z-index: 1; display: grid; grid-template-columns: 1fr 1fr;
          gap: 10px; justify-self: end; width: min(100%, 260px);
        }
        .glyph-card {
          aspect-ratio: 1; display: grid; place-items: center; border-radius: 16px;
          border: 1px solid rgba(255,255,255,.16);
          background: linear-gradient(145deg, rgba(255,255,255,.11), rgba(255,255,255,.04));
          box-shadow: inset 0 1px 0 rgba(255,255,255,.16);
        }
        .glyph-card span { font-family: var(--font-ar); font-weight: 700; font-size: 2.4rem; color: #f7e9ca; line-height: 1; transform: translateY(-3px); }
        .glyph-card:nth-child(even) { transform: translateY(18px); }
        .hero-art-note {
          grid-column: 1 / -1; text-align: end; color: var(--on-navy-muted);
          font-size: .66rem; letter-spacing: .14em; text-transform: uppercase; margin-top: 26px;
        }

        /* ---------- typography / sections ---------- */
        h1, h2, h3, h4 { color: var(--ink); letter-spacing: -.02em; }
        h2 { font-size: 1.45rem !important; }
        h3 { font-size: 1.10rem !important; }
        p, li { color: var(--ink-soft); line-height: 1.65; }
        .section-head { margin: 36px 0 16px 0; }
        .section-kicker {
          color: var(--accent); font-size: .70rem; font-weight: 700;
          letter-spacing: .16em; text-transform: uppercase; margin-bottom: 6px;
        }
        .section-head .section-title { font-size: 1.32rem !important; font-weight: 700; color: var(--ink); letter-spacing: -.02em; margin: 0 !important; padding: 0 !important; line-height: 1.3; }
        .section-copy { color: var(--muted); font-size: .92rem; margin-top: 6px; max-width: 70ch; }
        .muted { color: var(--muted); font-size: .84rem; }

        /* ---------- Streamlit widgets (token-driven for both themes) ---------- */
        label, [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p { color: var(--ink-soft) !important; }
        div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {
          background: var(--surface) !important; color: var(--ink) !important;
          border: 1px solid var(--line-strong) !important; border-radius: 10px !important;
        }
        div[data-baseweb="select"] svg { fill: var(--muted); }
        [data-testid="stSelectbox"] .react-aria-ComboBox > div {
          background: var(--surface) !important; color: var(--ink) !important;
          border: 1px solid var(--line-strong) !important; border-radius: 10px !important;
        }
        [data-testid="stSelectbox"] input { color: var(--ink) !important; -webkit-text-fill-color: var(--ink) !important; }
        [data-testid="stSelectbox"] svg { fill: var(--muted) !important; }
        .react-aria-Popover, [data-testid="stSelectboxVirtualDropdown"] {
          background: var(--surface) !important; color: var(--ink) !important;
          border: 1px solid var(--line-strong) !important; border-radius: 12px !important;
          box-shadow: var(--shadow-lg) !important;
        }
        [data-testid="stSelectboxVirtualDropdown"] [role="option"],
        [data-testid="stSelectboxVirtualDropdown"] [role="option"] * { color: var(--ink) !important; }
        [data-testid="stSelectboxVirtualDropdown"] [data-item-hl] { border-radius: 8px; }
        [data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover [data-item-hl],
        [data-testid="stSelectboxVirtualDropdown"] [role="option"][data-focused] [data-item-hl],
        [data-testid="stSelectboxVirtualDropdown"] [role="option"][data-selected="true"] [data-item-hl] { background: var(--accent-soft) !important; }
        div[data-baseweb="popover"] ul, div[data-baseweb="popover"] [role="listbox"] {
          background: var(--surface) !important; color: var(--ink) !important;
        }
        div[data-baseweb="popover"] li { color: var(--ink) !important; }
        div[data-baseweb="popover"] li:hover, div[data-baseweb="popover"] li[aria-selected="true"] {
          background: var(--accent-soft) !important;
        }
        [role="radiogroup"] label {
          background: var(--surface-2); border: 1px solid var(--line);
          border-radius: 10px; padding: 7px 11px; margin-bottom: 6px;
          transition: border-color .15s ease, background-color .15s ease;
        }
        [role="radiogroup"] label:hover { border-color: var(--accent); }
        [role="radiogroup"] label:has(input:checked) {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        div[data-testid="stImage"] img { border-radius: 12px; }
        div[data-testid="stMetric"] {
          background: var(--surface); border: 1px solid var(--line);
          border-radius: 14px; padding: 12px 14px; box-shadow: var(--shadow-sm);
        }
        div[data-testid="stMetricLabel"] { color: var(--muted) !important; }
        div[data-testid="stMetricValue"] { color: var(--ink) !important; font-variant-numeric: tabular-nums; }
        div[data-testid="stExpander"] {
          background: var(--surface-glass); border: 1px solid var(--line); border-radius: 14px;
        }
        div[data-testid="stExpander"] summary, div[data-testid="stExpander"] summary p { color: var(--ink) !important; }
        .stAlert { border-radius: 12px; background: var(--surface-2) !important; border: 1px solid var(--line); }
        .stAlert p, .stAlert div { color: var(--ink) !important; }
        div[data-testid="stCaptionContainer"], .stCaption { color: var(--muted) !important; }
        code, pre { background: var(--surface-2) !important; color: var(--ink) !important; border-radius: 8px; }
        hr { border-color: var(--line) !important; }
        [data-testid="stTabs"] [role="tablist"] { gap: 2px; border-bottom: 1px solid var(--line); }
        [data-testid="stTab"] {
          height: auto; padding: 11px 16px !important; color: var(--muted) !important;
          background: transparent !important; border-radius: 10px 10px 0 0;
          transition: color .15s ease;
        }
        [data-testid="stTab"] [data-testid="stMarkdownContainer"] p { font-size: .88rem !important; font-weight: 600 !important; color: inherit !important; }
        [data-testid="stTab"]:hover { color: var(--ink) !important; }
        [data-testid="stTab"][aria-selected="true"] { color: var(--accent) !important; background: transparent !important; }

        /* ---------- upload ---------- */
        .upload-panel {
          background: var(--surface-glass); border: 1px solid var(--line);
          border-radius: var(--radius); padding: 20px 22px 16px 22px; box-shadow: var(--shadow-sm);
        }
        div[data-testid="stFileUploader"] { background: transparent; }
        [data-testid="stFileUploaderDropzone"] {
          background: var(--surface) !important; border: 1.5px dashed var(--line-strong) !important;
          border-radius: 14px; padding: 14px 16px;
          transition: border-color .18s ease, background-color .18s ease;
        }
        [data-testid="stFileUploaderDropzone"]:hover { border-color: var(--accent) !important; background: var(--accent-soft) !important; }
        [data-testid="stFileUploaderDropzone"] button {
          background: var(--accent) !important; color: var(--on-accent) !important;
          border: 0 !important; border-radius: 10px !important; font-weight: 600 !important;
        }
        [data-testid="stFileUploaderDropzone"] button:hover { background: var(--accent-deep) !important; }
        [data-testid="stFileUploaderDropzone"] button, [data-testid="stFileUploaderDropzone"] button * { color: var(--on-accent) !important; }
        div[data-testid="stFileUploaderDropzoneInstructions"] div,
        div[data-testid="stFileUploaderDropzoneInstructions"] span { color: var(--ink-soft) !important; }
        .upload-hint { display: flex; flex-wrap: wrap; gap: 14px; color: var(--muted); font-size: .76rem; margin: 6px 2px 0 2px; }

        /* ---------- empty state ---------- */
        .step-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin-top: 6px; }
        .step-card {
          background: var(--surface); border: 1px solid var(--line);
          border-radius: var(--radius); padding: 20px; box-shadow: var(--shadow-sm);
        }
        .step-num { color: var(--gold-ink); font-size: .72rem; font-weight: 700; letter-spacing: .14em; }
        .step-card h3 { margin: 9px 0 7px 0; font-size: .98rem; letter-spacing: -.01em; color: var(--ink); }
        .step-card p { margin: 0; color: var(--muted); font-size: .83rem; line-height: 1.55; }
        .flow-strip {
          display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
          background: var(--surface); border: 1px solid var(--line);
          border-radius: 14px; padding: 13px 16px; margin-top: 18px;
        }
        .flow-step { color: var(--ink-soft); font-size: .78rem; font-weight: 600; }
        .flow-arrow { color: var(--gold); font-size: .9rem; }

        /* ---------- result card ---------- */
        .result-card {
          position: relative; overflow: hidden; border-radius: 22px; padding: 30px 32px; min-height: 100%;
          background:
            radial-gradient(520px 220px at 100% 0%, rgba(199,154,75,.23) 0%, transparent 65%),
            linear-gradient(135deg, var(--navy-1) 0%, var(--navy-2) 65%, var(--navy-3) 100%);
          color: var(--on-navy); border: 1px solid rgba(199,154,75,.35); box-shadow: var(--shadow-lg);
          display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 22px; align-items: center;
        }
        .result-card::after {
          content: ""; position: absolute; width: 220px; height: 220px; right: -90px; bottom: -120px;
          border-radius: 50%; background: radial-gradient(circle, rgba(199,154,75,.16), transparent 68%);
        }
        /* result_view.py sets two inline colours; unify them with the palette. */
        .result-card .muted { color: var(--on-navy-muted) !important; }
        .result-card code { color: var(--on-navy) !important; background: rgba(255,255,255,.10) !important; }
        .result-eyebrow { color: var(--on-navy-kicker); font-size: .68rem; font-weight: 700; letter-spacing: .18em; text-transform: uppercase; }
        .arabic-number {
          direction: ltr; unicode-bidi: isolate; font-family: var(--font-ar);
          font-size: clamp(2.9rem, 6vw, 4.7rem); line-height: 1.25; font-weight: 700; color: #fff7e5;
          letter-spacing: .10em; margin: 8px 0 10px 0; overflow-wrap: anywhere; font-variant-numeric: tabular-nums;
        }
        .result-meta { display: flex; flex-wrap: wrap; gap: 8px 10px; align-items: center; color: var(--on-navy-muted); font-size: .78rem; }
        .confidence-pill {
          display: inline-flex; align-items: center; gap: 6px;
          background: rgba(255,255,255,.08); border: 1px solid rgba(255,255,255,.16);
          color: #f0ddb5; border-radius: 999px; padding: 5px 11px;
          font-weight: 600; font-size: .76rem; font-variant-numeric: tabular-nums;
        }
        .confidence-pill.low { color: #ffd8cb; border-color: rgba(255,148,122,.35); background: rgba(168,69,56,.24); }
        .confidence-ring {
          --pct: 92; width: 110px; height: 110px; border-radius: 50%;
          display: grid; place-items: center; position: relative;
          background: conic-gradient(var(--gold) var(--pct), rgba(255,255,255,.11) 0);
        }
        .confidence-ring::before {
          content: ""; position: absolute; inset: 8px; border-radius: 50%;
          background: var(--navy-1); box-shadow: inset 0 0 0 1px rgba(255,255,255,.08);
        }
        .ring-label { position: relative; z-index: 1; text-align: center; line-height: 1.1; }
        .ring-value { display: block; font-size: 1.35rem; font-weight: 700; color: #fff7e5; font-variant-numeric: tabular-nums; letter-spacing: -.03em; }
        .ring-caption { display: block; font-size: .58rem; letter-spacing: .13em; text-transform: uppercase; color: var(--on-navy-muted); margin-top: 3px; }
        .result-warning {
          grid-column: 1 / -1; margin-top: 4px; padding: 10px 12px; border-radius: 10px;
          background: rgba(168,69,56,.18); border: 1px solid rgba(255,148,122,.25);
          color: #ffd8cb; font-size: .80rem; line-height: 1.5;
        }

        /* ---------- digit tiles ---------- */
        .digit-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(132px, 1fr)); gap: 12px; }
        .digit-tile {
          background: var(--surface); border: 1px solid var(--line); border-radius: 15px;
          padding: 14px 12px 12px 12px; text-align: center; box-shadow: var(--shadow-sm); min-width: 0;
        }
        .digit-tile img {
          width: 78px; height: 78px; object-fit: contain; background: var(--navy-1);
          border-radius: 11px; padding: 6px; border: 1px solid var(--line-strong);
        }
        .digit-label { font-family: var(--font-ar); font-size: 1.65rem; font-weight: 700; color: var(--ink); line-height: 1.2; margin-top: 9px; }
        .digit-caption { color: var(--muted); font-size: .72rem; margin-top: 1px; font-variant-numeric: tabular-nums; }
        .confidence-bar { height: 5px; border-radius: 99px; background: var(--track); margin: 9px 0 2px 0; overflow: hidden; }
        .confidence-bar > span { display: block; height: 100%; border-radius: 99px; background: linear-gradient(90deg, var(--accent), var(--accent-bright)); }
        .digit-tile details { margin-top: 6px; text-align: start; }
        .digit-tile summary { cursor: pointer; color: var(--muted); font-size: .68rem; list-style: none; padding: 3px 0; }
        .digit-tile summary::-webkit-details-marker { display: none; }
        .digit-tile summary::after { content: " +"; color: var(--gold-ink); font-weight: 700; }
        .digit-tile details[open] summary::after { content: " −"; }
        .top3 { margin: 4px 0 0 0; padding: 0; list-style: none; }
        .top3 li { display: flex; justify-content: space-between; gap: 8px; color: var(--muted); font-size: .68rem; padding: 2px 0; font-variant-numeric: tabular-nums; }
        .top3 b { color: var(--ink-soft); font-weight: 600; }

        .prob-card { background: var(--surface); border: 1px solid var(--line); border-radius: 14px; padding: 15px 16px; margin: 10px 0; }
        .prob-title { color: var(--ink); font-size: .84rem; font-weight: 600; margin-bottom: 9px; font-variant-numeric: tabular-nums; }
        .prob-title .glyph { font-family: var(--font-ar); font-size: 1.25rem; margin: 0 4px; color: var(--accent); }
        .prob-row { display: grid; grid-template-columns: 54px minmax(0, 1fr) 58px; gap: 9px; align-items: center; margin: 4px 0; font-variant-numeric: tabular-nums; }
        .prob-name { color: var(--muted); font-size: .70rem; white-space: nowrap; }
        .prob-track { height: 7px; border-radius: 99px; overflow: hidden; background: var(--track); }
        .prob-fill { display: block; height: 100%; border-radius: 99px; background: linear-gradient(90deg, var(--accent), var(--accent-bright)); }
        .prob-value { color: var(--ink-soft); font-size: .70rem; text-align: end; }

        .panel { background: var(--surface-glass); border: 1px solid var(--line); border-radius: var(--radius); padding: 18px 20px; box-shadow: var(--shadow-sm); }

        /* ---------- sidebar (deep green, light text) ---------- */
        [data-testid="stSidebar"] {
          background:
            radial-gradient(420px 260px at 100% 0%, rgba(199,154,75,.15), transparent 62%),
            linear-gradient(180deg, #0d211c 0%, #0a1d19 100%);
          border-inline-end: 1px solid rgba(199,154,75,.18);
        }
        [data-testid="stSidebar"] > div { padding-top: 3.6rem; }
        [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] p, [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { color: #e8e1d4 !important; }
        [data-testid="stSidebar"] .stCaption,
        [data-testid="stSidebar"] div[data-testid="stCaptionContainer"] { color: #a3b8ae !important; }
        [data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.12) !important; }
        [data-testid="stSidebar"] div[data-baseweb="select"] > div {
          background: rgba(255,255,255,.07) !important;
          border: 1px solid rgba(255,255,255,.15) !important;
          color: #fff8e9 !important; border-radius: 10px !important;
        }
        [data-testid="stSidebar"] div[data-baseweb="select"] svg { fill: #cbbf9f; }
        [data-testid="stSidebar"] [data-testid="stSelectbox"] .react-aria-ComboBox > div {
          background: rgba(255,255,255,.07) !important; border: 1px solid rgba(255,255,255,.16) !important;
          color: #fff8e9 !important; border-radius: 10px !important;
        }
        [data-testid="stSidebar"] [data-testid="stSelectbox"] input { color: #fff8e9 !important; -webkit-text-fill-color: #fff8e9 !important; }
        [data-testid="stSidebar"] [data-testid="stSelectbox"] svg { fill: #cbbf9f !important; }
        [data-testid="stSidebar"] [role="radiogroup"] label {
          background: rgba(255,255,255,.045); border: 1px solid rgba(255,255,255,.10);
          border-radius: 10px; padding: 8px 10px; margin-bottom: 6px;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label:hover { background: rgba(255,255,255,.08); border-color: rgba(199,154,75,.4); }
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
          background: rgba(90,201,170,.16); border-color: rgba(90,201,170,.55);
        }
        [data-testid="stSidebar"] .stAlert { background: rgba(255,255,255,.06) !important; border: 1px solid rgba(255,255,255,.13) !important; }
        [data-testid="stSidebar"] .stAlert p, [data-testid="stSidebar"] .stAlert div { color: #f3e3dd !important; }
        [data-testid="stSidebar"] code, [data-testid="stSidebar"] pre { background: rgba(255,255,255,.07) !important; color: #f0e5cf !important; }
        .side-brand { display: flex; align-items: center; gap: 10px; padding: 4px 0 2px 0; margin-bottom: 14px; }
        .side-brand .brand-mark { width: 36px; height: 36px; flex-basis: 36px; font-size: 1.15rem; }
        .side-brand-name { color: #fff8e9 !important; font-size: .94rem; font-weight: 700; line-height: 1.1; }
        .side-brand-sub { display: block; color: #9db4a9 !important; font-size: .62rem; letter-spacing: .15em; text-transform: uppercase; margin-top: 3px; }
        .side-status {
          display: flex; align-items: center; gap: 8px; border: 1px solid rgba(255,255,255,.12);
          background: rgba(255,255,255,.045); border-radius: 11px; padding: 9px 11px;
          color: #d9e4dc; font-size: .74rem; margin: 4px 0 12px 0;
        }
        .side-status span { color: #d9e4dc !important; }
        .side-label { color: #cbbf9f !important; font-size: .64rem; letter-spacing: .15em; text-transform: uppercase; font-weight: 700; margin: 14px 0 6px 0; }

        /* ---------- footer ---------- */
        .footer {
          margin-top: 42px; padding-top: 16px; border-top: 1px solid var(--line);
          display: flex; flex-wrap: wrap; justify-content: space-between; gap: 10px;
          color: var(--muted); font-size: .72rem;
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
            animation-duration: .001ms !important; animation-iteration-count: 1 !important;
            transition-duration: .001ms !important;
          }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if theme == "dark":
        # Dark mode only redefines tokens; components above already use them.
        st.markdown(
            """
            <style>
            :root {
              color-scheme: dark;
              --bg: #08110e;
              --glow-1: #123027;
              --glow-2: #3b2f1d;
              --surface: #0f1f19;
              --surface-2: #0b1813;
              --surface-glass: rgba(15, 31, 25, .84);
              --track: #19291f;
              --ink: #f2ede3;
              --ink-soft: #d3ddd7;
              --muted: #a2b4ab;
              --line: #223a30;
              --line-strong: #3c574b;
              --accent: #5ac9aa;
              --accent-deep: #8ee1c8;
              --accent-soft: #17362d;
              --accent-bright: #55c5a5;
              --on-accent: #08201a;
              --gold: #d8b56f;
              --gold-ink: #d8b56f;
              --warn: #fbbf24;
              --warn-soft: #3b2f1d;
              --danger: #ff9a83;
              --danger-soft: #3a211e;
              --shadow-sm: 0 1px 2px rgba(0,0,0,.25), 0 10px 28px rgba(0,0,0,.18);
              --shadow-lg: 0 28px 70px rgba(0,0,0,.45);
            }
            </style>
            """,
            unsafe_allow_html=True,
        )

    if lang == "ar":
        st.markdown(
            """
            <style>
            :root { --font-main: var(--font-ar); }
            html, body, [class*="css"] { font-family: var(--font-ar); }
            .stApp, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] { direction: rtl; }
            /* Letter-spacing breaks Arabic letter joining; keep it only on digits. */
            .stApp :where(h1, h2, h3, h4, p, span, div, label, li, summary, a, button):not(.arabic-number) {
              letter-spacing: 0 !important; text-transform: none !important;
            }
            .hero h1 { line-height: 1.35; }
            .hero p, .step-card p, .section-copy { line-height: 1.8; }
            .topbar, .hero, .section-head, .step-card, .footer, .upload-hint { text-align: right; }
            .hero-copy { text-align: right; }
            .hero-art { direction: ltr; }
            .flow-strip { direction: rtl; }
            .flow-arrow { display: inline-block; transform: scaleX(-1); }
            .arabic-number, code, pre, .confidence-ring, .digit-tile img { direction: ltr; }
            .digit-tile { text-align: center; }
            [data-testid="stFileUploaderDropzone"] { text-align: right; }
            /* Streamlit's internal uploader copy is English-only. In Arabic mode
               hide that copy and keep a clearly labelled Arabic action button. */
            [data-testid="stFileUploaderDropzoneInstructions"] { display: none; }
            [data-testid="stFileUploaderDropzone"] button p { display: none; }
            [data-testid="stFileUploaderDropzone"] button { direction: rtl; }
            [data-testid="stFileUploaderDropzone"] button::after {
              content: "اختر ملفًا"; font-family: var(--font-ar); font-weight: 600; font-size: .86rem;
            }
            [data-testid="stTabs"] [role="tablist"] { direction: rtl; }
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
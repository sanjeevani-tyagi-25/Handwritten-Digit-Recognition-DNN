"""Interactive Streamlit web application for Handwritten Digit Recognition (DNN).

Arctic Tech Dashboard UI (Light & Dark Modes):
- Sidebar: DIGIT.AI workspace branding, navigation, Light/Dark theme switcher,
  and live model status / evaluated MNIST test accuracy.
- Predict Digit: Responsive two-column dashboard with Upload Image and Draw Digit
  inputs on the left, and an oversized prediction result card, top-3 classes, and
  horizontal 0-9 probability chart on the right, plus optional preprocessing debug.
- Prediction History: Session-persisted prediction log with thumbnails and clear action.
- Model Information: Dataset specs, DNN architecture, and actual evaluation metrics
  plus theme-aware confusion matrix and training curves read from outputs/.

All inference, preprocessing, and model loading strictly reuse ``src/data_preprocessing.py``
and ``src/predict.py`` without altering ML logic, architecture, or model weights.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from streamlit_drawable_canvas import st_canvas

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.data_preprocessing import (
    load_mnist_data,
    preprocess_digit_image,
    preprocess_user_image,
    preprocess_user_image_with_debug,
)
from src.predict import load_trained_model, predict_digit


# ------------------------------------------------------------------------------
# Page Configuration & Arctic Tech Color System
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="DIGIT.AI — Handwritten Digit Recognition",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

ARCTIC_THEMES: dict[str, dict[str, str]] = {
    "Light": {
        "name": "Light",
        "main_bg": "#F0F7F7",
        "primary_surface": "#FFFFFF",
        "secondary_surface": "#E5F0F0",
        "primary_text": "#263B43",
        "secondary_text": "#71858A",
        "primary_accent": "#167D83",
        "secondary_accent": "#50A9A4",
        "success": "#438B75",
        "border": "#D6E5E5",
        "highlight": "#A7D8C8",
        "bar_muted": "#D6E5E5",
        "grid": "#E5F0F0",
        "shadow": "rgba(38, 59, 67, 0.06)",
        "shadow_hover": "rgba(22, 125, 131, 0.12)",
        "header_grad": "linear-gradient(135deg, #FFFFFF 0%, #E5F0F0 100%)",
        "result_grad": "linear-gradient(160deg, #FFFFFF 0%, #F0F7F7 100%)",
        "badge_text": "#FFFFFF",
        "heatmap_mid": "#A7D8C8",
    },
    "Dark": {
        "name": "Dark",
        "main_bg": "#151F24",
        "primary_surface": "#202E34",
        "secondary_surface": "#293B42",
        "primary_text": "#EDF5F5",
        "secondary_text": "#A5B8BC",
        "primary_accent": "#5CC6C0",
        "secondary_accent": "#8BD8D1",
        "success": "#76C7A5",
        "border": "#354B52",
        "highlight": "#B1E6DA",
        "bar_muted": "#354B52",
        "grid": "#293B42",
        "shadow": "rgba(0, 0, 0, 0.28)",
        "shadow_hover": "rgba(92, 198, 192, 0.14)",
        "header_grad": "linear-gradient(135deg, #202E34 0%, #293B42 100%)",
        "result_grad": "linear-gradient(160deg, #202E34 0%, #151F24 100%)",
        "badge_text": "#151F24",
        "heatmap_mid": "#354B52",
    },
}


def get_active_theme() -> dict[str, str]:
    """Return the active Arctic Tech theme dictionary, defaulting to Light Mode."""
    mode = st.session_state.get("theme_mode", "Light")
    if mode not in ARCTIC_THEMES:
        mode = "Light"
        st.session_state["theme_mode"] = mode
    return ARCTIC_THEMES[mode]


def build_theme_css(t: dict[str, str]) -> str:
    """Build reusable CSS for the active Arctic Tech Light or Dark palette."""
    return f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&family=JetBrains+Mono:wght@500;600&display=swap');

    :root {{
        --arctic-main-bg: {t["main_bg"]};
        --arctic-surface-1: {t["primary_surface"]};
        --arctic-surface-2: {t["secondary_surface"]};
        --arctic-text-1: {t["primary_text"]};
        --arctic-text-2: {t["secondary_text"]};
        --arctic-accent-1: {t["primary_accent"]};
        --arctic-accent-2: {t["secondary_accent"]};
        --arctic-success: {t["success"]};
        --arctic-border: {t["border"]};
        --arctic-highlight: {t["highlight"]};
    }}

    html, body, .stApp {{
        background-color: {t["main_bg"]};
        color: {t["primary_text"]};
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        overflow-x: clip;
    }}

    div[data-testid="stMainBlockContainer"],
    .block-container {{
        padding-top: 5.25rem !important;
        padding-bottom: 2.75rem;
        padding-left: 2rem;
        padding-right: 2rem;
        max-width: 1240px;
    }}

    header[data-testid="stHeader"] {{
        background-color: {t["main_bg"]};
        border-bottom: 1px solid {t["border"]};
        height: 3.75rem;
    }}

    header[data-testid="stHeader"] button,
    header[data-testid="stHeader"] svg {{
        color: {t["primary_text"]};
    }}

    /* Global Text & Markdown Contrast */
    .stMarkdown, .stMarkdown p, .stMarkdown li, .stCaption,
    label, .stRadio label, .stCheckbox label, .stSlider label {{
        color: {t["primary_text"]};
    }}
    .stCaption, small {{
        color: {t["secondary_text"]} !important;
    }}

    h1, h2, h3, h4 {{
        font-family: 'Space Grotesk', 'Inter', sans-serif;
        color: {t["primary_text"]};
        letter-spacing: -0.02em;
    }}

    /* Sidebar Navigation */
    section[data-testid="stSidebar"] {{
        background-color: {t["primary_surface"]};
        border-right: 1px solid {t["border"]};
        color: {t["primary_text"]};
    }}
    section[data-testid="stSidebar"] hr {{
        border-color: {t["border"]};
        margin: 0.9rem 0;
    }}

    .brand-box {{
        display: flex;
        align-items: center;
        gap: 0.75rem;
        padding: 0.25rem 0 0.5rem 0;
    }}
    .brand-icon {{
        width: 40px;
        height: 40px;
        border-radius: 10px;
        background: linear-gradient(135deg, {t["primary_accent"]}, {t["secondary_accent"]});
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        box-shadow: 0 4px 12px {t["shadow"]};
    }}
    .brand-title {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.15rem;
        font-weight: 700;
        color: {t["primary_text"]};
        line-height: 1.1;
        letter-spacing: 0.02em;
    }}
    .brand-sub {{
        font-size: 0.65rem;
        font-weight: 600;
        letter-spacing: 0.11em;
        color: {t["secondary_text"]};
        text-transform: uppercase;
        margin-top: 0.15rem;
    }}

    .sidebar-section-label {{
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.11em;
        text-transform: uppercase;
        color: {t["secondary_text"]};
        margin-bottom: 0.45rem;
    }}

    /* Sidebar Radio Navigation Items */
    section[data-testid="stSidebar"] div[role="radiogroup"] {{
        gap: 0.35rem;
    }}
    section[data-testid="stSidebar"] div[role="radiogroup"] label {{
        background-color: {t["main_bg"]};
        border: 1px solid {t["border"]};
        border-radius: 10px;
        padding: 0.52rem 0.8rem;
        margin: 0;
        width: 100%;
        transition: border-color 0.18s ease, background-color 0.18s ease, transform 0.15s ease;
    }}
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
        border-color: {t["primary_accent"]};
        background-color: {t["secondary_surface"]};
    }}
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
        background-color: {t["primary_accent"]};
        border-color: {t["primary_accent"]};
        box-shadow: 0 4px 12px {t["shadow_hover"]};
    }}
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p,
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) span {{
        color: {t["badge_text"]} !important;
        font-weight: 600;
    }}

    /* Compact Model Status Card in Sidebar */
    .status-card {{
        background-color: {t["secondary_surface"]};
        border: 1px solid {t["border"]};
        border-radius: 12px;
        padding: 0.85rem 0.95rem;
    }}
    .status-row {{
        display: flex;
        align-items: center;
        gap: 0.5rem;
        font-size: 0.85rem;
        font-weight: 600;
        color: {t["primary_text"]};
        margin-bottom: 0.55rem;
    }}
    .status-dot-ok {{
        width: 9px;
        height: 9px;
        border-radius: 999px;
        background-color: {t["success"]};
        box-shadow: 0 0 0 3px rgba(67, 139, 117, 0.22);
        display: inline-block;
        flex-shrink: 0;
    }}
    .status-dot-err {{
        width: 9px;
        height: 9px;
        border-radius: 999px;
        background-color: #D96B52;
        display: inline-block;
        flex-shrink: 0;
    }}
    .status-metric-label {{
        font-size: 0.68rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: {t["secondary_text"]};
        font-weight: 600;
    }}
    .status-metric-val {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.35rem;
        font-weight: 700;
        color: {t["success"]};
        line-height: 1.2;
    }}

    /* Main Header */
    .arctic-header {{
        background: {t["header_grad"]};
        border: 1px solid {t["border"]};
        border-left: 4px solid {t["primary_accent"]};
        border-radius: 16px;
        padding: 1.5rem;
        margin: 0 0 1.35rem 0;
        box-shadow: 0 6px 22px {t["shadow"]};
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 1rem 1.5rem;
        width: 100%;
        box-sizing: border-box;
    }}
    .header-text-group {{
        flex: 1 1 360px;
        min-width: 0;
    }}
    .header-kicker {{
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: {t["primary_accent"]};
        margin-bottom: 0.35rem;
        line-height: 1.2;
    }}
    .header-title {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.95rem;
        font-weight: 700;
        color: {t["primary_text"]};
        margin: 0 0 0.35rem 0;
        line-height: 1.2;
    }}
    .header-subtitle {{
        color: {t["secondary_text"]};
        font-size: 0.96rem;
        margin: 0;
        line-height: 1.5;
        max-width: 68ch;
    }}
    .header-badges {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        align-items: center;
        justify-content: flex-end;
        flex: 0 1 auto;
    }}
    .arctic-badge {{
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        background-color: {t["primary_surface"]};
        border: 1px solid {t["border"]};
        color: {t["primary_text"]};
        border-radius: 999px;
        padding: 0.36rem 0.85rem;
        font-size: 0.78rem;
        font-weight: 600;
        white-space: nowrap;
    }}
    .arctic-badge-accent {{
        border-color: {t["primary_accent"]};
        color: {t["primary_accent"]};
    }}

    /* Cards & Surfaces */
    .arctic-card {{
        background-color: {t["primary_surface"]};
        border: 1px solid {t["border"]};
        border-radius: 14px;
        padding: 1.25rem 1.35rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 16px {t["shadow"]};
        transition: border-color 0.18s ease, box-shadow 0.18s ease;
    }}
    .arctic-card:hover {{
        border-color: {t["secondary_accent"]};
        box-shadow: 0 8px 22px {t["shadow_hover"]};
    }}

    div[data-testid="stVerticalBlockBorderWrapper"] {{
        background-color: {t["primary_surface"]};
        border-color: {t["border"]} !important;
        border-radius: 14px !important;
        box-shadow: 0 4px 16px {t["shadow"]};
    }}

    .panel-kicker {{
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: {t["primary_accent"]};
        margin-bottom: 0.2rem;
    }}
    .panel-title {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.25rem;
        font-weight: 600;
        color: {t["primary_text"]};
        margin: 0 0 0.25rem 0;
    }}
    .panel-note {{
        font-size: 0.88rem;
        color: {t["secondary_text"]};
        line-height: 1.5;
        margin-bottom: 0.75rem;
    }}

    /* Prediction Result Hero Card */
    .result-hero-card {{
        background: {t["result_grad"]};
        border: 1px solid {t["border"]};
        border-top: 4px solid {t["primary_accent"]};
        border-radius: 16px;
        padding: 1.6rem 1.5rem 1.45rem 1.5rem;
        text-align: center;
        margin-bottom: 1rem;
        box-shadow: 0 8px 26px {t["shadow"]};
    }}
    .result-eyebrow {{
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.15em;
        text-transform: uppercase;
        color: {t["secondary_text"]};
        margin-bottom: 0.35rem;
    }}
    .result-digit {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 4.8rem;
        font-weight: 700;
        color: {t["primary_text"]};
        line-height: 1.0;
        margin: 0.2rem 0 0.75rem 0;
    }}
    .result-meta-row {{
        display: flex;
        flex-wrap: wrap;
        justify-content: center;
        align-items: center;
        gap: 0.6rem;
    }}
    .confidence-pill {{
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        background-color: {t["primary_accent"]};
        color: {t["badge_text"]};
        border-radius: 999px;
        padding: 0.38rem 1rem;
        font-size: 0.9rem;
        font-weight: 700;
    }}
    .status-pill-inline {{
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        background-color: {t["secondary_surface"]};
        border: 1px solid {t["border"]};
        color: {t["success"]};
        border-radius: 999px;
        padding: 0.36rem 0.85rem;
        font-size: 0.82rem;
        font-weight: 600;
    }}

    /* Top-3 Mini Cards */
    .top3-grid {{
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.65rem;
        margin-bottom: 1rem;
    }}
    .top3-tile {{
        background-color: {t["primary_surface"]};
        border: 1px solid {t["border"]};
        border-radius: 12px;
        padding: 0.65rem 0.75rem;
        text-align: center;
    }}
    .top3-tile-best {{
        border-color: {t["primary_accent"]};
        background-color: {t["secondary_surface"]};
    }}
    .top3-rank {{
        font-size: 0.68rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: {t["secondary_text"]};
        font-weight: 600;
    }}
    .top3-digit {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.35rem;
        font-weight: 700;
        color: {t["primary_text"]};
        line-height: 1.2;
    }}
    .top3-prob {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        color: {t["primary_accent"]};
        font-weight: 600;
    }}

    /* Metric Tiles */
    .kpi-card {{
        background-color: {t["primary_surface"]};
        border: 1px solid {t["border"]};
        border-radius: 12px;
        padding: 0.9rem 1.05rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 3px 12px {t["shadow"]};
    }}
    .kpi-label {{
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        color: {t["secondary_text"]};
        font-weight: 700;
        margin-bottom: 0.25rem;
    }}
    .kpi-value {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.32rem;
        font-weight: 700;
        color: {t["primary_text"]};
    }}
    .kpi-accent {{ color: {t["primary_accent"]}; }}
    .kpi-success {{ color: {t["success"]}; }}

    /* Buttons */
    .stButton > button[kind="primary"],
    button[data-testid="stBaseButton-primary"] {{
        background-color: {t["primary_accent"]} !important;
        color: {t["badge_text"]} !important;
        border: 1px solid {t["primary_accent"]} !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        transition: background-color 0.16s ease, box-shadow 0.16s ease !important;
    }}
    .stButton > button[kind="primary"]:hover,
    button[data-testid="stBaseButton-primary"]:hover {{
        background-color: {t["secondary_accent"]} !important;
        border-color: {t["secondary_accent"]} !important;
        box-shadow: 0 5px 15px {t["shadow_hover"]} !important;
    }}

    .stButton > button[kind="secondary"],
    button[data-testid="stBaseButton-secondary"] {{
        background-color: {t["primary_surface"]} !important;
        color: {t["primary_text"]} !important;
        border: 1px solid {t["border"]} !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        transition: border-color 0.16s ease, background-color 0.16s ease !important;
    }}
    .stButton > button[kind="secondary"]:hover:not(:disabled),
    button[data-testid="stBaseButton-secondary"]:hover:not(:disabled) {{
        border-color: {t["primary_accent"]} !important;
        background-color: {t["secondary_surface"]} !important;
        color: {t["primary_accent"]} !important;
    }}

    /* Horizontal Radio Input Selector & Theme Switcher */
    div[data-testid="stHorizontalBlock"] div[role="radiogroup"],
    .main-input-selector div[role="radiogroup"] {{
        gap: 0.5rem;
    }}
    div[role="radiogroup"][aria-orientation="horizontal"] label {{
        background-color: {t["secondary_surface"]};
        border: 1px solid {t["border"]};
        border-radius: 10px;
        padding: 0.42rem 0.9rem;
        transition: all 0.16s ease;
    }}
    div[role="radiogroup"][aria-orientation="horizontal"] label:hover {{
        border-color: {t["primary_accent"]};
    }}
    div[role="radiogroup"][aria-orientation="horizontal"] label:has(input:checked) {{
        background-color: {t["primary_accent"]};
        border-color: {t["primary_accent"]};
    }}
    div[role="radiogroup"][aria-orientation="horizontal"] label:has(input:checked) p,
    div[role="radiogroup"][aria-orientation="horizontal"] label:has(input:checked) span {{
        color: {t["badge_text"]} !important;
        font-weight: 600;
    }}

    /* File Uploader Dropzone */
    section[data-testid="stFileUploaderDropzone"] {{
        background-color: {t["secondary_surface"]};
        border: 1.5px dashed {t["secondary_accent"]};
        border-radius: 12px;
        padding: 1.35rem 1rem;
        color: {t["primary_text"]};
        transition: border-color 0.18s ease, background-color 0.18s ease;
    }}
    section[data-testid="stFileUploaderDropzone"]:hover {{
        border-color: {t["primary_accent"]};
        background-color: {t["primary_surface"]};
    }}
    section[data-testid="stFileUploaderDropzone"] small,
    section[data-testid="stFileUploaderDropzone"] span,
    section[data-testid="stFileUploaderDropzone"] div {{
        color: {t["primary_text"]};
    }}
    section[data-testid="stFileUploaderDropzone"] button {{
        background-color: {t["primary_accent"]};
        color: {t["badge_text"]};
        border: none;
        border-radius: 8px;
        font-weight: 600;
    }}

    /* Canvas Framing & Hover Polish */
    .canvas-shell {{
        border: 1px solid {t["border"]};
        border-radius: 14px;
        padding: 0.65rem;
        background-color: {t["secondary_surface"]};
        display: flex;
        justify-content: center;
        margin: 0.35rem 0 0.85rem 0;
        transition: border-color 0.18s ease, box-shadow 0.18s ease;
    }}
    .canvas-shell:hover {{
        border-color: {t["primary_accent"]};
        box-shadow: 0 6px 18px {t["shadow_hover"]};
    }}
    div[data-testid="stBidiComponent"] {{
        border-radius: 12px;
        overflow: hidden;
        cursor: crosshair;
        margin: 0 auto 0.65rem auto;
        border: 1px solid {t["border"]};
        transition: border-color 0.18s ease, box-shadow 0.18s ease;
    }}
    div[data-testid="stBidiComponent"]:hover {{
        border-color: {t["primary_accent"]};
        box-shadow: 0 6px 18px {t["shadow_hover"]};
    }}

    /* Gallery & Comparison Sections */
    .comparison-banner {{
        margin-top: 1.5rem;
        margin-bottom: 0.9rem;
        padding-top: 1.1rem;
        border-top: 1px solid {t["border"]};
    }}
    .comparison-kicker {{
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.13em;
        text-transform: uppercase;
        color: {t["primary_accent"]};
        margin-bottom: 0.2rem;
    }}
    .comparison-title {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.28rem;
        font-weight: 700;
        color: {t["primary_text"]};
        margin: 0 0 0.2rem 0;
        letter-spacing: 0.01em;
    }}
    .comparison-subtitle {{
        font-size: 0.9rem;
        color: {t["secondary_text"]};
        margin: 0;
    }}
    .sample-badge-user {{
        display: inline-block;
        background-color: {t["primary_accent"]};
        color: {t["badge_text"]};
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        padding: 0.22rem 0.6rem;
        border-radius: 999px;
        margin-bottom: 0.45rem;
    }}
    .sample-badge-mnist {{
        display: inline-block;
        background-color: {t["secondary_surface"]};
        border: 1px solid {t["border"]};
        color: {t["primary_text"]};
        font-size: 0.66rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        padding: 0.2rem 0.55rem;
        border-radius: 999px;
        margin-bottom: 0.45rem;
    }}
    .sample-meta {{
        font-size: 0.76rem;
        color: {t["secondary_text"]};
        margin-top: 0.35rem;
        line-height: 1.4;
    }}
    .sim-pill {{
        display: inline-block;
        margin-top: 0.25rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        color: {t["primary_accent"]};
        font-weight: 600;
    }}
    .alt-header-card {{
        background-color: {t["secondary_surface"]};
        border: 1px solid {t["border"]};
        border-left: 3px solid {t["secondary_accent"]};
        border-radius: 12px;
        padding: 0.85rem 1.05rem;
        margin-bottom: 0.75rem;
    }}
    .alt-title {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.05rem;
        font-weight: 700;
        color: {t["primary_text"]};
        margin: 0;
    }}
    .alt-prob {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.82rem;
        color: {t["primary_accent"]};
        font-weight: 600;
    }}
    .tech-chip-grid {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 0.5rem;
    }}
    .tech-chip {{
        background-color: {t["secondary_surface"]};
        border: 1px solid {t["border"]};
        color: {t["primary_text"]};
        border-radius: 999px;
        padding: 0.32rem 0.85rem;
        font-size: 0.82rem;
        font-weight: 600;
    }}

    /* Expanders & Code/Dataframes */
    details[data-testid="stExpander"] {{
        background-color: {t["primary_surface"]};
        border: 1px solid {t["border"]};
        border-radius: 12px;
        color: {t["primary_text"]};
    }}
    details[data-testid="stExpander"] summary,
    details[data-testid="stExpander"] summary p {{
        color: {t["primary_text"]};
        font-weight: 600;
    }}

    div[data-testid="stMetric"] {{
        background-color: {t["secondary_surface"]};
        border: 1px solid {t["border"]};
        border-radius: 10px;
        padding: 0.65rem 0.85rem;
    }}
    div[data-testid="stMetricLabel"] p {{
        color: {t["secondary_text"]} !important;
    }}
    div[data-testid="stMetricValue"] {{
        color: {t["primary_text"]} !important;
    }}

    /* Responsive Breakpoints */
    @media (max-width: 900px) {{
        div[data-testid="stMainBlockContainer"],
        .block-container {{
            padding-top: 5rem !important;
            padding-left: 1.15rem;
            padding-right: 1.15rem;
        }}
        .arctic-header {{
            padding: 1.25rem;
            align-items: flex-start;
        }}
        .header-badges {{
            justify-content: flex-start;
        }}
        .header-title {{
            font-size: 1.55rem;
        }}
        .result-digit {{
            font-size: 3.8rem;
        }}
    }}

    @media (max-width: 640px) {{
        div[data-testid="stMainBlockContainer"],
        .block-container {{
            padding-top: 4.85rem !important;
            padding-left: 0.9rem;
            padding-right: 0.9rem;
        }}
        .arctic-header {{
            padding: 1.1rem;
        }}
        .top3-grid {{
            grid-template-columns: 1fr;
        }}
        .header-title {{
            font-size: 1.38rem;
        }}
    }}
</style>
"""


# ------------------------------------------------------------------------------
# Cached Loaders & Pure Preprocessing Helpers (Unchanged Logic)
# ------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading trained DNN model...")
def get_cached_model() -> Any:
    """Load and cache the persisted Keras DNN model."""
    return load_trained_model(config.MODEL_PATH)


@st.cache_data
def load_evaluation_results() -> dict[str, Any] | None:
    """Load actual evaluation metrics from outputs/evaluation_results.json if present."""
    eval_path = config.EVALUATION_RESULTS_PATH
    if not eval_path.exists():
        return None
    try:
        with eval_path.open("r", encoding="utf-8") as fp:
            return json.load(fp)
    except Exception:
        return None


@st.cache_data
def load_training_history() -> dict[str, Any] | None:
    """Load actual epoch-wise training metrics from outputs/training_history.json if present."""
    hist_path = config.TRAINING_HISTORY_PATH
    if not hist_path.exists():
        return None
    try:
        with hist_path.open("r", encoding="utf-8") as fp:
            return json.load(fp)
    except Exception:
        return None


@st.cache_data
def load_classification_report_text() -> str | None:
    """Load actual classification report text from outputs/classification_report.txt if present."""
    report_path = config.CLASSIFICATION_REPORT_PATH
    if not report_path.exists():
        return None
    try:
        return report_path.read_text(encoding="utf-8")
    except Exception:
        return None


@st.cache_data(show_spinner="Loading MNIST reference samples...")
def get_cached_mnist_train_samples() -> tuple[np.ndarray, np.ndarray]:
    """Load and cache genuine MNIST training images and integer labels."""
    (x_train, y_train), _ = load_mnist_data(verbose=False)
    return x_train, y_train


def select_mnist_samples_for_digit(
    digit: int,
    count: int = 5,
    seed_offset: int = 0,
) -> list[tuple[int, np.ndarray]]:
    """Select reproducible genuine MNIST training samples belonging to ``digit``."""
    x_train, y_train = get_cached_mnist_train_samples()
    class_indices = np.where(y_train == int(digit))[0]
    if class_indices.size == 0:
        return []

    sample_count = min(count, int(class_indices.size))
    rng = np.random.default_rng(config.RANDOM_SEED + seed_offset * 100 + int(digit))
    chosen = rng.choice(class_indices, size=sample_count, replace=False)
    return [(int(idx), x_train[int(idx)]) for idx in chosen]


def compute_cosine_similarity(user_28x28: np.ndarray, mnist_28x28: np.ndarray) -> float:
    """Compute pixel-space cosine similarity in [0, 1] between two 28x28 normalized digits."""
    vec_u = np.asarray(user_28x28, dtype=np.float32).ravel()
    if float(vec_u.max()) > 1.0:
        vec_u = vec_u / np.float32(config.PIXEL_MAX_VALUE)

    vec_m = np.asarray(mnist_28x28, dtype=np.float32).ravel()
    if float(vec_m.max()) > 1.0:
        vec_m = vec_m / np.float32(config.PIXEL_MAX_VALUE)

    norm_u = float(np.linalg.norm(vec_u))
    norm_m = float(np.linalg.norm(vec_m))
    if norm_u <= 1e-8 or norm_m <= 1e-8:
        return 0.0
    sim = float(np.dot(vec_u, vec_m) / (norm_u * norm_m))
    return max(0.0, min(1.0, sim))


def _make_history_thumbnail(image: Any, max_size: tuple[int, int] = (96, 96)) -> np.ndarray:
    """Create a compact RGB/L thumbnail array from the original input image for history."""
    if isinstance(image, Image.Image):
        thumb = image.copy()
    else:
        arr = np.asarray(image)
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
        thumb = Image.fromarray(arr)
    thumb.thumbnail(max_size, Image.Resampling.LANCZOS)
    return np.asarray(thumb)


def prepare_uploaded_with_debug(uploaded_bytes: bytes) -> tuple[Image.Image, dict[str, Any]]:
    """Safely decode uploaded image bytes and run the shared preprocessing pipeline.

    Raises:
        ValueError: If image bytes are unreadable, unsupported, or blank.
    """
    if not uploaded_bytes:
        raise ValueError("Uploaded file is empty.")

    try:
        with Image.open(io.BytesIO(uploaded_bytes)) as img:
            img.load()
            pil_image = ImageOps.exif_transpose(img.copy())
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(
            "Unable to decode the uploaded file as a valid PNG/JPG/JPEG image."
        ) from exc

    if pil_image.width == 0 or pil_image.height == 0:
        raise ValueError("Uploaded image has zero width or height.")

    debug_info = preprocess_digit_image(pil_image, background_hex=None, flatten=False)
    return pil_image, debug_info


def prepare_uploaded_pil_image(uploaded_bytes: bytes) -> tuple[Image.Image, np.ndarray]:
    """Decode uploaded image bytes and return (original PIL Image, 28x28 uint8 preview)."""
    pil_image, debug_info = prepare_uploaded_with_debug(uploaded_bytes)
    return pil_image, debug_info["final_28x28_uint8"]


def prepare_canvas_with_debug(
    canvas_rgba: np.ndarray | None,
    background_hex: str = "#000000",
) -> tuple[Image.Image, dict[str, Any]]:
    """Validate canvas RGBA output and run the shared preprocessing pipeline.

    Raises:
        ValueError: If the canvas has not been drawn on or is blank.
    """
    if canvas_rgba is None:
        raise ValueError("Canvas is empty. Please draw a digit before predicting.")

    rgba = np.asarray(canvas_rgba)
    if rgba.ndim == 2:
        pil_rgba = Image.fromarray(rgba.astype(np.uint8)).convert("RGBA")
    elif rgba.ndim == 3 and rgba.shape[2] in (3, 4):
        pil_rgba = Image.fromarray(rgba.astype(np.uint8)).convert("RGBA")
    else:
        raise ValueError(f"Invalid canvas image shape: {rgba.shape}.")

    bg_color = (
        (255, 255, 255, 255)
        if background_hex.upper() == "#FFFFFF"
        else (0, 0, 0, 255)
    )
    composited = Image.alpha_composite(
        Image.new("RGBA", pil_rgba.size, bg_color),
        pil_rgba,
    ).convert("L")
    if float(np.ptp(np.asarray(composited, dtype=np.uint8))) < 10.0:
        raise ValueError("No digit strokes detected on the canvas. Please draw a digit first.")

    debug_info = preprocess_digit_image(
        pil_rgba, background_hex=background_hex, flatten=False
    )
    return composited, debug_info


def prepare_canvas_image(
    canvas_rgba: np.ndarray | None,
    background_hex: str = "#000000",
) -> tuple[np.ndarray, np.ndarray]:
    """Convert RGBA canvas output into (28x28 uint8 preview, 28x28 float32 model input)."""
    _, debug_info = prepare_canvas_with_debug(canvas_rgba, background_hex=background_hex)
    return debug_info["final_28x28_uint8"], debug_info["model_input"][0]


def predict_from_preprocessed_28x28(
    image_28x28: np.ndarray,
    model: Any,
) -> dict[str, Any]:
    """Run ``src.predict.predict_digit`` on an already preprocessed 28x28 MNIST-oriented image."""
    arr = np.asarray(image_28x28)
    if np.issubdtype(arr.dtype, np.floating) and float(arr.max()) <= 1.0:
        normalized_input = arr.astype(np.float32)
    else:
        normalized_input = arr.astype(np.float32) / np.float32(config.PIXEL_MAX_VALUE)
    return predict_digit(normalized_input, model=model, is_preprocessed=True)


def append_prediction_history(
    source: str,
    preview_28x28: np.ndarray,
    result: dict[str, Any],
    fingerprint: str | None = None,
    original_image: Any = None,
) -> None:
    """Append a prediction record to Streamlit session state (avoiding rerun duplicates)."""
    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = []

    if fingerprint is not None:
        if st.session_state.get("last_fingerprint") == fingerprint:
            return
        st.session_state["last_fingerprint"] = fingerprint

    orig_thumb = (
        _make_history_thumbnail(original_image)
        if original_image is not None
        else preview_28x28.copy()
    )

    entry = {
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "source": source,
        "predicted_digit": int(result["predicted_digit"]),
        "confidence": float(result["confidence"]),
        "probabilities": list(result["class_probabilities"]),
        "thumbnail": preview_28x28.copy(),
        "original_thumbnail": orig_thumb,
    }
    st.session_state["prediction_history"].insert(0, entry)


# ------------------------------------------------------------------------------
# Arctic Tech UI Components
# ------------------------------------------------------------------------------
def render_sidebar() -> str:
    """Render minimal Arctic Tech sidebar with branding, nav, model status, and theme toggle."""
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-box">
                <div class="brand-icon">
                    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                        <rect x="3" y="3" width="7" height="7" rx="1.5" fill="#FFFFFF" fill-opacity="0.95"/>
                        <rect x="14" y="3" width="7" height="7" rx="1.5" fill="#FFFFFF" fill-opacity="0.65"/>
                        <rect x="3" y="14" width="7" height="7" rx="1.5" fill="#FFFFFF" fill-opacity="0.65"/>
                        <rect x="14" y="14" width="7" height="7" rx="1.5" fill="#FFFFFF" fill-opacity="0.95"/>
                    </svg>
                </div>
                <div>
                    <div class="brand-title">DIGIT.AI</div>
                    <div class="brand-sub">MACHINE LEARNING WORKSPACE</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()
        st.markdown('<div class="sidebar-section-label">Navigation</div>', unsafe_allow_html=True)
        active_page = st.radio(
            "Navigation",
            options=["Predict Digit", "Prediction History", "About DIGIT.AI"],
            key="sidebar_nav",
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown('<div class="sidebar-section-label">Appearance</div>', unsafe_allow_html=True)
        st.radio(
            "Theme",
            options=["Light", "Dark"],
            horizontal=True,
            key="theme_mode",
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown('<div class="sidebar-section-label">System Status</div>', unsafe_allow_html=True)
        model_exists = config.MODEL_PATH.exists()
        dot_cls = "status-dot-ok" if model_exists else "status-dot-err"
        status_text = "DNN Model Loaded" if model_exists else "DNN Model Missing"

        st.markdown(
            f"""
            <div class="status-card">
                <div class="status-row" style="margin-bottom:0;">
                    <span class="{dot_cls}"></span>
                    <span>{status_text}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return active_page


def render_main_header(theme: dict[str, str]) -> None:
    """Render the compact Arctic Tech main dashboard header with badges and model status."""
    model_ok = config.MODEL_PATH.exists()
    status_badge = (
        f'<span class="arctic-badge" style="color:{theme["success"]};">● DNN Ready</span>'
        if model_ok
        else '<span class="arctic-badge" style="color:#D96B52;">● Model Missing</span>'
    )

    st.markdown(
        f"""
        <div class="arctic-header">
            <div class="header-text-group">
                <div class="header-kicker">AI RECOGNITION LAB</div>
                <div class="header-title">Handwritten Digit Recognition</div>
                <p class="header-subtitle">
                    Draw or upload a handwritten digit and let our neural network recognize it.
                </p>
            </div>
            <div class="header-badges">
                <span class="arctic-badge arctic-badge-accent">MNIST DATASET</span>
                <span class="arctic-badge">DEEP NEURAL NETWORK</span>
                {status_badge}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_results(result: dict[str, Any], theme: dict[str, str]) -> None:
    """Render the prominent Arctic Tech result card, top-3 classes, and horizontal chart."""
    digit = int(result["predicted_digit"])
    confidence_pct = float(result["confidence"]) * 100.0
    probs = [float(p) for p in result["class_probabilities"]]

    st.markdown(
        f"""
        <div class="result-hero-card">
            <div class="result-eyebrow">PREDICTED DIGIT</div>
            <div class="result-digit">{digit}</div>
            <div class="result-meta-row">
                <span class="confidence-pill">Confidence: {confidence_pct:.2f}%</span>
                <span class="status-pill-inline">● Inference Verified</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top-3 predicted classes summary
    top3_idx = np.argsort(probs)[::-1][:3]
    top3_html = '<div class="top3-grid">'
    for rank, cls_idx in enumerate(top3_idx, start=1):
        tile_cls = "top3-tile top3-tile-best" if rank == 1 else "top3-tile"
        top3_html += (
            f'<div class="{tile_cls}">'
            f'<div class="top3-rank">Rank #{rank}</div>'
            f'<div class="top3-digit">Digit {int(cls_idx)}</div>'
            f'<div class="top3-prob">{probs[int(cls_idx)] * 100:.2f}%</div>'
            f"</div>"
        )
    top3_html += "</div>"
    st.markdown(top3_html, unsafe_allow_html=True)

    # Coordinated horizontal bar chart for digits 0-9
    digit_labels = [str(d) for d in config.CLASS_LABELS]
    prob_df = pd.DataFrame(
        {
            "Digit": digit_labels,
            "Probability (%)": [p * 100.0 for p in probs],
            "Role": [
                "Predicted"
                if d == digit
                else ("Runner-up" if d in top3_idx else "Other")
                for d in config.CLASS_LABELS
            ],
        }
    )

    fig = px.bar(
        prob_df,
        x="Probability (%)",
        y="Digit",
        orientation="h",
        color="Role",
        color_discrete_map={
            "Predicted": theme["primary_accent"],
            "Runner-up": theme["secondary_accent"],
            "Other": theme["bar_muted"],
        },
        category_orders={"Digit": digit_labels},
        text=prob_df["Probability (%)"].map(lambda v: f"{v:.1f}%"),
        title="Class Probability Distribution (0–9)",
    )
    fig.update_traces(
        textposition="outside",
        textfont=dict(color=theme["primary_text"], size=11),
        showlegend=False,
        cliponaxis=False,
    )
    fig.update_layout(
        paper_bgcolor=theme["primary_surface"],
        plot_bgcolor=theme["primary_surface"],
        font=dict(
            color=theme["primary_text"],
            family="Inter, Segoe UI, sans-serif",
        ),
        title_font=dict(
            family="Space Grotesk, Inter, sans-serif",
            size=16,
            color=theme["primary_text"],
        ),
        xaxis=dict(
            range=[0, 116],
            title="Probability (%)",
            title_font=dict(color=theme["secondary_text"], size=12),
            tickfont=dict(color=theme["secondary_text"]),
            gridcolor=theme["grid"],
            zerolinecolor=theme["border"],
        ),
        yaxis=dict(
            title="Digit",
            title_font=dict(color=theme["secondary_text"], size=12),
            tickfont=dict(color=theme["primary_text"], size=12),
            type="category",
            autorange="reversed",
        ),
        height=345,
        margin=dict(l=22, r=42, t=46, b=24),
    )

    with st.container(border=True):
        st.plotly_chart(fig, width="stretch")

    with st.expander("View Exact Class Probabilities (0–9)"):
        table_df = pd.DataFrame(
            {
                "Digit": config.CLASS_LABELS,
                "Probability": [round(p, 6) for p in probs],
                "Confidence (%)": [f"{p * 100:.2f}%" for p in probs],
            }
        )
        st.dataframe(table_df, width="stretch", hide_index=True)


def render_awaiting_result_card() -> None:
    """Render clean placeholder in the right column before an inference is run."""
    st.markdown(
        """
        <div class="result-hero-card" style="padding: 2.6rem 1.5rem;">
            <div class="result-eyebrow">PREDICTED DIGIT</div>
            <div class="result-digit" style="opacity: 0.28;">—</div>
            <div class="result-meta-row">
                <span class="status-pill-inline">● Awaiting Input</span>
            </div>
            <p class="panel-note" style="margin: 1rem auto 0 auto; max-width: 38ch;">
                Upload a handwritten digit image or draw on the canvas on the left to
                view the predicted digit, confidence score, and probability distribution across 0–9.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_preprocessing_debug(
    original_image: Any,
    debug_info: dict[str, Any],
    expanded: bool = False,
) -> None:
    """Render actual preprocessing stage outputs in a compact collapsible expander."""
    with st.expander("Preprocessing Pipeline Preview", expanded=expanded):
        st.caption(
            "Input preprocessing: Grayscale → Crop → Center → Resize → Normalize"
        )
        c1, c2, c3, c4 = st.columns(4, gap="small")
        with c1:
            st.image(original_image, caption="1. Original Input", width="stretch")
        with c2:
            gray_caption = (
                "2. Grayscale (Inverted)"
                if debug_info["was_inverted"]
                else "2. Grayscale"
            )
            gray_disp = (
                debug_info["inverted"]
                if debug_info["was_inverted"] and debug_info["inverted"] is not None
                else debug_info["grayscale"]
            )
            st.image(gray_disp, caption=gray_caption, clamp=True, width="stretch")
        with c3:
            st.image(
                debug_info["cropped"],
                caption="3. Cropped & Centered",
                clamp=True,
                width="stretch",
            )
        with c4:
            st.image(
                debug_info["final_28x28_uint8"],
                caption="4. Final 28×28 Input",
                clamp=True,
                width="stretch",
            )

        bbox = debug_info["bbox"]
        bw, bh = debug_info["bbox_size"]
        s1, s2, s3, s4, s5 = st.columns(5, gap="small")
        s1.metric("Min Pixel", f"{debug_info['min_val']:.4f}")
        s2.metric("Max Pixel", f"{debug_info['max_val']:.4f}")
        s3.metric("Mean Intensity", f"{debug_info['mean_val']:.4f}")
        s4.metric("Input Shape", f"{debug_info['shape']}")
        s5.metric("BBox (W×H)", f"{bw}×{bh} px")
        st.caption(
            f"Bounding Box: `{bbox}` · Polarity Inverted: `{debug_info['was_inverted']}` · Dtype: `{debug_info['dtype']}`"
        )


def render_mnist_comparison_gallery(
    user_28x28_uint8: np.ndarray,
    predicted_digit: int,
    theme: dict[str, str],
) -> None:
    """Render 'YOUR HANDWRITING VS MNIST DATASET' side-by-side comparison gallery."""
    st.markdown(
        """
        <div class="comparison-banner">
            <div class="comparison-kicker">Visual Dataset Comparison</div>
            <div class="comparison-title">YOUR HANDWRITING VS MNIST DATASET</div>
            <p class="comparison-subtitle">
                Explore how different people write the same digit.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        samples = select_mnist_samples_for_digit(predicted_digit, count=5, seed_offset=0)
    except Exception as exc:
        st.warning(f"Unable to load MNIST reference samples: {exc}")
        return

    cols = st.columns(1 + len(samples), gap="medium")

    with cols[0]:
        with st.container(border=True):
            st.markdown('<span class="sample-badge-user">YOUR INPUT</span>', unsafe_allow_html=True)
            st.image(user_28x28_uint8, clamp=True, width="stretch")
            st.markdown(
                f'<div class="sample-meta">Preprocessed 28×28<br/>Predicted: <strong>Digit {predicted_digit}</strong></div>',
                unsafe_allow_html=True,
            )

    for slot_idx, ((train_idx, mnist_img), col) in enumerate(zip(samples, cols[1:]), start=1):
        cos_sim = compute_cosine_similarity(user_28x28_uint8, mnist_img)
        with col:
            with st.container(border=True):
                st.markdown('<span class="sample-badge-mnist">MNIST SAMPLE</span>', unsafe_allow_html=True)
                st.image(mnist_img, clamp=True, width="stretch")
                st.markdown(
                    f'<div class="sample-meta">Train #{train_idx} · Class {predicted_digit}</div>'
                    f'<div class="sim-pill">Cosine Sim: {cos_sim * 100:.1f}%</div>',
                    unsafe_allow_html=True,
                )

    st.caption(
        "Cosine Similarity is computed purely from normalized 28×28 pixel intensity vectors "
        "(dot product divided by L2 norms) and is separate from neural network softmax confidence."
    )


def render_alternative_interpretations(result: dict[str, Any]) -> None:
    """Render 'OTHER POSSIBLE INTERPRETATIONS' for the next two highest-probability classes."""
    probs = [float(p) for p in result["class_probabilities"]]
    ranked = [int(i) for i in np.argsort(probs)[::-1]]
    top_digit = ranked[0]
    alt_digits = ranked[1:3]

    st.markdown(
        f"""
        <div class="comparison-banner">
            <div class="comparison-kicker">Model Uncertainty Context</div>
            <div class="comparison-title">OTHER POSSIBLE INTERPRETATIONS</div>
            <p class="comparison-subtitle">
                Top predicted class: <strong>Digit {top_digit}</strong> ({probs[top_digit] * 100:.2f}% model probability).
                Below are the next two highest-probability classes from the neural network output alongside
                genuine MNIST training examples—shown for visual context, not as true labels.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        alt_cols = st.columns(2, gap="large")
        for rank_offset, (alt_digit, parent_col) in enumerate(zip(alt_digits, alt_cols), start=2):
            alt_prob_pct = probs[alt_digit] * 100.0
            alt_samples = select_mnist_samples_for_digit(alt_digit, count=3, seed_offset=rank_offset)
            with parent_col:
                with st.container(border=True):
                    st.markdown(
                        f"""
                        <div class="alt-header-card">
                            <div class="alt-title">Alternative #{rank_offset - 1}: Digit {alt_digit}</div>
                            <div class="alt-prob">Model Output Probability: {alt_prob_pct:.2f}%</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    sample_cols = st.columns(len(alt_samples), gap="small")
                    for (train_idx, mnist_img), s_col in zip(alt_samples, sample_cols):
                        with s_col:
                            st.image(
                                mnist_img,
                                caption=f"MNIST #{train_idx} (Class {alt_digit})",
                                clamp=True,
                                width="stretch",
                            )
    except Exception as exc:
        st.warning(f"Unable to load alternative MNIST comparison samples: {exc}")


def render_predict_page(model: Any, theme: dict[str, str]) -> None:
    """Render the responsive two-column Predict Digit dashboard."""
    if "upload_reset_nonce" not in st.session_state:
        st.session_state["upload_reset_nonce"] = 0
    if "canvas_reset_nonce" not in st.session_state:
        st.session_state["canvas_reset_nonce"] = 0

    col_left, col_right = st.columns([1.05, 1.25], gap="large")
    active_result: dict[str, Any] | None = None
    debug_payload: tuple[Any, dict[str, Any]] | None = None

    with col_left:
        with st.container(border=True):
            st.markdown(
                """
                <div class="panel-kicker">Input Source</div>
                <div class="panel-title">Select Input Method</div>
                """,
                unsafe_allow_html=True,
            )
            input_method = st.radio(
                "Input Method",
                options=["Upload Image", "Draw Digit"],
                horizontal=True,
                key="input_method_selector",
                label_visibility="collapsed",
            )

            if input_method == "Upload Image":
                st.markdown(
                    '<div class="panel-note">Upload a PNG, JPG, or JPEG image of a single handwritten digit (0–9).</div>',
                    unsafe_allow_html=True,
                )
                uploader_key = f"digit_uploader_{st.session_state['upload_reset_nonce']}"
                uploaded_file = st.file_uploader(
                    "Choose a handwritten digit image",
                    type=["png", "jpg", "jpeg"],
                    key=uploader_key,
                    label_visibility="collapsed",
                )

                if st.button(
                    "Clear / Reset Upload",
                    type="secondary",
                    use_container_width=True,
                    ):
                    disabled=uploaded_file is None and "last_upload_result" not in st.session_state,
                    key="reset_upload_btn",
            
                    st.session_state["upload_reset_nonce"] += 1
                    st.session_state.pop("last_upload_orig", None)
                    st.session_state.pop("last_upload_preview", None)
                    st.session_state.pop("last_upload_debug", None)
                    st.session_state.pop("last_upload_result", None)
                    st.session_state.pop("last_fingerprint", None)
                    st.rerun()

                if uploaded_file is not None:
                    file_bytes = uploaded_file.getvalue()
                    fingerprint = f"upload:{hashlib.sha256(file_bytes).hexdigest()}"
                    try:
                        orig_pil, debug_info = prepare_uploaded_with_debug(file_bytes)
                        result = predict_digit(
                            debug_info["model_input"][0],
                            model=model,
                            is_preprocessed=True,
                        )
                        preview_28x28 = debug_info["final_28x28_uint8"]
                        append_prediction_history(
                            "Upload",
                            preview_28x28,
                            result,
                            fingerprint=fingerprint,
                            original_image=orig_pil,
                        )
                        st.session_state["last_upload_orig"] = orig_pil
                        st.session_state["last_upload_preview"] = preview_28x28
                        st.session_state["last_upload_debug"] = debug_info
                        st.session_state["last_upload_result"] = result
                    except ValueError as exc:
                        st.warning(str(exc))
                        st.session_state.pop("last_upload_result", None)
                    except Exception as exc:
                        st.error(f"Could not process the uploaded image: {exc}")
                        st.session_state.pop("last_upload_result", None)

            else:
                st.markdown(
                    """
                    <div class="panel-kicker" style="margin-top:0.25rem;">Sketchpad Workspace</div>
                    <div class="panel-title" style="font-size:1.12rem;">Draw Your Digit</div>
                    <div class="panel-note">Draw a single digit from 0–9 inside the canvas.</div>
                    """,
                    unsafe_allow_html=True,
                )
                c_ctrl1, c_ctrl2 = st.columns([1, 1], gap="medium")
                with c_ctrl1:
                    stroke_width = st.slider(
                        "Brush Size",
                        min_value=8,
                        max_value=30,
                        value=config.CANVAS_STROKE_WIDTH,
                        step=2,
                        key="canvas_stroke_width",
                    )
                with c_ctrl2:
                    bg_mode = st.radio(
                        "Background Mode",
                        options=["Light Canvas", "Dark Canvas"],
                        horizontal=True,
                        key="canvas_bg_mode",
                    )

                is_light_canvas = bg_mode == "Light Canvas"
                bg_hex = "#FFFFFF" if is_light_canvas else "#000000"
                ink_hex = "#000000" if is_light_canvas else "#FFFFFF"

                canvas_key = f"digit_drawing_canvas_{st.session_state['canvas_reset_nonce']}"
                canvas_result = st_canvas(
                    fill_color="rgba(0, 0, 0, 0)",
                    stroke_width=stroke_width,
                    stroke_color=ink_hex,
                    background_color=bg_hex,
                    update_streamlit=True,
                    height=config.CANVAS_SIZE,
                    width=config.CANVAS_SIZE,
                    drawing_mode="freedraw",
                    return_image_data=True,
                    key=canvas_key,
                )

                btn_col1, btn_col2 = st.columns([1.4, 1], gap="small")
                with btn_col1:
                    predict_clicked = st.button(
                        "Predict Digit",
                        type="primary",
                        width="stretch",
                        key="predict_drawn_btn",
                    )
                with btn_col2:
                    if st.button(
                        "Clear",
                        type="secondary",
                        width="stretch",
                        key="reset_canvas_btn",
                    ):
                        st.session_state["canvas_reset_nonce"] += 1
                        st.session_state.pop("last_draw_orig", None)
                        st.session_state.pop("last_draw_debug", None)
                        st.session_state.pop("last_draw_preview", None)
                        st.session_state.pop("last_draw_result", None)
                        st.session_state.pop("last_fingerprint", None)
                        st.rerun()

                if predict_clicked:
                    try:
                        composited_pil, debug_info = prepare_canvas_with_debug(
                            canvas_result.image_data,
                            background_hex=bg_hex,
                        )
                        result = predict_digit(
                            debug_info["model_input"][0],
                            model=model,
                            is_preprocessed=True,
                        )
                        preview_28x28 = debug_info["final_28x28_uint8"]
                        fingerprint = (
                            f"draw:{hashlib.sha256(preview_28x28.tobytes()).hexdigest()}"
                        )
                        append_prediction_history(
                            "Drawing",
                            preview_28x28,
                            result,
                            fingerprint=fingerprint,
                            original_image=composited_pil,
                        )
                        st.session_state["last_draw_orig"] = composited_pil
                        st.session_state["last_draw_debug"] = debug_info
                        st.session_state["last_draw_preview"] = preview_28x28
                        st.session_state["last_draw_result"] = result
                    except ValueError as exc:
                        st.warning(str(exc))
                    except Exception as exc:
                        st.error(f"Prediction failed for the drawn image: {exc}")

        # Previews (Original + Preprocessed 28x28)
        if input_method == "Upload Image" and "last_upload_result" in st.session_state:
            active_result = st.session_state["last_upload_result"]
            orig_img = st.session_state["last_upload_orig"]
            prev_28 = st.session_state["last_upload_preview"]
            debug_payload = (orig_img, st.session_state["last_upload_debug"])
            with st.container(border=True):
                st.markdown('<div class="panel-kicker">Input Previews</div>', unsafe_allow_html=True)
                p1, p2 = st.columns(2, gap="medium")
                with p1:
                    st.image(orig_img, caption=f"Original ({orig_img.width}×{orig_img.height})", width="stretch")
                with p2:
                    st.image(prev_28, caption="Preprocessed 28×28", clamp=True, width="stretch")

        elif input_method == "Draw Digit" and "last_draw_result" in st.session_state:
            active_result = st.session_state["last_draw_result"]
            orig_img = st.session_state["last_draw_orig"]
            prev_28 = st.session_state["last_draw_preview"]
            debug_payload = (orig_img, st.session_state["last_draw_debug"])
            with st.container(border=True):
                st.markdown('<div class="panel-kicker">Input Previews</div>', unsafe_allow_html=True)
                p1, p2 = st.columns(2, gap="medium")
                with p1:
                    st.image(orig_img, caption="Canvas Capture", clamp=True, width="stretch")
                with p2:
                    st.image(prev_28, caption="Preprocessed 28×28", clamp=True, width="stretch")

    with col_right:
        if active_result is not None:
            render_prediction_results(active_result, theme)
        else:
            render_awaiting_result_card()

    if debug_payload is not None:
        render_preprocessing_debug(debug_payload[0], debug_payload[1], expanded=False)

    if active_result is not None and debug_payload is not None:
        user_28x28 = debug_payload[1]["final_28x28_uint8"]
        pred_digit = int(active_result["predicted_digit"])
        render_mnist_comparison_gallery(user_28x28, pred_digit, theme)
        render_alternative_interpretations(active_result)
    else:
        st.markdown(
            """
            <div class="comparison-banner">
                <div class="comparison-kicker">Visual Dataset Comparison</div>
                <div class="comparison-title">YOUR HANDWRITING VS MNIST DATASET</div>
                <p class="comparison-subtitle">
                    Explore how different people write the same digit. Upload an image or draw a digit
                    above to compare your input side-by-side with genuine MNIST training samples.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_history_page() -> None:
    """Render the Prediction History page with clean Arctic Tech cards."""
    history: list[dict[str, Any]] = st.session_state.get("prediction_history", [])

    header_col, btn_col = st.columns([3.2, 1], vertical_alignment="center")
    with header_col:
        st.markdown(
            f"""
            <div class="panel-kicker">Session Telemetry</div>
            <div class="panel-title">Prediction History ({len(history)})</div>
            <div class="panel-note">Chronological record of digit classifications during the current session.</div>
            """,
            unsafe_allow_html=True,
        )
    with btn_col:
        if st.button(
            "Clear History",
            width="stretch",
            disabled=len(history) == 0,
            type="secondary",
            key="clear_history_btn",
        ):
            st.session_state["prediction_history"] = []
            st.session_state.pop("last_fingerprint", None)
            st.rerun()

    if not history:
        st.markdown(
            """
            <div class="arctic-card" style="text-align:center; padding: 2.6rem 1.5rem;">
                <div class="panel-kicker">No Predictions Yet</div>
                <div class="panel-title">Session History Is Empty</div>
                <p class="panel-note" style="margin: 0.45rem auto 0 auto; max-width: 42ch;">
                    Run an inference from <strong>Predict Digit</strong> via image upload or the
                    drawing canvas to populate your prediction log here.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    for idx, item in enumerate(history, start=1):
        with st.container(border=True):
            c_num, c_img, c_pred, c_meta = st.columns(
                [0.65, 0.85, 1.5, 2.2], vertical_alignment="center"
            )
            with c_num:
                st.markdown(
                    f'<div class="kpi-label">Entry</div><div class="kpi-value kpi-accent">#{idx}</div>',
                    unsafe_allow_html=True,
                )
            with c_img:
                st.image(
                    item.get("original_thumbnail", item["thumbnail"]),
                    caption="Input",
                    width=68,
                    clamp=True,
                )
            with c_pred:
                st.markdown(
                    f'<div class="kpi-label">Predicted Digit</div>'
                    f'<div class="kpi-value">{item["predicted_digit"]} '
                    f'<span style="font-size:0.9rem;font-weight:600;color:var(--arctic-success);">'
                    f'({item["confidence"] * 100:.2f}%)</span></div>',
                    unsafe_allow_html=True,
                )
            with c_meta:
                probs = item["probabilities"]
                top3_idx = np.argsort(probs)[::-1][:3]
                top3_str = " · ".join(f"{int(d)}: {probs[int(d)] * 100:.1f}%" for d in top3_idx)
                st.markdown(
                    f"**Source:** `{item['source']}` &nbsp;·&nbsp; **Time:** `{item['timestamp']}`  \n"
                    f"Top 3: `{top3_str}`"
                )


def render_about_page(
    model: Any,
    eval_results: dict[str, Any] | None,
    training_history: dict[str, Any] | None,
    theme: dict[str, str],
) -> None:
    """Render the About DIGIT.AI page with overview, dataset, architecture, evaluation & stack."""
    st.markdown(
        """
        <div class="panel-kicker">Documentation & Evaluation</div>
        <div class="panel-title">About DIGIT.AI</div>
        <div class="panel-note">
            System overview, MNIST dataset profile, Deep Neural Network topology, and verified test performance.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Project Overview
    with st.container(border=True):
        st.markdown(
            """
            <div class="panel-kicker">Project Overview</div>
            <div class="panel-title" style="font-size:1.15rem;">What DIGIT.AI Does & How It Works</div>
            <p class="panel-note" style="margin-bottom:0.5rem;">
                <strong>DIGIT.AI</strong> classifies handwritten digits (<code>0–9</code>) from uploaded images
                or interactive sketchpad drawings in real time. Converting freehand handwriting into structured
                numerical labels is a foundational computer vision problem underlying form digitization,
                postal sorting, and optical character recognition.
            </p>
            <p class="panel-note" style="margin-bottom:0;">
                Each input is converted to grayscale, polarity-aligned to white-on-black, cropped to its
                foreground bounding box, centered by center-of-mass on a 28×28 canvas, normalized to
                <code>[0, 1]</code>, flattened into 784 features, and passed through a trained TensorFlow/Keras
                Deep Neural Network producing softmax probabilities across all 10 digit classes.
            </p>
            """,
            unsafe_allow_html=True,
        )

    # Dataset Information
    st.markdown("#### Dataset")
    d1, d2, d3, d4, d5 = st.columns(5)
    dataset_cards = [
        (d1, "Dataset", "MNIST", ""),
        (d2, "Training Images", "60,000", "kpi-accent"),
        (d3, "Testing Images", "10,000", "kpi-accent"),
        (d4, "Image Size", "28 × 28 Grayscale", ""),
        (d5, "Classes", "10 (0–9)", ""),
    ]
    for col, lbl, val, extra_cls in dataset_cards:
        with col:
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-label">{lbl}</div>'
                f'<div class="kpi-value {extra_cls}">{val}</div></div>',
                unsafe_allow_html=True,
            )

    # DNN Architecture
    with st.container(border=True):
        st.markdown(
            '<div class="panel-kicker">Model Architecture</div>'
            '<div class="panel-title" style="font-size:1.12rem;">Deep Neural Network Layers</div>',
            unsafe_allow_html=True,
        )
        arch_df = pd.DataFrame(
            [
                {"Stage": "1", "Layer": "Flatten", "Configuration": "784 input features (28×28 grayscale)", "Activation": "—"},
                {"Stage": "2", "Layer": "Dense", "Configuration": "256 neurons", "Activation": "ReLU"},
                {"Stage": "3", "Layer": "Dropout", "Configuration": "Rate = 0.2", "Activation": "—"},
                {"Stage": "4", "Layer": "Dense", "Configuration": "128 neurons", "Activation": "ReLU"},
                {"Stage": "5", "Layer": "Dropout", "Configuration": "Rate = 0.2", "Activation": "—"},
                {"Stage": "6", "Layer": "Output Dense", "Configuration": "10 neurons", "Activation": "Softmax"},
            ]
        )
        st.dataframe(arch_df, width="stretch", hide_index=True)

        summary_buf = io.StringIO()
        model.summary(print_fn=lambda line: summary_buf.write(line + "\n"))
        with st.expander("Keras Model Summary (Loaded Weights)"):
            st.code(summary_buf.getvalue(), language="text")

    # Technologies Used (strictly those used in the project)
    with st.container(border=True):
        st.markdown(
            """
            <div class="panel-kicker">Tech Stack</div>
            <div class="panel-title" style="font-size:1.1rem;">Technologies Used</div>
            <div class="tech-chip-grid">
                <span class="tech-chip">Python 3.10</span>
                <span class="tech-chip">TensorFlow / Keras</span>
                <span class="tech-chip">NumPy</span>
                <span class="tech-chip">Pandas</span>
                <span class="tech-chip">Streamlit</span>
                <span class="tech-chip">Scikit-learn</span>
                <span class="tech-chip">Matplotlib</span>
                <span class="tech-chip">Plotly</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Evaluation Metrics from actual JSON
    st.markdown("#### Evaluation (Measured on the Held-Out MNIST Test Dataset)")
    st.caption(
        "All evaluation metrics below are loaded directly from `outputs/evaluation_results.json` and "
        "`outputs/classification_report.txt` on the 10,000-image MNIST test set."
    )
    if eval_results is None:
        st.warning(
            f"Evaluation results file `{config.EVALUATION_RESULTS_PATH}` was not found. "
            "Run `python -m src.evaluate` to generate actual test metrics."
        )
        return

    test_acc = float(eval_results["test_accuracy"]) * 100.0
    test_loss = float(eval_results["test_loss"])
    macro_f1 = float(eval_results["macro_avg"]["f1_score"]) * 100.0
    n_test = int(eval_results["num_test_samples"])

    e1, e2, e3, e4 = st.columns(4)
    eval_cards = [
        (e1, "Test Accuracy", f"{test_acc:.2f}%", "kpi-success"),
        (e2, "Test Loss", f"{test_loss:.6f}", "kpi-accent"),
        (e3, "Macro F1-Score", f"{macro_f1:.2f}%", "kpi-success"),
        (e4, "Test Samples", f"{n_test:,}", ""),
    ]
    for col, lbl, val, extra_cls in eval_cards:
        with col:
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-label">{lbl}</div>'
                f'<div class="kpi-value {extra_cls}">{val}</div></div>',
                unsafe_allow_html=True,
            )

    if "per_class_metrics" in eval_results:
        per_class = eval_results["per_class_metrics"]
        pc_df = pd.DataFrame(
            [
                {
                    "Digit": digit,
                    "Precision": round(float(vals["precision"]), 4),
                    "Recall": round(float(vals["recall"]), 4),
                    "F1-Score": round(float(vals["f1_score"]), 4),
                    "Support": int(vals["support"]),
                }
                for digit, vals in per_class.items()
            ]
        )
        with st.container(border=True):
            st.markdown(
                '<div class="panel-kicker">Per-Class Breakdown</div>'
                '<div class="panel-title" style="font-size:1.1rem;">Classification Report & Metrics</div>',
                unsafe_allow_html=True,
            )
            st.dataframe(pc_df, width="stretch", hide_index=True)

            report_txt = load_classification_report_text()
            if report_txt is not None:
                with st.expander("View Full Classification Report (outputs/classification_report.txt)"):
                    st.code(report_txt, language="text")

    # Theme-aware Charts (Confusion Matrix & Training History from JSON)
    chart_c1, chart_c2 = st.columns(2, gap="large")
    if "confusion_matrix" in eval_results:
        cm = np.asarray(eval_results["confusion_matrix"], dtype=int)
        labels = [str(d) for d in config.CLASS_LABELS]
        cm_fig = px.imshow(
            cm,
            x=labels,
            y=labels,
            text_auto=True,
            color_continuous_scale=[
                theme["secondary_surface"],
                theme["heatmap_mid"],
                theme["primary_accent"],
            ],
            labels=dict(x="Predicted Digit", y="True Digit", color="Count"),
            title=f"Confusion Matrix (Test Accuracy: {test_acc:.2f}%)",
        )
        cm_fig.update_layout(
            paper_bgcolor=theme["primary_surface"],
            plot_bgcolor=theme["primary_surface"],
            font=dict(color=theme["primary_text"], family="Inter, sans-serif"),
            title_font=dict(family="Space Grotesk, sans-serif", size=15, color=theme["primary_text"]),
            coloraxis_colorbar=dict(
                tickfont=dict(color=theme["secondary_text"]),
                title_font=dict(color=theme["secondary_text"]),
            ),
            height=420,
            margin=dict(l=20, r=20, t=50, b=20),
        )
        cm_fig.update_xaxes(type="category", tickfont=dict(color=theme["primary_text"]))
        cm_fig.update_yaxes(type="category", tickfont=dict(color=theme["primary_text"]))
        with chart_c1:
            with st.container(border=True):
                st.plotly_chart(cm_fig, width="stretch")

    if training_history is not None and "accuracy" in training_history:
        epochs = list(range(1, len(training_history["accuracy"]) + 1))
        hist_fig = go.Figure()
        hist_fig.add_trace(
            go.Scatter(
                x=epochs,
                y=[v * 100.0 for v in training_history["accuracy"]],
                mode="lines+markers",
                name="Train Accuracy (%)",
                line=dict(color=theme["primary_accent"], width=2.5),
            )
        )
        hist_fig.add_trace(
            go.Scatter(
                x=epochs,
                y=[v * 100.0 for v in training_history["val_accuracy"]],
                mode="lines+markers",
                name="Val Accuracy (%)",
                line=dict(color=theme["success"], width=2.5, dash="dash"),
            )
        )
        hist_fig.update_layout(
            title="Training & Validation Accuracy (%)",
            paper_bgcolor=theme["primary_surface"],
            plot_bgcolor=theme["primary_surface"],
            font=dict(color=theme["primary_text"], family="Inter, sans-serif"),
            title_font=dict(family="Space Grotesk, sans-serif", size=15, color=theme["primary_text"]),
            xaxis=dict(
                title="Epoch",
                gridcolor=theme["grid"],
                tickfont=dict(color=theme["secondary_text"]),
                title_font=dict(color=theme["secondary_text"]),
            ),
            yaxis=dict(
                title="Accuracy (%)",
                gridcolor=theme["grid"],
                tickfont=dict(color=theme["secondary_text"]),
                title_font=dict(color=theme["secondary_text"]),
            ),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
                font=dict(color=theme["primary_text"]),
            ),
            height=420,
            margin=dict(l=20, r=20, t=55, b=20),
        )
        with chart_c2:
            with st.container(border=True):
                st.plotly_chart(hist_fig, width="stretch")


def main() -> None:
    """Render the Arctic Tech Handwritten Digit Recognition dashboard."""
    if "theme_mode" not in st.session_state:
        st.session_state["theme_mode"] = "Light"
    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = []

    theme = get_active_theme()
    st.markdown(build_theme_css(theme), unsafe_allow_html=True)

    eval_results = load_evaluation_results()
    training_history = load_training_history()

    active_page = render_sidebar()
    render_main_header(theme)

    try:
        model = get_cached_model()
    except FileNotFoundError:
        st.error(
            f"Trained model file not found at `{config.MODEL_PATH}`.\n\n"
            "Train and save the DNN model first by running:\n"
            "```powershell\n"
            "python -m src.train\n"
            "python -m src.evaluate\n"
            "```"
        )
        return
    except Exception as exc:
        st.error(f"Failed to load the trained DNN model: {exc}")
        return

    if active_page == "Predict Digit":
        render_predict_page(model, theme=theme)
    elif active_page == "Prediction History":
        render_history_page()
    else:
        render_about_page(
            model=model,
            eval_results=eval_results,
            training_history=training_history,
            theme=theme,
        )


if __name__ == "__main__":
    main()

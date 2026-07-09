"""
AI-Powered Virtual Try-On System
==================================
Polished Streamlit UI — purple/pink dark theme
Pages: Try On · Browse Catalog · My Style Profile · Outfit Builder
"""

from __future__ import annotations

import io
import json
import logging
import os
import pickle
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from PIL import Image

# ─── Page config (must be first Streamlit call) ─────────────────────────────
st.set_page_config(
    page_title="AI Virtual Try-On",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

    /* ── Global ── */
    html, body, [class*="css"] {
        font-family: 'Inter', 'Space Grotesk', system-ui, sans-serif;
    }
    .stApp {
        background: #0F0B1E !important;
    }
    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #13102A 0%, #1A1530 100%) !important;
        border-right: 1px solid #2D2550 !important;
    }
    [data-testid="stSidebar"] * { color: #F5F3FF !important; }
    [data-testid="stSidebarContent"] { padding: 1.5rem 1rem; }

    /* ── Radio nav ── */
    [data-testid="stSidebar"] .stRadio label {
        background: transparent;
        border-radius: 10px;
        padding: 8px 14px;
        display: block;
        cursor: pointer;
        transition: background 0.2s;
        font-size: 0.95rem;
        font-weight: 500;
        color: #C4B5FD !important;
        margin: 2px 0;
    }
    [data-testid="stSidebar"] .stRadio label:hover {
        background: #2D2550 !important;
    }
    [data-testid="stSidebar"] [aria-checked="true"] + label,
    [data-testid="stSidebar"] .stRadio [data-checked="true"] label {
        background: linear-gradient(135deg, #7C3AED22, #C026D322) !important;
        border-left: 3px solid #A855F7 !important;
        color: #F5F3FF !important;
    }

    /* ── Headings ── */
    h1 {
        font-family: 'Space Grotesk', sans-serif !important;
        background: linear-gradient(135deg, #A855F7, #EC4899) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
        background-clip: text !important;
        font-weight: 700 !important;
        font-size: 2.2rem !important;
    }
    h2, h3 { color: #F5F3FF !important; font-weight: 600 !important; }
    p, li  { color: #C4B5FD !important; }
    label  { color: #DDD6FE !important; }
    .stCaption { color: #7C3AED !important; }

    /* ── Cards ── */
    .vt-card {
        background: #1A1530;
        border: 1px solid #2D2550;
        border-radius: 16px;
        padding: 14px;
        transition: border-color 0.25s, transform 0.2s, box-shadow 0.2s;
        position: relative;
        overflow: hidden;
    }
    .vt-card:hover {
        border-color: #7C3AED;
        transform: translateY(-3px);
        box-shadow: 0 8px 30px #7C3AED33;
    }
    .vt-card-title {
        font-size: 0.88rem;
        font-weight: 600;
        color: #F5F3FF;
        margin: 8px 0 4px;
        line-height: 1.3;
    }
    .vt-card-price {
        font-size: 0.9rem;
        font-weight: 700;
        background: linear-gradient(135deg, #A855F7, #EC4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .vt-card-badges { margin-top: 4px; }

    /* ── Upload zones ── */
    [data-testid="stFileUploader"] {
        background: #1A1530 !important;
        border: 2px dashed #3D2C7A !important;
        border-radius: 16px !important;
        transition: border-color 0.2s !important;
    }
    [data-testid="stFileUploader"]:hover {
        border-color: #7C3AED !important;
    }
    [data-testid="stFileUploader"] section { padding: 1.5rem !important; }

    /* ── Gradient button (primary) ── */
    .stButton > button[kind="primary"],
    .grad-btn button,
    div[data-testid="stButton"] > button {
        background: linear-gradient(135deg, #7C3AED 0%, #C026D3 100%) !important;
        color: #fff !important;
        border: none !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        padding: 0.6rem 1.2rem !important;
        transition: opacity 0.2s, transform 0.15s !important;
        box-shadow: 0 4px 20px #7C3AED44 !important;
        letter-spacing: 0.01em !important;
    }
    div[data-testid="stButton"] > button:hover {
        opacity: 0.88 !important;
        transform: translateY(-1px) !important;
    }
    div[data-testid="stButton"] > button:active {
        transform: translateY(0) !important;
    }

    /* ── Download button ── */
    [data-testid="stDownloadButton"] button {
        background: #1A1530 !important;
        color: #A855F7 !important;
        border: 1px solid #7C3AED !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }
    [data-testid="stDownloadButton"] button:hover {
        background: #2D2550 !important;
    }

    /* ── Select / Input ── */
    [data-testid="stSelectbox"] > div,
    [data-testid="stTextInput"] > div > div {
        background: #1A1530 !important;
        border: 1px solid #2D2550 !important;
        border-radius: 10px !important;
        color: #F5F3FF !important;
    }
    [data-baseweb="select"] { background: #1A1530 !important; }
    [data-baseweb="select"] * { color: #F5F3FF !important; background: #1A1530 !important; }
    [data-baseweb="popover"] { background: #1A1530 !important; }

    /* ── Slider ── */
    [data-testid="stSlider"] .stSlider div[role="slider"] {
        background: linear-gradient(135deg, #7C3AED, #C026D3) !important;
    }

    /* ── Metrics ── */
    [data-testid="stMetric"] {
        background: #1A1530;
        border: 1px solid #2D2550;
        border-radius: 14px;
        padding: 1rem 1.2rem;
    }
    [data-testid="stMetricLabel"]  { color: #A78BFA !important; font-size: 0.8rem !important; }
    [data-testid="stMetricValue"]  { color: #F5F3FF !important; font-size: 1.8rem !important; font-weight: 700 !important; }

    /* ── Result box ── */
    .result-box {
        background: #1A1530;
        border: 2px solid #7C3AED;
        border-radius: 20px;
        padding: 18px;
        box-shadow: 0 0 40px #7C3AED22;
    }

    /* ── Similar row card ── */
    .sim-card {
        background: #1A1530;
        border: 1px solid #2D2550;
        border-radius: 14px;
        padding: 10px;
        text-align: center;
        transition: border-color 0.2s;
    }
    .sim-card:hover { border-color: #C026D3; }

    /* ── Badge ── */
    .badge {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 20px;
        font-size: 0.72rem;
        font-weight: 600;
        margin: 2px 1px;
    }
    .badge-purple { background:#7C3AED22; color:#A855F7; border:1px solid #7C3AED44; }
    .badge-pink   { background:#C026D322; color:#E879F9; border:1px solid #C026D344; }
    .badge-gray   { background:#2D2550;   color:#A78BFA; border:1px solid #3D3060;   }

    /* ── Score bar ── */
    .score-bar-bg  { background:#2D2550; border-radius:8px; height:6px; width:100%; overflow:hidden; }
    .score-bar-fg  { background:linear-gradient(90deg,#7C3AED,#C026D3); border-radius:8px; height:6px; }

    /* ── Outfit board ── */
    .outfit-board {
        background: linear-gradient(135deg, #1A1530, #13102A);
        border: 1px solid #3D2C7A;
        border-radius: 20px;
        padding: 20px;
        margin-bottom: 24px;
        position: relative;
    }
    .outfit-board-title {
        font-size: 1rem;
        font-weight: 700;
        color: #A855F7;
        margin-bottom: 4px;
    }

    /* ── Section divider ── */
    .vt-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, #3D2C7A, transparent);
        margin: 24px 0;
    }

    /* ── Status messages override ── */
    [data-testid="stAlert"] {
        background: #1A1530 !important;
        border: 1px solid #3D2C7A !important;
        border-radius: 12px !important;
        color: #DDD6FE !important;
    }

    /* ── Spinner ── */
    [data-testid="stSpinner"] { color: #A855F7 !important; }

    /* ── Expander ── */
    [data-testid="stExpander"] {
        background: #1A1530 !important;
        border: 1px solid #2D2550 !important;
        border-radius: 12px !important;
    }
    [data-testid="stExpander"] summary { color: #A78BFA !important; }

    /* ── Dataframe ── */
    [data-testid="stDataFrame"] { background: #1A1530 !important; border-radius: 12px !important; }

    /* ── Toggle ── */
    [data-testid="stToggle"] span { background: #3D2C7A !important; }

    /* ── Hide branding ── */
    #MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }

    /* ── Multiselect ── */
    [data-baseweb="tag"] {
        background: linear-gradient(135deg, #7C3AED33, #C026D333) !important;
        border: 1px solid #7C3AED !important;
        border-radius: 8px !important;
        color: #F5F3FF !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─── Constants & paths ───────────────────────────────────────────────────────
CATALOG_PATH   = Path("data/catalog.csv")
ENRICHED_PATH  = Path("data/catalog_enriched.csv")
EMBEDDING_PATH = Path("data/embeddings/catalog_embeddings.pkl")
EMB_NPY_PATH   = Path("data/embeddings/embeddings.npy")
IDS_NPY_PATH   = Path("data/embeddings/item_ids.npy")
PROFILES_DIR   = Path("data/user_profiles")
PROFILES_DIR.mkdir(parents=True, exist_ok=True)

CATEGORIES = ["All", "Tops", "Bottoms", "Dresses", "Outerwear", "Footwear", "Accessories"]
STYLES     = ["All", "Casual", "Formal", "Streetwear", "Classic", "Bohemian", "Elegant", "Sporty", "Vintage"]
GENDERS    = ["All", "men", "women", "unisex"]

STYLE_AXES = ["Casual", "Formal", "Sporty", "Elegant", "Streetwear"]

TRYON_MESSAGES = [
    "🔍 Detecting your pose…",
    "📐 Measuring your proportions…",
    "✂️ Segmenting the garment…",
    "🧵 Draping the fabric…",
    "🎨 Blending colours naturally…",
    "✨ Adding final touches…",
]


# ─── Helpers ─────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_catalog() -> pd.DataFrame:
    path = ENRICHED_PATH if ENRICHED_PATH.exists() else CATALOG_PATH
    if path.exists():
        df = pd.read_csv(path)
        df["image_url"] = df["image_url"].str.replace("'", "", regex=False).str.strip()
        return df
    return pd.DataFrame()


@st.cache_resource(show_spinner=False)
def load_new_engine():
    if EMB_NPY_PATH.exists() and IDS_NPY_PATH.exists():
        try:
            from backend.app.services.similarity import SimilarityEngine
            cat_path = ENRICHED_PATH if ENRICHED_PATH.exists() else CATALOG_PATH
            return SimilarityEngine(EMB_NPY_PATH, cat_path, IDS_NPY_PATH)
        except Exception as exc:
            logger.warning("SimilarityEngine load failed: %s", exc)
    return None


@st.cache_resource(show_spinner=False)
def load_embeddings() -> dict:
    if EMBEDDING_PATH.exists():
        with open(EMBEDDING_PATH, "rb") as fh:
            return pickle.load(fh)
    return {}


@st.cache_resource(show_spinner=False)
def get_similarity_engine(catalog, embeddings_dict):
    if catalog.empty or not embeddings_dict:
        return None
    from modules.recommendation import SimilaritySearch
    return SimilaritySearch(embeddings_dict, catalog)


@st.cache_resource(show_spinner=False)
def get_outfit_engine(catalog):
    if catalog.empty:
        return None
    from backend.app.services.outfit_generator import OutfitGenerator
    return OutfitGenerator()


def load_image_from_url(url: str, size=(280, 360)) -> Image.Image:
    try:
        resp = requests.get(url.strip(), timeout=8)
        resp.raise_for_status()
        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
        return img.resize(size, Image.LANCZOS)
    except Exception:
        from utils.image_utils import create_placeholder_image
        return create_placeholder_image(size[0], size[1])


def get_user_id() -> str:
    if "user_id" not in st.session_state:
        st.session_state["user_id"] = str(uuid.uuid4())[:8]
    return st.session_state["user_id"]


def get_personalization_engine(user_id: str):
    from modules.recommendation import PersonalizationEngine
    return PersonalizationEngine(user_id)


def get_user_profile():
    from backend.app.services.user_profile import UserProfile
    return UserProfile


def badge(text: str, kind: str = "purple") -> str:
    return f'<span class="badge badge-{kind}">{text}</span>'


def score_bar(score: float, label: str = "") -> str:
    pct = int(score * 100)
    return (
        f'<div style="margin:6px 0">'
        f'<div style="display:flex;justify-content:space-between;margin-bottom:3px">'
        f'<span style="font-size:0.72rem;color:#A78BFA">{label}</span>'
        f'<span style="font-size:0.72rem;color:#7C3AED;font-weight:600">{pct}%</span>'
        f'</div>'
        f'<div class="score-bar-bg"><div class="score-bar-fg" style="width:{pct}%"></div></div>'
        f'</div>'
    )


def divider():
    st.markdown('<div class="vt-divider"></div>', unsafe_allow_html=True)


def coherence_donut(score: float, size: int = 160):
    """Plotly donut chart as a circular progress indicator."""
    remaining = 100 - score
    fig = go.Figure(go.Pie(
        values=[score, remaining],
        hole=0.72,
        marker=dict(
            colors=["#A855F7", "#2D2550"],
            line=dict(width=0),
        ),
        textinfo="none",
        hoverinfo="none",
        sort=False,
        direction="clockwise",
    ))
    fig.add_annotation(
        text=f"<b>{score:.0f}</b>",
        x=0.5, y=0.55,
        font=dict(size=22, color="#F5F3FF", family="Space Grotesk"),
        showarrow=False,
    )
    fig.add_annotation(
        text="/100",
        x=0.5, y=0.38,
        font=dict(size=11, color="#A78BFA"),
        showarrow=False,
    )
    fig.update_layout(
        showlegend=False,
        margin=dict(l=0, r=0, t=0, b=0),
        width=size, height=size,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def radar_chart(style_vals: dict):
    categories = list(style_vals.keys())
    values     = list(style_vals.values())
    values_closed = values + [values[0]]
    categories_closed = categories + [categories[0]]
    fig = go.Figure(go.Scatterpolar(
        r=values_closed,
        theta=categories_closed,
        fill="toself",
        fillcolor="rgba(124, 58, 237, 0.25)",
        line=dict(color="#A855F7", width=2),
        marker=dict(color="#C026D3", size=6),
    ))
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            angularaxis=dict(
                tickfont=dict(size=12, color="#DDD6FE"),
                linecolor="#3D2C7A",
            ),
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                tickfont=dict(size=9, color="#7C3AED"),
                gridcolor="#2D2550",
                linecolor="#3D2C7A",
            ),
        ),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#DDD6FE"),
        margin=dict(l=40, r=40, t=20, b=20),
        height=300,
    )
    return fig


def compute_style_distribution(liked_df: pd.DataFrame) -> dict:
    """Compute style axis percentages from liked items."""
    base = {s: 5 for s in STYLE_AXES}
    if liked_df.empty:
        return base
    for _, row in liked_df.iterrows():
        s = str(row.get("style", "")).strip()
        for axis in STYLE_AXES:
            if axis.lower() in s.lower():
                base[axis] = min(100, base[axis] + 20)
    total = sum(base.values()) or 1
    return {k: round(v / total * 100) for k, v in base.items()}


# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        """
        <div style="text-align:center;margin-bottom:1.5rem">
          <div style="font-size:2.5rem">✨</div>
          <div style="font-family:'Space Grotesk',sans-serif;font-size:1.3rem;
               font-weight:700;background:linear-gradient(135deg,#A855F7,#EC4899);
               -webkit-background-clip:text;-webkit-text-fill-color:transparent;
               background-clip:text">AI Try-On</div>
          <div style="font-size:0.72rem;color:#7C3AED;margin-top:4px;letter-spacing:0.08em">
               POWERED BY CLIP · OOTDIFFUSION</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    NAV_OPTIONS = [
        "🏠 Home", "✨ Try On", "👗 Browse Catalog", "🤖 AI Picks",
        "💫 My Style Profile", "🎯 Outfit Builder", "⚙️ Account",
    ]
    if "nav_radio" not in st.session_state:
        st.session_state["nav_radio"] = "🏠 Home"
    if "pending_nav" in st.session_state:
        st.session_state["nav_radio"] = st.session_state.pop("pending_nav")

    page = st.radio(
        "Navigation",
        NAV_OPTIONS,
        key="nav_radio",
        label_visibility="collapsed",
    )

    divider()

    uid = get_user_id()
    is_guest = st.session_state.get("account_name") is None
    acct_label = st.session_state.get("account_name", "Guest")
    st.markdown(
        f"""
        <div style="background:#1A1530;border:1px solid #2D2550;border-radius:12px;
             padding:12px;margin-bottom:1rem">
          <div style="font-size:0.72rem;color:#7C3AED;letter-spacing:0.05em;margin-bottom:4px">
               {"GUEST MODE" if is_guest else "SIGNED IN AS"}</div>
          <div style="font-family:monospace;color:#A855F7;font-size:0.9rem">
               {acct_label if not is_guest else uid}</div>
          <div style="font-size:0.7rem;color:#4B3C7A;margin-top:4px">
               {"Set a name in ⚙️ Account to persist your profile" if is_guest else "Likes & try-ons saved to this profile"}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div style="font-size:0.7rem;color:#3D2C7A;text-align:center">'
        'CLIP · MediaPipe · OOTDiffusion · Streamlit</div>',
        unsafe_allow_html=True,
    )


# ─── Load data ───────────────────────────────────────────────────────────────
catalog     = load_catalog()
new_engine  = load_new_engine()
embeddings  = load_embeddings()
sim_engine  = new_engine or (get_similarity_engine(catalog, embeddings) if not catalog.empty else None)
out_engine  = get_outfit_engine(catalog)
UserProfile = get_user_profile()


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PAGE 0 — HOME / LANDING                                                ║
# ╚══════════════════════════════════════════════════════════════════════════╝
if page == "🏠 Home":
    st.markdown(
        '<div style="text-align:center;padding:40px 10px 20px">'
        '<div style="font-size:0.8rem;color:#C026D3;letter-spacing:0.15em;'
        'font-weight:600;margin-bottom:10px">AI-POWERED VIRTUAL TRY-ON</div>'
        '<div style="font-size:2.6rem;font-weight:800;line-height:1.15;'
        'background:linear-gradient(135deg,#A855F7,#EC4899);-webkit-background-clip:text;'
        '-webkit-text-fill-color:transparent;background-clip:text">'
        'Try before you buy.<br>Powered by AI.</div>'
        '<div style="font-size:1rem;color:#A78BFA;max-width:560px;margin:18px auto 0;'
        'line-height:1.6">Upload a photo, pick any garment, and see it on you instantly — '
        'then get personalised colour, fit, and outfit recommendations tailored to your '
        'skin tone and body type.</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    hc1, hc2, hc3 = st.columns([1, 1, 1])
    with hc2:
        if st.button("✨ Start Your Try-On", use_container_width=True, type="primary"):
            st.session_state["pending_nav"] = "✨ Try On"
            st.rerun()

    divider()

    # ── How it works ──────────────────────────────────────────────────────────
    st.markdown(
        '<div style="text-align:center;font-size:1.1rem;font-weight:700;color:#F5F3FF;'
        'margin-bottom:24px">How It Works</div>',
        unsafe_allow_html=True,
    )
    hw1, hw2, hw3 = st.columns(3, gap="large")
    steps = [
        ("📸", "1. Upload", "Add a clear full-body photo of yourself plus any garment image."),
        ("🪄", "2. Generate", "OOTDiffusion renders a realistic composite of you wearing the item."),
        ("🎯", "3. Get Styled", "CLIP-powered AI recommends colours, fits, and complete outfits."),
    ]
    for col, (icon, title, desc) in zip([hw1, hw2, hw3], steps):
        with col:
            st.markdown(
                f'<div style="background:#1A1530;border:1px solid #2D2550;border-radius:16px;'
                f'padding:24px;text-align:center;height:180px">'
                f'<div style="font-size:2.2rem">{icon}</div>'
                f'<div style="font-size:1rem;font-weight:700;color:#A855F7;margin:10px 0 6px">'
                f'{title}</div>'
                f'<div style="font-size:0.8rem;color:#A78BFA;line-height:1.5">{desc}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    divider()

    # ── Trending strip ───────────────────────────────────────────────────────
    st.markdown(
        '<div style="font-size:1.1rem;font-weight:700;color:#F5F3FF;margin-bottom:4px">'
        '🔥 Trending Garments</div>'
        '<div style="font-size:0.8rem;color:#7C69B0;margin-bottom:16px">'
        'Popular picks from the catalog — click Browse Catalog to explore all items.</div>',
        unsafe_allow_html=True,
    )
    if not catalog.empty:
        trend_sample = catalog.sample(min(4, len(catalog)), random_state=3)
        tcols = st.columns(len(trend_sample), gap="medium")
        for tcol, (_, row) in zip(tcols, trend_sample.iterrows()):
            with tcol:
                timg = load_image_from_url(row["image_url"], size=(220, 280))
                st.markdown('<div class="vt-card">', unsafe_allow_html=True)
                st.image(timg, use_container_width=True)
                st.markdown(
                    f'<div class="vt-card-title">{row["name"]}</div>'
                    f'<div class="vt-card-price">£{row["price"]:.2f}</div>'
                    + badge(row["style"], "gray"),
                    unsafe_allow_html=True,
                )
                if st.button("Try this on →", key=f"home_try_{row['id']}", use_container_width=True):
                    st.session_state["preload_garment_id"] = int(row["id"])
                    st.session_state["pending_nav"] = "✨ Try On"
                    st.rerun()
                st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("Catalog not loaded.")

    divider()
    st.markdown(
        '<div style="text-align:center;font-size:0.78rem;color:#4B3C7A">'
        'Browsing as guest — try-on works instantly. '
        'Set a name in ⚙️ Account to keep your style profile between visits.</div>',
        unsafe_allow_html=True,
    )


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PAGE 1 — TRY ON                                                        ║
# ╚══════════════════════════════════════════════════════════════════════════╝
elif page == "✨ Try On":
    st.markdown("# ✨ Virtual Try-On")
    st.markdown(
        '<p style="color:#A78BFA;margin-top:-8px">Upload your photo + a garment to see the AI-powered result. '
        'Powered by <b style="color:#C026D3">OOTDiffusion</b> via HuggingFace Spaces.</p>',
        unsafe_allow_html=True,
    )
    divider()

    # ── Preloaded garment (from Browse Catalog / Outfit Builder / Home) ────────
    preload_id = st.session_state.pop("preload_garment_id", None)
    preload_row = None
    if preload_id is not None and not catalog.empty:
        _pr = catalog[catalog["id"] == preload_id]
        if not _pr.empty:
            preload_row = _pr.iloc[0]
            st.markdown(
                f'<div style="background:linear-gradient(135deg,#7C3AED22,#C026D322);'
                f'border:1px solid #7C3AED44;border-radius:12px;padding:10px 16px;'
                f'margin-bottom:12px;color:#DDD6FE;font-size:0.85rem">'
                f'👗 Pre-loaded from catalog: <b style="color:#A855F7">{preload_row["name"]}</b> '
                f'— upload your photo below to try it on.</div>',
                unsafe_allow_html=True,
            )

    # ── Upload row ────────────────────────────────────────────────────────────
    up_left, up_right = st.columns(2, gap="large")

    with up_left:
        st.markdown(
            '<div style="font-size:0.8rem;font-weight:600;color:#A855F7;'
            'letter-spacing:0.06em;margin-bottom:6px">YOUR PHOTO</div>',
            unsafe_allow_html=True,
        )
        person_file = st.file_uploader(
            "Upload a clear, full-body frontal photo",
            type=["jpg", "jpeg", "png", "webp"],
            key="person_upload",
            label_visibility="collapsed",
        )
        if person_file:
            st.image(person_file, caption="Your photo", use_container_width=True)

    with up_right:
        st.markdown(
            '<div style="font-size:0.8rem;font-weight:600;color:#C026D3;'
            'letter-spacing:0.06em;margin-bottom:6px">GARMENT IMAGE</div>',
            unsafe_allow_html=True,
        )
        garment_file = st.file_uploader(
            "Upload the garment product photo (skip if pre-loaded above)",
            type=["jpg", "jpeg", "png", "webp"],
            key="garment_upload",
            label_visibility="collapsed",
        )
        if garment_file:
            st.image(garment_file, caption="Garment", use_container_width=True)
        elif preload_row is not None:
            _pimg = load_image_from_url(preload_row["image_url"], size=(300, 380))
            st.image(_pimg, caption=preload_row["name"], use_container_width=True)

    # ── Settings + generate button ────────────────────────────────────────────
    divider()
    use_hf  = st.toggle("Use OOTDiffusion (HF)", value=True)
    gen_btn = st.button("✨ Generate Try-On", use_container_width=True, type="primary")

    # ── Result area ───────────────────────────────────────────────────────────
    divider()
    if gen_btn:
        garment_image = None
        garment_label = "custom garment"
        garment_desc  = "clothing item"
        denoise_steps = 20

        if garment_file:
            garment_image = Image.open(garment_file).convert("RGB")
        elif preload_row is not None:
            garment_image = load_image_from_url(preload_row["image_url"], size=(768, 1024))
            garment_label = preload_row["name"]

        if person_file is None:
            st.warning("⚠️  Please upload your photo first.")
        elif garment_image is None:
            st.warning("⚠️  Please upload a garment image.")
        else:
            person_image = Image.open(person_file).convert("RGB")
            r_left, r_right = st.columns([1.1, 1], gap="large")

            with r_left:
                # Loading sequence
                status = st.empty()
                progress = st.progress(0)
                pose = None
                body_meta = {}

                for i, msg in enumerate(TRYON_MESSAGES[:2]):
                    status.markdown(
                        f'<div style="background:#1A1530;border:1px solid #3D2C7A;'
                        f'border-radius:12px;padding:12px 16px;color:#DDD6FE">'
                        f'{msg}</div>',
                        unsafe_allow_html=True,
                    )
                    progress.progress((i + 1) / len(TRYON_MESSAGES))

                try:
                    from modules.preprocessing import detect_pose
                    pose = detect_pose(person_image)
                    if not pose.is_valid:
                        pose = None
                    else:
                        body_meta = pose.body_metadata or {}
                except Exception:
                    pose = None

                for i, msg in enumerate(TRYON_MESSAGES[2:], start=2):
                    status.markdown(
                        f'<div style="background:#1A1530;border:1px solid #3D2C7A;'
                        f'border-radius:12px;padding:12px 16px;color:#DDD6FE">'
                        f'{msg}</div>',
                        unsafe_allow_html=True,
                    )
                    progress.progress((i + 1) / len(TRYON_MESSAGES))

                try:
                    from modules.tryon_engine import run_tryon
                    result_img, method = run_tryon(
                        person_image, garment_image,
                        garment_description=garment_desc,
                        denoise_steps=denoise_steps,
                        seed=42,
                        use_hf_space=use_hf,
                        pose_result=pose,
                    )
                    status.empty()
                    progress.empty()

                    st.markdown('<div class="result-box">', unsafe_allow_html=True)
                    st.image(result_img, caption=f"Wearing: {garment_label}", use_container_width=True)
                    st.markdown("</div>", unsafe_allow_html=True)

                    if method == "ootdiffusion":
                        st.markdown(badge("🤖 OOTDiffusion", "purple"), unsafe_allow_html=True)
                    else:
                        st.markdown(badge("📐 Landmark-Guided Composite", "pink"), unsafe_allow_html=True)

                    if body_meta:
                        bt = body_meta.get("body_type", "").replace("_", " ").title()
                        if bt:
                            st.caption(f"Body build detected: {bt}")

                    ac1, ac2, ac3 = st.columns(3)
                    with ac1:
                        buf = io.BytesIO()
                        result_img.save(buf, format="JPEG", quality=92)
                        st.download_button(
                            "⬇️ Download",
                            data=buf.getvalue(),
                            file_name="tryon_result.jpg",
                            mime="image/jpeg",
                            use_container_width=True,
                        )
                    with ac2:
                        if st.button("❤️ Save", use_container_width=True, help="Save to My Style Profile"):
                            hist = st.session_state.setdefault("tryon_history", [])
                            thumb = result_img.copy()
                            thumb.thumbnail((200, 260))
                            hist.insert(0, {
                                "thumb": thumb,
                                "garment_label": garment_label,
                                "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
                            })
                            st.session_state["tryon_history"] = hist[:12]
                            st.balloons()
                            st.success("Saved to your Style Profile!")
                    with ac3:
                        if st.button("🔄 Try Another Garment", use_container_width=True):
                            st.session_state.pop("garment_upload", None)
                            st.rerun()

                    # Colour palette
                    try:
                        from modules.color_analysis import extract_palette
                        palette = extract_palette(result_img, n_colors=5)
                        swatches = "".join(
                            f'<span style="display:inline-block;width:24px;height:24px;'
                            f'border-radius:50%;background:{p["hex"]};margin:2px;'
                            f'border:2px solid #3D2C7A" title="{p["name"]}"></span>'
                            for p in palette
                        )
                        names = " · ".join(p["name"] for p in palette[:4])
                        st.markdown(
                            f'<div style="margin-top:12px">'
                            f'<div style="font-size:0.75rem;color:#7C3AED;margin-bottom:4px">COLOUR PALETTE</div>'
                            f'{swatches}'
                            f'<div style="font-size:0.75rem;color:#6B5FA0;margin-top:4px">{names}</div></div>',
                            unsafe_allow_html=True,
                        )
                    except Exception:
                        pass

                    # Store result for similar row
                    st.session_state["last_result_img"] = result_img
                    st.session_state["last_garment_label"] = garment_label

                except Exception as exc:
                    status.empty()
                    progress.empty()
                    st.error(f"Try-on failed — please try again. ({exc})")

            with r_right:
                st.markdown(
                    '<div style="font-size:0.8rem;font-weight:600;color:#A855F7;'
                    'letter-spacing:0.06em;margin-bottom:12px">SIMILAR ITEMS</div>',
                    unsafe_allow_html=True,
                )
                # Find similar garments using the uploaded garment's CLIP embedding
                sims = []
                try:
                    if new_engine is not None:
                        from modules.feature_extraction import get_image_embedding
                        q_emb = get_image_embedding(garment_image)
                        sims  = new_engine.find_similar(q_emb, top_k=5)[:4]
                except Exception:
                    sims = []
                if not sims:
                    sims = catalog.sample(min(4, len(catalog)), random_state=7).to_dict("records") if not catalog.empty else []
                    for r in sims:
                        r["similarity_score"] = 0.0

                for sim_item in sims:
                    with st.container():
                        sc1, sc2 = st.columns([1, 2])
                        with sc1:
                            try:
                                si = load_image_from_url(sim_item.get("image_url", ""), size=(100, 130))
                                st.image(si, use_container_width=True)
                            except Exception:
                                pass
                        with sc2:
                            score = sim_item.get("similarity_score", 0)
                            st.markdown(
                                f'<div style="font-size:0.82rem;font-weight:600;color:#F5F3FF;'
                                f'line-height:1.3">{sim_item.get("name","")[:30]}</div>'
                                f'<div class="vt-card-price" style="font-size:0.8rem">'
                                f'£{sim_item.get("price",0):.2f}</div>',
                                unsafe_allow_html=True,
                            )
                            if score > 0:
                                st.markdown(score_bar(score, "Match"), unsafe_allow_html=True)
                            if st.button("Try this ↗", key=f"try_sim_{sim_item.get('id','')}", use_container_width=True):
                                st.session_state["preload_garment_id"] = int(sim_item.get("id"))
                                st.rerun()
                        st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)

            # ══════════════════════════════════════════════════════════
            #  AI STYLE ANALYSIS PANEL (below both result columns)
            # ══════════════════════════════════════════════════════════
            divider()
            st.markdown(
                '<div style="font-size:1.25rem;font-weight:700;'
                'background:linear-gradient(135deg,#A855F7,#EC4899);'
                '-webkit-background-clip:text;-webkit-text-fill-color:transparent;'
                'background-clip:text;margin-bottom:4px">🤖 AI Style Analysis</div>'
                '<div style="font-size:0.82rem;color:#7C69B0;margin-bottom:18px">'
                'Personalised recommendations derived from your photo — skin tone, '
                'body type, colour palette, and fit advice.</div>',
                unsafe_allow_html=True,
            )

            try:
                from modules.style_advisor import (
                    analyze_skin_tone, analyze_body_type,
                    catalog_recs_for_skin, catalog_recs_for_body,
                )

                with st.spinner("Analysing your photo…"):
                    skin = analyze_skin_tone(person_image)
                    body = analyze_body_type(pose)

                tab_skin, tab_body, tab_picks, tab_combos, tab_patterns = st.tabs([
                    "🎨 Skin Tone & Colours",
                    "👤 Body Type & Fits",
                    "👗 Catalog Picks",
                    "🔥 Trending Combos",
                    "✏️ Patterns & Tips",
                ])

                # ── TAB 1: Skin Tone & Colours ────────────────────────
                with tab_skin:
                    sk1, sk2 = st.columns([1, 1.6], gap="large")
                    with sk1:
                        st.markdown(
                            f'<div style="background:#1A1530;border:1px solid #3D2C7A;'
                            f'border-radius:16px;padding:20px;text-align:center">'
                            f'<div style="width:70px;height:70px;border-radius:50%;'
                            f'background:{skin["skin_hex"]};margin:0 auto 12px;'
                            f'border:3px solid #7C3AED;box-shadow:0 0 20px {skin["skin_hex"]}55"></div>'
                            f'<div style="font-size:1rem;font-weight:700;color:#F5F3FF">'
                            f'{skin["skin_name"]}</div>'
                            f'<div style="font-size:0.75rem;color:#7C3AED;margin:6px 0">'
                            f'{skin["depth"].upper()} · {skin["undertone"].upper()}</div>'
                            f'<div style="font-size:0.78rem;color:#A78BFA;line-height:1.5">'
                            f'{skin["description"]}</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                        st.markdown(
                            f'<div style="background:#1A1530;border:1px solid #2D2550;'
                            f'border-radius:12px;padding:14px;margin-top:12px;text-align:center">'
                            f'<div style="font-size:0.72rem;color:#7C3AED;font-weight:600;'
                            f'letter-spacing:0.06em;margin-bottom:8px">SEASONAL PALETTE</div>'
                            f'<div style="font-size:0.95rem;font-weight:700;color:#A855F7">'
                            f'{skin["season_name"]}</div>'
                            f'<div style="font-size:0.75rem;color:#7C69B0;margin-top:4px;line-height:1.5">'
                            f'{skin["season_desc"]}</div>'
                            f'<div style="font-size:0.75rem;color:#C026D3;margin-top:8px">'
                            f'✨ Metals: {skin["metals"]}</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

                    with sk2:
                        st.markdown(
                            '<div style="font-size:0.75rem;font-weight:600;color:#A855F7;'
                            'letter-spacing:0.06em;margin-bottom:10px">YOUR BEST COLOURS</div>',
                            unsafe_allow_html=True,
                        )
                        swatches_html = "".join(
                            f'<span style="display:inline-block;width:32px;height:32px;'
                            f'border-radius:50%;background:{h};margin:4px;border:2px solid #3D2C7A;'
                            f'box-shadow:0 2px 8px {h}55" title="{h}"></span>'
                            for h in skin["hex_swatches"]
                        )
                        st.markdown(
                            f'<div style="margin-bottom:14px">{swatches_html}</div>',
                            unsafe_allow_html=True,
                        )
                        best_tags = "".join(
                            f'<span style="display:inline-block;background:#7C3AED22;'
                            f'color:#C4B5FD;border:1px solid #7C3AED44;border-radius:20px;'
                            f'padding:3px 10px;font-size:0.72rem;margin:2px">{c}</span>'
                            for c in skin["best_colors"]
                        )
                        st.markdown(
                            f'<div style="margin-bottom:12px">{best_tags}</div>',
                            unsafe_allow_html=True,
                        )

                        if skin["avoid_colors"]:
                            st.markdown(
                                '<div style="font-size:0.75rem;font-weight:600;color:#EC4899;'
                                'letter-spacing:0.06em;margin:10px 0 6px">COLOURS TO AVOID</div>',
                                unsafe_allow_html=True,
                            )
                            avoid_tags = "".join(
                                f'<span style="display:inline-block;background:#EC489922;'
                                f'color:#F9A8D4;border:1px solid #EC489944;border-radius:20px;'
                                f'padding:3px 10px;font-size:0.72rem;margin:2px">✗ {c}</span>'
                                for c in skin["avoid_colors"]
                            )
                            st.markdown(avoid_tags, unsafe_allow_html=True)

                        st.markdown(
                            '<div style="font-size:0.75rem;font-weight:600;color:#A78BFA;'
                            'letter-spacing:0.06em;margin:10px 0 6px">SAFE NEUTRALS</div>',
                            unsafe_allow_html=True,
                        )
                        neutral_tags = "".join(
                            f'<span style="display:inline-block;background:#2D2550;'
                            f'color:#DDD6FE;border:1px solid #3D3060;border-radius:20px;'
                            f'padding:3px 10px;font-size:0.72rem;margin:2px">{c}</span>'
                            for c in skin["neutrals"]
                        )
                        st.markdown(neutral_tags, unsafe_allow_html=True)

                # ── TAB 2: Body Type & Fits ───────────────────────────
                with tab_body:
                    bt1, bt2 = st.columns([1, 1.6], gap="large")
                    with bt1:
                        st.markdown(
                            f'<div style="background:#1A1530;border:1px solid #3D2C7A;'
                            f'border-radius:16px;padding:24px;text-align:center">'
                            f'<div style="font-size:4rem;margin-bottom:8px">{body["icon"]}</div>'
                            f'<div style="font-size:1.2rem;font-weight:700;color:#A855F7">'
                            f'{body["label"]} Shape</div>'
                            f'<div style="font-size:0.8rem;color:#A78BFA;margin-top:8px;'
                            f'line-height:1.6">{body["description"]}</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                        st.markdown(
                            f'<div style="background:linear-gradient(135deg,#7C3AED22,#C026D322);'
                            f'border:1px solid #7C3AED44;border-radius:12px;padding:14px;'
                            f'margin-top:12px">'
                            f'<div style="font-size:0.72rem;color:#A855F7;font-weight:600;'
                            f'letter-spacing:0.06em;margin-bottom:6px">💡 STYLE TIP</div>'
                            f'<div style="font-size:0.82rem;color:#DDD6FE;line-height:1.6">'
                            f'{body["style_tip"]}</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

                    with bt2:
                        def _tag_list(items, color="#7C3AED", bg="#7C3AED22"):
                            return "".join(
                                f'<span style="display:inline-block;background:{bg};color:{color};'
                                f'border:1px solid {color}44;border-radius:20px;'
                                f'padding:3px 12px;font-size:0.75rem;margin:3px">✓ {i}</span>'
                                for i in items
                            )

                        def _avoid_list(items):
                            return "".join(
                                f'<span style="display:inline-block;background:#EC489922;color:#F9A8D4;'
                                f'border:1px solid #EC489944;border-radius:20px;'
                                f'padding:3px 12px;font-size:0.75rem;margin:3px">✗ {i}</span>'
                                for i in items
                            )

                        st.markdown(
                            '<div style="font-size:0.75rem;font-weight:600;color:#A855F7;'
                            'letter-spacing:0.06em;margin-bottom:6px">BEST SILHOUETTES</div>'
                            + _tag_list(body["best_silhouettes"])
                            + '<div style="font-size:0.75rem;font-weight:600;color:#A855F7;'
                            'letter-spacing:0.06em;margin:12px 0 6px">BEST FITS</div>'
                            + _tag_list(body["best_fits"], "#C026D3", "#C026D322")
                            + '<div style="font-size:0.75rem;font-weight:600;color:#EC4899;'
                            'letter-spacing:0.06em;margin:12px 0 6px">AVOID</div>'
                            + _avoid_list(body["avoid"]),
                            unsafe_allow_html=True,
                        )

                # ── TAB 3: Catalog Picks ──────────────────────────────
                with tab_picks:
                    p1, p2 = st.columns(2, gap="large")
                    with p1:
                        st.markdown(
                            '<div style="font-size:0.8rem;font-weight:600;color:#A855F7;'
                            'margin-bottom:12px">🎨 PICKS FOR YOUR SKIN TONE</div>',
                            unsafe_allow_html=True,
                        )
                        skin_recs = catalog_recs_for_skin(skin, catalog, top_k=4)
                        if not skin_recs.empty:
                            sc = st.columns(2, gap="small")
                            for col, (_, row) in zip(sc * 4, skin_recs.iterrows()):
                                with col:
                                    img = load_image_from_url(row["image_url"], size=(160, 200))
                                    st.image(img, use_container_width=True)
                                    st.markdown(
                                        f'<div style="font-size:0.72rem;font-weight:600;'
                                        f'color:#DDD6FE">{row["name"][:22]}</div>'
                                        f'<div style="font-size:0.72rem;background:linear-gradient'
                                        f'(135deg,#A855F7,#EC4899);-webkit-background-clip:text;'
                                        f'-webkit-text-fill-color:transparent;background-clip:text;'
                                        f'font-weight:700">£{row["price"]:.2f}</div>'
                                        + badge(row["color"], "purple"),
                                        unsafe_allow_html=True,
                                    )
                    with p2:
                        st.markdown(
                            '<div style="font-size:0.8rem;font-weight:600;color:#C026D3;'
                            'margin-bottom:12px">👤 PICKS FOR YOUR BODY TYPE</div>',
                            unsafe_allow_html=True,
                        )
                        body_recs = catalog_recs_for_body(body, catalog, top_k=4)
                        if not body_recs.empty:
                            bc = st.columns(2, gap="small")
                            for col, (_, row) in zip(bc * 4, body_recs.iterrows()):
                                with col:
                                    img = load_image_from_url(row["image_url"], size=(160, 200))
                                    st.image(img, use_container_width=True)
                                    st.markdown(
                                        f'<div style="font-size:0.72rem;font-weight:600;'
                                        f'color:#DDD6FE">{row["name"][:22]}</div>'
                                        f'<div style="font-size:0.72rem;background:linear-gradient'
                                        f'(135deg,#A855F7,#EC4899);-webkit-background-clip:text;'
                                        f'-webkit-text-fill-color:transparent;background-clip:text;'
                                        f'font-weight:700">£{row["price"]:.2f}</div>'
                                        + badge(row["category"], "pink"),
                                        unsafe_allow_html=True,
                                    )

                # ── TAB 4: Trending Combos ────────────────────────────
                with tab_combos:
                    if out_engine is not None and not catalog.empty:
                        st.markdown(
                            '<div style="font-size:0.8rem;color:#7C69B0;margin-bottom:16px">'
                            'Complete outfit suggestions tailored to your body type — '
                            'generated by the colour-theory compatibility engine.</div>',
                            unsafe_allow_html=True,
                        )
                        pref_cats = body.get("preferred_categories", ["Tops"])
                        seed_pool = catalog[catalog["category"].isin(pref_cats)]
                        if seed_pool.empty:
                            seed_pool = catalog
                        seed_row = seed_pool.sample(1, random_state=17).iloc[0]

                        with st.spinner("Building trending combos…"):
                            combos = [
                                out_engine.generate_outfit(
                                    seed_row.to_dict(), catalog, n_suggestions=3
                                )
                                for _ in range(2)
                            ]

                        for ci, combo in enumerate(combos):
                            coh = float(combo.get("coherence_score", 0))
                            st.markdown(
                                f'<div class="outfit-board">'
                                f'<div class="outfit-board-title">Trending Look {ci+1} &nbsp;'
                                f'<span style="color:#C026D3">·</span>&nbsp;'
                                f'Coherence <b style="color:#A855F7">{coh:.0f}/100</b></div>',
                                unsafe_allow_html=True,
                            )
                            combo_items = [combo["seed"]]
                            for slot in combo.get("pairs", {}).values():
                                if slot:
                                    combo_items.append(slot[0])
                            cc = st.columns(min(5, len(combo_items)), gap="small")
                            for col, item in zip(cc, combo_items):
                                with col:
                                    ci_img = load_image_from_url(
                                        item.get("image_url", ""), size=(130, 170)
                                    )
                                    st.image(ci_img, use_container_width=True)
                                    st.markdown(
                                        f'<div style="font-size:0.7rem;color:#DDD6FE;'
                                        f'font-weight:600">{item.get("name","")[:20]}</div>'
                                        + badge(item.get("category",""), "gray"),
                                        unsafe_allow_html=True,
                                    )
                            st.markdown("</div>", unsafe_allow_html=True)
                    else:
                        st.info("Outfit engine not loaded — catalog may be empty.")

                # ── TAB 5: Patterns & Tips ────────────────────────────
                with tab_patterns:
                    pt1, pt2 = st.columns(2, gap="large")
                    with pt1:
                        st.markdown(
                            '<div style="font-size:0.8rem;font-weight:600;color:#A855F7;'
                            'margin-bottom:10px">✅ PATTERNS THAT WORK FOR YOU</div>',
                            unsafe_allow_html=True,
                        )
                        good_tags = "".join(
                            f'<div style="background:#1A1530;border:1px solid #2D2550;'
                            f'border-radius:10px;padding:10px 14px;margin-bottom:8px;'
                            f'color:#DDD6FE;font-size:0.8rem">✓ {p}</div>'
                            for p in body["best_patterns"]
                        )
                        st.markdown(good_tags, unsafe_allow_html=True)

                    with pt2:
                        st.markdown(
                            '<div style="font-size:0.8rem;font-weight:600;color:#EC4899;'
                            'margin-bottom:10px">❌ PATTERNS / STYLES TO AVOID</div>',
                            unsafe_allow_html=True,
                        )
                        avoid_tags = "".join(
                            f'<div style="background:#EC489911;border:1px solid #EC489933;'
                            f'border-radius:10px;padding:10px 14px;margin-bottom:8px;'
                            f'color:#F9A8D4;font-size:0.8rem">✗ {a}</div>'
                            for a in body["avoid"]
                        )
                        st.markdown(avoid_tags, unsafe_allow_html=True)

                    divider()
                    st.markdown(
                        '<div style="font-size:0.8rem;font-weight:600;color:#A855F7;'
                        'margin-bottom:12px">🧠 COMPLETE STYLE GUIDE FOR YOU</div>',
                        unsafe_allow_html=True,
                    )
                    guide_rows = [
                        ("👗 Body shape",    body["label"]),
                        ("🎨 Skin undertone", skin["undertone"].title()),
                        ("🌊 Skin depth",     skin["depth"].title()),
                        ("🌸 Seasonal palette", skin["season_name"]),
                        ("💍 Best metals",    skin["metals"]),
                        ("👕 Best fits",      ", ".join(body["best_fits"])),
                        ("📐 Best silhouette", body["best_silhouettes"][0]),
                        ("🚫 Avoid",          body["avoid"][0] if body["avoid"] else "—"),
                    ]
                    for label, value in guide_rows:
                        st.markdown(
                            f'<div style="display:flex;justify-content:space-between;'
                            f'padding:8px 12px;background:#1A1530;border:1px solid #2D2550;'
                            f'border-radius:8px;margin-bottom:4px">'
                            f'<span style="color:#A78BFA;font-size:0.8rem">{label}</span>'
                            f'<span style="color:#F5F3FF;font-size:0.8rem;font-weight:600">'
                            f'{value}</span></div>',
                            unsafe_allow_html=True,
                        )

            except Exception as _sa_err:
                st.info(f"Style analysis unavailable: {_sa_err}")

    else:
        st.markdown(
            '<div style="background:#1A1530;border:2px dashed #3D2C7A;'
            'border-radius:20px;padding:60px 20px;text-align:center">'
            '<div style="font-size:4rem">🪞</div>'
            '<div style="font-size:1.1rem;font-weight:600;color:#A855F7;margin-top:12px">'
            'Your try-on result will appear here</div>'
            '<div style="font-size:0.85rem;color:#4B3C7A;margin-top:8px">'
            'Upload your photo and garment above, then hit Generate</div>'
            '</div>',
            unsafe_allow_html=True,
        )


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PAGE 2 — BROWSE CATALOG                                                ║
# ╚══════════════════════════════════════════════════════════════════════════╝
elif page == "👗 Browse Catalog":
    st.markdown("# 👗 Browse Catalog")
    st.markdown(
        f'<p style="color:#A78BFA;margin-top:-8px">'
        f'<b style="color:#A855F7">{len(catalog)}</b> garments — filter, search, and find visually similar items.</p>',
        unsafe_allow_html=True,
    )
    divider()

    if catalog.empty:
        st.warning("Catalog not found. Make sure `data/catalog.csv` exists.")
        st.stop()

    # ── Filter sidebar ────────────────────────────────────────────────────────
    fl, main_area = st.columns([1, 3], gap="large")

    with fl:
        st.markdown(
            '<div style="font-size:0.75rem;font-weight:600;color:#7C3AED;'
            'letter-spacing:0.08em;margin-bottom:12px">FILTERS</div>',
            unsafe_allow_html=True,
        )
        search_q     = st.text_input("🔍 Search", placeholder="blue shirt, denim…", label_visibility="collapsed")
        cat_filter   = st.selectbox("Category", CATEGORIES, key="cat_f")
        style_filter = st.selectbox("Style", STYLES, key="style_f")
        gender_filter = st.selectbox("Gender", GENDERS, key="gender_f")
        sort_by      = st.selectbox("Sort by", ["Name", "Price ↑", "Price ↓"])

        divider()
        st.markdown(
            '<div style="font-size:0.75rem;font-weight:600;color:#7C3AED;'
            'letter-spacing:0.08em;margin-bottom:8px">COLOUR</div>',
            unsafe_allow_html=True,
        )
        all_colors = sorted(catalog["color"].dropna().unique().tolist())
        color_filter = st.multiselect("Colour", all_colors, label_visibility="collapsed")

    with main_area:
        # Apply filters
        df = catalog.copy()
        if search_q:
            mask = (
                df["name"].str.contains(search_q, case=False, na=False)
                | df.get("description", pd.Series(dtype=str)).str.contains(search_q, case=False, na=False)
                | df["color"].str.contains(search_q, case=False, na=False)
                | df["style"].str.contains(search_q, case=False, na=False)
            )
            df = df[mask]
        if cat_filter != "All":
            df = df[df["category"] == cat_filter]
        if style_filter != "All":
            df = df[df["style"] == style_filter]
        if gender_filter != "All":
            df = df[df["gender"] == gender_filter]
        if color_filter:
            df = df[df["color"].isin(color_filter)]
        if sort_by == "Price ↑":
            df = df.sort_values("price")
        elif sort_by == "Price ↓":
            df = df.sort_values("price", ascending=False)
        else:
            df = df.sort_values("name")

        st.markdown(
            f'<div style="font-size:0.82rem;color:#7C3AED;margin-bottom:12px">'
            f'Showing <b style="color:#A855F7">{len(df)}</b> results</div>',
            unsafe_allow_html=True,
        )

        if df.empty:
            st.info("No items match your filters.")
            st.stop()

        uid   = get_user_id()
        p_eng = get_personalization_engine(uid)
        prof  = p_eng.get_profile_summary()
        liked_ids    = set(prof["liked_ids"])
        disliked_ids = set(prof["disliked_ids"])

        COLS = 3
        rows = [df.iloc[i: i + COLS] for i in range(0, len(df), COLS)]

        for row_df in rows:
            cols = st.columns(COLS, gap="medium")
            for col, (_, item) in zip(cols, row_df.iterrows()):
                with col:
                    iid = int(item["id"])
                    img = load_image_from_url(item["image_url"], size=(280, 340))

                    st.markdown('<div class="vt-card">', unsafe_allow_html=True)
                    st.image(img, use_container_width=True)
                    st.markdown(
                        f'<div class="vt-card-title">{item["name"]}</div>'
                        f'<div class="vt-card-price">£{item["price"]:.2f}</div>'
                        f'<div class="vt-card-badges">'
                        + badge(item["color"], "purple")
                        + badge(item["style"], "gray")
                        + '</div>',
                        unsafe_allow_html=True,
                    )
                    bc1, bc2, bc3, bc4 = st.columns(4)
                    with bc1:
                        heart = "❤️" if iid in liked_ids else "🤍"
                        if st.button(heart, key=f"like_{iid}", help="Like"):
                            emb = embeddings.get(iid)
                            if emb is not None:
                                p_eng.record_like(iid, emb, item.to_dict())
                            if new_engine is not None:
                                new_emb = new_engine.embedding_for_id(iid)
                                idx     = new_engine.index_for_id(iid)
                                if new_emb is not None and idx is not None:
                                    UserProfile.record_interaction(uid, idx, new_emb, liked=True)
                            st.rerun()
                    with bc2:
                        x_icon = "✖️" if iid in disliked_ids else "👎"
                        if st.button(x_icon, key=f"dislike_{iid}", help="Dislike"):
                            emb = embeddings.get(iid)
                            if emb is not None:
                                p_eng.record_dislike(iid, emb, item.to_dict())
                            if new_engine is not None:
                                new_emb = new_engine.embedding_for_id(iid)
                                idx     = new_engine.index_for_id(iid)
                                if new_emb is not None and idx is not None:
                                    UserProfile.record_interaction(uid, idx, new_emb, liked=False)
                            st.rerun()
                    with bc3:
                        if st.button("≈", key=f"sim_{iid}", help="Find similar"):
                            st.session_state["similar_to"] = iid
                            st.rerun()
                    with bc4:
                        if st.button("👕", key=f"tryon_{iid}", help="Try this on"):
                            st.session_state["preload_garment_id"] = iid
                            st.session_state["pending_nav"] = "✨ Try On"
                            st.rerun()
                    st.markdown("</div>", unsafe_allow_html=True)

        # ── Similar panel ─────────────────────────────────────────────────────
        if "similar_to" in st.session_state and sim_engine:
            anchor_id  = st.session_state["similar_to"]
            anchor_row = catalog[catalog["id"] == anchor_id]
            if not anchor_row.empty:
                anchor = anchor_row.iloc[0]
                divider()
                st.markdown(
                    f'<div style="font-size:1rem;font-weight:700;color:#A855F7;margin-bottom:12px">'
                    f'🔍 Similar to: {anchor["name"]}</div>',
                    unsafe_allow_html=True,
                )

                similar_list = []
                if new_engine is not None:
                    emb_q = new_engine.embedding_for_id(anchor_id)
                    if emb_q is not None:
                        similar_list = new_engine.find_similar(emb_q, top_k=9)
                        similar_list = [r for r in similar_list if r["id"] != anchor_id][:4]

                if similar_list:
                    scols = st.columns(4, gap="medium")
                    for scol, row in zip(scols, similar_list):
                        with scol:
                            simg  = load_image_from_url(row["image_url"], size=(200, 260))
                            score = row.get("similarity_score", 0)
                            st.image(simg, use_container_width=True)
                            st.markdown(
                                f'<div class="vt-card-title">{row["name"]}</div>'
                                f'<div class="vt-card-price">£{row["price"]:.2f}</div>',
                                unsafe_allow_html=True,
                            )
                            st.markdown(score_bar(score, f"Match"), unsafe_allow_html=True)
                else:
                    st.info("No similar items found.")

                if st.button("✖ Close"):
                    del st.session_state["similar_to"]
                    st.rerun()


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PAGE 3 — MY STYLE PROFILE                                              ║
# ╚══════════════════════════════════════════════════════════════════════════╝
elif page == "💫 My Style Profile":
    st.markdown("# 💫 My Style Profile")
    st.markdown(
        '<p style="color:#A78BFA;margin-top:-8px">Your personalised style snapshot, '
        'built from what you like and dislike.</p>',
        unsafe_allow_html=True,
    )
    divider()

    uid  = get_user_id()
    eng  = get_personalization_engine(uid)
    prof = eng.get_profile_summary()

    # ── Stats ─────────────────────────────────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("❤️ Likes",        prof["total_likes"])
    m2.metric("👎 Dislikes",     prof["total_dislikes"])
    m3.metric("🔄 Interactions", prof["interactions"])
    liked_df = catalog[catalog["id"].isin(prof["liked_ids"])] if not catalog.empty else pd.DataFrame()
    m4.metric("🧺 Items Saved",  len(liked_df))

    divider()

    # ── Radar + style tags ────────────────────────────────────────────────────
    chart_col, tags_col = st.columns([1.2, 1], gap="large")

    with chart_col:
        st.markdown("### 📊 Style Distribution")
        style_dist = compute_style_distribution(liked_df)
        fig = radar_chart(style_dist)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with tags_col:
        st.markdown("### 🏷️ Your Top Styles")
        if prof["top_styles"]:
            tags_html = "".join(badge(s, "purple") for s in prof["top_styles"])
            st.markdown(tags_html, unsafe_allow_html=True)
        else:
            st.caption("Like items to build your style profile.")

        st.markdown("### 🎨 Your Colours")
        if prof["top_colors"]:
            tags_html = "".join(badge(c, "pink") for c in prof["top_colors"])
            st.markdown(tags_html, unsafe_allow_html=True)
        else:
            st.caption("Like items to see colour preferences.")

    divider()

    # ── Try-on history ───────────────────────────────────────────────────────
    st.markdown("### 🕓 Try-On History")
    hist = st.session_state.get("tryon_history", [])
    if not hist:
        st.markdown(
            '<div style="background:#1A1530;border:1px solid #2D2550;border-radius:14px;'
            'padding:24px;text-align:center;color:#4B3C7A;font-size:0.85rem">'
            'No saved try-ons yet — hit ❤️ Save after generating a result.</div>',
            unsafe_allow_html=True,
        )
    else:
        hcols = st.columns(min(6, len(hist)), gap="small")
        for hcol, entry in zip(hcols, hist):
            with hcol:
                st.image(entry["thumb"], use_container_width=True)
                st.markdown(
                    f'<div style="font-size:0.7rem;color:#DDD6FE;font-weight:600">'
                    f'{entry["garment_label"][:20]}</div>'
                    f'<div style="font-size:0.65rem;color:#4B3C7A">{entry["timestamp"]}</div>',
                    unsafe_allow_html=True,
                )

    divider()

    # ── Liked items grid ──────────────────────────────────────────────────────
    st.markdown("### ❤️ Items You Liked")
    if liked_df.empty:
        st.markdown(
            '<div style="background:#1A1530;border:1px solid #2D2550;border-radius:14px;'
            'padding:32px;text-align:center;color:#4B3C7A">'
            '<div style="font-size:2rem">🤍</div>'
            '<div style="margin-top:8px;font-size:0.9rem">No liked items yet — browse the catalog and hit ❤️</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    else:
        liked_cols = st.columns(min(4, len(liked_df)), gap="medium")
        for lcol, (_, row) in zip(liked_cols, liked_df.iterrows()):
            with lcol:
                img = load_image_from_url(row["image_url"], size=(200, 260))
                st.image(img, use_container_width=True)
                st.markdown(
                    f'<div class="vt-card-title">{row["name"]}</div>'
                    f'<div class="vt-card-price">£{row["price"]:.2f}</div>',
                    unsafe_allow_html=True,
                )

    divider()

    # ── Personalised recommendations ──────────────────────────────────────────
    st.markdown("### ✨ Recommended For You")

    if new_engine is None and sim_engine is None:
        st.info("Recommendations require CLIP embeddings. Run `python scripts/build_embeddings.py`.")
    elif prof["interactions"] == 0:
        st.markdown(
            '<div style="background:#1A1530;border:1px solid #3D2C7A;border-radius:14px;'
            'padding:16px;color:#A78BFA;font-size:0.88rem;margin-bottom:16px">'
            '💡 Like a few garments in the Catalog to get personalised picks.</div>',
            unsafe_allow_html=True,
        )
        st.markdown("**In the meantime — popular picks:**")
        sample = catalog.sample(min(4, len(catalog)), random_state=42)
        rcols  = st.columns(4, gap="medium")
        for rcol, (_, row) in zip(rcols, sample.iterrows()):
            with rcol:
                img = load_image_from_url(row["image_url"], size=(200, 260))
                st.image(img, use_container_width=True)
                st.markdown(
                    f'<div class="vt-card-title">{row["name"]}</div>'
                    f'<div class="vt-card-price">£{row["price"]:.2f}</div>',
                    unsafe_allow_html=True,
                )
    else:
        recs_list = []
        if new_engine is not None:
            pv        = UserProfile.get_preference_vector(uid)
            liked_idx = UserProfile.liked_indices(uid)
            if pv is not None:
                recs_list = new_engine.find_similar(pv, top_k=16)
            elif liked_idx:
                recs_list = new_engine.get_personalized_recommendations(liked_idx, top_k=16)
            recs_list = [r for r in recs_list if r["id"] not in prof["liked_ids"]][:8]

        if recs_list:
            rcols = st.columns(4, gap="medium")
            for rcol, row in zip(rcols, recs_list[:4]):
                with rcol:
                    img = load_image_from_url(row["image_url"], size=(200, 260))
                    st.image(img, use_container_width=True)
                    st.markdown(
                        f'<div class="vt-card-title">{row["name"]}</div>'
                        f'<div class="vt-card-price">£{row["price"]:.2f}</div>',
                        unsafe_allow_html=True,
                    )
        else:
            st.info("No recommendations yet — like more items to personalise your feed.")

    divider()

    # ── Reset ─────────────────────────────────────────────────────────────────
    if st.button("🗑️ Reset My Profile", help="Clears all likes, dislikes and preference history"):
        profile_file = Path(f"data/user_profiles/{uid}.json")
        if profile_file.exists():
            profile_file.unlink()
        if "user_id" in st.session_state:
            del st.session_state["user_id"]
        st.success("Profile reset.")
        st.rerun()


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PAGE 4 — OUTFIT BUILDER                                                ║
# ╚══════════════════════════════════════════════════════════════════════════╝
elif page == "🎯 Outfit Builder":
    st.markdown("# 🎯 Outfit Builder")
    st.markdown(
        '<p style="color:#A78BFA;margin-top:-8px">Pick a seed garment and the AI will assemble '
        'colour-compatible, style-coherent complete outfits.</p>',
        unsafe_allow_html=True,
    )
    divider()

    if catalog.empty:
        st.warning("Catalog not loaded.")
        st.stop()

    seed_col, outfits_col = st.columns([1, 2.5], gap="large")

    with seed_col:
        st.markdown(
            '<div style="font-size:0.75rem;font-weight:600;color:#7C3AED;'
            'letter-spacing:0.08em;margin-bottom:12px">① PICK A SEED PIECE</div>',
            unsafe_allow_html=True,
        )

        cat_o   = st.selectbox("Category", ["All"] + CATEGORIES[1:], key="ob_cat")
        style_o = st.selectbox("Style", ["All"] + STYLES[1:], key="ob_style")

        df_f = catalog.copy()
        if cat_o != "All":
            df_f = df_f[df_f["category"] == cat_o]
        if style_o != "All":
            df_f = df_f[df_f["style"] == style_o]

        item_names = df_f["name"].tolist()
        if not item_names:
            st.info("No items match your filter.")
            st.stop()

        selected_name = st.selectbox("Select garment", item_names, key="ob_item")
        anchor_row    = df_f[df_f["name"] == selected_name].iloc[0]
        anchor_id     = int(anchor_row["id"])

        n_outfits = st.slider("Outfits to generate", 1, 5, 3)
        build_btn = st.button("✨ Build Outfits", use_container_width=True, type="primary")

        if st.session_state.get("ob_anchor_id") != anchor_id:
            st.session_state.pop("ob_outfits", None)

        divider()
        st.markdown(
            '<div style="font-size:0.75rem;color:#7C3AED;margin-bottom:8px">SEED PIECE</div>',
            unsafe_allow_html=True,
        )
        anchor_img = load_image_from_url(anchor_row["image_url"], size=(240, 300))
        st.image(anchor_img, use_container_width=True)
        st.markdown(
            f'<div class="vt-card-title">{anchor_row["name"]}</div>'
            f'<div class="vt-card-price">£{anchor_row["price"]:.2f}</div>'
            + badge(anchor_row["color"], "purple")
            + badge(anchor_row["style"], "gray"),
            unsafe_allow_html=True,
        )
        if st.button("👕 Try This Outfit On", use_container_width=True):
            st.session_state["preload_garment_id"] = anchor_id
            st.session_state["pending_nav"] = "✨ Try On"
            st.rerun()

    with outfits_col:
        st.markdown(
            '<div style="font-size:0.75rem;font-weight:600;color:#C026D3;'
            'letter-spacing:0.08em;margin-bottom:12px">② YOUR OUTFIT SUGGESTIONS</div>',
            unsafe_allow_html=True,
        )

        if build_btn:
            if out_engine is None:
                st.warning("Outfit engine not ready.")
            else:
                with st.spinner("🎨 Generating outfits…"):
                    outfits = [
                        out_engine.generate_outfit(anchor_row.to_dict(), catalog, n_suggestions=3)
                        for _ in range(n_outfits)
                    ]
                st.session_state["ob_outfits"]   = outfits
                st.session_state["ob_anchor_id"] = anchor_id

        outfits = st.session_state.get("ob_outfits", [])

        if not outfits:
            st.markdown(
                '<div style="background:#1A1530;border:2px dashed #3D2C7A;'
                'border-radius:20px;padding:60px 20px;text-align:center">'
                '<div style="font-size:3rem">👗</div>'
                '<div style="font-size:1rem;font-weight:600;color:#7C3AED;margin-top:12px">'
                'Select a seed piece and click Build Outfits</div>'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            for oi, outfit in enumerate(outfits):
                coh_score = float(outfit.get("coherence_score", 0))

                # Outfit board
                st.markdown(
                    f'<div class="outfit-board">'
                    f'<div class="outfit-board-title">Look {oi + 1}</div>',
                    unsafe_allow_html=True,
                )

                board_items_col, coh_col = st.columns([3, 1])

                with board_items_col:
                    all_items = [outfit["seed"]]
                    for slot_items in outfit.get("pairs", {}).values():
                        if slot_items:
                            all_items.append(slot_items[0])

                    item_cols = st.columns(min(5, len(all_items)), gap="small")
                    for ic, item in zip(item_cols, all_items):
                        with ic:
                            iimg = load_image_from_url(
                                item.get("image_url", ""), size=(140, 180)
                            )
                            st.image(iimg, use_container_width=True)
                            st.markdown(
                                f'<div style="font-size:0.73rem;font-weight:600;color:#DDD6FE;'
                                f'line-height:1.3;margin-top:4px">'
                                f'{str(item.get("name",""))[:24]}</div>'
                                f'<div style="font-size:0.75rem;background:linear-gradient(135deg,#A855F7,#EC4899);'
                                f'-webkit-background-clip:text;-webkit-text-fill-color:transparent;'
                                f'background-clip:text;font-weight:700">£{item.get("price",0):.2f}</div>'
                                + badge(item.get("category", ""), "gray"),
                                unsafe_allow_html=True,
                            )

                with coh_col:
                    st.markdown(
                        '<div style="text-align:center;padding-top:8px">'
                        '<div style="font-size:0.7rem;color:#7C3AED;font-weight:600;'
                        'letter-spacing:0.06em;margin-bottom:4px">COHERENCE</div>'
                        '</div>',
                        unsafe_allow_html=True,
                    )
                    fig_donut = coherence_donut(coh_score, size=130)
                    st.plotly_chart(
                        fig_donut,
                        use_container_width=False,
                        config={"displayModeBar": False},
                        key=f"donut_{oi}",
                    )

                st.markdown("</div>", unsafe_allow_html=True)

    # ── Colour compatibility reference ────────────────────────────────────────
    divider()
    with st.expander("📖 Colour Compatibility Reference"):
        st.markdown("Our engine uses a colour-theory compatibility matrix. Here's what pairs well:")
        from backend.app.services.outfit_generator import OutfitGenerator as _OG
        cc_data = [{"Colour": k, "Pairs Well With": ", ".join(v[:5])} for k, v in _OG.COMPLEMENTARY_COLORS.items()]
        st.dataframe(pd.DataFrame(cc_data), use_container_width=True, hide_index=True)


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PAGE 3 — AI PICKS                                                      ║
# ╚══════════════════════════════════════════════════════════════════════════╝
elif page == "🤖 AI Picks":
    st.markdown("# 🤖 AI Picks")
    st.markdown(
        '<p style="color:#A78BFA;margin-top:-8px">'
        'Powered by <b style="color:#A855F7">CLIP ViT-B/32</b> embeddings + '
        '<b style="color:#C026D3">cosine similarity</b>. '
        'The engine learns your taste from every like and dislike.</p>',
        unsafe_allow_html=True,
    )
    divider()

    uid   = get_user_id()
    p_eng = get_personalization_engine(uid)
    prof  = p_eng.get_profile_summary()
    liked_ids    = set(prof["liked_ids"])
    disliked_ids = set(prof["disliked_ids"])

    # ── How-it-works banner ──────────────────────────────────────────────────
    st.markdown(
        """
        <div style="display:flex;gap:12px;margin-bottom:24px;flex-wrap:wrap">
          <div style="flex:1;min-width:180px;background:#1A1530;border:1px solid #2D2550;
               border-radius:14px;padding:16px 18px">
            <div style="font-size:1.4rem">🖼️</div>
            <div style="font-size:0.82rem;font-weight:600;color:#A855F7;margin:6px 0 2px">
                CLIP Embeddings</div>
            <div style="font-size:0.75rem;color:#7C69B0;line-height:1.5">
                Every garment is encoded into a 512-dim visual vector by OpenAI CLIP</div>
          </div>
          <div style="flex:1;min-width:180px;background:#1A1530;border:1px solid #2D2550;
               border-radius:14px;padding:16px 18px">
            <div style="font-size:1.4rem">📐</div>
            <div style="font-size:0.82rem;font-weight:600;color:#A855F7;margin:6px 0 2px">
                Cosine Similarity</div>
            <div style="font-size:0.75rem;color:#7C69B0;line-height:1.5">
                Items are ranked by angular distance to your preference vector</div>
          </div>
          <div style="flex:1;min-width:180px;background:#1A1530;border:1px solid #2D2550;
               border-radius:14px;padding:16px 18px">
            <div style="font-size:1.4rem">❤️</div>
            <div style="font-size:0.82rem;font-weight:600;color:#C026D3;margin:6px 0 2px">
                Live Personalisation</div>
            <div style="font-size:0.75rem;color:#7C69B0;line-height:1.5">
                Each like/dislike shifts your preference vector in real time</div>
          </div>
          <div style="flex:1;min-width:180px;background:#1A1530;border:1px solid #2D2550;
               border-radius:14px;padding:16px 18px">
            <div style="font-size:1.4rem">🎯</div>
            <div style="font-size:0.82rem;font-weight:600;color:#C026D3;margin:6px 0 2px">
                Zero Cold Start</div>
            <div style="font-size:0.75rem;color:#7C69B0;line-height:1.5">
                Before any likes, shows diverse popular picks across all categories</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Engine status ────────────────────────────────────────────────────────
    has_engine = new_engine is not None
    col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)
    col_stat1.metric("🧠 CLIP Items",      45 if has_engine else 0)
    col_stat2.metric("📏 Embedding Dim",   512 if has_engine else "—")
    col_stat3.metric("❤️ Your Likes",      prof["total_likes"])
    col_stat4.metric("🎯 Interactions",    prof["interactions"])

    divider()

    # ── Personalised recommendations ─────────────────────────────────────────
    has_liked = prof["interactions"] > 0

    if not has_engine:
        st.warning(
            "CLIP embeddings not found. Run `python scripts/build_embeddings.py` to activate the engine."
        )
    elif not has_liked:
        # Cold-start: show diverse picks across categories
        st.markdown(
            '<div style="background:linear-gradient(135deg,#1A1530,#13102A);'
            'border:1px solid #3D2C7A;border-radius:14px;padding:16px 20px;margin-bottom:20px">'
            '<div style="font-size:0.85rem;color:#A78BFA">'
            '💡 <b style="color:#A855F7">Tip:</b> Like items in Browse Catalog '
            'and the AI will tailor these picks specifically to your taste. '
            'Until then, here are diverse picks from every category.</div>'
            '</div>',
            unsafe_allow_html=True,
        )

        st.markdown("### 🌟 Discover — One from Every Category")
        cats_to_show = ["Tops", "Bottoms", "Outerwear", "Dresses", "Footwear", "Accessories"]
        discover_cols = st.columns(6, gap="medium")
        for dcol, cat_name in zip(discover_cols, cats_to_show):
            subset = catalog[catalog["category"] == cat_name]
            if subset.empty:
                continue
            row = subset.sample(1, random_state=42).iloc[0]
            with dcol:
                img = load_image_from_url(row["image_url"], size=(180, 220))
                st.image(img, use_container_width=True)
                st.markdown(
                    f'<div style="font-size:0.72rem;font-weight:600;color:#A855F7;'
                    f'letter-spacing:0.05em">{cat_name.upper()}</div>'
                    f'<div style="font-size:0.78rem;color:#DDD6FE;font-weight:600;'
                    f'margin:2px 0">{row["name"][:22]}</div>'
                    f'<div style="font-size:0.78rem;background:linear-gradient(135deg,#A855F7,#EC4899);'
                    f'-webkit-background-clip:text;-webkit-text-fill-color:transparent;'
                    f'background-clip:text;font-weight:700">£{row["price"]:.2f}</div>',
                    unsafe_allow_html=True,
                )

        divider()
        st.markdown("### 🔀 Random Deep Cuts — Items You Haven't Seen")
        deep_sample = catalog.sample(min(8, len(catalog)), random_state=99)
        dcols = st.columns(4, gap="medium")
        for dcol, (_, row) in zip(dcols, deep_sample.head(4).iterrows()):
            iid = int(row["id"])
            with dcol:
                img = load_image_from_url(row["image_url"], size=(220, 280))
                st.markdown('<div class="vt-card">', unsafe_allow_html=True)
                st.image(img, use_container_width=True)
                st.markdown(
                    f'<div class="vt-card-title">{row["name"]}</div>'
                    f'<div class="vt-card-price">£{row["price"]:.2f}</div>'
                    + badge(row["color"], "purple") + badge(row["style"], "gray"),
                    unsafe_allow_html=True,
                )
                bc1, bc2 = st.columns(2)
                with bc1:
                    heart = "❤️" if iid in liked_ids else "🤍"
                    if st.button(heart, key=f"ai_like_cold_{iid}", help="Like"):
                        emb = embeddings.get(iid)
                        if emb is not None:
                            p_eng.record_like(iid, emb, row.to_dict())
                        if new_engine is not None:
                            new_emb = new_engine.embedding_for_id(iid)
                            idx     = new_engine.index_for_id(iid)
                            if new_emb is not None and idx is not None:
                                UserProfile.record_interaction(uid, idx, new_emb, liked=True)
                        st.rerun()
                with bc2:
                    if st.button("≈ Similar", key=f"ai_sim_cold_{iid}"):
                        st.session_state["ai_similar_to"] = iid
                        st.rerun()
                st.markdown("</div>", unsafe_allow_html=True)

    else:
        # ── Personalised mode ────────────────────────────────────────────────
        pv        = UserProfile.get_preference_vector(uid)
        liked_idx = UserProfile.liked_indices(uid)

        if pv is not None:
            raw_recs  = new_engine.find_similar(pv, top_k=30)
        elif liked_idx:
            raw_recs  = new_engine.get_personalized_recommendations(liked_idx, top_k=30)
        else:
            raw_recs  = []

        recs_all  = [r for r in raw_recs if r["id"] not in liked_ids]

        # ── Personalised picks ────────────────────────────────────────────────
        st.markdown("### ✨ Personalised For You")
        st.markdown(
            f'<div style="font-size:0.8rem;color:#7C69B0;margin-bottom:16px">'
            f'Based on <b style="color:#A855F7">{prof["total_likes"]} likes</b> · '
            f'Sorted by CLIP cosine similarity to your preference vector</div>',
            unsafe_allow_html=True,
        )

        top_recs = recs_all[:8]
        if top_recs:
            row1, row2 = top_recs[:4], top_recs[4:8]
            for rec_row in [row1, row2]:
                rcols = st.columns(4, gap="medium")
                for rcol, item in zip(rcols, rec_row):
                    iid = item["id"]
                    with rcol:
                        img = load_image_from_url(item["image_url"], size=(220, 280))
                        score = item.get("similarity_score", 0)
                        st.markdown('<div class="vt-card">', unsafe_allow_html=True)
                        st.image(img, use_container_width=True)
                        st.markdown(
                            f'<div class="vt-card-title">{item["name"]}</div>'
                            f'<div class="vt-card-price">£{item["price"]:.2f}</div>'
                            + badge(item["color"], "purple")
                            + badge(item["style"], "gray"),
                            unsafe_allow_html=True,
                        )
                        st.markdown(score_bar(score, "Match"), unsafe_allow_html=True)
                        bc1, bc2 = st.columns(2)
                        with bc1:
                            heart = "❤️" if iid in liked_ids else "🤍"
                            if st.button(heart, key=f"ai_like_{iid}", help="Like"):
                                cat_row = catalog[catalog["id"] == iid]
                                if not cat_row.empty:
                                    emb = embeddings.get(iid)
                                    if emb is not None:
                                        p_eng.record_like(iid, emb, cat_row.iloc[0].to_dict())
                                new_emb = new_engine.embedding_for_id(iid)
                                idx     = new_engine.index_for_id(iid)
                                if new_emb is not None and idx is not None:
                                    UserProfile.record_interaction(uid, idx, new_emb, liked=True)
                                st.rerun()
                        with bc2:
                            if st.button("≈", key=f"ai_sim_{iid}", help="Find similar"):
                                st.session_state["ai_similar_to"] = iid
                                st.rerun()
                        st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.info("Not enough data yet — like a few more items.")

        divider()

        # ── Category breakdown ────────────────────────────────────────────────
        st.markdown("### 📂 Top Picks by Category")
        cats_with_recs = {}
        for r in recs_all:
            cat_name = r.get("category", "Other")
            if cat_name not in cats_with_recs:
                cats_with_recs[cat_name] = []
            if len(cats_with_recs[cat_name]) < 3:
                cats_with_recs[cat_name].append(r)

        for cat_name, cat_recs in cats_with_recs.items():
            with st.expander(f"{cat_name} — {len(cat_recs)} picks", expanded=False):
                exp_cols = st.columns(min(3, len(cat_recs)), gap="medium")
                for ecol, item in zip(exp_cols, cat_recs):
                    iid = item["id"]
                    with ecol:
                        img   = load_image_from_url(item["image_url"], size=(200, 260))
                        score = item.get("similarity_score", 0)
                        st.image(img, use_container_width=True)
                        st.markdown(
                            f'<div class="vt-card-title">{item["name"]}</div>'
                            f'<div class="vt-card-price">£{item["price"]:.2f}</div>',
                            unsafe_allow_html=True,
                        )
                        st.markdown(score_bar(score, "Match"), unsafe_allow_html=True)

        divider()

        # ── Preference vector visualisation ──────────────────────────────────
        st.markdown("### 🧠 Your Preference Vector (Taste Map)")
        st.markdown(
            '<div style="font-size:0.78rem;color:#7C69B0;margin-bottom:12px">'
            'This is the average CLIP embedding of everything you liked — '
            'the AI uses it as your style fingerprint to rank all 45 garments.</div>',
            unsafe_allow_html=True,
        )
        if pv is not None:
            # Show first 64 dimensions as a heatmap-style bar chart
            dims  = np.array(pv[:64])
            colors = ["#A855F7" if v >= 0 else "#EC4899" for v in dims]
            fig_pv = go.Figure(go.Bar(
                x=list(range(len(dims))),
                y=dims.tolist(),
                marker=dict(color=colors, line=dict(width=0)),
                hovertemplate="Dim %{x}: %{y:.4f}<extra></extra>",
            ))
            fig_pv.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=0, r=0, t=0, b=0),
                height=160,
                xaxis=dict(
                    showgrid=False, zeroline=False,
                    tickfont=dict(color="#4B3C7A", size=9),
                    title=dict(text="Embedding dimension (first 64 of 512)", font=dict(color="#4B3C7A", size=10)),
                ),
                yaxis=dict(
                    showgrid=True, gridcolor="#2D2550", zeroline=True, zerolinecolor="#3D2C7A",
                    tickfont=dict(color="#4B3C7A", size=9),
                ),
                font=dict(color="#DDD6FE"),
            )
            st.plotly_chart(fig_pv, use_container_width=True, config={"displayModeBar": False})
            st.caption(
                f"Purple = positive activation · Pink = negative · "
                f"Vector norm: {float(np.linalg.norm(pv)):.4f}"
            )

    # ── Similar items panel ──────────────────────────────────────────────────
    if "ai_similar_to" in st.session_state and new_engine is not None:
        anchor_id  = st.session_state["ai_similar_to"]
        anchor_row = catalog[catalog["id"] == anchor_id]
        if not anchor_row.empty:
            anchor = anchor_row.iloc[0]
            divider()
            st.markdown(
                f'<div style="font-size:0.95rem;font-weight:700;color:#A855F7;margin-bottom:14px">'
                f'🔍 Visually Similar to: <span style="color:#F5F3FF">{anchor["name"]}</span></div>',
                unsafe_allow_html=True,
            )
            emb_q = new_engine.embedding_for_id(anchor_id)
            sims  = new_engine.find_similar(emb_q, top_k=9) if emb_q is not None else []
            sims  = [r for r in sims if r["id"] != anchor_id][:4]

            if sims:
                sim_cols = st.columns(4, gap="medium")
                for scol, item in zip(sim_cols, sims):
                    with scol:
                        simg  = load_image_from_url(item["image_url"], size=(200, 260))
                        score = item.get("similarity_score", 0)
                        st.image(simg, use_container_width=True)
                        st.markdown(
                            f'<div class="vt-card-title">{item["name"]}</div>'
                            f'<div class="vt-card-price">£{item["price"]:.2f}</div>',
                            unsafe_allow_html=True,
                        )
                        st.markdown(score_bar(score, "CLIP Match"), unsafe_allow_html=True)
            else:
                st.info("No similar items found.")

            if st.button("✖ Close similar panel", key="ai_close_sim"):
                del st.session_state["ai_similar_to"]
                st.rerun()


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PAGE 7 — ACCOUNT / SETTINGS                                            ║
# ╚══════════════════════════════════════════════════════════════════════════╝
elif page == "⚙️ Account":
    st.markdown("# ⚙️ Account & Settings")
    st.markdown(
        '<p style="color:#A78BFA;margin-top:-8px">Manage your profile, saved photos, '
        'preferences, and privacy.</p>',
        unsafe_allow_html=True,
    )
    divider()

    uid = get_user_id()
    is_guest = st.session_state.get("account_name") is None

    # ── Sign in / guest ──────────────────────────────────────────────────────
    st.markdown("### 👤 Profile")
    ac1, ac2 = st.columns([2, 1], gap="large")
    with ac1:
        name_input = st.text_input(
            "Display name",
            value=st.session_state.get("account_name", ""),
            placeholder="Enter a name to save your profile across visits",
        )
        bcol1, bcol2 = st.columns(2)
        with bcol1:
            if st.button("💾 Save Name", use_container_width=True):
                if name_input.strip():
                    st.session_state["account_name"] = name_input.strip()
                    st.success(f"Signed in as {name_input.strip()}")
                    st.rerun()
                else:
                    st.warning("Enter a name first.")
        with bcol2:
            if st.button("🚪 Continue as Guest", use_container_width=True):
                st.session_state.pop("account_name", None)
                st.info("Switched to guest mode — likes still work this session only.")
                st.rerun()
    with ac2:
        st.markdown(
            f'<div style="background:#1A1530;border:1px solid #2D2550;border-radius:12px;'
            f'padding:16px;text-align:center">'
            f'<div style="font-size:2rem">{"🔓" if is_guest else "✅"}</div>'
            f'<div style="font-size:0.85rem;color:#A855F7;font-weight:700;margin-top:6px">'
            f'{"Guest Mode" if is_guest else "Signed In"}</div>'
            f'<div style="font-size:0.72rem;color:#4B3C7A;margin-top:4px;font-family:monospace">'
            f'ID: {uid}</div></div>',
            unsafe_allow_html=True,
        )

    divider()

    # ── Saved photos ─────────────────────────────────────────────────────────
    st.markdown("### 📸 Saved Photos")
    st.caption("Photos from your try-on history — reuse them without re-uploading.")
    hist = st.session_state.get("tryon_history", [])
    if not hist:
        st.markdown(
            '<div style="background:#1A1530;border:1px solid #2D2550;border-radius:14px;'
            'padding:24px;text-align:center;color:#4B3C7A;font-size:0.85rem">'
            'No saved try-on photos yet.</div>',
            unsafe_allow_html=True,
        )
    else:
        pcols = st.columns(min(6, len(hist)), gap="small")
        for pcol, entry in zip(pcols, hist):
            with pcol:
                st.image(entry["thumb"], use_container_width=True)
                st.caption(entry["timestamp"])

    divider()

    # ── Preferences ──────────────────────────────────────────────────────────
    st.markdown("### 🎛️ Preferences")
    pc1, pc2 = st.columns(2, gap="large")
    with pc1:
        body_pref = st.selectbox(
            "Body type",
            ["Not set", "Hourglass", "Pear", "Inverted Triangle", "Rectangle", "Apple"],
            index=["Not set", "Hourglass", "Pear", "Inverted Triangle", "Rectangle", "Apple"].index(
                st.session_state.get("pref_body_type", "Not set")
            ),
        )
        st.session_state["pref_body_type"] = body_pref
    with pc2:
        fav_categories = st.multiselect(
            "Favourite categories",
            CATEGORIES[1:] if len(CATEGORIES) > 1 else [],
            default=st.session_state.get("pref_fav_categories", []),
        )
        st.session_state["pref_fav_categories"] = fav_categories

    divider()

    # ── Privacy / delete data ────────────────────────────────────────────────
    st.markdown("### 🔒 Privacy & Data")
    st.caption("All processing happens locally in this session — your photos are never stored on external servers.")
    dc1, dc2 = st.columns(2)
    with dc1:
        if st.button("🗑️ Clear Try-On History", use_container_width=True):
            st.session_state["tryon_history"] = []
            st.success("Try-on history cleared.")
            st.rerun()
    with dc2:
        if st.button("⚠️ Delete All My Data", use_container_width=True):
            profile_file = Path(f"data/user_profiles/{uid}.json")
            if profile_file.exists():
                profile_file.unlink()
            for key in ["user_id", "tryon_history", "account_name", "pref_body_type", "pref_fav_categories"]:
                st.session_state.pop(key, None)
            st.success("All data deleted. Starting fresh.")
            st.rerun()

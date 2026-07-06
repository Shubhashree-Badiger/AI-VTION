"""
AI-Powered Virtual Try-On System
==================================
Main Streamlit application with four tabs:
  1. ✨ Virtual Try-On
  2. 👔 Browse Catalog
  3. 💫 My Style Profile
  4. 👗 Outfit Builder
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
import requests
import streamlit as st
from PIL import Image

# ─── Page config (must be first Streamlit call) ─────────────────────────────
st.set_page_config(
    page_title="AI Virtual Try-On Mirror",
    page_icon="🪞",
    layout="wide",
    initial_sidebar_state="expanded",
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── Global ── */
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp { background: #0D0D0D; }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111 0%, #1A1A1A 100%);
        border-right: 1px solid #2A2A2A;
    }
    [data-testid="stSidebar"] h1 { color: #C9A96E; font-size: 1.4rem; }

    /* ── Headings ── */
    h1 { color: #C9A96E !important; font-weight: 700; }
    h2, h3 { color: #E8E8E8 !important; }
    p, li, label { color: #C0C0C0 !important; }

    /* ── Cards ── */
    .garment-card {
        background: #1A1A1A;
        border: 1px solid #2A2A2A;
        border-radius: 12px;
        padding: 12px;
        margin-bottom: 16px;
        transition: border-color 0.2s;
    }
    .garment-card:hover { border-color: #C9A96E; }

    /* ── Result image box ── */
    .result-box {
        background: #1A1A1A;
        border: 2px solid #C9A96E;
        border-radius: 16px;
        padding: 16px;
        text-align: center;
    }

    /* ── Badge ── */
    .badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        margin: 2px;
    }
    .badge-gold   { background:#C9A96E22; color:#C9A96E; border:1px solid #C9A96E55; }
    .badge-gray   { background:#33333355; color:#aaa;    border:1px solid #555; }
    .badge-green  { background:#1B4332;   color:#52B788; border:1px solid #52B78855; }

    /* ── Score bar ── */
    .score-bar-bg  { background:#2A2A2A; border-radius:8px; height:8px; width:100%; }
    .score-bar-fg  { background:linear-gradient(90deg,#C9A96E,#E8C87A); border-radius:8px; height:8px; }

    /* ── Tabs ── */
    .stTabs [data-baseweb="tab-list"] { background: #111; border-bottom: 1px solid #2A2A2A; gap: 4px; }
    .stTabs [data-baseweb="tab"] { color: #888 !important; padding: 10px 20px; border-radius: 8px 8px 0 0; }
    .stTabs [aria-selected="true"] { color: #C9A96E !important; border-bottom: 2px solid #C9A96E !important; background: #1A1A1A; }

    /* ── Buttons ── */
    .stButton>button {
        background: linear-gradient(135deg, #C9A96E, #A07840) !important;
        color: #000 !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        transition: opacity 0.2s !important;
    }
    .stButton>button:hover { opacity: 0.85 !important; }

    /* ── Uploader ── */
    [data-testid="stFileUploader"] {
        background: #1A1A1A;
        border: 2px dashed #333;
        border-radius: 12px;
        padding: 10px;
    }

    /* ── Section divider ── */
    .section-divider { border-top: 1px solid #2A2A2A; margin: 24px 0; }

    /* ── Colour swatches ── */
    .swatch {
        display: inline-block;
        width: 22px; height: 22px;
        border-radius: 50%;
        margin: 2px;
        border: 1px solid #444;
    }

    /* ── Outfit card ── */
    .outfit-card {
        background: #1A1A1A;
        border: 1px solid #2A2A2A;
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 20px;
    }

    /* ── Hide Streamlit branding ── */
    #MainMenu, footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─── Constants & paths ───────────────────────────────────────────────────────
CATALOG_PATH    = Path("data/catalog.csv")
ENRICHED_PATH   = Path("data/catalog_enriched.csv")
EMBEDDING_PATH  = Path("data/embeddings/catalog_embeddings.pkl")
EMB_NPY_PATH    = Path("data/embeddings/embeddings.npy")
IDS_NPY_PATH    = Path("data/embeddings/item_ids.npy")
PROFILES_DIR    = Path("data/user_profiles")
PROFILES_DIR.mkdir(parents=True, exist_ok=True)

CATEGORIES = ["All", "Tops", "Bottoms", "Dresses", "Outerwear", "Footwear", "Accessories"]
STYLES     = ["All", "Casual", "Formal", "Streetwear", "Classic", "Bohemian", "Elegant", "Sporty", "Vintage"]
GENDERS    = ["All", "men", "women", "unisex"]


# ─── Cached loaders ──────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_catalog() -> pd.DataFrame:
    if CATALOG_PATH.exists():
        df = pd.read_csv(CATALOG_PATH)
        # Clean up any stray quotes in image URLs
        df["image_url"] = df["image_url"].str.replace("'", "", regex=False).str.strip()
        return df
    return pd.DataFrame()


@st.cache_resource(show_spinner=False)
def load_new_engine():
    """Load the new vectorised SimilarityEngine (embeddings.npy). Returns None if not built yet."""
    if EMB_NPY_PATH.exists() and IDS_NPY_PATH.exists():
        try:
            from backend.app.services.similarity import SimilarityEngine
            cat_path = ENRICHED_PATH if ENRICHED_PATH.exists() else CATALOG_PATH
            return SimilarityEngine(EMB_NPY_PATH, cat_path, IDS_NPY_PATH)
        except Exception as _exc:
            logger.warning("Could not load SimilarityEngine: %s", _exc)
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
    """New OutfitGenerator — works without embeddings."""
    if catalog.empty:
        return None
    from backend.app.services.outfit_generator import OutfitGenerator
    return OutfitGenerator()


def load_image_from_url(url: str, size=(280, 360)) -> Image.Image:
    """Load image from URL with fallback placeholder."""
    try:
        resp = requests.get(url.strip(), timeout=8)
        resp.raise_for_status()
        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
        return img.resize(size, Image.LANCZOS)
    except Exception:
        from utils.image_utils import create_placeholder_image
        return create_placeholder_image(size[0], size[1])


def get_user_id() -> str:
    """Return a stable session-scoped user ID."""
    if "user_id" not in st.session_state:
        st.session_state["user_id"] = str(uuid.uuid4())[:8]
    return st.session_state["user_id"]


def get_personalization_engine(user_id: str):
    from modules.recommendation import PersonalizationEngine
    return PersonalizationEngine(user_id)


def get_user_profile():
    """Return the new in-memory UserProfile class (class-level state)."""
    from backend.app.services.user_profile import UserProfile
    return UserProfile


def render_color_swatches(palette: list[dict]) -> str:
    """Render HTML colour swatches from a palette list."""
    swatches = "".join(
        f'<span class="swatch" style="background:{p["hex"]}" title="{p["name"]} ({p["percentage"]}%)"></span>'
        for p in palette
    )
    return swatches


def score_bar_html(score: float, label: str = "") -> str:
    pct = int(score * 100)
    return (
        f'<div style="margin:4px 0">'
        f'<span style="font-size:0.75rem;color:#888">{label}</span>'
        f'<div class="score-bar-bg"><div class="score-bar-fg" style="width:{pct}%"></div></div>'
        f'</div>'
    )


# ─── Sidebar ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("# 🪞 Virtual Try-On")
    st.markdown(
        '<span class="badge badge-gold">AI-Powered Fashion</span>',
        unsafe_allow_html=True,
    )
    st.markdown("---")

    st.markdown("### Navigation")
    page = st.radio(
        "Go to",
        ["✨ Virtual Try-On", "👔 Browse Catalog", "💫 My Style Profile", "👗 Outfit Builder"],
        label_visibility="collapsed",
    )

    st.markdown("---")

    # User ID display
    uid = get_user_id()
    st.markdown(f"**Your Style ID:** `{uid}`")
    st.markdown(
        '<small style="color:#666">Your likes/dislikes are saved to this session.</small>',
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown(
        '<small style="color:#555">Built with CLIP · MediaPipe · OOTDiffusion · Streamlit</small>',
        unsafe_allow_html=True,
    )


# ─── Load data ───────────────────────────────────────────────────────────────
catalog    = load_catalog()
new_engine = load_new_engine()          # vectorised SimilarityEngine (embeddings.npy)
embeddings = load_embeddings()          # legacy pickle fallback
sim_engine = new_engine or (get_similarity_engine(catalog, embeddings) if not catalog.empty else None)
out_engine = get_outfit_engine(catalog)
UserProfile = get_user_profile()


# ============================================================================
# PAGE 1 — VIRTUAL TRY-ON
# ============================================================================
if page == "✨ Virtual Try-On":
    st.markdown("# ✨ Virtual Try-On")
    st.markdown(
        "Upload your photo and a garment image to see how it looks on you. "
        "Powered by **OOTDiffusion** via HuggingFace Spaces."
    )
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    col_inputs, col_result = st.columns([1, 1], gap="large")

    with col_inputs:
        st.markdown("### 📸 Your Photo")
        person_file = st.file_uploader(
            "Upload a clear, full-body frontal photo",
            type=["jpg", "jpeg", "png", "webp"],
            key="person_upload",
        )

        st.markdown("### 👕 Garment Image")
        garment_file = st.file_uploader(
            "Upload the garment product photo",
            type=["jpg", "jpeg", "png", "webp"],
            key="garment_upload",
        )

        # Or pick from catalog
        st.markdown("### — or pick from catalog —")
        if not catalog.empty:
            catalog_names = ["None"] + catalog["name"].tolist()
            selected_name = st.selectbox("Select a catalog garment", catalog_names, key="catalog_pick")
            if selected_name != "None":
                sel_row = catalog[catalog["name"] == selected_name].iloc[0]
                st.markdown(
                    f'<span class="badge badge-gold">{sel_row["category"]}</span>'
                    f'<span class="badge badge-gray">{sel_row["color"]}</span>'
                    f'<span class="badge badge-gray">{sel_row["style"]}</span>',
                    unsafe_allow_html=True,
                )
                try:
                    cat_img = load_image_from_url(sel_row["image_url"], size=(200, 260))
                    st.image(cat_img, caption=sel_row["name"], use_container_width=False, width=200)
                except Exception:
                    pass
        else:
            st.info("Catalog not loaded yet.")

        st.markdown("### ⚙️ Settings")
        denoise_steps = st.slider("Quality / Speed", 10, 50, 20, 5,
                                  help="More steps = better quality but slower.")
        use_hf = st.toggle("Use HuggingFace Space (OOTDiffusion)", value=True,
                           help="Uncheck to use local composite fallback (instant but not photorealistic).")
        garment_desc = st.text_input("Garment description (optional)", "clothing item")

        run_btn = st.button("🪄 Generate Try-On", use_container_width=True)

    with col_result:
        st.markdown("### 🪞 Try-On Result")

        if run_btn:
            # Determine garment source
            garment_image = None
            garment_label = "custom garment"

            if garment_file:
                garment_image = Image.open(garment_file).convert("RGB")
            elif "catalog_pick" in st.session_state and st.session_state["catalog_pick"] != "None":
                sel_row   = catalog[catalog["name"] == st.session_state["catalog_pick"]].iloc[0]
                garment_image = load_image_from_url(sel_row["image_url"])
                garment_label = sel_row["name"]
                garment_desc  = sel_row.get("description", garment_desc)

            if person_file is None:
                st.warning("⚠️ Please upload your photo first.")
            elif garment_image is None:
                st.warning("⚠️ Please upload or select a garment.")
            else:
                person_image = Image.open(person_file).convert("RGB")

                # ── Step 1: Pose detection & body measurement ─────────────
                status_box = st.empty()
                pose = None
                body_meta = {}

                status_box.info("🔍 Detecting your pose and measuring body proportions…")
                try:
                    from modules.preprocessing import detect_pose
                    pose = detect_pose(person_image)
                    if not pose.is_valid:
                        # Soft warn — don't block. Try-on continues with fixed-ratio composite.
                        status_box.warning(
                            f"⚠️ {pose.validation_message} "
                            "Try-on will use standard placement."
                        )
                        pose = None
                    else:
                        body_meta = pose.body_metadata or {}
                        body_type = body_meta.get("body_type", "").replace("_", " ").title()
                        sw_px     = body_meta.get("shoulder_width_px", "—")
                        th_px     = body_meta.get("torso_height_px",   "—")
                        status_box.success(
                            f"✅ Pose detected — confidence **{pose.confidence:.0%}** | "
                            f"Build: **{body_type or 'detected'}** | "
                            f"Shoulder span: **{sw_px}px** | Torso: **{th_px}px**"
                        )
                except Exception as e:
                    status_box.warning(f"⚠️ Pose detection skipped — proceeding without landmarks.")
                    pose = None

                # ── Step 2: Garment analysis ──────────────────────────────
                status_box2 = st.empty()
                status_box2.info("👕 Analysing garment shape and removing background…")

                # ── Step 3: Try-on generation ─────────────────────────────
                status_box2.info("🧵 Draping the fabric onto your body…")
                try:
                    from modules.tryon_engine import run_tryon
                    result_img, method = run_tryon(
                        person_image,
                        garment_image,
                        garment_description=garment_desc,
                        denoise_steps=denoise_steps,
                        seed=42,
                        use_hf_space=use_hf,
                        pose_result=pose,       # ← pass landmarks for accurate placement
                    )

                    status_box2.info("✨ Adding final touches…")

                    # ── Display result ────────────────────────────────────
                    status_box2.empty()
                    st.markdown('<div class="result-box">', unsafe_allow_html=True)
                    st.image(result_img, caption=f"Wearing: {garment_label}", use_container_width=True)
                    st.markdown("</div>", unsafe_allow_html=True)

                    # Method badge
                    if method == "ootdiffusion":
                        method_html = '<span class="badge badge-green">🤖 OOTDiffusion (AI Generated)</span>'
                    else:
                        method_html = '<span class="badge badge-gold">📐 Landmark-Guided Composite</span>'
                    st.markdown(method_html, unsafe_allow_html=True)

                    # Body fit info
                    if body_meta:
                        bt = body_meta.get("body_type", "").replace("_", " ").title()
                        sr = body_meta.get("shoulder_to_hip_ratio", "")
                        info_parts = []
                        if bt:
                            info_parts.append(f"Body build: **{bt}**")
                        if sr:
                            info_parts.append(f"Shoulder/Hip ratio: **{sr}**")
                        if info_parts:
                            st.caption(" · ".join(info_parts))

                    bc1, bc2 = st.columns(2)
                    with bc1:
                        buf = io.BytesIO()
                        result_img.save(buf, format="JPEG", quality=92)
                        st.download_button(
                            "⬇️ Download Result",
                            data=buf.getvalue(),
                            file_name="tryon_result.jpg",
                            mime="image/jpeg",
                            use_container_width=True,
                        )
                    with bc2:
                        if st.button("❤️ Save to Favourites", use_container_width=True):
                            st.balloons()

                    # Colour palette
                    st.markdown("#### 🎨 Colour Palette")
                    try:
                        from modules.color_analysis import extract_palette
                        palette  = extract_palette(result_img, n_colors=5)
                        swatches = render_color_swatches(palette)
                        names    = " · ".join(p["name"] for p in palette[:4])
                        st.markdown(
                            f'{swatches} <span style="color:#888;font-size:0.8rem">{names}</span>',
                            unsafe_allow_html=True,
                        )
                    except Exception:
                        pass

                except Exception as exc:
                    status_box2.empty()
                    st.error(f"Try-on failed: {exc}")

        else:
            st.markdown(
                """
                <div style="background:#1A1A1A;border:2px dashed #333;border-radius:16px;
                            padding:60px 20px;text-align:center;color:#555;">
                    <div style="font-size:3rem">🪞</div>
                    <div style="margin-top:12px">Upload your photo & garment,<br>then hit <b style="color:#C9A96E">Generate Try-On</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Show side-by-side uploaded previews
            if person_file or garment_file:
                pc, gc = st.columns(2)
                if person_file:
                    with pc:
                        st.image(person_file, caption="Your photo", use_container_width=True)
                if garment_file:
                    with gc:
                        st.image(garment_file, caption="Garment", use_container_width=True)


# ============================================================================
# PAGE 2 — BROWSE CATALOG
# ============================================================================
elif page == "👔 Browse Catalog":
    st.markdown("# 👔 Browse Catalog")
    st.markdown(f"**{len(catalog)} garments** — filter, search, and find similar items.")
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    if catalog.empty:
        st.warning("Catalog not found. Make sure `data/catalog.csv` exists.")
        st.stop()

    # ── Filters ──────────────────────────────────────────────────────────────
    f1, f2, f3, f4, f5 = st.columns([2, 1, 1, 1, 1])
    with f1:
        search_q = st.text_input("🔍 Search", placeholder="e.g. blue shirt")
    with f2:
        cat_filter = st.selectbox("Category", CATEGORIES, key="cat_f")
    with f3:
        style_filter = st.selectbox("Style", STYLES, key="style_f")
    with f4:
        gender_filter = st.selectbox("Gender", GENDERS, key="gender_f")
    with f5:
        sort_by = st.selectbox("Sort", ["Name", "Price ↑", "Price ↓"])

    # Apply filters
    df = catalog.copy()
    if search_q:
        mask = (
            df["name"].str.contains(search_q, case=False, na=False)
            | df["description"].str.contains(search_q, case=False, na=False)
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
    if sort_by == "Price ↑":
        df = df.sort_values("price")
    elif sort_by == "Price ↓":
        df = df.sort_values("price", ascending=False)
    else:
        df = df.sort_values("name")

    st.caption(f"Showing {len(df)} results")
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    if df.empty:
        st.info("No items match your filters.")
        st.stop()

    # ── Grid ─────────────────────────────────────────────────────────────────
    uid   = get_user_id()
    p_eng = get_personalization_engine(uid)
    profile_summary = p_eng.get_profile_summary()
    liked_ids    = set(profile_summary["liked_ids"])
    disliked_ids = set(profile_summary["disliked_ids"])

    cols_per_row = 4
    rows = [df.iloc[i : i + cols_per_row] for i in range(0, len(df), cols_per_row)]

    for row_df in rows:
        cols = st.columns(cols_per_row)
        for col, (_, item) in zip(cols, row_df.iterrows()):
            with col:
                iid = int(item["id"])
                # Image
                img = load_image_from_url(item["image_url"], size=(260, 320))
                st.image(img, use_container_width=True)

                # Meta
                st.markdown(
                    f'<b style="color:#E8E8E8;font-size:0.9rem">{item["name"]}</b><br>'
                    f'<span style="color:#C9A96E;font-size:0.9rem">£{item["price"]:.2f}</span>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<span class="badge badge-gray">{item["color"]}</span>'
                    f'<span class="badge badge-gray">{item["style"]}</span>',
                    unsafe_allow_html=True,
                )

                # Like / dislike / similar buttons
                bc1, bc2, bc3 = st.columns(3)
                with bc1:
                    heart = "❤️" if iid in liked_ids else "🤍"
                    if st.button(heart, key=f"like_{iid}", help="Like this item"):
                        # Update old engine (for profile display / persistence)
                        emb = embeddings.get(iid)
                        if emb is not None:
                            p_eng.record_like(iid, emb, item.to_dict())
                        # Update new engine (for vectorised recommendations)
                        if new_engine is not None:
                            new_emb = new_engine.embedding_for_id(iid)
                            idx = new_engine.index_for_id(iid)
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
                            idx = new_engine.index_for_id(iid)
                            if new_emb is not None and idx is not None:
                                UserProfile.record_interaction(uid, idx, new_emb, liked=False)
                        st.rerun()
                with bc3:
                    if st.button("≈", key=f"sim_{iid}", help="Find similar"):
                        st.session_state["similar_to"] = iid
                        st.rerun()

    # ── Similar items panel ───────────────────────────────────────────────────
    if "similar_to" in st.session_state and sim_engine:
        anchor_id  = st.session_state["similar_to"]
        anchor_row = catalog[catalog["id"] == anchor_id]
        if not anchor_row.empty:
            anchor = anchor_row.iloc[0]
            st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
            st.markdown(f"### 🔍 Similar to: {anchor['name']}")

            if new_engine is not None:
                emb_q = new_engine.embedding_for_id(anchor_id)
                similar_list = new_engine.find_similar(emb_q, top_k=9) if emb_q is not None else []
                similar_list = [r for r in similar_list if r["id"] != anchor_id][:8]
                if similar_list:
                    scols = st.columns(min(4, len(similar_list)))
                    for col, row in zip(scols, similar_list):
                        with col:
                            simg = load_image_from_url(row["image_url"], size=(200, 260))
                            st.image(simg, use_container_width=True)
                            score = row.get("similarity_score", 0)
                            st.markdown(
                                f'<b style="font-size:0.85rem;color:#E8E8E8">{row["name"]}</b><br>'
                                f'<span style="color:#C9A96E">£{row["price"]:.2f}</span><br>',
                                unsafe_allow_html=True,
                            )
                            st.markdown(
                                score_bar_html(score, f"Match: {score:.0%}"),
                                unsafe_allow_html=True,
                            )
                else:
                    st.info("No similar items found. The embedding may not exist for this item.")
            elif embeddings:
                similar = sim_engine.find_similar_by_id(anchor_id, top_k=8)
                if not similar.empty:
                    scols = st.columns(min(4, len(similar)))
                    for col, (_, row) in zip(scols, similar.iterrows()):
                        with col:
                            simg = load_image_from_url(row["image_url"], size=(200, 260))
                            st.image(simg, use_container_width=True)
                            score = row.get("similarity_score", 0)
                            st.markdown(
                                f'<b style="font-size:0.85rem;color:#E8E8E8">{row["name"]}</b><br>'
                                f'<span style="color:#C9A96E">£{row["price"]:.2f}</span><br>',
                                unsafe_allow_html=True,
                            )
                            st.markdown(
                                score_bar_html(score, f"Match: {score:.0%}"),
                                unsafe_allow_html=True,
                            )
            else:
                st.info("Run `python scripts/build_embeddings.py` to enable similarity search.")

            if st.button("✖ Close similar panel"):
                del st.session_state["similar_to"]
                st.rerun()


# ============================================================================
# PAGE 3 — MY STYLE PROFILE
# ============================================================================
elif page == "💫 My Style Profile":
    st.markdown("# 💫 My Style Profile")
    st.markdown("Your personalised style summary, built from your likes and dislikes.")
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    uid  = get_user_id()
    eng  = get_personalization_engine(uid)
    prof = eng.get_profile_summary()

    # ── Stats ─────────────────────────────────────────────────────────────────
    m1, m2, m3 = st.columns(3)
    m1.metric("❤️ Total Likes",    prof["total_likes"])
    m2.metric("👎 Total Dislikes", prof["total_dislikes"])
    m3.metric("🔄 Interactions",   prof["interactions"])

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    col_style, col_color = st.columns(2)

    with col_style:
        st.markdown("### 🎨 Top Styles")
        if prof["top_styles"]:
            for s in prof["top_styles"]:
                st.markdown(f'<span class="badge badge-gold">{s}</span>', unsafe_allow_html=True)
        else:
            st.caption("Like some items to build your style profile.")

    with col_color:
        st.markdown("### 🎨 Top Colours")
        if prof["top_colors"]:
            for c in prof["top_colors"]:
                st.markdown(f'<span class="badge badge-gray">{c}</span>', unsafe_allow_html=True)
        else:
            st.caption("Like some items to see your colour preferences.")

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # ── Liked items ────────────────────────────────────────────────────────────
    if prof["liked_ids"] and not catalog.empty:
        st.markdown("### ❤️ Items You Liked")
        liked_df = catalog[catalog["id"].isin(prof["liked_ids"])]
        lcols = st.columns(min(4, len(liked_df)))
        for col, (_, row) in zip(lcols, liked_df.iterrows()):
            with col:
                img = load_image_from_url(row["image_url"], size=(200, 260))
                st.image(img, use_container_width=True)
                st.caption(row["name"])

    # ── Personalised recommendations ─────────────────────────────────────────
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    st.markdown("### ✨ Recommended For You")

    if new_engine is None and (sim_engine is None or not embeddings):
        st.info("Recommendations require CLIP embeddings. Run `python scripts/build_embeddings.py`.")
    elif prof["interactions"] == 0:
        st.info("Like a few garments in the Catalog to get personalised recommendations.")

        st.markdown("**In the meantime, here are some popular picks:**")
        sample = catalog.sample(min(8, len(catalog)), random_state=42)
        rcols  = st.columns(4)
        for col, (_, row) in zip(rcols, sample.head(4).iterrows()):
            with col:
                img = load_image_from_url(row["image_url"], size=(200, 260))
                st.image(img, use_container_width=True)
                st.caption(row["name"])
    else:
        # Use new vectorised engine when available, fall back to old
        if new_engine is not None:
            pv = UserProfile.get_preference_vector(uid)
            liked_idx = UserProfile.liked_indices(uid)
            if pv is not None:
                recs_list = new_engine.find_similar(pv, top_k=16)
            elif liked_idx:
                recs_list = new_engine.get_personalized_recommendations(liked_idx, top_k=16)
            else:
                recs_list = []
            recs_list = [r for r in recs_list if r["id"] not in prof["liked_ids"]][:8]
            if recs_list:
                rcols = st.columns(4)
                for col, row in zip(rcols, recs_list[:4]):
                    with col:
                        img = load_image_from_url(row["image_url"], size=(200, 260))
                        st.image(img, use_container_width=True)
                        st.markdown(
                            f'<b style="font-size:0.85rem">{row["name"]}</b><br>'
                            f'<span style="color:#C9A96E">£{row["price"]:.2f}</span>',
                            unsafe_allow_html=True,
                        )
        else:
            pv = eng.preference_vector
            if pv is not None:
                recs = sim_engine.find_similar(pv, top_k=16)
                recs = eng.personalise_ranking(recs, embeddings)
                recs = recs[~recs["id"].isin(prof["liked_ids"])].head(8)
                if not recs.empty:
                    rcols = st.columns(4)
                    for col, (_, row) in zip(rcols, recs.head(4).iterrows()):
                        with col:
                            img = load_image_from_url(row["image_url"], size=(200, 260))
                            st.image(img, use_container_width=True)
                            st.markdown(
                                f'<b style="font-size:0.85rem">{row["name"]}</b><br>'
                                f'<span style="color:#C9A96E">£{row["price"]:.2f}</span>',
                                unsafe_allow_html=True,
                            )

    # ── Reset ─────────────────────────────────────────────────────────────────
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    if st.button("🗑️ Reset My Profile", help="Clear all likes, dislikes and preference history"):
        profile_file = Path(f"data/user_profiles/{uid}.json")
        if profile_file.exists():
            profile_file.unlink()
        st.success("Profile reset. Refreshing…")
        st.rerun()


# ============================================================================
# PAGE 4 — OUTFIT BUILDER
# ============================================================================
elif page == "👗 Outfit Builder":
    st.markdown("# 👗 Outfit Builder")
    st.markdown(
        "Select an anchor garment and let the AI assemble complete, "
        "colour-compatible outfit suggestions."
    )
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    if catalog.empty:
        st.warning("Catalog not loaded.")
        st.stop()

    # ── Anchor selection ──────────────────────────────────────────────────────
    col_sel, col_out = st.columns([1, 2], gap="large")

    with col_sel:
        st.markdown("### 1️⃣ Choose an Anchor Piece")

        # Filter controls
        cat_o  = st.selectbox("Category", ["All"] + CATEGORIES[1:], key="ob_cat")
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

        n_outfits = st.slider("Number of outfits", 1, 5, 3)
        build_btn = st.button("✨ Build Outfits", use_container_width=True)

        # Invalidate cached outfits if anchor changed
        if st.session_state.get("ob_anchor_id") != anchor_id:
            st.session_state.pop("ob_outfits", None)

        # Anchor preview
        st.markdown("**Anchor piece:**")
        anchor_img = load_image_from_url(anchor_row["image_url"], size=(240, 300))
        st.image(anchor_img, use_container_width=True)
        st.markdown(
            f'<b style="color:#E8E8E8">{anchor_row["name"]}</b><br>'
            f'<span style="color:#C9A96E">£{anchor_row["price"]:.2f}</span><br>'
            f'<span class="badge badge-gold">{anchor_row["color"]}</span>'
            f'<span class="badge badge-gray">{anchor_row["style"]}</span>',
            unsafe_allow_html=True,
        )

    with col_out:
        st.markdown("### 2️⃣ Your Outfit Suggestions")

        if build_btn or "ob_outfits" in st.session_state:
            if build_btn:
                if out_engine is None:
                    st.warning("Outfit engine not ready (catalog may be empty).")
                    st.stop()
                with st.spinner("🎨 Building outfits…"):
                    # New OutfitGenerator generates one outfit dict per call
                    outfits = [
                        out_engine.generate_outfit(anchor_row.to_dict(), catalog, n_suggestions=3)
                        for _ in range(n_outfits)
                    ]
                st.session_state["ob_outfits"]   = outfits
                st.session_state["ob_anchor_id"] = anchor_id

            outfits = st.session_state.get("ob_outfits", [])
            if not outfits:
                st.info("No outfits could be generated. Try a different garment.")
            else:
                for oi, outfit in enumerate(outfits):
                    with st.container():
                        coh_score = outfit.get("coherence_score", 0)
                        coh_frac  = coh_score / 100.0
                        st.markdown(
                            f'<div class="outfit-card">'
                            f'<b style="color:#C9A96E;font-size:1rem">'
                            f'Look {oi+1}</b>',
                            unsafe_allow_html=True,
                        )
                        st.markdown(
                            score_bar_html(coh_frac, f"Coherence: {coh_score:.0f}/100"),
                            unsafe_allow_html=True,
                        )

                        # Flatten seed + all pair items into one list for display
                        all_items = [outfit["seed"]]
                        for slot_items in outfit.get("pairs", {}).values():
                            if slot_items:
                                all_items.append(slot_items[0])

                        item_cols = st.columns(min(5, len(all_items)))
                        for ic, item in zip(item_cols, all_items):
                            with ic:
                                iimg = load_image_from_url(
                                    item.get("image_url", ""), size=(160, 200)
                                )
                                st.image(iimg, use_container_width=True)
                                st.markdown(
                                    f'<span style="font-size:0.75rem;color:#C0C0C0">'
                                    f'{str(item.get("name",""))[:28]}</span><br>'
                                    f'<span style="color:#C9A96E;font-size:0.8rem">'
                                    f'£{item.get("price",0):.2f}</span>',
                                    unsafe_allow_html=True,
                                )
                                st.markdown(
                                    f'<span class="badge badge-gray">{item.get("category","")}</span>',
                                    unsafe_allow_html=True,
                                )

                        st.markdown("</div>", unsafe_allow_html=True)

        else:
            st.markdown(
                """
                <div style="background:#1A1A1A;border:2px dashed #333;border-radius:16px;
                            padding:60px 20px;text-align:center;color:#555;">
                    <div style="font-size:3rem">👗</div>
                    <div style="margin-top:12px">Select an anchor piece and click<br>
                    <b style="color:#C9A96E">Build Outfits</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ── Colour compatibility guide ─────────────────────────────────────────────
    with st.expander("📖 Colour Compatibility Reference"):
        st.markdown(
            "Our outfit engine uses a colour-theory based compatibility matrix. "
            "Here's a simplified view of what colours work together:"
        )
        from backend.app.services.outfit_generator import OutfitGenerator as _OG
        cc_data = [{"Colour": k, "Pairs Well With": ", ".join(v[:5])} for k, v in _OG.COMPLEMENTARY_COLORS.items()]
        st.dataframe(pd.DataFrame(cc_data), use_container_width=True, hide_index=True)

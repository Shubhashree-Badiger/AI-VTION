"""
FastAPI REST API
================
Exposes all system capabilities as a REST API with auto-generated
interactive documentation at /docs.
"""

from __future__ import annotations

import io
import json
import logging
import pickle
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from PIL import Image

from modules.color_analysis import extract_palette
from modules.feature_extraction import get_image_embedding, batch_embed_catalog
from modules.preprocessing import detect_pose, validate_garment_image
from modules.recommendation import (
    OutfitGenerator,
    PersonalizationEngine,
    SimilaritySearch,
)
from modules.tryon_engine import run_tryon, image_to_bytes

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="AI Virtual Try-On API",
    description=(
        "REST API for the AI-Powered Virtual Try-On System. "
        "Endpoints cover try-on generation, garment recommendation, "
        "outfit building, and user style personalisation."
    ),
    version="1.0.0",
)

_ALLOWED_ORIGINS = [
    "http://localhost:5000",
    "http://127.0.0.1:5000",
    "https://*.replit.dev",
    "https://*.repl.co",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_origin_regex=r"https://.*\.(replit\.dev|repl\.co)",
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Startup: load catalog & embeddings
# ---------------------------------------------------------------------------
_CATALOG_PATH   = Path("data/catalog.csv")
_EMBEDDING_PATH = Path("data/embeddings/catalog_embeddings.pkl")

catalog: pd.DataFrame = pd.DataFrame()
embeddings: dict[int, np.ndarray] = {}
similarity_engine: Optional[SimilaritySearch] = None
outfit_engine: Optional[OutfitGenerator]      = None


@app.on_event("startup")
async def startup_event() -> None:
    global catalog, embeddings, similarity_engine, outfit_engine
    if _CATALOG_PATH.exists():
        catalog = pd.read_csv(_CATALOG_PATH)
        logger.info("Loaded catalog: %d items.", len(catalog))
    if _EMBEDDING_PATH.exists():
        with open(_EMBEDDING_PATH, "rb") as fh:
            embeddings = pickle.load(fh)
        logger.info("Loaded %d embeddings.", len(embeddings))
    if not catalog.empty and embeddings:
        similarity_engine = SimilaritySearch(embeddings, catalog)
        outfit_engine     = OutfitGenerator(catalog, embeddings)
        logger.info("Recommendation engine ready.")


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@app.get("/health", tags=["System"])
def health_check():
    return {
        "status":          "ok",
        "catalog_items":   len(catalog),
        "embeddings_loaded": len(embeddings),
    }


# ---------------------------------------------------------------------------
# Try-On
# ---------------------------------------------------------------------------

@app.post("/tryon", tags=["Try-On"])
async def virtual_tryon(
    person_image:    UploadFile = File(..., description="Full-body person photo"),
    garment_image:   UploadFile = File(..., description="Garment product photo"),
    garment_desc:    str        = Form("clothing item"),
    denoise_steps:   int        = Form(20),
    seed:            int        = Form(42),
    validate_pose:   bool       = Form(True),
    use_hf_space:    bool       = Form(True),
):
    """
    Generate a virtual try-on result.

    Returns the result image as JPEG.
    """
    person_bytes  = await person_image.read()
    garment_bytes = await garment_image.read()

    person_pil  = Image.open(io.BytesIO(person_bytes)).convert("RGB")
    garment_pil = Image.open(io.BytesIO(garment_bytes)).convert("RGB")

    # Validate garment image
    garment_ok, garment_msg = validate_garment_image(garment_pil)
    if not garment_ok:
        raise HTTPException(status_code=400, detail=garment_msg)

    # Validate pose
    pose_result = None
    if validate_pose:
        pose_result = detect_pose(person_pil)
        if not pose_result.is_valid:
            raise HTTPException(status_code=400, detail=pose_result.validation_message)

    result_image, method = run_tryon(
        person_pil,
        garment_pil,
        garment_description=garment_desc,
        denoise_steps=denoise_steps,
        seed=seed,
        use_hf_space=use_hf_space,
    )

    headers = {
        "X-Tryon-Method":     method,
        "X-Pose-Confidence":  str(round(pose_result.confidence, 3)) if pose_result else "N/A",
    }
    img_bytes = image_to_bytes(result_image, fmt="JPEG")
    return StreamingResponse(io.BytesIO(img_bytes), media_type="image/jpeg", headers=headers)


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------

@app.get("/catalog", tags=["Catalog"])
def get_catalog(
    category: Optional[str] = None,
    style:    Optional[str] = None,
    color:    Optional[str] = None,
    gender:   Optional[str] = None,
    limit:    int = 50,
    offset:   int = 0,
):
    """Return paginated catalog items, optionally filtered."""
    df = catalog.copy()
    if category:
        df = df[df["category"].str.lower() == category.lower()]
    if style:
        df = df[df["style"].str.lower() == style.lower()]
    if color:
        df = df[df["color"].str.lower() == color.lower()]
    if gender:
        df = df[df["gender"].str.lower() == gender.lower()]

    total = len(df)
    page  = df.iloc[offset : offset + limit]
    return {"total": total, "items": page.to_dict("records")}


@app.get("/catalog/{item_id}", tags=["Catalog"])
def get_item(item_id: int):
    """Return a single catalog item by ID."""
    row = catalog[catalog["id"] == item_id]
    if row.empty:
        raise HTTPException(status_code=404, detail="Item not found.")
    return row.iloc[0].to_dict()


# ---------------------------------------------------------------------------
# Recommendations
# ---------------------------------------------------------------------------

@app.post("/recommend/similar", tags=["Recommendations"])
async def recommend_similar(
    image:    Optional[UploadFile] = File(None,  description="Garment image to match"),
    item_id:  Optional[int]        = Form(None,  description="Catalog item ID to match"),
    top_k:    int                  = Form(8),
    category: Optional[str]        = Form(None),
    user_id:  Optional[str]        = Form(None),
):
    """Find visually similar garments by image upload or catalog item ID."""
    if similarity_engine is None:
        raise HTTPException(status_code=503, detail="Recommendation engine not ready.")

    if item_id is not None:
        results = similarity_engine.find_similar_by_id(item_id, top_k=top_k, category_filter=category)
        query_emb = embeddings.get(item_id)
    elif image is not None:
        img_bytes = await image.read()
        pil_img   = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        query_emb = get_image_embedding(pil_img)
        results   = similarity_engine.find_similar(
            query_emb, top_k=top_k, category_filter=category
        )
    else:
        raise HTTPException(status_code=400, detail="Provide either item_id or image.")

    if user_id and query_emb is not None:
        engine  = PersonalizationEngine(user_id)
        results = engine.personalise_ranking(results, embeddings)

    return {"items": results.to_dict("records") if not results.empty else []}


@app.post("/recommend/outfit", tags=["Recommendations"])
def generate_outfit(item_id: int, n_outfits: int = 3):
    """Generate complete outfit suggestions around a catalog item."""
    if outfit_engine is None:
        raise HTTPException(status_code=503, detail="Outfit engine not ready.")
    row = catalog[catalog["id"] == item_id]
    if row.empty:
        raise HTTPException(status_code=404, detail="Item not found.")
    outfits = outfit_engine.generate_outfits(row.iloc[0], n_outfits=n_outfits)
    return {"outfits": outfits}


# ---------------------------------------------------------------------------
# User Profile / Personalisation
# ---------------------------------------------------------------------------

@app.get("/profile/{user_id}", tags=["Profile"])
def get_profile(user_id: str):
    """Return a user's style profile summary."""
    engine = PersonalizationEngine(user_id)
    return engine.get_profile_summary()


@app.post("/profile/{user_id}/like", tags=["Profile"])
def like_item(user_id: str, item_id: int):
    """Record a like for a catalog item."""
    row = catalog[catalog["id"] == item_id]
    if row.empty:
        raise HTTPException(status_code=404, detail="Item not found.")
    emb = embeddings.get(item_id)
    if emb is None:
        raise HTTPException(status_code=422, detail="Item has no embedding yet; cannot update preference.")
    engine = PersonalizationEngine(user_id)
    engine.record_like(item_id, emb, row.iloc[0].to_dict())
    return {"status": "liked", "item_id": item_id}


@app.post("/profile/{user_id}/dislike", tags=["Profile"])
def dislike_item(user_id: str, item_id: int):
    """Record a dislike for a catalog item."""
    row = catalog[catalog["id"] == item_id]
    if row.empty:
        raise HTTPException(status_code=404, detail="Item not found.")
    emb = embeddings.get(item_id)
    if emb is None:
        raise HTTPException(status_code=422, detail="Item has no embedding yet; cannot update preference.")
    engine = PersonalizationEngine(user_id)
    engine.record_dislike(item_id, emb, row.iloc[0].to_dict())
    return {"status": "disliked", "item_id": item_id}


@app.get("/profile/{user_id}/recommendations", tags=["Profile"])
def personalised_recommendations(user_id: str, top_k: int = 8):
    """Return personalised garment recommendations for a user."""
    if similarity_engine is None:
        raise HTTPException(status_code=503, detail="Recommendation engine not ready.")
    engine = PersonalizationEngine(user_id)
    pv     = engine.preference_vector
    if pv is None:
        # Cold start: return popular items
        sample = catalog.head(top_k)
        return {"items": sample.to_dict("records"), "cold_start": True}

    results = similarity_engine.find_similar(pv, top_k=top_k * 2)
    results = engine.personalise_ranking(results, embeddings)
    return {"items": results.head(top_k).to_dict("records"), "cold_start": False}


# ---------------------------------------------------------------------------
# Garment Analysis
# ---------------------------------------------------------------------------

@app.post("/analyze/garment", tags=["Analysis"])
async def analyze_garment(image: UploadFile = File(...)):
    """Extract colour palette, style and pattern from a garment image."""
    img_bytes = await image.read()
    pil_img   = Image.open(io.BytesIO(img_bytes)).convert("RGB")

    palette        = extract_palette(pil_img)
    embedding      = get_image_embedding(pil_img)

    from modules.feature_extraction import classify_style, classify_pattern
    style, style_conf   = classify_style(pil_img)
    pattern, pat_conf   = classify_pattern(pil_img)

    return {
        "palette":         palette,
        "style":           style,
        "style_confidence": style_conf,
        "pattern":         pattern,
        "pattern_confidence": pat_conf,
        "embedding_dim":   len(embedding),
    }

"""
FastAPI REST API
================
Exposes all system capabilities as a REST API with auto-generated
interactive documentation at /docs.
"""

from __future__ import annotations

import io
import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from PIL import Image

from modules.color_analysis import extract_palette
from modules.feature_extraction import get_image_embedding, batch_embed_catalog
from modules.preprocessing import detect_pose, validate_garment_image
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
    version="2.0.0",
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
# Startup: load catalog & recommendation engines
# ---------------------------------------------------------------------------
_CATALOG_PATH      = Path("data/catalog.csv")
_ENRICHED_PATH     = Path("data/catalog_enriched.csv")
_EMB_NPY_PATH      = Path("data/embeddings/embeddings.npy")
_IDS_NPY_PATH      = Path("data/embeddings/item_ids.npy")

catalog: pd.DataFrame = pd.DataFrame()


@app.on_event("startup")
async def startup_event() -> None:
    global catalog

    # Load catalog
    cat_path = _ENRICHED_PATH if _ENRICHED_PATH.exists() else _CATALOG_PATH
    if cat_path.exists():
        catalog = pd.read_csv(cat_path)
        logger.info("Loaded catalog: %d items from %s.", len(catalog), cat_path)
    else:
        logger.warning("No catalog file found.")

    # Initialise new vectorised recommendation engine (embeddings.npy)
    if _EMB_NPY_PATH.exists() and _IDS_NPY_PATH.exists():
        try:
            from backend.app.services.similarity import SimilarityEngine
            from backend.app.routes.recommend import init_engines

            engine = SimilarityEngine(
                embeddings_path=_EMB_NPY_PATH,
                metadata_path=cat_path,
                ids_path=_IDS_NPY_PATH,
            )
            init_engines(engine, catalog)
            logger.info("New vectorised SimilarityEngine ready.")
        except Exception as exc:
            logger.warning("Could not init new SimilarityEngine: %s", exc)
    else:
        logger.info(
            "embeddings.npy not found — run `python scripts/build_embeddings.py` "
            "to enable /recommend/* endpoints."
        )


# ---------------------------------------------------------------------------
# Mount new recommendation router
# ---------------------------------------------------------------------------
from backend.app.routes.recommend import router as recommend_router

app.include_router(recommend_router, prefix="/recommend", tags=["Recommendations"])


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@app.get("/health", tags=["System"])
def health_check():
    emb_ready = _EMB_NPY_PATH.exists() and _IDS_NPY_PATH.exists()
    return {
        "status":          "ok",
        "catalog_items":   len(catalog),
        "embeddings_ready": emb_ready,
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
    """Generate a virtual try-on result. Returns the result image as JPEG."""
    person_bytes  = await person_image.read()
    garment_bytes = await garment_image.read()

    person_pil  = Image.open(io.BytesIO(person_bytes)).convert("RGB")
    garment_pil = Image.open(io.BytesIO(garment_bytes)).convert("RGB")

    garment_ok, garment_msg = validate_garment_image(garment_pil)
    if not garment_ok:
        raise HTTPException(status_code=400, detail=garment_msg)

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
        "X-Tryon-Method":    method,
        "X-Pose-Confidence": str(round(pose_result.confidence, 3)) if pose_result else "N/A",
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
# Garment Analysis
# ---------------------------------------------------------------------------

@app.post("/analyze/garment", tags=["Analysis"])
async def analyze_garment(image: UploadFile = File(...)):
    """Extract colour palette, style and pattern from a garment image."""
    img_bytes = await image.read()
    pil_img   = Image.open(io.BytesIO(img_bytes)).convert("RGB")

    palette            = extract_palette(pil_img)
    embedding          = get_image_embedding(pil_img)

    from modules.feature_extraction import classify_style, classify_pattern
    style, style_conf  = classify_style(pil_img)
    pattern, pat_conf  = classify_pattern(pil_img)

    return {
        "palette":              palette,
        "style":                style,
        "style_confidence":     style_conf,
        "pattern":              pattern,
        "pattern_confidence":   pat_conf,
        "embedding_dim":        len(embedding),
    }

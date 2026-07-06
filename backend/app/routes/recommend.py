"""
Recommendation API Routes
==========================
Four endpoints wired to SimilarityEngine, OutfitGenerator, and UserProfile.

Mount this router on the FastAPI app with:
    app.include_router(router, prefix="/recommend", tags=["Recommendations"])
"""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from backend.app.services.outfit_generator import OutfitGenerator
from backend.app.services.similarity import SimilarityEngine
from backend.app.services.user_profile import UserProfile

logger = logging.getLogger(__name__)
router = APIRouter()

# ---------------------------------------------------------------------------
# Shared engine instances (injected via FastAPI dependency)
# ---------------------------------------------------------------------------

_engine: Optional[SimilarityEngine]    = None
_outfit_gen: Optional[OutfitGenerator] = None
_catalog_df: Optional[pd.DataFrame]   = None


def init_engines(engine: SimilarityEngine, catalog: pd.DataFrame) -> None:
    """Call this once at application startup to inject the loaded engines."""
    global _engine, _outfit_gen, _catalog_df
    _engine     = engine
    _catalog_df = catalog
    _outfit_gen = OutfitGenerator()
    logger.info("Recommendation engines initialised (%d items).", engine.n_items)


def _require_engine() -> SimilarityEngine:
    if _engine is None:
        raise HTTPException(
            status_code=503,
            detail="Recommendation engine not ready. Run scripts/build_embeddings.py first.",
        )
    return _engine


def _require_outfit_gen() -> OutfitGenerator:
    if _outfit_gen is None:
        raise HTTPException(status_code=503, detail="Outfit engine not ready.")
    return _outfit_gen


def _require_catalog() -> pd.DataFrame:
    if _catalog_df is None or _catalog_df.empty:
        raise HTTPException(status_code=503, detail="Catalog not loaded.")
    return _catalog_df


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class SimilarRequest(BaseModel):
    item_id:         int         = Field(..., description="Catalog item ID to find similar items for")
    top_k:           int         = Field(10, ge=1, le=50)
    category_filter: Optional[str] = Field(None, description="Restrict results to this category")


class PersonalizedRequest(BaseModel):
    user_id: str = Field(..., description="User identifier")
    top_k:   int = Field(10, ge=1, le=50)


class OutfitRequest(BaseModel):
    item_id:       int = Field(..., description="Seed catalog item ID")
    n_suggestions: int = Field(3, ge=1, le=10, description="Candidates per outfit slot")


class FeedbackRequest(BaseModel):
    user_id: str  = Field(..., description="User identifier")
    item_id: int  = Field(..., description="Catalog item ID")
    liked:   bool = Field(..., description="True = like, False = dislike")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post("/similar", summary="Find visually similar garments")
def recommend_similar(
    req: SimilarRequest,
    engine: SimilarityEngine = Depends(_require_engine),
):
    """
    Return the top-k most visually similar catalog items to ``item_id``.

    Similarity is computed as cosine distance over CLIP ViT-B/32 embeddings.
    """
    emb = engine.embedding_for_id(req.item_id)
    if emb is None:
        raise HTTPException(
            status_code=404,
            detail=f"Item {req.item_id} not found in embedding store. "
                   "Run scripts/build_embeddings.py to add it.",
        )
    results = engine.find_similar(
        emb,
        top_k=req.top_k + 1,                   # +1 so we can drop the query item itself
        category_filter=req.category_filter,
    )
    results = [r for r in results if r["id"] != req.item_id][: req.top_k]
    return {"item_id": req.item_id, "results": results, "count": len(results)}


@router.post("/personalized", summary="Personalised recommendations for a user")
def recommend_personalized(
    req: PersonalizedRequest,
    engine: SimilarityEngine = Depends(_require_engine),
):
    """
    Return recommendations tuned to a user's interaction history.

    If the user has no history (cold start), returns an empty list with a
    ``cold_start: true`` flag — the caller should fall back to popular items.
    """
    pv = UserProfile.get_preference_vector(req.user_id)
    if pv is None:
        liked = UserProfile.liked_indices(req.user_id)
        if liked:
            results = engine.get_personalized_recommendations(liked, top_k=req.top_k)
        else:
            return {
                "user_id":    req.user_id,
                "cold_start": True,
                "results":    [],
                "count":      0,
            }
    else:
        results = engine.find_similar(pv, top_k=req.top_k)

    return {
        "user_id":    req.user_id,
        "cold_start": False,
        "results":    results,
        "count":      len(results),
    }


@router.post("/outfit", summary="Generate a complete outfit suggestion")
def recommend_outfit(
    req: OutfitRequest,
    engine: SimilarityEngine  = Depends(_require_engine),
    outfit_gen: OutfitGenerator = Depends(_require_outfit_gen),
    catalog: pd.DataFrame       = Depends(_require_catalog),
):
    """
    Build a complete outfit around the seed item.

    Returns the seed, compatible items per slot (Bottoms, Outerwear, etc.),
    and a 0–100 coherence score based on colour + style compatibility rules.
    """
    row = catalog[catalog["id"] == req.item_id]
    if row.empty:
        raise HTTPException(status_code=404, detail=f"Item {req.item_id} not found in catalog.")

    seed_item = row.iloc[0].to_dict()
    outfit    = outfit_gen.generate_outfit(
        seed_item, catalog, n_suggestions=req.n_suggestions
    )
    return outfit


@router.post("/feedback", summary="Record a like or dislike interaction")
def record_feedback(
    req: FeedbackRequest,
    engine: SimilarityEngine = Depends(_require_engine),
):
    """
    Record a like/dislike for a catalog item and update the user's
    preference vector accordingly.

    The preference vector shifts +0.3 toward the item embedding on a like,
    or −0.3 away on a dislike, then is L2-normalised.
    """
    emb = engine.embedding_for_id(req.item_id)
    if emb is None:
        raise HTTPException(
            status_code=404,
            detail=f"Item {req.item_id} not in embedding store.",
        )

    item_index = engine.index_for_id(req.item_id)
    if item_index is None:
        raise HTTPException(status_code=404, detail=f"Item {req.item_id} index not found.")

    UserProfile.record_interaction(
        user_id    = req.user_id,
        item_index = item_index,
        embedding  = emb,
        liked      = req.liked,
    )

    profile = UserProfile.get_profile(req.user_id)
    return {
        "status":            "recorded",
        "user_id":           req.user_id,
        "item_id":           req.item_id,
        "liked":             req.liked,
        "total_interactions": profile["interaction_count"],
    }

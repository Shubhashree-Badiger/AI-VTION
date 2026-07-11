"""
Recommendation API Routes
==========================
Five endpoints — four original + one new /full — all delegating to
RecommendationEngine instead of using SimilarityEngine directly.

Endpoints
---------
POST /recommend/similar        — visually similar items (CLIP)
POST /recommend/personalized   — user-personalised recommendations
POST /recommend/outfit         — complete outfit generation
POST /recommend/feedback       — record a like / dislike / view / tryon
POST /recommend/full           — full ranked + explained pipeline (new)

The existing SimilarityEngine class is untouched — RecommendationEngine
wraps it internally and exposes the same helpers for backward compat.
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
from backend.app.services.recommendation.engine import RecommendationEngine
from backend.app.services.recommendation.personalization import UserPreferenceModel

logger = logging.getLogger(__name__)
router = APIRouter()

# ---------------------------------------------------------------------------
# Shared engine instances (injected via FastAPI dependency)
# ---------------------------------------------------------------------------

_engine:    Optional[SimilarityEngine]     = None
_rec_engine: Optional[RecommendationEngine] = None
_outfit_gen: Optional[OutfitGenerator]     = None
_catalog_df: Optional[pd.DataFrame]        = None


def init_engines(engine: SimilarityEngine, catalog: pd.DataFrame) -> None:
    """Call once at application startup to inject loaded engines."""
    global _engine, _rec_engine, _outfit_gen, _catalog_df
    _engine      = engine
    _catalog_df  = catalog
    _outfit_gen  = OutfitGenerator()
    _rec_engine  = RecommendationEngine()   # uses default paths
    logger.info("Recommendation engines initialised (%d items).", engine.n_items)


def _require_engine() -> SimilarityEngine:
    if _engine is None:
        raise HTTPException(
            status_code=503,
            detail="Recommendation engine not ready. Run scripts/build_embeddings.py first.",
        )
    return _engine


def _require_rec_engine() -> RecommendationEngine:
    if _rec_engine is None:
        raise HTTPException(status_code=503, detail="RecommendationEngine not ready.")
    return _rec_engine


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
    item_id:         int            = Field(..., description="Catalog item ID")
    top_k:           int            = Field(10, ge=1, le=50)
    category_filter: Optional[str] = Field(None, description="Restrict to this category")


class PersonalizedRequest(BaseModel):
    user_id: str = Field(..., description="User identifier")
    top_k:   int = Field(10, ge=1, le=50)


class OutfitRequest(BaseModel):
    item_id:       int = Field(..., description="Seed catalog item ID")
    n_suggestions: int = Field(3, ge=1, le=10)


class FeedbackRequest(BaseModel):
    user_id: str            = Field(..., description="User identifier")
    item_id: int            = Field(..., description="Catalog item ID")
    liked:   bool           = Field(..., description="True=like, False=dislike")
    action:  Optional[str] = Field(
        None,
        description="Interaction type: like|dislike|view|tryon. "
                    "Overrides 'liked' when provided.",
    )


class FullRecommendRequest(BaseModel):
    item_id: int            = Field(..., description="Seed catalog item ID")
    user_id: Optional[str] = Field(None, description="User identifier (optional)")
    top_k:   int            = Field(10, ge=1, le=50)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post("/similar", summary="Find visually similar garments")
def recommend_similar(
    req: SimilarRequest,
    engine: SimilarityEngine = Depends(_require_engine),
):
    """
    Return top-k most visually similar catalog items to *item_id* via CLIP.
    """
    emb = engine.embedding_for_id(req.item_id)
    if emb is None:
        raise HTTPException(
            status_code=404,
            detail=f"Item {req.item_id} not found in embedding store.",
        )
    results = engine.find_similar(emb, top_k=req.top_k + 1, category_filter=req.category_filter)
    results = [r for r in results if r["id"] != req.item_id][: req.top_k]
    return {"item_id": req.item_id, "results": results, "count": len(results)}


@router.post("/personalized", summary="Personalised recommendations for a user")
def recommend_personalized(
    req: PersonalizedRequest,
    engine: SimilarityEngine = Depends(_require_engine),
):
    """
    Personalised recs using the new UserPreferenceModel with recency decay.

    Falls back to the legacy UserProfile if no new-model history exists,
    then to cold-start empty list.
    """
    # Try new preference model first
    pv = UserPreferenceModel.get_preference_vector(req.user_id)
    if pv is not None:
        results = engine.find_similar(pv, top_k=req.top_k)
        return {
            "user_id":    req.user_id,
            "cold_start": False,
            "results":    results,
            "count":      len(results),
        }

    # Legacy fallback
    legacy_pv = UserProfile.get_preference_vector(req.user_id)
    if legacy_pv is None:
        liked = UserProfile.liked_indices(req.user_id)
        if liked:
            results = engine.get_personalized_recommendations(liked, top_k=req.top_k)
        else:
            return {"user_id": req.user_id, "cold_start": True, "results": [], "count": 0}
    else:
        results = engine.find_similar(legacy_pv, top_k=req.top_k)

    return {
        "user_id":    req.user_id,
        "cold_start": False,
        "results":    results,
        "count":      len(results),
    }


@router.post("/outfit", summary="Generate a complete outfit suggestion")
def recommend_outfit(
    req: OutfitRequest,
    engine: SimilarityEngine    = Depends(_require_engine),
    outfit_gen: OutfitGenerator = Depends(_require_outfit_gen),
    catalog: pd.DataFrame       = Depends(_require_catalog),
):
    """Build a complete outfit around the seed item."""
    row = catalog[catalog["id"] == req.item_id]
    if row.empty:
        raise HTTPException(status_code=404, detail=f"Item {req.item_id} not found.")
    seed_item = row.iloc[0].to_dict()
    outfit    = outfit_gen.generate_outfit(seed_item, catalog, n_suggestions=req.n_suggestions)
    return outfit


@router.post("/feedback", summary="Record a like or dislike interaction")
def record_feedback(
    req: FeedbackRequest,
    engine:     SimilarityEngine     = Depends(_require_engine),
    rec_engine: RecommendationEngine = Depends(_require_rec_engine),
):
    """
    Record a like/dislike/view/tryon and update both the legacy UserProfile
    and the new UserPreferenceModel.
    """
    emb = engine.embedding_for_id(req.item_id)
    if emb is None:
        raise HTTPException(status_code=404, detail=f"Item {req.item_id} not in embedding store.")

    item_index = engine.index_for_id(req.item_id)
    if item_index is None:
        raise HTTPException(status_code=404, detail=f"Item {req.item_id} index not found.")

    # Determine action string
    if req.action and req.action in ("like", "dislike", "view", "tryon"):
        action = req.action
    else:
        action = "like" if req.liked else "dislike"

    # Update legacy model (backward compat)
    UserProfile.record_interaction(
        user_id=req.user_id,
        item_index=item_index,
        embedding=emb,
        liked=(action != "dislike"),
    )

    # Update new recommendation model
    rec_engine.record_feedback(
        user_id=req.user_id,
        item_id=req.item_id,
        action=action,
    )

    profile = UserProfile.get_profile(req.user_id)
    return {
        "status":              "recorded",
        "user_id":             req.user_id,
        "item_id":             req.item_id,
        "action":              action,
        "total_interactions":  profile["interaction_count"],
    }


@router.post("/full", summary="Full ranked + explained recommendations")
def recommend_full(
    req: FullRecommendRequest,
    rec_engine: RecommendationEngine = Depends(_require_rec_engine),
):
    """
    Run the complete AI recommendation pipeline:
      CandidateGenerator → DiversityFilter → RecommendationRanker → Explainer

    Returns a ranked list with explanation strings and blended final scores.
    """
    row_check = rec_engine._catalog[rec_engine._catalog["id"] == req.item_id]
    if row_check.empty:
        raise HTTPException(status_code=404, detail=f"Item {req.item_id} not found.")

    results = rec_engine.recommend(
        item_id=req.item_id,
        user_id=req.user_id,
        top_k=req.top_k,
    )
    return {
        "item_id":  req.item_id,
        "user_id":  req.user_id,
        "results":  results,
        "count":    len(results),
    }

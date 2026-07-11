"""
RecommendationRanker
====================
Blends three signals into a single ``final_score`` per candidate and
optionally injects exploration diversity.

Scoring formula
---------------
    final_score = 0.5 × visual_similarity
                + 0.3 × personalization_score
                + 0.2 × source_bonus

    source_bonus:
        complementary → 1.0
        visual        → 0.8
        attribute     → 0.6
        trending      → 0.4

    personalization_score:
        cosine similarity to the user's preference vector (0 if no history)

Exploration
-----------
With probability ``exploration_rate`` (default 15 %), one mid-ranked item
is randomly swapped with a lower-ranked item from a different style bucket,
so recommendations do not converge to a filter bubble over time.
"""

from __future__ import annotations

import logging
import random
from typing import Optional

import numpy as np

from backend.app.services.recommendation.personalization import UserPreferenceModel
from backend.app.services.similarity import SimilarityEngine

logger = logging.getLogger(__name__)

_SOURCE_BONUS: dict[str, float] = {
    "complementary": 1.0,
    "visual":        0.8,
    "attribute":     0.6,
    "trending":      0.4,
}


class RecommendationRanker:
    """
    Ranks a filtered candidate pool into a final ordered recommendation list.

    Parameters
    ----------
    similarity_engine : Used to retrieve embeddings for personalization scoring.
    """

    def __init__(self, similarity_engine: SimilarityEngine) -> None:
        self._engine = similarity_engine

    def rank(
        self,
        candidates: list[dict],
        user_id: Optional[str]             = None,
        preference_model: type[UserPreferenceModel] = UserPreferenceModel,
        top_k: int                         = 10,
        exploration_rate: float            = 0.15,
    ) -> list[dict]:
        """
        Score, optionally diversify, and return the top *top_k* candidates.

        Parameters
        ----------
        candidates       : Filtered candidate pool (each dict has a ``source`` key).
        user_id          : If supplied, personalises the score.
        preference_model : Class implementing ``get_preference_vector``.
        top_k            : Number of results to return.
        exploration_rate : Probability (0–1) of swapping one mid-ranked item.

        Returns
        -------
        List of candidate dicts with a ``final_score`` key, sorted descending.
        """
        if not candidates:
            return []

        pv: Optional[np.ndarray] = None
        if user_id:
            pv = preference_model.get_preference_vector(user_id)

        scored: list[dict] = []
        for cand in candidates:
            cand = dict(cand)   # shallow copy — don't mutate caller's data

            vis_sim   = float(cand.get("similarity_score", 0.0))
            src_bonus = _SOURCE_BONUS.get(str(cand.get("source", "trending")), 0.4)

            pers_score = 0.0
            if pv is not None:
                emb = self._engine.embedding_for_id(int(cand.get("id", -1)))
                if emb is not None:
                    pers_score = float(np.dot(pv, emb))   # both already L2-normalised

            cand["personalization_score"] = round(pers_score, 4)
            cand["source_bonus"]          = src_bonus
            cand["final_score"] = round(
                0.5 * vis_sim + 0.3 * pers_score + 0.2 * src_bonus, 4
            )
            scored.append(cand)

        scored.sort(key=lambda x: x["final_score"], reverse=True)

        # Exploration: swap one mid-ranked item for variety
        if len(scored) > top_k + 2 and random.random() < exploration_rate:
            scored = self._inject_exploration(scored, top_k)

        return scored[:top_k]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _inject_exploration(ranked: list[dict], top_k: int) -> list[dict]:
        """
        Swap one item from positions [top_k//3 : top_k*2//3] (mid-tier)
        with a lower-ranked item whose style differs from all top items.
        """
        if len(ranked) <= top_k:
            return ranked

        top_styles: set[str] = {
            str(ranked[i].get("style", "")).lower() for i in range(top_k)
        }
        mid_start  = top_k // 3
        mid_end    = top_k * 2 // 3
        swap_from  = random.randint(mid_start, mid_end - 1)

        # Find a lower-ranked item with a different style
        for j in range(top_k, len(ranked)):
            if str(ranked[j].get("style", "")).lower() not in top_styles:
                ranked[swap_from], ranked[j] = ranked[j], ranked[swap_from]
                logger.debug(
                    "Exploration: swapped rank %d (id=%d) with rank %d (id=%d).",
                    swap_from, ranked[j]["id"], j, ranked[swap_from]["id"],
                )
                break

        return ranked

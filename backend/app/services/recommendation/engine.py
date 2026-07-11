"""
RecommendationEngine
====================
Single entry point for the full AI recommendation pipeline.

Pipeline
--------
    generate_all(item_id)
        → filter_all(disliked_ids)
        → rank(user_id, top_k)
        → explain each result
        → return annotated list

Usage
-----
    engine = RecommendationEngine(
        embeddings_path="data/embeddings/embeddings.npy",
        metadata_path="data/catalog_enriched.csv",
    )
    results = engine.recommend(item_id=42, user_id="user-123", top_k=10)
    engine.record_feedback(user_id="user-123", item_id=7, action="like")
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from backend.app.services.similarity import SimilarityEngine
from backend.app.services.recommendation.candidate_generation import CandidateGenerator
from backend.app.services.recommendation.diversity_filter import DiversityFilter
from backend.app.services.recommendation.personalization import UserPreferenceModel
from backend.app.services.recommendation.ranking import RecommendationRanker
from backend.app.services.recommendation.explainer import RecommendationExplainer

logger = logging.getLogger(__name__)

_DEFAULT_EMB_PATH = Path("data/embeddings/embeddings.npy")
_DEFAULT_IDS_PATH = Path("data/embeddings/item_ids.npy")
_DEFAULT_CAT_PATH = Path("data/catalog_enriched.csv")


class RecommendationEngine:
    """
    Full AI recommendation pipeline in a single object.

    Parameters
    ----------
    embeddings_path : Path to embeddings.npy  (shape [N, 512]).
    metadata_path   : Path to catalog_enriched.csv.
    ids_path        : Path to item_ids.npy  (shape [N]).
    """

    def __init__(
        self,
        embeddings_path: str | Path = _DEFAULT_EMB_PATH,
        metadata_path:   str | Path = _DEFAULT_CAT_PATH,
        ids_path:        str | Path = _DEFAULT_IDS_PATH,
    ) -> None:
        self._catalog = pd.read_csv(metadata_path)

        self._sim_engine = SimilarityEngine(
            embeddings_path=embeddings_path,
            metadata_path=metadata_path,
            ids_path=ids_path,
        )
        self._candidates = CandidateGenerator(self._sim_engine, self._catalog)
        self._diversity  = DiversityFilter(self._sim_engine)
        self._ranker     = RecommendationRanker(self._sim_engine)
        self._explainer  = RecommendationExplainer(UserPreferenceModel)

        logger.info(
            "RecommendationEngine ready: %d items.", self._sim_engine.n_items
        )

    # ------------------------------------------------------------------
    # Primary API
    # ------------------------------------------------------------------

    def recommend(
        self,
        item_id: int,
        user_id: Optional[str] = None,
        top_k: int = 10,
    ) -> list[dict]:
        """
        Return a ranked, explained list of recommendations for *item_id*.

        Parameters
        ----------
        item_id : Seed catalog item ID.
        user_id : Optional user identifier for personalisation.
        top_k   : Number of results to return.

        Returns
        -------
        List of dicts, each containing:
            item_id, name, image_url, category, style, price,
            final_score, source, explanation
        """
        # 1. Generate candidates from all four signals
        candidates = self._candidates.generate_all(item_id, user_id=user_id)

        # 2. Filter: deduplicate, cap categories, remove negatives
        disliked_ids = UserPreferenceModel.get_disliked_ids(user_id) if user_id else []
        candidates   = self._diversity.filter_all(candidates, disliked_item_ids=disliked_ids)

        # 3. Rank with personalised blended score
        ranked = self._ranker.rank(
            candidates,
            user_id=user_id,
            top_k=top_k,
        )

        # 4. Explain each result
        output: list[dict] = []
        for item in ranked:
            explanation = self._explainer.explain(item, user_id=user_id)
            output.append({
                "item_id":     int(item.get("id", 0)),
                "name":        item.get("name", ""),
                "image_url":   item.get("image_url", ""),
                "image_path":  item.get("image_url", ""),   # alias for API compat
                "category":    item.get("category", ""),
                "style":       item.get("style", ""),
                "price":       float(item.get("price", 0)),
                "final_score": item.get("final_score", 0.0),
                "source":      item.get("source", "visual"),
                "explanation": explanation,
            })

        logger.debug("recommend(%d, %s): %d results.", item_id, user_id, len(output))
        return output

    def record_feedback(
        self,
        user_id: str,
        item_id: int,
        action: str,
    ) -> None:
        """
        Record a user interaction and update the preference model.

        Parameters
        ----------
        user_id : Unique user identifier.
        item_id : Catalog item ID.
        action  : One of "like", "dislike", "view", "tryon".
        """
        emb = self._sim_engine.embedding_for_id(item_id)

        # Look up style label for distribution tracking
        row = self._catalog[self._catalog["id"] == item_id]
        style_label = str(row.iloc[0]["style"]) if not row.empty else ""

        UserPreferenceModel.record_interaction(
            user_id=user_id,
            item_id=item_id,
            action=action,
            embedding=emb,
            style_label=style_label,
        )
        logger.debug("record_feedback: user=%s item=%d action=%s", user_id, item_id, action)

    # ------------------------------------------------------------------
    # Passthrough helpers (for route compatibility)
    # ------------------------------------------------------------------

    def embedding_for_id(self, item_id: int) -> Optional[np.ndarray]:
        """Delegate to the underlying SimilarityEngine."""
        return self._sim_engine.embedding_for_id(item_id)

    @property
    def n_items(self) -> int:
        return self._sim_engine.n_items

    @property
    def similarity_engine(self) -> SimilarityEngine:
        """Expose raw SimilarityEngine for routes that need direct access."""
        return self._sim_engine

"""
DiversityFilter
===============
Post-processing stage that cleans the raw candidate pool before ranking:

1. **deduplicate**          — drops near-identical items by embedding similarity.
2. **enforce_category_spread** — caps items per sub-category so results vary.
3. **apply_negative_filter**   — excludes items too similar to disliked ones.

Call ``filter_all`` to run all three in sequence.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from backend.app.services.similarity import SimilarityEngine

logger = logging.getLogger(__name__)


class DiversityFilter:
    """
    Cleans a candidate pool to maximise relevance and variety.

    Parameters
    ----------
    similarity_engine : Used to look up embeddings for near-dupe checks.
    """

    def __init__(self, similarity_engine: SimilarityEngine) -> None:
        self._engine = similarity_engine

    # ------------------------------------------------------------------
    # Individual filters
    # ------------------------------------------------------------------

    def deduplicate(
        self,
        candidates: list[dict],
        embedding_threshold: float = 0.97,
    ) -> list[dict]:
        """
        Remove items whose CLIP embeddings are almost identical to an
        already-kept item (cosine similarity ≥ *embedding_threshold*).

        Items without an embedding are always kept (conservative fallback).

        Parameters
        ----------
        candidates          : Ordered list of candidate dicts.
        embedding_threshold : Cosine similarity cutoff — 0.97 by default.

        Returns
        -------
        Deduplicated candidate list, preserving original order.
        """
        kept: list[dict]     = []
        kept_embs: list[np.ndarray] = []

        for cand in candidates:
            emb = self._engine.embedding_for_id(int(cand.get("id", -1)))
            if emb is None:
                kept.append(cand)
                continue

            # Check against all kept embeddings in one batch
            if kept_embs:
                matrix = np.stack(kept_embs, axis=0)   # [K, 512]
                sims   = matrix @ emb                   # [K]
                if float(sims.max()) >= embedding_threshold:
                    logger.debug("deduplicate: dropped %d (sim=%.4f)", cand["id"], sims.max())
                    continue

            kept.append(cand)
            kept_embs.append(emb)

        return kept

    def enforce_category_spread(
        self,
        candidates: list[dict],
        max_per_category: int = 3,
    ) -> list[dict]:
        """
        Cap the number of items from the same ``subcategory`` (falls back
        to ``category``) to *max_per_category*.

        Parameters
        ----------
        candidates        : List of candidate dicts.
        max_per_category  : Maximum items per category bucket.

        Returns
        -------
        Filtered candidate list.
        """
        counts: dict[str, int] = {}
        kept: list[dict]       = []

        for cand in candidates:
            cat = str(cand.get("subcategory") or cand.get("category") or "unknown")
            if counts.get(cat, 0) < max_per_category:
                kept.append(cand)
                counts[cat] = counts.get(cat, 0) + 1
            else:
                logger.debug("enforce_category_spread: dropped %d (cat=%s, count=%d)", cand["id"], cat, counts[cat])

        return kept

    def apply_negative_filter(
        self,
        candidates: list[dict],
        disliked_item_ids: list[int],
        similarity_threshold: float = 0.85,
    ) -> list[dict]:
        """
        Remove items too similar to any item the user explicitly disliked.

        Parameters
        ----------
        candidates          : List of candidate dicts.
        disliked_item_ids   : Item IDs the user has disliked.
        similarity_threshold: Cosine similarity cutoff — 0.85 by default.

        Returns
        -------
        Filtered candidate list.
        """
        if not disliked_item_ids:
            return candidates

        # Build disliked embedding matrix once
        disliked_embs: list[np.ndarray] = []
        for did in disliked_item_ids:
            emb = self._engine.embedding_for_id(did)
            if emb is not None:
                disliked_embs.append(emb)

        if not disliked_embs:
            return candidates

        disliked_matrix = np.stack(disliked_embs, axis=0)  # [D, 512]

        kept: list[dict] = []
        for cand in candidates:
            emb = self._engine.embedding_for_id(int(cand.get("id", -1)))
            if emb is None:
                kept.append(cand)
                continue

            sims = disliked_matrix @ emb   # [D]
            if float(sims.max()) >= similarity_threshold:
                logger.debug(
                    "apply_negative_filter: dropped %d (max_dislike_sim=%.4f)",
                    cand["id"], sims.max(),
                )
                continue
            kept.append(cand)

        return kept

    # ------------------------------------------------------------------
    # Combined pipeline
    # ------------------------------------------------------------------

    def filter_all(
        self,
        candidates: list[dict],
        disliked_item_ids: Optional[list[int]] = None,
    ) -> list[dict]:
        """
        Run all three filters in sequence:
          deduplicate → enforce_category_spread → apply_negative_filter

        Parameters
        ----------
        candidates        : Raw candidate pool from CandidateGenerator.
        disliked_item_ids : Optional list of item IDs the user disliked.

        Returns
        -------
        Cleaned, diverse candidate list.
        """
        before = len(candidates)
        candidates = self.deduplicate(candidates)
        candidates = self.enforce_category_spread(candidates)
        if disliked_item_ids:
            candidates = self.apply_negative_filter(candidates, disliked_item_ids)
        logger.debug("filter_all: %d → %d candidates.", before, len(candidates))
        return candidates

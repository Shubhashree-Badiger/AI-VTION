"""
CandidateGenerator
==================
Produces a merged candidate pool for a given (item_id, user_id) pair by
combining four complementary retrieval signals:

* visual          — CLIP-embedding cosine similarity (via SimilarityEngine)
* attribute       — shared category + overlapping style/season/occasion tags
* complementary   — category-pair compatibility (tops↔bottoms, etc.)
* trending        — most-liked items across all users (cold-start fallback)

Each candidate dict carries a ``source`` tag so downstream stages know
how it was retrieved.
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from typing import Optional

import numpy as np
import pandas as pd

from backend.app.services.similarity import SimilarityEngine

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Category compatibility: maps a category to its complementary categories
# ---------------------------------------------------------------------------
CATEGORY_PAIRS: dict[str, list[str]] = {
    "Tops":       ["Bottoms", "Outerwear", "Accessories"],
    "Bottoms":    ["Tops", "Footwear", "Accessories"],
    "Dresses":    ["Outerwear", "Footwear", "Accessories"],
    "Outerwear":  ["Tops", "Bottoms", "Dresses"],
    "Footwear":   ["Bottoms", "Dresses"],
    "Accessories":["Tops", "Bottoms", "Dresses", "Outerwear"],
    "Activewear": ["Footwear", "Accessories"],
    "Swimwear":   ["Accessories", "Outerwear"],
}

# Global interaction log: {user_id: [item_id, ...]}  — used for trending
_interaction_log: dict[str, list[int]] = defaultdict(list)


class CandidateGenerator:
    """
    Generates candidate items from four complementary retrieval signals.

    Parameters
    ----------
    similarity_engine : Pre-initialised SimilarityEngine instance.
    catalog           : Full catalog as a pandas DataFrame.
    """

    def __init__(
        self,
        similarity_engine: SimilarityEngine,
        catalog: pd.DataFrame,
    ) -> None:
        self._engine  = similarity_engine
        self._catalog = catalog.copy()

        # Pre-build tag columns as sets for fast overlap checks
        def _tag_set(row: pd.Series, col: str) -> frozenset:
            val = row.get(col, "")
            if pd.isna(val) or val == "":
                return frozenset()
            return frozenset(str(val).lower().split("|"))

        self._catalog["_style_tags"]  = self._catalog.apply(lambda r: _tag_set(r, "style"),  axis=1)
        self._catalog["_season_tags"] = self._catalog.apply(lambda r: _tag_set(r, "season"), axis=1)

        logger.info("CandidateGenerator ready with %d catalog items.", len(self._catalog))

    # ------------------------------------------------------------------
    # Public retrieval methods
    # ------------------------------------------------------------------

    def visual_candidates(
        self,
        item_id: int,
        top_k: int = 50,
    ) -> list[dict]:
        """
        Return up to *top_k* items visually similar to *item_id* via CLIP.

        Returns
        -------
        List of candidate dicts with ``source="visual"`` and
        ``similarity_score`` set.
        """
        emb = self._engine.embedding_for_id(item_id)
        if emb is None:
            logger.warning("visual_candidates: item %d not in embedding store.", item_id)
            return []

        results = self._engine.find_similar(emb, top_k=top_k + 1)
        results = [r for r in results if r["id"] != item_id][:top_k]
        for r in results:
            r["source"] = "visual"
        return results

    def attribute_candidates(
        self,
        item_id: int,
        top_k: int = 50,
    ) -> list[dict]:
        """
        Return items sharing the same category + at least one overlapping
        style or season tag — purely metadata-driven, independent of embeddings.

        Returns
        -------
        List of candidate dicts sorted by tag-overlap score, tagged
        ``source="attribute"``.
        """
        anchor_rows = self._catalog[self._catalog["id"] == item_id]
        if anchor_rows.empty:
            return []
        anchor = anchor_rows.iloc[0]

        anchor_cat    = str(anchor.get("category", "")).strip()
        anchor_style  = anchor["_style_tags"]
        anchor_season = anchor["_season_tags"]

        pool = self._catalog[
            (self._catalog["id"] != item_id)
            & (self._catalog["category"].fillna("") == anchor_cat)
        ].copy()

        if pool.empty:
            return []

        def _overlap(row: pd.Series) -> int:
            return (
                len(row["_style_tags"]  & anchor_style)
                + len(row["_season_tags"] & anchor_season)
            )

        pool["_attr_score"] = pool.apply(_overlap, axis=1)
        pool = pool[pool["_attr_score"] >= 0].sort_values("_attr_score", ascending=False).head(top_k)

        results = pool.drop(columns=["_style_tags", "_season_tags", "_attr_score"]).to_dict("records")
        for r in results:
            r["source"] = "attribute"
            r.setdefault("similarity_score", 0.0)
        return results

    def complementary_candidates(
        self,
        item_id: int,
        top_k: int = 30,
    ) -> list[dict]:
        """
        Return items from complementary categories (e.g. bottoms for a top).

        Returns
        -------
        List of candidate dicts tagged ``source="complementary"``.
        """
        anchor_rows = self._catalog[self._catalog["id"] == item_id]
        if anchor_rows.empty:
            return []
        anchor = anchor_rows.iloc[0]

        anchor_cat   = str(anchor.get("category", "")).strip()
        comp_cats    = CATEGORY_PAIRS.get(anchor_cat, [])
        if not comp_cats:
            return []

        pool = self._catalog[
            (self._catalog["id"] != item_id)
            & (self._catalog["category"].isin(comp_cats))
        ].copy()

        if pool.empty:
            return []

        results = (
            pool.drop(columns=["_style_tags", "_season_tags"])
            .sample(frac=1, random_state=42)   # shuffle for variety
            .head(top_k)
            .to_dict("records")
        )
        for r in results:
            r["source"] = "complementary"
            r.setdefault("similarity_score", 0.0)
        return results

    def trending_candidates(self, top_k: int = 20) -> list[dict]:
        """
        Return the most-liked items across all users — used as a cold-start
        fallback when there is no interaction history.

        Returns
        -------
        List of candidate dicts tagged ``source="trending"``.
        """
        if not _interaction_log:
            # Absolute cold start — return top-N by price as a proxy for popularity
            sample = self._catalog.sort_values("price", ascending=False).head(top_k)
        else:
            all_ids: list[int] = []
            for ids in _interaction_log.values():
                all_ids.extend(ids)
            counts     = Counter(all_ids)
            top_ids    = [iid for iid, _ in counts.most_common(top_k)]
            sample     = self._catalog[self._catalog["id"].isin(top_ids)]

        results = sample.drop(columns=["_style_tags", "_season_tags"], errors="ignore").to_dict("records")
        for r in results:
            r["source"] = "trending"
            r.setdefault("similarity_score", 0.0)
        return results

    def generate_all(
        self,
        item_id: int,
        user_id: Optional[str] = None,
    ) -> list[dict]:
        """
        Merge all four retrieval signals into one deduplicated candidate pool.

        Each item appears only once; in case of collision the source with
        highest priority is kept (complementary > visual > attribute > trending).

        Parameters
        ----------
        item_id : Seed catalog item ID.
        user_id : If supplied, logs this call for trending tracking.

        Returns
        -------
        Flat list of candidate dicts, each carrying a ``source`` tag.
        """
        priority = {"complementary": 0, "visual": 1, "attribute": 2, "trending": 3}

        buckets: list[list[dict]] = [
            self.complementary_candidates(item_id, top_k=30),
            self.visual_candidates(item_id, top_k=50),
            self.attribute_candidates(item_id, top_k=50),
            self.trending_candidates(top_k=20),
        ]

        seen: dict[int, dict] = {}
        for bucket in buckets:
            for cand in bucket:
                cid = int(cand.get("id", -1))
                if cid == item_id:
                    continue
                if cid not in seen:
                    seen[cid] = cand
                else:
                    # Keep whichever source has higher priority
                    existing_p = priority.get(seen[cid]["source"], 9)
                    new_p      = priority.get(cand["source"],      9)
                    if new_p < existing_p:
                        seen[cid] = cand

        if user_id:
            _interaction_log[user_id].append(item_id)

        result = list(seen.values())
        logger.debug("generate_all(%d): %d candidates.", item_id, len(result))
        return result


def record_like(user_id: str, item_id: int) -> None:
    """Register a like interaction for trending computation."""
    _interaction_log[user_id].append(item_id)

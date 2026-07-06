"""
SimilarityEngine
================
Fully vectorized cosine similarity search over CLIP embeddings.

Loads embeddings.npy (shape [N, 512]) and catalog_enriched.csv once at
init, normalizes the matrix a single time, then uses pure matrix-multiply
for all subsequent queries — no Python loops in the hot path.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_DEFAULT_EMB_PATH = Path("data/embeddings/embeddings.npy")
_DEFAULT_IDS_PATH = Path("data/embeddings/item_ids.npy")
_DEFAULT_CAT_PATH = Path("data/catalog_enriched.csv")


class SimilarityEngine:
    """
    Vectorized similarity search over pre-computed CLIP embeddings.

    Parameters
    ----------
    embeddings_path : path to embeddings.npy  (shape [N, 512])
    metadata_path   : path to catalog_enriched.csv
    ids_path        : path to item_ids.npy  (shape [N]) — row-to-item-id map
    """

    def __init__(
        self,
        embeddings_path: str | Path = _DEFAULT_EMB_PATH,
        metadata_path: str | Path = _DEFAULT_CAT_PATH,
        ids_path: str | Path = _DEFAULT_IDS_PATH,
    ) -> None:
        self._catalog = pd.read_csv(metadata_path)

        raw = np.load(embeddings_path).astype(np.float32)           # [N, 512]
        self._item_ids: np.ndarray = np.load(ids_path).astype(int)  # [N]

        # Normalise once — all subsequent queries just need a dot-product
        norms = np.linalg.norm(raw, axis=1, keepdims=True) + 1e-10
        self._norm_matrix: np.ndarray = raw / norms                  # [N, 512]

        # Build a category array aligned with matrix rows for fast masking
        id_to_cat: dict[int, str] = dict(
            zip(self._catalog["id"].astype(int), self._catalog["category"].fillna(""))
        )
        self._categories: np.ndarray = np.array(
            [id_to_cat.get(int(iid), "") for iid in self._item_ids]
        )

        logger.info(
            "SimilarityEngine ready: %d items, embedding dim %d.",
            len(self._item_ids),
            self._norm_matrix.shape[1],
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def find_similar(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        category_filter: Optional[str] = None,
    ) -> list[dict]:
        """
        Return top-k most similar catalog items to ``query_embedding``.

        Uses normalise-once + matrix-multiply: O(N*D) with no Python loops
        in the scoring path.

        Parameters
        ----------
        query_embedding : 1-D float array of length 512.
        top_k           : Number of results.
        category_filter : If supplied, restrict to this category string.

        Returns
        -------
        List of item dicts (catalog columns + ``similarity_score``),
        sorted descending by similarity_score.
        """
        q = query_embedding.astype(np.float32)
        q = q / (np.linalg.norm(q) + 1e-10)

        # Vectorized scoring — single matrix multiply, no loops
        scores: np.ndarray = self._norm_matrix @ q   # [N]

        # Category mask: set non-matching rows to sentinel -2.0
        active_mask = np.ones(len(scores), dtype=bool)
        if category_filter:
            active_mask = self._categories == category_filter
            scores = np.where(active_mask, scores, -2.0)

        # Top-k via argpartition (faster than full argsort for large N)
        k = min(top_k * 3, len(scores))
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]

        # Remove sentinel rows — MUST happen before slice so category filter is honoured
        top_idx = top_idx[active_mask[top_idx]]
        top_idx = top_idx[:top_k]

        result_item_ids = self._item_ids[top_idx]
        result_scores   = scores[top_idx]

        # Build result DataFrame via vectorized pandas merge
        score_series = pd.Series(result_scores, index=result_item_ids, name="similarity_score")
        result_df = (
            self._catalog[self._catalog["id"].isin(result_item_ids)]
            .copy()
            .set_index("id")
        )
        result_df["similarity_score"] = score_series
        result_df = (
            result_df
            .dropna(subset=["similarity_score"])
            .sort_values("similarity_score", ascending=False)
            .head(top_k)
            .reset_index()
        )
        result_df["similarity_score"] = result_df["similarity_score"].round(4)

        return result_df.to_dict("records")

    def get_personalized_recommendations(
        self,
        liked_indices: list[int],
        top_k: int = 10,
    ) -> list[dict]:
        """
        Average the embeddings of liked items into a preference vector,
        then run find_similar with that vector.

        Parameters
        ----------
        liked_indices : 0-based row indices into the embeddings matrix.
        top_k         : Number of recommendations to return.
        """
        if not liked_indices:
            return []

        valid = [i for i in liked_indices if 0 <= i < len(self._norm_matrix)]
        if not valid:
            return []

        liked_embs  = self._norm_matrix[valid]    # [M, 512]
        pref_vector = liked_embs.mean(axis=0)     # [512]
        return self.find_similar(pref_vector, top_k=top_k)

    # ------------------------------------------------------------------
    # Helpers used by routes
    # ------------------------------------------------------------------

    def embedding_for_id(self, item_id: int) -> Optional[np.ndarray]:
        """Return the normalised embedding for a catalog item ID, or None."""
        matches = np.where(self._item_ids == item_id)[0]
        if len(matches) == 0:
            return None
        return self._norm_matrix[matches[0]]

    def index_for_id(self, item_id: int) -> Optional[int]:
        """Return the 0-based matrix row index for a catalog item ID, or None."""
        matches = np.where(self._item_ids == item_id)[0]
        return int(matches[0]) if len(matches) > 0 else None

    @property
    def n_items(self) -> int:
        return len(self._item_ids)

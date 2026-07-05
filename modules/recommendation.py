"""
Recommendation Engine  (Original Contribution)
===============================================
Three sub-systems built from scratch:

1. SimilaritySearch  — cosine similarity over CLIP embeddings.
2. PersonalizationEngine — running preference vector updated from likes/dislikes.
3. OutfitGenerator   — colour & style compatibility rules to build complete outfits.
"""

from __future__ import annotations

import json
import logging
import math
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PROFILES_DIR = Path("data/user_profiles")
PROFILES_DIR.mkdir(parents=True, exist_ok=True)

EMBEDDING_DIM = 512

# ---------------------------------------------------------------------------
# Colour compatibility matrix (simplified Itten colour wheel rules)
# ---------------------------------------------------------------------------
_COMPATIBLE_COLORS: dict[str, list[str]] = {
    "Black":    ["White", "Gray", "Red", "Blue", "Green", "Purple", "Beige", "Cream"],
    "White":    ["Black", "Navy", "Blue", "Gray", "Red", "Olive", "Teal"],
    "Gray":     ["Black", "White", "Navy", "Red", "Pink", "Blue"],
    "Red":      ["Black", "White", "Gray", "Navy", "Beige", "Cream"],
    "Pink":     ["Black", "White", "Gray", "Navy", "Lavender"],
    "Orange":   ["Navy", "White", "Black", "Brown", "Olive"],
    "Yellow":   ["Navy", "Black", "White", "Gray", "Purple"],
    "Beige":    ["Black", "Brown", "Navy", "White", "Olive", "Teal"],
    "Brown":    ["Beige", "Cream", "Olive", "Orange", "White", "Black"],
    "Green":    ["White", "Beige", "Brown", "Black", "Navy"],
    "Olive":    ["White", "Beige", "Brown", "Navy", "Black"],
    "Blue":     ["White", "Beige", "Gray", "Navy", "Black", "Red"],
    "Navy":     ["White", "Beige", "Red", "Yellow", "Olive", "Gray"],
    "Purple":   ["White", "Black", "Gray", "Lavender", "Beige"],
    "Lavender": ["White", "Gray", "Purple", "Black", "Beige"],
    "Teal":     ["White", "Beige", "Black", "Navy", "Coral"],
    "Cream":    ["Black", "Navy", "Brown", "Beige", "Teal"],
    "Maroon":   ["White", "Beige", "Cream", "Black", "Navy"],
}

# Style compatibility matrix
_COMPATIBLE_STYLES: dict[str, list[str]] = {
    "Casual":     ["Casual", "Streetwear", "Sporty"],
    "Formal":     ["Formal", "Classic", "Elegant"],
    "Sporty":     ["Casual", "Sporty", "Streetwear"],
    "Bohemian":   ["Bohemian", "Casual", "Vintage"],
    "Classic":    ["Classic", "Formal", "Elegant"],
    "Streetwear": ["Streetwear", "Casual", "Sporty"],
    "Elegant":    ["Elegant", "Formal", "Classic"],
    "Vintage":    ["Vintage", "Bohemian", "Casual"],
}

# Outfit composition templates  (category → needed companions)
_OUTFIT_TEMPLATES: list[dict] = [
    {"name": "Smart Casual",  "anchor": "Tops",      "needs": ["Bottoms"],               "optional": ["Outerwear", "Footwear", "Accessories"]},
    {"name": "Full Outfit",   "anchor": "Tops",      "needs": ["Bottoms", "Footwear"],    "optional": ["Outerwear", "Accessories"]},
    {"name": "Dress Look",    "anchor": "Dresses",   "needs": ["Footwear"],               "optional": ["Outerwear", "Accessories"]},
    {"name": "Layered Look",  "anchor": "Tops",      "needs": ["Bottoms", "Outerwear"],   "optional": ["Footwear"]},
    {"name": "Sport Set",     "anchor": "Tops",      "needs": ["Bottoms"],               "optional": ["Footwear"]},
]


# ============================================================================
# 1. Similarity Search
# ============================================================================

class SimilaritySearch:
    """Find visually similar garments using cosine similarity over CLIP embeddings."""

    def __init__(self, embeddings: dict[int, np.ndarray], catalog: pd.DataFrame):
        self._embeddings = embeddings   # item_id → 512-dim ndarray
        self._catalog    = catalog      # full catalog DataFrame
        self._matrix, self._ids = self._build_matrix()

    def _build_matrix(self) -> tuple[np.ndarray, list[int]]:
        ids = [iid for iid in self._embeddings if iid in self._catalog["id"].values]
        if not ids:
            return np.zeros((0, EMBEDDING_DIM)), []
        matrix = np.stack([self._embeddings[i] for i in ids])
        return matrix, ids

    def find_similar(
        self,
        query_embedding: np.ndarray,
        top_k: int = 8,
        exclude_ids: Optional[list[int]] = None,
        category_filter: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Return top-k most similar items to a query embedding.

        Parameters
        ----------
        query_embedding : 512-dim L2-normalised vector.
        top_k           : Number of results.
        exclude_ids     : Item IDs to exclude (e.g. the query item itself).
        category_filter : If set, only return items in this category.
        """
        if self._matrix.shape[0] == 0:
            return pd.DataFrame()

        q = query_embedding / (np.linalg.norm(query_embedding) + 1e-10)
        scores = self._matrix @ q                 # cosine similarity

        order  = np.argsort(-scores)
        result_rows = []
        seen = set(exclude_ids or [])

        for idx in order:
            iid   = self._ids[idx]
            if iid in seen:
                continue
            row = self._catalog[self._catalog["id"] == iid]
            if row.empty:
                continue
            if category_filter and row.iloc[0]["category"] != category_filter:
                continue
            row = row.copy()
            row["similarity_score"] = round(float(scores[idx]), 4)
            result_rows.append(row)
            seen.add(iid)
            if len(result_rows) >= top_k:
                break

        return pd.concat(result_rows, ignore_index=True) if result_rows else pd.DataFrame()

    def find_similar_by_id(
        self,
        item_id: int,
        top_k: int = 8,
        category_filter: Optional[str] = None,
    ) -> pd.DataFrame:
        """Find items similar to a catalog item by its ID."""
        if item_id not in self._embeddings:
            return pd.DataFrame()
        emb = self._embeddings[item_id]
        return self.find_similar(emb, top_k=top_k, exclude_ids=[item_id], category_filter=category_filter)


# ============================================================================
# 2. Personalisation Engine
# ============================================================================

class PersonalizationEngine:
    """
    Maintains a per-user preference vector (running mean of liked embeddings minus
    disliked embeddings) and returns personalised item rankings.
    """

    def __init__(self, user_id: str):
        self.user_id = user_id
        self._profile_path = PROFILES_DIR / f"{user_id}.json"
        self._profile = self._load_profile()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load_profile(self) -> dict:
        if self._profile_path.exists():
            with open(self._profile_path) as fh:
                p = json.load(fh)
            # Convert serialised lists back to numpy arrays
            if p.get("preference_vector"):
                p["preference_vector"] = np.array(p["preference_vector"], dtype=np.float32)
            return p
        return {
            "user_id":          self.user_id,
            "liked_ids":        [],
            "disliked_ids":     [],
            "preference_vector": None,
            "style_scores":     {},
            "color_scores":     {},
            "interaction_count": 0,
        }

    def _save_profile(self) -> None:
        p = dict(self._profile)
        if isinstance(p.get("preference_vector"), np.ndarray):
            p["preference_vector"] = p["preference_vector"].tolist()
        with open(self._profile_path, "w") as fh:
            json.dump(p, fh, indent=2)

    # ------------------------------------------------------------------
    # Feedback ingestion
    # ------------------------------------------------------------------

    def record_like(self, item_id: int, embedding: np.ndarray, item_row: Optional[dict] = None) -> None:
        if item_id in self._profile["liked_ids"]:
            return
        self._profile["liked_ids"].append(item_id)
        self._profile["interaction_count"] += 1
        self._update_preference_vector(embedding, direction=+1.0)
        if item_row:
            self._update_attribute_scores(item_row, direction=+1.0)
        self._save_profile()

    def record_dislike(self, item_id: int, embedding: np.ndarray, item_row: Optional[dict] = None) -> None:
        if item_id in self._profile["disliked_ids"]:
            return
        self._profile["disliked_ids"].append(item_id)
        self._profile["interaction_count"] += 1
        self._update_preference_vector(embedding, direction=-0.5)
        if item_row:
            self._update_attribute_scores(item_row, direction=-0.5)
        self._save_profile()

    def _update_preference_vector(self, embedding: np.ndarray, direction: float) -> None:
        pv = self._profile.get("preference_vector")
        if pv is None:
            pv = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        pv = pv + direction * embedding
        norm = np.linalg.norm(pv)
        if norm > 1e-10:
            pv = pv / norm
        self._profile["preference_vector"] = pv

    def _update_attribute_scores(self, item_row: dict, direction: float) -> None:
        style = item_row.get("style", "")
        color = item_row.get("color", "")
        if style:
            self._profile["style_scores"][style] = (
                self._profile["style_scores"].get(style, 0.0) + direction
            )
        if color:
            self._profile["color_scores"][color] = (
                self._profile["color_scores"].get(color, 0.0) + direction
            )

    # ------------------------------------------------------------------
    # Ranking
    # ------------------------------------------------------------------

    def personalise_ranking(
        self,
        candidates: pd.DataFrame,
        embeddings: dict[int, np.ndarray],
        weight: float = 0.4,
    ) -> pd.DataFrame:
        """
        Re-rank a candidate DataFrame by blending similarity_score with
        personal preference alignment.

        Parameters
        ----------
        candidates : DataFrame with ``id`` and ``similarity_score`` columns.
        embeddings : Dict mapping item_id → embedding.
        weight     : How much personal preference influences ranking (0–1).
        """
        if candidates.empty or self._profile["preference_vector"] is None:
            return candidates

        pv = self._profile["preference_vector"]
        pv = pv / (np.linalg.norm(pv) + 1e-10)

        personal_scores = []
        for _, row in candidates.iterrows():
            iid = int(row["id"])
            if iid in embeddings:
                score = float(embeddings[iid] @ pv)
            else:
                score = 0.0
            personal_scores.append(score)

        candidates = candidates.copy()
        candidates["personal_score"]  = personal_scores
        sim_col = "similarity_score" if "similarity_score" in candidates.columns else "personal_score"
        candidates["blended_score"]   = (
            (1 - weight) * candidates[sim_col] + weight * candidates["personal_score"]
        )
        return candidates.sort_values("blended_score", ascending=False).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Profile stats
    # ------------------------------------------------------------------

    def get_profile_summary(self) -> dict:
        ss = self._profile["style_scores"]
        cs = self._profile["color_scores"]
        top_styles = sorted(ss, key=lambda k: ss[k], reverse=True)[:3]
        top_colors = sorted(cs, key=lambda k: cs[k], reverse=True)[:3]
        return {
            "user_id":         self.user_id,
            "total_likes":     len(self._profile["liked_ids"]),
            "total_dislikes":  len(self._profile["disliked_ids"]),
            "interactions":    self._profile["interaction_count"],
            "top_styles":      top_styles,
            "top_colors":      top_colors,
            "liked_ids":       self._profile["liked_ids"],
            "disliked_ids":    self._profile["disliked_ids"],
        }

    @property
    def preference_vector(self) -> Optional[np.ndarray]:
        return self._profile.get("preference_vector")


# ============================================================================
# 3. Outfit Generator
# ============================================================================

class OutfitGenerator:
    """
    Generate complete outfit suggestions around an anchor garment.

    Uses colour-compatibility and style-compatibility rules to assemble
    coherent sets (top + bottom + outerwear + footwear + accessory) and
    assigns each outfit a coherence score (0–1).
    """

    def __init__(self, catalog: pd.DataFrame, embeddings: dict[int, np.ndarray]):
        self._catalog    = catalog
        self._embeddings = embeddings

    def generate_outfits(
        self,
        anchor_item: pd.Series,
        n_outfits: int = 3,
    ) -> list[dict]:
        """
        Build outfits around the given anchor item.

        Parameters
        ----------
        anchor_item : A single catalog row (pd.Series).
        n_outfits   : Number of outfit suggestions to return.

        Returns
        -------
        List of outfit dicts, each with:
            items         — list of item dicts
            coherence     — float 0–1
            outfit_name   — str
        """
        anchor_cat   = str(anchor_item.get("category", "Tops"))
        anchor_color = str(anchor_item.get("color", "Black"))
        anchor_style = str(anchor_item.get("style", "Casual"))

        templates = [t for t in _OUTFIT_TEMPLATES if t["anchor"] == anchor_cat]
        if not templates:
            templates = _OUTFIT_TEMPLATES[:1]

        outfits = []
        used_sets: list[frozenset] = []

        for template in templates:
            for _ in range(max(n_outfits, 4)):
                outfit_items = [anchor_item.to_dict()]
                used_ids     = {int(anchor_item["id"])}
                coherence    = 1.0

                for needed_cat in template["needs"]:
                    candidate = self._pick_item(
                        needed_cat, anchor_color, anchor_style,
                        exclude_ids=used_ids
                    )
                    if candidate is not None:
                        outfit_items.append(candidate)
                        used_ids.add(int(candidate["id"]))
                        coherence *= self._item_coherence(anchor_color, anchor_style, candidate)

                for opt_cat in template.get("optional", []):
                    if len(outfit_items) >= 5:
                        break
                    candidate = self._pick_item(
                        opt_cat, anchor_color, anchor_style,
                        exclude_ids=used_ids
                    )
                    if candidate is not None:
                        outfit_items.append(candidate)
                        used_ids.add(int(candidate["id"]))
                        coherence *= self._item_coherence(anchor_color, anchor_style, candidate)

                id_set = frozenset(used_ids)
                if id_set in used_sets:
                    continue
                used_sets.append(id_set)

                coherence_final = round(coherence ** (1 / max(len(outfit_items) - 1, 1)), 3)
                outfits.append(
                    {
                        "outfit_name": template["name"],
                        "items":       outfit_items,
                        "coherence":   coherence_final,
                    }
                )
                if len(outfits) >= n_outfits:
                    break
            if len(outfits) >= n_outfits:
                break

        outfits.sort(key=lambda o: o["coherence"], reverse=True)
        return outfits[:n_outfits]

    def _pick_item(
        self,
        category: str,
        anchor_color: str,
        anchor_style: str,
        exclude_ids: set[int],
    ) -> Optional[dict]:
        """Pick the best-matching item from a category using colour & style rules."""
        pool = self._catalog[
            (self._catalog["category"] == category)
            & (~self._catalog["id"].isin(exclude_ids))
        ]
        if pool.empty:
            return None

        best_row, best_score = None, -1.0
        for _, row in pool.iterrows():
            score = self._item_coherence(anchor_color, anchor_style, row.to_dict())
            # Add small random tie-breaker for variety
            score += np.random.uniform(0, 0.05)
            if score > best_score:
                best_score = score
                best_row   = row.to_dict()
        return best_row

    @staticmethod
    def _item_coherence(anchor_color: str, anchor_style: str, item: dict) -> float:
        """Score how well an item pairs with the anchor's colour and style (0–1)."""
        item_color = str(item.get("color", ""))
        item_style = str(item.get("style", ""))

        compatible_colors = _COMPATIBLE_COLORS.get(anchor_color, [])
        compatible_styles = _COMPATIBLE_STYLES.get(anchor_style, [anchor_style])

        color_ok = (
            item_color in compatible_colors
            or item_color == anchor_color
            or anchor_color in _COMPATIBLE_COLORS.get(item_color, [])
        )
        style_ok = item_style in compatible_styles

        score = 0.5
        if color_ok:
            score += 0.35
        if style_ok:
            score += 0.15
        return round(score, 3)

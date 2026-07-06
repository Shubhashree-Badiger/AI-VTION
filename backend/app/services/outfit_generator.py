"""
OutfitGenerator
===============
Assembles complete outfit suggestions around a seed garment using
colour-compatibility and style-compatibility rules.

Coherence score is a 0–100 float combining:
  - colour compatibility  (50 % weight)
  - style compatibility   (50 % weight)
"""

from __future__ import annotations

import logging
import random
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


class OutfitGenerator:
    """
    Generate complete outfit suggestions around a seed garment.

    Class-level constants define the compatibility rules so they are
    readable, testable, and easy to extend.
    """

    # ── Colour compatibility (Itten colour-wheel rules) ─────────────────
    COMPLEMENTARY_COLORS: dict[str, list[str]] = {
        "Black":    ["White", "Gray", "Red", "Blue", "Green", "Purple", "Beige", "Cream", "Maroon", "Navy"],
        "White":    ["Black", "Navy", "Blue", "Gray", "Red", "Olive", "Teal", "Maroon", "Brown"],
        "Gray":     ["Black", "White", "Navy", "Red", "Pink", "Blue", "Lavender"],
        "Red":      ["Black", "White", "Gray", "Navy", "Beige", "Cream", "Olive"],
        "Pink":     ["Black", "White", "Gray", "Navy", "Lavender", "Beige"],
        "Orange":   ["Navy", "White", "Black", "Brown", "Olive", "Teal"],
        "Yellow":   ["Navy", "Black", "White", "Gray", "Purple", "Olive"],
        "Beige":    ["Black", "Brown", "Navy", "White", "Olive", "Teal", "Maroon"],
        "Brown":    ["Beige", "Cream", "Olive", "Orange", "White", "Black", "Navy"],
        "Green":    ["White", "Beige", "Brown", "Black", "Navy", "Olive"],
        "Olive":    ["White", "Beige", "Brown", "Navy", "Black", "Orange", "Yellow"],
        "Blue":     ["White", "Beige", "Gray", "Navy", "Black", "Red", "Orange"],
        "Navy":     ["White", "Beige", "Red", "Yellow", "Olive", "Gray", "Orange", "Pink"],
        "Purple":   ["White", "Black", "Gray", "Lavender", "Beige", "Yellow"],
        "Lavender": ["White", "Gray", "Purple", "Black", "Beige", "Pink"],
        "Teal":     ["White", "Beige", "Black", "Navy", "Coral", "Orange"],
        "Cream":    ["Black", "Navy", "Brown", "Beige", "Teal", "Maroon"],
        "Maroon":   ["White", "Beige", "Cream", "Black", "Navy", "Gray"],
        "Coral":    ["Navy", "White", "Teal", "Black", "Gray"],
    }

    # ── Style compatibility ─────────────────────────────────────────────
    STYLE_COMPATIBILITY: dict[str, list[str]] = {
        "Casual":     ["Casual", "Streetwear", "Sporty", "Bohemian"],
        "Formal":     ["Formal", "Classic", "Elegant"],
        "Sporty":     ["Casual", "Sporty", "Streetwear"],
        "Bohemian":   ["Bohemian", "Casual", "Vintage", "Elegant"],
        "Classic":    ["Classic", "Formal", "Elegant", "Casual"],
        "Streetwear": ["Streetwear", "Casual", "Sporty"],
        "Elegant":    ["Elegant", "Formal", "Classic", "Bohemian"],
        "Vintage":    ["Vintage", "Bohemian", "Casual", "Classic"],
    }

    # ── Category roles in an outfit ─────────────────────────────────────
    _OUTFIT_SLOTS: dict[str, list[str]] = {
        "Tops":      ["Bottoms", "Outerwear", "Footwear", "Accessories"],
        "Bottoms":   ["Tops", "Outerwear", "Footwear", "Accessories"],
        "Dresses":   ["Outerwear", "Footwear", "Accessories"],
        "Outerwear": ["Tops", "Bottoms", "Footwear"],
        "Footwear":  ["Tops", "Bottoms", "Outerwear"],
    }

    def generate_outfit(
        self,
        seed_item: dict,
        catalog_df: pd.DataFrame,
        n_suggestions: int = 3,
    ) -> dict:
        """
        Build outfit suggestions around ``seed_item``.

        Parameters
        ----------
        seed_item     : A single catalog item as a dict.
        catalog_df    : Full catalog DataFrame.
        n_suggestions : How many candidates to surface per slot.

        Returns
        -------
        dict with keys:
          ``seed``            – the anchor item dict
          ``pairs``           – {category: [item, …]} for each outfit slot
          ``coherence_score`` – 0–100 float (style + colour compatibility)
        """
        anchor_cat   = str(seed_item.get("category", "Tops"))
        anchor_color = str(seed_item.get("color", "Black"))
        anchor_style = str(seed_item.get("style", "Casual"))
        anchor_id    = int(seed_item.get("id", -1))

        slots = self._OUTFIT_SLOTS.get(anchor_cat, ["Bottoms", "Outerwear", "Footwear"])

        pairs: dict[str, list[dict]] = {}
        slot_scores: list[float] = []

        for slot_cat in slots:
            candidates = self._rank_candidates(
                catalog_df,
                slot_cat,
                anchor_color,
                anchor_style,
                exclude_id=anchor_id,
            )[:n_suggestions]

            if candidates:
                pairs[slot_cat] = candidates
                # Use best candidate's compatibility for coherence
                slot_scores.append(
                    self._pair_score(anchor_color, anchor_style, candidates[0])
                )

        coherence_score = self._compute_coherence(slot_scores)

        return {
            "seed":             seed_item,
            "pairs":            pairs,
            "coherence_score":  coherence_score,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _rank_candidates(
        self,
        catalog_df: pd.DataFrame,
        category: str,
        anchor_color: str,
        anchor_style: str,
        exclude_id: int,
    ) -> list[dict]:
        """Return catalog items in ``category`` sorted by compatibility with anchor."""
        pool = catalog_df[
            (catalog_df["category"] == category) &
            (catalog_df["id"] != exclude_id)
        ]
        if pool.empty:
            return []

        # Vectorized score computation
        pool = pool.copy()
        pool["_score"] = pool.apply(
            lambda row: self._pair_score(anchor_color, anchor_style, row.to_dict())
            + random.uniform(0, 0.03),   # small jitter for variety
            axis=1,
        )
        pool = pool.sort_values("_score", ascending=False).drop(columns=["_score"])
        return pool.to_dict("records")

    @classmethod
    def _pair_score(cls, anchor_color: str, anchor_style: str, item: dict) -> float:
        """
        Compute a [0, 1] compatibility score for an item vs the anchor.

        Colour compatibility contributes 0.5, style compatibility 0.5.
        """
        item_color = str(item.get("color", ""))
        item_style = str(item.get("style", ""))

        compat_colors = cls.COMPLEMENTARY_COLORS.get(anchor_color, [])
        compat_styles = cls.STYLE_COMPATIBILITY.get(anchor_style, [anchor_style])

        color_score = 0.0
        if item_color == anchor_color:
            color_score = 0.4                           # monochrome — ok but not ideal
        elif item_color in compat_colors:
            color_score = 1.0                           # direct compatibility
        elif anchor_color in cls.COMPLEMENTARY_COLORS.get(item_color, []):
            color_score = 0.8                           # reverse-compatible

        style_score = 1.0 if item_style in compat_styles else 0.0

        return round(0.5 * color_score + 0.5 * style_score, 4)

    @staticmethod
    def _compute_coherence(slot_scores: list[float]) -> float:
        """
        Aggregate per-slot scores into a single 0–100 coherence score.

        Uses a geometric mean so that one very incompatible slot drags the
        whole score down.
        """
        if not slot_scores:
            return 0.0
        import math
        log_sum = sum(math.log(max(s, 1e-6)) for s in slot_scores)
        geo_mean = math.exp(log_sum / len(slot_scores))
        return round(geo_mean * 100, 1)

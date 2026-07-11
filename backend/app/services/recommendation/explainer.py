"""
RecommendationExplainer
=======================
Generates a short, human-readable explanation for each recommendation,
based on the candidate's ``source`` tag, its scores, and the user's
profile context.

Example outputs
---------------
* "Similar to items you liked"          (visual + has user history)
* "Completes this outfit"               (complementary)
* "Matches your casual style"           (high personalisation + style label)
* "Trending in your style"              (trending + style matches history)
* "Similar style and colour"            (visual, cold-start)
* "Other customers also loved this"     (trending, cold-start)
"""

from __future__ import annotations

import logging
from typing import Optional

from backend.app.services.recommendation.personalization import UserPreferenceModel

logger = logging.getLogger(__name__)


class RecommendationExplainer:
    """
    Generates human-readable recommendation explanations.

    Parameters
    ----------
    preference_model : Class implementing ``get_style_distribution``.
    """

    def __init__(
        self,
        preference_model: type[UserPreferenceModel] = UserPreferenceModel,
    ) -> None:
        self._pref = preference_model

    def explain(
        self,
        candidate: dict,
        user_id: Optional[str] = None,
    ) -> str:
        """
        Return a short explanation string for a single candidate.

        Parameters
        ----------
        candidate : Candidate dict with at least ``source``, ``style``,
                    ``final_score``, and ``personalization_score`` keys.
        user_id   : If supplied, enables personalised explanations.

        Returns
        -------
        Non-empty explanation string.
        """
        source        = str(candidate.get("source", "visual")).lower()
        pers_score    = float(candidate.get("personalization_score", 0.0))
        item_style    = str(candidate.get("style", "")).strip()
        has_history   = False
        user_top_style: Optional[str] = None

        if user_id:
            dist = self._pref.get_style_distribution(user_id)
            if dist:
                has_history    = True
                user_top_style = next(iter(dist))   # highest-percentage style

        # ── Complementary ────────────────────────────────────────────
        if source == "complementary":
            return "Completes this outfit"

        # ── Trending ─────────────────────────────────────────────────
        if source == "trending":
            if has_history and user_top_style and item_style.lower() == user_top_style.lower():
                return f"Trending in your {item_style.lower()} style"
            return "Other customers also loved this"

        # ── Visual / attribute — personalised ────────────────────────
        if has_history:
            if pers_score >= 0.4:
                style_label = item_style or (user_top_style or "your")
                return f"Matches your {style_label.lower()} style"
            if pers_score >= 0.2:
                return "Similar to items you liked"
            return "You might also like this"

        # ── Cold-start fallbacks ──────────────────────────────────────
        if source == "attribute":
            return "Same style and season"
        return "Similar style and colour"

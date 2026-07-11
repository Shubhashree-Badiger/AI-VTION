"""
UserPreferenceModel
===================
In-memory per-user preference model keyed by user_id.

Designed so the in-memory dict can be swapped for a real DB (Redis /
Postgres) later without touching any caller code — all state is accessed
only through the public get/set methods.

Interaction types
-----------------
* "like"    — strong positive signal   (weight 3.0)
* "tryon"   — moderate positive signal (weight 2.0)
* "view"    — weak positive signal     (weight 0.5)
* "dislike" — negative signal          (weight 1.0, stored separately)

Recency decay
-------------
When computing the preference vector, more recent likes are weighted
higher using an exponential half-life of 30 interactions:
    weight(i) = base_weight * exp(-ln(2) / 30 * (N - 1 - i))
where i=0 is the oldest and i=N-1 is the newest interaction.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timezone
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# Interaction type weights
_ACTION_WEIGHT: dict[str, float] = {
    "like":    3.0,
    "tryon":   2.0,
    "view":    0.5,
    "dislike": 1.0,   # stored separately, used for negative filtering
}

_HALF_LIFE = 30   # interactions before weight halves


class UserPreferenceModel:
    """
    In-memory per-user preference model.

    All state lives in the class-level ``_store`` dict.  The interface
    is pure class-method style so a future implementation can replace
    ``_store`` with a DB-backed cache without any caller changes.
    """

    _store: dict[str, dict] = {}

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    @classmethod
    def record_interaction(
        cls,
        user_id: str,
        item_id: int,
        action: str,
        embedding: Optional[np.ndarray] = None,
        timestamp: Optional[datetime]   = None,
        style_label: Optional[str]      = None,
    ) -> None:
        """
        Record a single interaction event.

        Parameters
        ----------
        user_id     : Unique user identifier.
        item_id     : Catalog item ID.
        action      : One of "like", "dislike", "view", "tryon".
        embedding   : 512-dim CLIP embedding (needed for preference vector).
        timestamp   : Defaults to now (UTC).
        style_label : Optional style tag (e.g. "Casual") for distribution.
        """
        if action not in _ACTION_WEIGHT:
            logger.warning("Unknown action '%s' for user %s — ignoring.", action, user_id)
            return

        ts = timestamp or datetime.now(tz=timezone.utc)
        profile = cls._get_or_create(user_id)

        event: dict = {
            "item_id":     item_id,
            "action":      action,
            "timestamp":   ts.isoformat(),
            "style_label": style_label or "",
            "embedding":   embedding.copy() if embedding is not None else None,
        }

        if action == "dislike":
            profile["disliked_ids"].append(item_id)
        else:
            profile["interactions"].append(event)

        profile["interaction_count"] += 1
        logger.debug("record_interaction: user=%s item=%d action=%s", user_id, item_id, action)

    # ------------------------------------------------------------------
    # Read — preference vector
    # ------------------------------------------------------------------

    @classmethod
    def get_preference_vector(cls, user_id: str) -> Optional[np.ndarray]:
        """
        Compute a weighted average of liked/tryon/view item embeddings
        with exponential recency decay.

        Returns
        -------
        Normalised 512-dim preference vector, or ``None`` if no history.
        """
        profile = cls._store.get(user_id)
        if profile is None:
            return None

        interactions = [e for e in profile["interactions"] if e["embedding"] is not None]
        if not interactions:
            return None

        N     = len(interactions)
        decay = _ACTION_WEIGHT
        decay_const = math.log(2) / _HALF_LIFE

        weighted_sum = np.zeros(512, dtype=np.float64)
        total_weight = 0.0

        for i, event in enumerate(interactions):
            base_w    = decay.get(event["action"], 0.5)
            recency_w = math.exp(-decay_const * (N - 1 - i))
            w         = base_w * recency_w
            weighted_sum += w * event["embedding"].astype(np.float64)
            total_weight += w

        if total_weight < 1e-10:
            return None

        pv   = (weighted_sum / total_weight).astype(np.float32)
        norm = np.linalg.norm(pv)
        return (pv / norm).astype(np.float32) if norm > 1e-10 else None

    # ------------------------------------------------------------------
    # Read — style distribution
    # ------------------------------------------------------------------

    @classmethod
    def get_style_distribution(cls, user_id: str) -> dict[str, float]:
        """
        Return a dict of style label → percentage based on all positive
        interactions (like / tryon / view) that had a style_label set.

        Returns
        -------
        Dict ``{style: pct}`` where pct values sum to 100.0.
        Empty dict if there is no history.
        """
        profile = cls._store.get(user_id)
        if profile is None:
            return {}

        counts: dict[str, int] = {}
        for event in profile["interactions"]:
            label = event.get("style_label", "").strip()
            if label:
                counts[label] = counts.get(label, 0) + 1

        total = sum(counts.values())
        if total == 0:
            return {}
        return {k: round(v / total * 100, 1) for k, v in sorted(counts.items(), key=lambda x: -x[1])}

    # ------------------------------------------------------------------
    # Read — disliked IDs
    # ------------------------------------------------------------------

    @classmethod
    def get_disliked_ids(cls, user_id: str) -> list[int]:
        """Return the list of item IDs the user has explicitly disliked."""
        profile = cls._store.get(user_id)
        return list(profile["disliked_ids"]) if profile else []

    # ------------------------------------------------------------------
    # Read — full profile summary
    # ------------------------------------------------------------------

    @classmethod
    def get_profile(cls, user_id: str) -> dict:
        """Return a serialisable summary (no raw embeddings)."""
        profile = cls._store.get(user_id)
        if profile is None:
            return {
                "user_id":             user_id,
                "interaction_count":   0,
                "interactions":        [],
                "disliked_ids":        [],
                "has_preference_vector": False,
            }
        return {
            "user_id":             user_id,
            "interaction_count":   profile["interaction_count"],
            "interactions":        [
                {k: v for k, v in e.items() if k != "embedding"}
                for e in profile["interactions"]
            ],
            "disliked_ids":        profile["disliked_ids"],
            "has_preference_vector": cls.get_preference_vector(user_id) is not None,
        }

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @classmethod
    def _get_or_create(cls, user_id: str) -> dict:
        if user_id not in cls._store:
            cls._store[user_id] = {
                "interactions":    [],
                "disliked_ids":    [],
                "interaction_count": 0,
            }
        return cls._store[user_id]

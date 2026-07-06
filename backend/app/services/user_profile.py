"""
UserProfile
===========
In-memory per-user preference profile, structured so the backing store
can be swapped to a real database (Redis / Postgres) without changing
the public interface.

Preference vector update rule:
  pv ← pv + (δ × embedding)   where δ = +0.3 (like) or −0.3 (dislike)
  pv ← pv / ‖pv‖              (L2-normalise after every update)
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

_LIKE_DELTA    =  0.3
_DISLIKE_DELTA = -0.3


class UserProfile:
    """
    In-memory user preference store (structured for easy DB swap-in).

    All state lives in the class-level ``_store`` dict — one entry per
    user_id.  The interface is intentionally stateless (class-method
    style) so a future implementation can replace ``_store`` with a
    DB-backed cache.
    """

    _store: dict[str, dict] = {}

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    @classmethod
    def record_interaction(
        cls,
        user_id: str,
        item_index: int,
        embedding: np.ndarray,
        liked: bool,
    ) -> None:
        """
        Update the user's preference vector from a single interaction.

        Parameters
        ----------
        user_id    : Unique user identifier string.
        item_index : 0-based row index in the embeddings matrix
                     (stored for audit / cold-start recovery).
        embedding  : 512-dim normalised CLIP embedding of the item.
        liked      : True → like (+0.3 delta), False → dislike (−0.3 delta).
        """
        profile = cls._get_or_create(user_id)

        delta = _LIKE_DELTA if liked else _DISLIKE_DELTA

        pv: Optional[np.ndarray] = profile["preference_vector"]
        if pv is None:
            pv = np.zeros(len(embedding), dtype=np.float32)

        pv = pv + delta * embedding.astype(np.float32)

        # Normalise
        norm = np.linalg.norm(pv)
        if norm > 1e-10:
            pv = pv / norm

        profile["preference_vector"] = pv
        profile["interaction_count"] += 1

        if liked:
            profile["liked_indices"].append(item_index)
        else:
            profile["disliked_indices"].append(item_index)

        logger.debug(
            "UserProfile updated for %s: %s item_index=%d interactions=%d",
            user_id,
            "like" if liked else "dislike",
            item_index,
            profile["interaction_count"],
        )

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    @classmethod
    def get_preference_vector(cls, user_id: str) -> Optional[np.ndarray]:
        """
        Return the user's current L2-normalised preference vector, or
        ``None`` if there is no interaction history yet (cold-start).
        """
        profile = cls._store.get(user_id)
        if profile is None:
            return None
        return profile["preference_vector"]

    @classmethod
    def get_profile(cls, user_id: str) -> dict:
        """Return a serialisable summary of the user's profile."""
        profile = cls._store.get(user_id)
        if profile is None:
            return {
                "user_id":         user_id,
                "interaction_count": 0,
                "liked_indices":   [],
                "disliked_indices": [],
                "has_preference_vector": False,
            }
        return {
            "user_id":             user_id,
            "interaction_count":   profile["interaction_count"],
            "liked_indices":       profile["liked_indices"],
            "disliked_indices":    profile["disliked_indices"],
            "has_preference_vector": profile["preference_vector"] is not None,
        }

    @classmethod
    def liked_indices(cls, user_id: str) -> list[int]:
        """Return the list of liked item indices for a user."""
        profile = cls._store.get(user_id)
        if profile is None:
            return []
        return list(profile["liked_indices"])

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @classmethod
    def _get_or_create(cls, user_id: str) -> dict:
        if user_id not in cls._store:
            cls._store[user_id] = {
                "preference_vector": None,
                "interaction_count": 0,
                "liked_indices":    [],
                "disliked_indices": [],
            }
        return cls._store[user_id]

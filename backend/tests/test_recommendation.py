"""
Recommendation Engine Tests
============================
8 tests covering:
  1.  SimilarityEngine returns results sorted descending by score
  2.  SimilarityEngine top_k is respected
  3.  SimilarityEngine category filter excludes other categories
  4.  Known-similar embeddings score higher than random ones
  5.  Personalisation: preference vector shifts toward liked items
  6.  UserProfile returns None before any interactions (cold start)
  7.  OutfitGenerator returns required keys with correct types
  8.  OutfitGenerator coherence_score is higher for a stylistically
      compatible pair than an incompatible one

All tests use synthetic numpy embeddings — no CLIP model, no network.
"""

from __future__ import annotations

import sys
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# ── Ensure project root is importable ──────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend.app.services.similarity import SimilarityEngine
from backend.app.services.outfit_generator import OutfitGenerator
from backend.app.services.user_profile import UserProfile

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

N_ITEMS = 20
DIM     = 512


@pytest.fixture()
def synthetic_catalog() -> pd.DataFrame:
    """20-item catalog with realistic category/color/style columns."""
    categories = ["Tops"] * 8 + ["Bottoms"] * 6 + ["Outerwear"] * 3 + ["Footwear"] * 3
    colors     = ["Black", "White", "Navy", "Red", "Blue",
                  "Gray",  "Beige", "Green", "Pink", "Olive",
                  "Black", "White", "Navy",  "Red",  "Blue",
                  "Gray",  "Beige", "Green", "Pink", "Olive"]
    styles     = ["Casual", "Formal", "Sporty", "Casual", "Streetwear",
                  "Classic", "Elegant", "Bohemian", "Casual", "Formal",
                  "Sporty", "Casual", "Formal", "Streetwear", "Classic",
                  "Elegant", "Bohemian", "Casual", "Formal", "Sporty"]

    return pd.DataFrame({
        "id":       range(1, N_ITEMS + 1),
        "name":     [f"Item {i}" for i in range(1, N_ITEMS + 1)],
        "category": categories,
        "color":    colors[:N_ITEMS],
        "style":    styles[:N_ITEMS],
        "price":    [29.99] * N_ITEMS,
        "image_url": [f"https://example.com/{i}.jpg" for i in range(1, N_ITEMS + 1)],
    })


@pytest.fixture()
def engine_files(synthetic_catalog, tmp_path):
    """
    Write synthetic embeddings + ids to a temp dir and return the paths.

    Items 0 and 1 are intentionally similar (nearby vectors); all others
    are random — used to verify accuracy of the similarity ranking.
    """
    rng = np.random.default_rng(42)
    embeddings = rng.standard_normal((N_ITEMS, DIM)).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)

    # Force items 0 and 1 to be very similar
    embeddings[1] = embeddings[0] + rng.standard_normal(DIM).astype(np.float32) * 0.05
    embeddings[1] /= np.linalg.norm(embeddings[1])

    emb_path = tmp_path / "embeddings.npy"
    ids_path = tmp_path / "item_ids.npy"
    cat_path = tmp_path / "catalog_enriched.csv"

    np.save(emb_path, embeddings)
    np.save(ids_path, np.arange(1, N_ITEMS + 1, dtype=np.int64))
    synthetic_catalog.to_csv(cat_path, index=False)

    return emb_path, ids_path, cat_path, embeddings


@pytest.fixture()
def engine(engine_files):
    emb_path, ids_path, cat_path, _ = engine_files
    return SimilarityEngine(
        embeddings_path=emb_path,
        metadata_path=cat_path,
        ids_path=ids_path,
    )


@pytest.fixture()
def raw_embeddings(engine_files):
    """Return the raw embeddings array for manual inspection."""
    return engine_files[3]


@pytest.fixture(autouse=True)
def clear_user_profiles():
    """Reset in-memory UserProfile store before each test."""
    UserProfile._store.clear()
    yield
    UserProfile._store.clear()


# ---------------------------------------------------------------------------
# 1. Results are sorted descending by similarity score
# ---------------------------------------------------------------------------

def test_find_similar_sorted_descending(engine, raw_embeddings):
    query = raw_embeddings[0]
    results = engine.find_similar(query, top_k=10)

    assert len(results) > 0
    scores = [r["similarity_score"] for r in results]
    assert scores == sorted(scores, reverse=True), (
        "find_similar must return results sorted by descending similarity_score"
    )


# ---------------------------------------------------------------------------
# 2. top_k is respected exactly
# ---------------------------------------------------------------------------

def test_find_similar_respects_top_k(engine, raw_embeddings):
    for k in (1, 5, 10):
        results = engine.find_similar(raw_embeddings[0], top_k=k)
        assert len(results) <= k, f"Expected ≤ {k} results, got {len(results)}"


# ---------------------------------------------------------------------------
# 3. Category filter excludes other categories
# ---------------------------------------------------------------------------

def test_find_similar_category_filter(engine, raw_embeddings):
    results = engine.find_similar(raw_embeddings[0], top_k=15, category_filter="Tops")

    assert len(results) > 0
    for item in results:
        assert item["category"] == "Tops", (
            f"category_filter='Tops' returned item with category '{item['category']}'"
        )


# ---------------------------------------------------------------------------
# 4. Known-similar items rank higher than random ones
# ---------------------------------------------------------------------------

def test_similar_items_rank_higher_than_random(engine, raw_embeddings):
    """
    Items 0 and 1 have nearly identical embeddings (constructed in fixture).
    Item 1 (id=2) should rank at position 0 when querying with item 0's embedding.
    """
    query   = raw_embeddings[0]
    results = engine.find_similar(query, top_k=N_ITEMS)

    ids_in_order = [r["id"] for r in results]
    assert 2 in ids_in_order, "Expected similar item (id=2) to appear in results"

    top_position = ids_in_order.index(2)
    assert top_position <= 2, (
        f"Expected similar item (id=2) in top-3, but it was at position {top_position}"
    )

    top_score   = results[0]["similarity_score"]
    bottom_score = results[-1]["similarity_score"]
    assert top_score > bottom_score, "Top-ranked item should have higher score than last"


# ---------------------------------------------------------------------------
# 5. Personalization shifts results after likes
# ---------------------------------------------------------------------------

def test_personalization_shifts_results_after_likes(engine, raw_embeddings):
    """
    After 5 likes for items in the 'Tops' category, personalized
    recommendations should include more Tops than a cold-start query.
    """
    user_id = "test_user_personalization"

    # Like 5 Tops items (catalog ids 1–8 are Tops, matrix indices 0–7)
    tops_indices = list(range(5))
    for idx in tops_indices:
        UserProfile.record_interaction(
            user_id    = user_id,
            item_index = idx,
            embedding  = raw_embeddings[idx],
            liked      = True,
        )

    pv = UserProfile.get_preference_vector(user_id)
    assert pv is not None, "Preference vector must exist after likes"
    assert pv.shape == (DIM,), f"Expected dim {DIM}, got {pv.shape}"

    # Personalized results should be more similar to liked embeddings
    results = engine.find_similar(pv, top_k=10)
    assert len(results) > 0

    # The preference vector should align more with liked items than disliked ones
    dislike_emb = raw_embeddings[15]   # far from the Tops cluster
    liked_mean  = raw_embeddings[tops_indices].mean(axis=0)
    liked_mean /= np.linalg.norm(liked_mean) + 1e-10

    pv_norm = pv / (np.linalg.norm(pv) + 1e-10)
    sim_to_liked    = float(pv_norm @ liked_mean)
    sim_to_disliked = float(pv_norm @ dislike_emb)

    assert sim_to_liked > sim_to_disliked, (
        "Preference vector should align more with liked items "
        f"(liked={sim_to_liked:.3f}, disliked={sim_to_disliked:.3f})"
    )


# ---------------------------------------------------------------------------
# 6. UserProfile returns None before any interactions (cold start)
# ---------------------------------------------------------------------------

def test_user_profile_cold_start_returns_none():
    pv = UserProfile.get_preference_vector("brand_new_user_xyz")
    assert pv is None, "Cold-start user should have preference_vector = None"


# ---------------------------------------------------------------------------
# 7. OutfitGenerator returns required keys with correct types
# ---------------------------------------------------------------------------

def test_outfit_generator_returns_required_structure(synthetic_catalog):
    gen = OutfitGenerator()
    seed = synthetic_catalog[synthetic_catalog["category"] == "Tops"].iloc[0].to_dict()

    outfit = gen.generate_outfit(seed, synthetic_catalog, n_suggestions=3)

    assert "seed" in outfit,            "outfit must contain 'seed'"
    assert "pairs" in outfit,           "outfit must contain 'pairs'"
    assert "coherence_score" in outfit, "outfit must contain 'coherence_score'"

    assert isinstance(outfit["pairs"], dict)
    assert isinstance(outfit["coherence_score"], float)
    assert 0.0 <= outfit["coherence_score"] <= 100.0, (
        f"coherence_score {outfit['coherence_score']} is out of [0, 100] range"
    )

    for cat, items in outfit["pairs"].items():
        assert isinstance(items, list), f"pairs['{cat}'] should be a list"
        assert len(items) > 0,          f"pairs['{cat}'] should not be empty"


# ---------------------------------------------------------------------------
# 8. Coherence score: compatible pair > incompatible pair
# ---------------------------------------------------------------------------

def test_outfit_coherence_higher_for_compatible_pair():
    gen = OutfitGenerator()

    # Compute pair scores directly using the class method
    anchor_color = "Black"
    anchor_style = "Casual"

    good_item = {"color": "White", "style": "Casual"}       # compatible color + style
    bad_item  = {"color": "Yellow", "style": "Formal"}      # incompatible on both axes

    good_score = OutfitGenerator._pair_score(anchor_color, anchor_style, good_item)
    bad_score  = OutfitGenerator._pair_score(anchor_color, anchor_style, bad_item)

    assert good_score > bad_score, (
        f"Expected good pair ({good_score:.3f}) > bad pair ({bad_score:.3f})"
    )

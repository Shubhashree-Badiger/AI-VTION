"""
Feature Extraction Module
==========================
Converts garment images into 512-dimensional CLIP (ViT-B/32) embeddings,
plus automatically predicted style and pattern labels — zero manual tagging.

Embeddings are cached to disk so the expensive CLIP inference only runs once
per garment.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

CACHE_DIR = Path("data/embeddings")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Zero-shot classification labels used with CLIP
STYLE_LABELS = [
    "casual wear",
    "formal business wear",
    "sportswear athletic wear",
    "bohemian ethnic wear",
    "classic timeless wear",
    "streetwear urban fashion",
    "luxury elegant wear",
    "vintage retro wear",
]

PATTERN_LABELS = [
    "solid plain colour",
    "striped pattern",
    "floral pattern",
    "geometric pattern",
    "plaid checkered pattern",
    "animal print pattern",
    "abstract pattern",
    "camouflage pattern",
]

_model_cache: dict = {}


def _load_clip():
    """Lazy-load CLIP model (downloads once, then cached by transformers)."""
    if "model" not in _model_cache:
        logger.info("Loading CLIP ViT-B/32 model…")
        from transformers import CLIPModel, CLIPProcessor  # noqa: WPS433
        processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        model     = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        model.eval()
        _model_cache["model"]     = model
        _model_cache["processor"] = processor
        logger.info("CLIP model loaded.")
    return _model_cache["model"], _model_cache["processor"]


def _image_hash(image: Image.Image) -> str:
    """Stable hash of image bytes — used as cache key."""
    buf = image.tobytes()
    return hashlib.md5(buf).hexdigest()  # noqa: S324


def get_image_embedding(image: Image.Image, use_cache: bool = True) -> np.ndarray:
    """
    Return a 512-dim L2-normalised CLIP embedding for the given PIL image.

    Results are cached to disk keyed by image content hash.
    """
    key = _image_hash(image)
    cache_path = CACHE_DIR / f"{key}.pkl"

    if use_cache and cache_path.exists():
        with open(cache_path, "rb") as fh:
            return pickle.load(fh)

    model, processor = _load_clip()

    import torch  # noqa: WPS433
    with torch.no_grad():
        inputs  = processor(images=image, return_tensors="pt")
        feats   = model.get_image_features(**inputs)
        feats   = feats / feats.norm(dim=-1, keepdim=True)   # L2 normalise
        embedding = feats.squeeze().cpu().numpy()

    if use_cache:
        with open(cache_path, "wb") as fh:
            pickle.dump(embedding, fh)

    return embedding


def classify_style(image: Image.Image) -> tuple[str, float]:
    """
    Zero-shot classify the garment's style using CLIP text–image similarity.

    Returns (style_label, confidence_score).
    """
    try:
        model, processor = _load_clip()
        import torch

        with torch.no_grad():
            inputs  = processor(
                text=STYLE_LABELS,
                images=image,
                return_tensors="pt",
                padding=True,
            )
            outputs = model(**inputs)
            logits  = outputs.logits_per_image  # shape: [1, n_labels]
            probs   = logits.softmax(dim=-1).squeeze().cpu().numpy()

        best_idx  = int(np.argmax(probs))
        raw_label = STYLE_LABELS[best_idx]
        # Simplify label to first two words
        clean = " ".join(raw_label.split()[:2]).title()
        return clean, float(probs[best_idx])

    except Exception as exc:  # noqa: BLE001
        logger.warning("Style classification failed: %s", exc)
        return "Casual", 0.5


def classify_pattern(image: Image.Image) -> tuple[str, float]:
    """
    Zero-shot classify the garment's pattern using CLIP.

    Returns (pattern_label, confidence_score).
    """
    try:
        model, processor = _load_clip()
        import torch

        with torch.no_grad():
            inputs  = processor(
                text=PATTERN_LABELS,
                images=image,
                return_tensors="pt",
                padding=True,
            )
            outputs = model(**inputs)
            logits  = outputs.logits_per_image
            probs   = logits.softmax(dim=-1).squeeze().cpu().numpy()

        best_idx  = int(np.argmax(probs))
        raw_label = PATTERN_LABELS[best_idx]
        clean     = raw_label.split()[0].title()
        return clean, float(probs[best_idx])

    except Exception as exc:  # noqa: BLE001
        logger.warning("Pattern classification failed: %s", exc)
        return "Solid", 0.5


def batch_embed_catalog(
    catalog_df,
    image_col: str = "image_url",
    id_col: str = "id",
    embedding_store_path: str = "data/embeddings/catalog_embeddings.pkl",
) -> dict[int, np.ndarray]:
    """
    Compute and cache CLIP embeddings for all items in the catalog DataFrame.

    Parameters
    ----------
    catalog_df           : pandas DataFrame with at least `id_col` and `image_col`.
    image_col            : Column containing image file paths or URLs.
    id_col               : Column containing unique item IDs.
    embedding_store_path : Where to persist the id→embedding dict.

    Returns
    -------
    dict mapping item_id (int) → 512-dim ndarray.
    """
    import requests  # noqa: WPS433
    store_path = Path(embedding_store_path)

    # Load existing store
    if store_path.exists():
        with open(store_path, "rb") as fh:
            store: dict = pickle.load(fh)
    else:
        store = {}

    changed = False
    for _, row in catalog_df.iterrows():
        item_id = int(row[id_col])
        if item_id in store:
            continue  # already computed

        src = str(row[image_col])
        try:
            if src.startswith("http"):
                resp  = requests.get(src, timeout=10)
                image = Image.open(__import__("io").BytesIO(resp.content)).convert("RGB")
            else:
                image = Image.open(src).convert("RGB")

            emb = get_image_embedding(image, use_cache=False)
            store[item_id] = emb
            changed = True
            logger.info("Embedded catalog item %s", item_id)

        except Exception as exc:  # noqa: BLE001
            logger.warning("Skipping item %s (embedding failed): %s", item_id, exc)
            # Do NOT store a random/zero vector — leave item out of similarity search
            # so bad embeddings never pollute results.

    if changed:
        store_path.parent.mkdir(parents=True, exist_ok=True)
        with open(store_path, "wb") as fh:
            pickle.dump(store, fh)
        logger.info("Saved embedding store (%d items).", len(store))

    return store

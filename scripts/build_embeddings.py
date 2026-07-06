"""
Build Catalog Embeddings
========================
Downloads each catalog image, passes it through CLIP ViT-B/32, and saves:
  data/embeddings/embeddings.npy   — shape [N, 512], L2-normalised
  data/embeddings/item_ids.npy     — shape [N], catalog item IDs

The script is idempotent: if both files already exist and --force is not
passed, it exits immediately.

Usage:
    python scripts/build_embeddings.py
    python scripts/build_embeddings.py --force   # rebuild from scratch
"""

from __future__ import annotations

import argparse
import io
import logging
import sys
import time
from pathlib import Path

# Make project root importable
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import requests
from PIL import Image

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

CATALOG_PATH    = Path("data/catalog_enriched.csv")
EMB_PATH        = Path("data/embeddings/embeddings.npy")
IDS_PATH        = Path("data/embeddings/item_ids.npy")
BATCH_SIZE      = 8     # images per CLIP forward pass
REQUEST_TIMEOUT = 15    # seconds per image download


def download_image(url: str) -> Image.Image | None:
    """Download an image from a URL and return a PIL Image, or None on failure."""
    try:
        resp = requests.get(url, timeout=REQUEST_TIMEOUT, stream=True)
        resp.raise_for_status()
        return Image.open(io.BytesIO(resp.content)).convert("RGB")
    except Exception as exc:
        logger.warning("Failed to download %s: %s", url, exc)
        return None


def build_embeddings(force: bool = False) -> None:
    EMB_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not force and EMB_PATH.exists() and IDS_PATH.exists():
        existing_ids = np.load(IDS_PATH)
        logger.info(
            "Embeddings already exist (%d items). Use --force to rebuild.",
            len(existing_ids),
        )
        return

    if not CATALOG_PATH.exists():
        # Fall back to plain catalog.csv
        fallback = Path("data/catalog.csv")
        if fallback.exists():
            logger.info("catalog_enriched.csv not found; using catalog.csv.")
            catalog = pd.read_csv(fallback)
        else:
            logger.error("No catalog file found. Aborting.")
            sys.exit(1)
    else:
        catalog = pd.read_csv(CATALOG_PATH)

    logger.info("Loaded catalog: %d items.", len(catalog))

    # ── Lazy-load CLIP ──────────────────────────────────────────────────
    logger.info("Loading CLIP ViT-B/32 model (this may take ~60 s on first run)…")
    import torch
    from transformers import CLIPModel, CLIPProcessor

    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model     = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    logger.info("CLIP loaded on %s.", device)

    all_embeddings: list[np.ndarray] = []
    all_ids:        list[int]        = []

    rows   = list(catalog.iterrows())
    n_rows = len(rows)

    for batch_start in range(0, n_rows, BATCH_SIZE):
        batch_rows   = rows[batch_start : batch_start + BATCH_SIZE]
        batch_images = []
        batch_ids    = []

        for _, row in batch_rows:
            url = str(row.get("image_url", ""))
            if not url:
                continue
            img = download_image(url)
            if img is None:
                continue
            batch_images.append(img)
            batch_ids.append(int(row["id"]))

        if not batch_images:
            continue

        with torch.no_grad():
            inputs     = processor(images=batch_images, return_tensors="pt")
            pixel_vals = inputs["pixel_values"].to(device)
            vis_out    = model.vision_model(pixel_values=pixel_vals)
            feats      = model.visual_projection(vis_out.pooler_output)  # [B, 512]
            feats      = feats / feats.norm(dim=-1, keepdim=True)        # L2-normalise
            embs       = feats.cpu().numpy()

        all_embeddings.extend(embs)
        all_ids.extend(batch_ids)

        done = min(batch_start + BATCH_SIZE, n_rows)
        logger.info("Processed %d / %d items…", done, n_rows)

    if not all_embeddings:
        logger.error("No embeddings were generated. Check image URLs.")
        sys.exit(1)

    emb_matrix = np.stack(all_embeddings).astype(np.float32)   # [N, 512]
    ids_array  = np.array(all_ids, dtype=np.int64)              # [N]

    np.save(EMB_PATH, emb_matrix)
    np.save(IDS_PATH, ids_array)

    logger.info(
        "Saved %d embeddings → %s, %s",
        len(all_ids), EMB_PATH, IDS_PATH,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build catalog CLIP embeddings.")
    parser.add_argument("--force", action="store_true", help="Rebuild even if files exist.")
    args = parser.parse_args()
    t0 = time.time()
    build_embeddings(force=args.force)
    logger.info("Done in %.1f s.", time.time() - t0)

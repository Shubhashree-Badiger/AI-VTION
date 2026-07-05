"""
Build / Rebuild Catalog Embeddings
====================================
Run this script once (or whenever the catalog changes) to pre-compute
CLIP embeddings for all catalog items and store them to disk.

Usage:
    python scripts/build_catalog.py

The script is idempotent: items that already have a cached embedding
are skipped, so re-running after adding new catalog rows is fast.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Make sure the project root is on the path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

from modules.feature_extraction import batch_embed_catalog

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    catalog_path   = Path("data/catalog.csv")
    embedding_path = "data/embeddings/catalog_embeddings.pkl"

    if not catalog_path.exists():
        logger.error("Catalog not found at %s. Aborting.", catalog_path)
        sys.exit(1)

    catalog = pd.read_csv(catalog_path)
    logger.info("Loaded catalog: %d items.", len(catalog))

    logger.info("Computing CLIP embeddings (this may take a few minutes on CPU)…")
    store = batch_embed_catalog(
        catalog,
        image_col="image_url",
        id_col="id",
        embedding_store_path=embedding_path,
    )

    logger.info("Done. %d embeddings stored at %s.", len(store), embedding_path)


if __name__ == "__main__":
    main()

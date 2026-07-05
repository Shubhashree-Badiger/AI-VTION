"""
Color Analysis Module
=====================
Extracts dominant colour palette from garment images using K-Means clustering
(scikit-learn).  Returns a list of (R, G, B) tuples and human-readable names.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# Named colour reference table  (representative RGB centroids)
_NAMED_COLORS: list[tuple[str, tuple[int, int, int]]] = [
    ("Black",   (10,  10,  10)),
    ("White",   (245, 245, 245)),
    ("Gray",    (128, 128, 128)),
    ("Red",     (200,  30,  30)),
    ("Pink",    (230, 100, 130)),
    ("Orange",  (230, 120,  30)),
    ("Yellow",  (240, 210,  30)),
    ("Beige",   (210, 185, 155)),
    ("Brown",   (130,  80,  30)),
    ("Green",   ( 40, 150,  60)),
    ("Olive",   (100, 120,  40)),
    ("Blue",    ( 30,  80, 180)),
    ("Navy",    ( 15,  25,  90)),
    ("Purple",  (110,  40, 160)),
    ("Lavender",(170, 140, 210)),
    ("Teal",    ( 30, 140, 140)),
    ("Cream",   (255, 248, 220)),
    ("Maroon",  (120,   0,  30)),
]


def _nearest_name(rgb: tuple[int, int, int]) -> str:
    """Return the closest named colour for an RGB triplet."""
    r, g, b = rgb
    best_name, best_dist = "Unknown", float("inf")
    for name, (cr, cg, cb) in _NAMED_COLORS:
        dist = (r - cr) ** 2 + (g - cg) ** 2 + (b - cb) ** 2
        if dist < best_dist:
            best_dist = dist
            best_name = name
    return best_name


def extract_palette(
    image: Image.Image,
    n_colors: int = 5,
    sample_size: int = 3000,
) -> list[dict]:
    """
    Extract the dominant colour palette from a garment image.

    Parameters
    ----------
    image     : PIL image of the garment.
    n_colors  : Number of dominant colours to extract (default 5).
    sample_size: Pixel sample size passed to K-Means (default 3000).

    Returns
    -------
    List of dicts, each with keys: ``rgb``, ``hex``, ``name``, ``percentage``.
    """
    from sklearn.cluster import KMeans  # lazy import

    try:
        img = image.convert("RGB").resize((200, 200), Image.LANCZOS)
        pixels = np.array(img).reshape(-1, 3).astype(float)

        # Optionally subsample for speed
        if len(pixels) > sample_size:
            idx = np.random.choice(len(pixels), sample_size, replace=False)
            pixels = pixels[idx]

        k = min(n_colors, len(pixels))
        km = KMeans(n_clusters=k, n_init=5, random_state=42)
        km.fit(pixels)

        centers   = km.cluster_centers_.astype(int)
        counts    = np.bincount(km.labels_, minlength=k)
        total     = counts.sum()
        order     = np.argsort(-counts)

        palette = []
        for i in order:
            rgb  = tuple(int(c) for c in centers[i])
            pct  = round(float(counts[i]) / total * 100, 1)
            palette.append(
                {
                    "rgb":        rgb,
                    "hex":        "#{:02X}{:02X}{:02X}".format(*rgb),
                    "name":       _nearest_name(rgb),
                    "percentage": pct,
                }
            )
        return palette

    except Exception as exc:  # noqa: BLE001
        logger.warning("Color extraction failed: %s", exc)
        return [{"rgb": (128, 128, 128), "hex": "#808080", "name": "Gray", "percentage": 100.0}]


def dominant_color_name(image: Image.Image) -> str:
    """Convenience: return just the name of the single most dominant colour."""
    palette = extract_palette(image, n_colors=3)
    return palette[0]["name"] if palette else "Unknown"


def palette_to_css_gradient(palette: list[dict]) -> str:
    """Convert a palette to a CSS linear-gradient string for display."""
    stops = ", ".join(p["hex"] for p in palette)
    return f"linear-gradient(to right, {stops})"

"""
Style Advisor
=============
Analyses a person photo to extract:
  1. Skin tone — depth (light/medium/dark/deep) + undertone (warm/cool/neutral)
  2. Body type — from MediaPipe pose landmarks or image proportions
  3. Colour recommendations keyed to skin undertone
  4. Clothing silhouette, fit, and pattern advice keyed to body type
  5. Catalog filtering helpers
"""
from __future__ import annotations

import colorsys
from typing import Optional

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import KMeans


# ─── Skin-tone knowledge base ────────────────────────────────────────────────

SKIN_NAMES = {
    "light_warm":    "Ivory / Warm Fair",
    "light_cool":    "Porcelain / Cool Fair",
    "light_neutral": "Fair Neutral",
    "medium_warm":   "Golden Beige",
    "medium_cool":   "Rose Beige",
    "medium_neutral":"Warm Caramel",
    "dark_warm":     "Bronze / Warm Brown",
    "dark_cool":     "Cool Deep Brown",
    "dark_neutral":  "Rich Brown",
    "deep_warm":     "Espresso / Warm Deep",
    "deep_cool":     "Cool Ebony",
    "deep_neutral":  "Deep Neutral",
}

UNDERTONE_DATA = {
    "warm": {
        "description": "Your skin has golden, peachy, or yellow undertones.",
        "best_colors": ["Terracotta", "Coral", "Warm Red", "Mustard", "Olive Green",
                        "Camel", "Peach", "Burnt Orange", "Gold", "Rust", "Cream"],
        "avoid_colors": ["Ice Blue", "Cool Grey", "Stark White", "Neon Green", "Electric Blue"],
        "neutral_anchors": ["Cream", "Beige", "Camel", "Off-White"],
        "hex_swatches": ["#C96A4A", "#E8956D", "#D4AC0D", "#708238",
                         "#C19A6B", "#FA8072", "#FFD700", "#8B4513", "#E2725B", "#A0785A"],
        "metals": "Gold, Copper, Bronze",
        "season": "Spring / Autumn",
    },
    "cool": {
        "description": "Your skin has pink, red, or bluish undertones.",
        "best_colors": ["Cobalt Blue", "Emerald Green", "Rose Pink", "Lavender",
                        "Burgundy", "Navy", "Fuchsia", "Icy Lilac", "Purple", "Raspberry"],
        "avoid_colors": ["Orange", "Rust", "Warm Mustard", "Peach", "Warm Camel"],
        "neutral_anchors": ["Stark White", "Charcoal", "Light Grey", "Navy"],
        "hex_swatches": ["#003087", "#50C878", "#FF007F", "#E6E6FA",
                         "#800020", "#000080", "#FF00FF", "#9932CC", "#DC143C", "#4169E1"],
        "metals": "Silver, White Gold, Platinum",
        "season": "Summer / Winter",
    },
    "neutral": {
        "description": "Your skin has a balanced mix of warm and cool tones — lucky you!",
        "best_colors": ["Teal", "Dusty Rose", "Soft White", "Slate Blue", "Sage Green",
                        "Mauve", "Taupe", "Dusty Blue", "Chocolate Brown", "Jade Green"],
        "avoid_colors": [],
        "neutral_anchors": ["Taupe", "Greige", "Warm Grey", "Ivory"],
        "hex_swatches": ["#008080", "#C9B1A0", "#F5F5DC", "#708090",
                         "#8FBC8F", "#DDA0DD", "#483C32", "#00827F", "#B0A090", "#6B8E8E"],
        "metals": "Gold, Silver — both work",
        "season": "Spring / Summer / Autumn / Winter blend",
    },
}

SEASONAL_PALETTES = {
    ("light",  "warm"):   ("Spring",  "Bright, warm, clear — think sunlit florals and warm pastels."),
    ("light",  "cool"):   ("Summer",  "Soft, muted, cool — think powdery pastels and dove grey."),
    ("medium", "warm"):   ("Autumn",  "Rich, earthy, warm — think rust, olive, and mustard."),
    ("medium", "cool"):   ("Summer",  "Cool mid-tones — think dusty rose, mauve, and slate."),
    ("dark",   "warm"):   ("Autumn",  "Deep, saturated warm hues — think cognac, forest, and spice."),
    ("dark",   "cool"):   ("Winter",  "Bold, clear, high-contrast — think jewel tones and ink."),
    ("deep",   "warm"):   ("Autumn",  "Very rich, warm, intense — think deep ochre and mahogany."),
    ("deep",   "cool"):   ("Winter",  "High-contrast, cool, vivid — think ivory against deep jewel."),
    ("light",  "neutral"):("Spring",  "Warm-soft blend — bright yet gentle colours suit you well."),
    ("medium", "neutral"):("Autumn",  "Earthy and balanced — muted naturals and dusty tones."),
    ("dark",   "neutral"):("Autumn",  "Rich and grounded — deep warm neutrals and earth tones."),
    ("deep",   "neutral"):("Winter",  "Bold statement colours, high contrast — jewels and neutrals."),
}

# Colors in catalog that lean warm / cool / neutral
CATALOG_WARM_COLORS  = {"Red", "Orange", "Coral", "Rust", "Terracotta", "Mustard",
                         "Yellow", "Gold", "Peach", "Olive", "Camel", "Brown", "Beige", "Pink"}
CATALOG_COOL_COLORS  = {"Blue", "Navy", "Purple", "Lavender", "Fuchsia",
                         "Emerald", "Teal", "Cobalt", "Burgundy", "Grey", "Silver"}
CATALOG_NEUTRAL_COLORS = {"White", "Black", "Grey", "Beige", "Cream", "Nude", "Tan"}


# ─── Body-type knowledge base ─────────────────────────────────────────────────

BODY_TYPE_DATA = {
    "hourglass": {
        "icon": "⏳", "label": "Hourglass",
        "description": "Balanced shoulders and hips with a naturally defined waist.",
        "best_silhouettes": ["Wrap dresses", "Bodycon", "Belted coats", "Fitted blazers", "A-line skirts"],
        "best_fits": ["Slim fit", "Tailored", "Wrap"],
        "best_patterns": ["Vertical stripes", "Small prints", "Solid colours", "Wrap patterns"],
        "avoid": ["Oversized boxy cuts", "Shapeless sacks", "Excessive volume everywhere"],
        "style_tip": "Accentuate your waist — it's your best feature. Belts and wrap styles are your friends.",
        "preferred_categories": ["Dresses", "Tops", "Outerwear"],
    },
    "pear": {
        "icon": "🍐", "label": "Pear",
        "description": "Hips wider than shoulders with a slender upper body.",
        "best_silhouettes": ["A-line skirts", "Wide-leg trousers", "Peplum tops", "Boat necklines", "Structured shoulders"],
        "best_fits": ["A-line", "Flared", "Bootcut"],
        "best_patterns": ["Bold prints on top", "Dark solids on bottom", "Horizontal stripes on top"],
        "avoid": ["Tapered trousers", "Pencil skirts", "Large hip prints", "Low-rise jeans"],
        "style_tip": "Draw attention upward with bold tops and statement necklines. Dark bottoms slim the hips.",
        "preferred_categories": ["Tops", "Outerwear", "Accessories"],
    },
    "inverted_triangle": {
        "icon": "🔻", "label": "Inverted Triangle",
        "description": "Shoulders broader than hips — a strong, athletic silhouette.",
        "best_silhouettes": ["Wide-leg trousers", "Full skirts", "A-line dresses", "Flared jeans", "Low necklines"],
        "best_fits": ["Relaxed on top", "Wide-leg", "Flared"],
        "best_patterns": ["Volume below the waist", "Bold prints on hips/legs", "Simple or solid tops"],
        "avoid": ["Shoulder pads", "Halter necks", "Tight straight-leg trousers", "Cap sleeves"],
        "style_tip": "Balance your broad shoulders by adding volume at the hips and legs.",
        "preferred_categories": ["Bottoms", "Dresses"],
    },
    "rectangle": {
        "icon": "▭", "label": "Rectangle",
        "description": "Shoulders, waist and hips roughly the same width.",
        "best_silhouettes": ["Peplum tops", "Ruffled skirts", "Layered looks", "Belted styles", "Wrap dresses"],
        "best_fits": ["Relaxed fit", "Layered", "Gathered"],
        "best_patterns": ["Horizontal stripes", "Large prints", "Colour blocking"],
        "avoid": ["Straight column dresses", "Clingy fabrics with no waist shaping"],
        "style_tip": "Create curves with volume, ruffles, and belted waist details.",
        "preferred_categories": ["Dresses", "Tops", "Outerwear"],
    },
    "apple": {
        "icon": "🍎", "label": "Apple",
        "description": "Fuller midsection with slender legs and defined shoulders.",
        "best_silhouettes": ["Empire waist", "A-line dresses", "Flowy blouses", "V-neck styles", "Straight-leg trousers"],
        "best_fits": ["Empire waist", "A-line", "Relaxed around torso"],
        "best_patterns": ["Vertical stripes", "Small prints", "Dark centre panels"],
        "avoid": ["Tight waistbands", "Cropped tops", "Clingy midsection", "Natural-waist belts"],
        "style_tip": "Elongate the torso with V-necks and draw the eye to your best assets — great legs and shoulders.",
        "preferred_categories": ["Dresses", "Tops", "Outerwear"],
    },
}


# ─── Core analysis functions ──────────────────────────────────────────────────

def _dominant_rgb(arr: np.ndarray, n: int = 5) -> list[np.ndarray]:
    """KMeans on a pixel array; return centers sorted by cluster size."""
    pixels = arr.reshape(-1, 3).astype(np.float32)
    if len(pixels) < n * 10:
        return [pixels.mean(axis=0).astype(np.uint8)]
    km = KMeans(n_clusters=n, n_init=4, random_state=42, max_iter=100)
    km.fit(pixels)
    counts = np.bincount(km.labels_)
    order  = np.argsort(-counts)
    return [km.cluster_centers_[i].astype(np.uint8) for i in order]


def _classify_undertone(r: int, g: int, b: int) -> str:
    h, s, v = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
    h_deg = h * 360
    if 10 <= h_deg <= 55:
        return "warm"
    if h_deg < 10 or h_deg > 320:
        return "cool"
    # Use channel bias as fallback
    if r > b + 15:
        return "warm"
    if b > r + 10:
        return "cool"
    return "neutral"


def _classify_depth(v: float) -> str:
    if v > 0.80:  return "light"
    if v > 0.62:  return "medium"
    if v > 0.42:  return "dark"
    return "deep"


def analyze_skin_tone(person_image: Image.Image) -> dict:
    """
    Detect skin tone from a person photo.
    Samples the upper-centre region (likely face/neck/décolletage).
    Returns a structured dict with undertone, depth, hex, palette, seasonal.
    """
    img  = person_image.convert("RGB").resize((300, 400), Image.LANCZOS)
    arr  = np.array(img)
    h, w = arr.shape[:2]

    # Sample upper-centre: face + neck area
    region = arr[int(h * 0.05): int(h * 0.55), int(w * 0.20): int(w * 0.80)]

    # Try to isolate skin-like pixels: warm hue, moderate saturation, not too dark/bright
    flat = region.reshape(-1, 3).astype(np.float32)
    skin_mask = []
    for pix in flat:
        r, g, b = int(pix[0]), int(pix[1]), int(pix[2])
        hh, ss, vv = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
        hd = hh * 360
        is_skin = (
            0.15 < vv < 0.96 and
            ss > 0.04 and
            (0 <= hd <= 55 or hd >= 340)
        )
        skin_mask.append(is_skin)
    skin_mask = np.array(skin_mask)
    skin_pixels = flat[skin_mask]

    if len(skin_pixels) > 50:
        analysis_region = skin_pixels.reshape(-1, 1, 3).astype(np.uint8)
        analysis_region = analysis_region.reshape(-1, 3)
        centers = _dominant_rgb(analysis_region, n=3)
    else:
        centers = _dominant_rgb(region, n=5)

    # Pick best representative skin colour
    best = centers[0]
    for c in centers:
        r, g, b = int(c[0]), int(c[1]), int(c[2])
        hh, ss, vv = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
        hd = hh * 360
        if 0.20 < vv < 0.95 and ss > 0.03:
            best = c
            break

    r, g, b = int(best[0]), int(best[1]), int(best[2])
    _, _, v  = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)

    undertone = _classify_undertone(r, g, b)
    depth     = _classify_depth(v)
    key       = f"{depth}_{undertone}"
    hex_color = f"#{r:02X}{g:02X}{b:02X}"

    palette_info = UNDERTONE_DATA[undertone]
    season_key   = (depth, undertone)
    season_name, season_desc = SEASONAL_PALETTES.get(
        season_key, ("Universal", "Most palettes work for you.")
    )

    return {
        "skin_hex":      hex_color,
        "undertone":     undertone,
        "depth":         depth,
        "skin_name":     SKIN_NAMES.get(key, f"{depth.title()} {undertone.title()}"),
        "description":   palette_info["description"],
        "best_colors":   palette_info["best_colors"],
        "avoid_colors":  palette_info["avoid_colors"],
        "neutrals":      palette_info["neutral_anchors"],
        "hex_swatches":  palette_info["hex_swatches"],
        "metals":        palette_info["metals"],
        "season_name":   season_name,
        "season_desc":   season_desc,
    }


def analyze_body_type(pose_result=None) -> dict:
    """
    Classify body type from MediaPipe pose landmarks.
    Falls back to 'rectangle' profile when no pose data is available.
    """
    body_type = "rectangle"

    if pose_result is not None and getattr(pose_result, "is_valid", False):
        meta  = getattr(pose_result, "body_metadata", {}) or {}
        bt    = str(meta.get("body_type", "")).lower()

        for key in BODY_TYPE_DATA:
            if key.replace("_", "") in bt.replace("_", ""):
                body_type = key
                break

        # Fallback: infer from shoulder-to-hip ratio
        if body_type == "rectangle" and not bt:
            ratio = meta.get("shoulder_to_hip_ratio")
            if ratio is not None:
                try:
                    ratio = float(ratio)
                    if ratio > 1.15:
                        body_type = "inverted_triangle"
                    elif ratio < 0.85:
                        body_type = "pear"
                except ValueError:
                    pass

    data = BODY_TYPE_DATA.get(body_type, BODY_TYPE_DATA["rectangle"])
    return {"body_type": body_type, **data}


def catalog_recs_for_skin(skin: dict, catalog: pd.DataFrame, top_k: int = 6) -> pd.DataFrame:
    """Return catalog rows whose color matches the detected skin undertone."""
    if catalog.empty:
        return pd.DataFrame()

    undertone = skin["undertone"]
    if undertone == "warm":
        target = CATALOG_WARM_COLORS | CATALOG_NEUTRAL_COLORS
    elif undertone == "cool":
        target = CATALOG_COOL_COLORS | CATALOG_NEUTRAL_COLORS
    else:
        target = CATALOG_WARM_COLORS | CATALOG_COOL_COLORS | CATALOG_NEUTRAL_COLORS

    mask = catalog["color"].isin(target)
    recs = catalog[mask]
    if len(recs) < top_k:
        recs = catalog
    return recs.sample(min(top_k, len(recs)), random_state=7).reset_index(drop=True)


def catalog_recs_for_body(body: dict, catalog: pd.DataFrame, top_k: int = 6) -> pd.DataFrame:
    """Return catalog rows that suit the detected body type."""
    if catalog.empty:
        return pd.DataFrame()

    cats = body.get("preferred_categories", ["Tops", "Bottoms"])
    mask = catalog["category"].isin(cats)
    recs = catalog[mask]
    if len(recs) < top_k:
        recs = catalog
    return recs.sample(min(top_k, len(recs)), random_state=42).reset_index(drop=True)

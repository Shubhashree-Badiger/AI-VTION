"""
Image Utility Helpers
=====================
Common image I/O, resizing, and display helpers shared across modules.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Union

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont, ImageOps


def load_image(source: Union[str, Path, bytes, io.BytesIO]) -> Image.Image:
    """
    Load a PIL Image from a file path, URL, raw bytes, or BytesIO buffer.
    Always returns an RGB image.
    """
    if isinstance(source, (str, Path)):
        src = str(source)
        if src.startswith("http"):
            resp = requests.get(src, timeout=10)
            resp.raise_for_status()
            return Image.open(io.BytesIO(resp.content)).convert("RGB")
        return Image.open(src).convert("RGB")
    if isinstance(source, bytes):
        return Image.open(io.BytesIO(source)).convert("RGB")
    if isinstance(source, io.BytesIO):
        source.seek(0)
        return Image.open(source).convert("RGB")
    raise TypeError(f"Unsupported source type: {type(source)}")


def resize_to_fit(image: Image.Image, max_width: int = 512, max_height: int = 768) -> Image.Image:
    """Resize image to fit within max_width × max_height, preserving aspect ratio."""
    w, h = image.size
    scale = min(max_width / w, max_height / h, 1.0)
    if scale < 1.0:
        image = image.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    return image


def image_to_base64(image: Image.Image, fmt: str = "JPEG") -> str:
    """Encode a PIL image as a base64 data-URI string."""
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    mime = "image/jpeg" if fmt.upper() == "JPEG" else "image/png"
    return f"data:{mime};base64,{b64}"


def image_to_bytes(image: Image.Image, fmt: str = "JPEG") -> bytes:
    """Encode a PIL image as raw bytes."""
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return buf.getvalue()


def bytes_to_image(data: bytes) -> Image.Image:
    """Decode raw bytes to a PIL Image."""
    return Image.open(io.BytesIO(data)).convert("RGB")


def add_label(
    image: Image.Image,
    text: str,
    position: str = "bottom",
    bg_color: tuple = (0, 0, 0, 180),
    text_color: tuple = (255, 255, 255),
) -> Image.Image:
    """Overlay a text label on an image (top or bottom band)."""
    img = image.convert("RGBA")
    w, h = img.size
    band_h = max(30, h // 10)

    overlay = Image.new("RGBA", (w, band_h), bg_color)
    draw    = ImageDraw.Draw(overlay)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", 14)
    except Exception:
        font = ImageFont.load_default()

    draw.text((10, 6), text, fill=text_color, font=font)

    result = img.copy()
    if position == "bottom":
        result.paste(overlay, (0, h - band_h), overlay)
    else:
        result.paste(overlay, (0, 0), overlay)

    return result.convert("RGB")


def create_placeholder_image(
    width: int = 300,
    height: int = 400,
    color: tuple = (40, 40, 40),
    text: str = "No Image",
) -> Image.Image:
    """Create a dark placeholder image with centred text."""
    img  = Image.new("RGB", (width, height), color)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", 18)
    except Exception:
        font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((width - tw) // 2, (height - th) // 2), text, fill=(160, 160, 160), font=font)
    return img


def load_image_safe(url: str, fallback_size: tuple = (300, 400)) -> Image.Image:
    """Load an image from a URL; return a placeholder on any error."""
    try:
        return load_image(url)
    except Exception:
        return create_placeholder_image(*fallback_size, text="Image unavailable")

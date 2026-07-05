"""
Virtual Try-On Engine
======================
Wraps the OOTDiffusion / IDM-VTON model behind a simple Python interface.
On Replit (CPU-only), we call a public Hugging Face Space via gradio_client
so the heavy diffusion inference runs on HF's GPU cluster.

Fallback: if the HF Space is unavailable, a lightweight PIL composite
is generated as a visual placeholder so the rest of the app remains usable.
"""

from __future__ import annotations

import io
import logging
import os
import tempfile
from pathlib import Path
from typing import Optional

from PIL import Image

logger = logging.getLogger(__name__)

# Public HF Space that hosts IDM-VTON (Virtual Try-On)
_HF_SPACE = "Nymbo/Virtual-Try-On"
_API_NAME  = "/tryon"


def _try_gradio_client(
    person_image: Image.Image,
    garment_image: Image.Image,
    garment_description: str = "clothing item",
    denoise_steps: int = 20,
    seed: int = 42,
) -> Optional[Image.Image]:
    """Call the HF Space using gradio_client and return the result image."""
    try:
        from gradio_client import Client, handle_file  # noqa: WPS433

        client = Client(_HF_SPACE)

        # Save images to temp files (gradio_client requires file paths)
        with tempfile.TemporaryDirectory() as tmp_dir:
            person_path  = os.path.join(tmp_dir, "person.jpg")
            garment_path = os.path.join(tmp_dir, "garment.jpg")
            person_image.convert("RGB").save(person_path,  "JPEG")
            garment_image.convert("RGB").save(garment_path, "JPEG")

            result = client.predict(
                dict={
                    "background": handle_file(person_path),
                    "layers":     [],
                    "composite":  None,
                },
                garm_img=handle_file(garment_path),
                garment_des=garment_description,
                is_checked=True,
                is_checked_crop=False,
                denoise_steps=denoise_steps,
                seed=seed,
                api_name=_API_NAME,
            )

        # result is (output_image_path, masked_image_path)
        output_path = result[0] if isinstance(result, (list, tuple)) else result
        return Image.open(output_path).convert("RGB")

    except Exception as exc:  # noqa: BLE001
        logger.warning("HF Space call failed: %s", exc)
        return None


def _fallback_composite(
    person_image: Image.Image,
    garment_image: Image.Image,
) -> Image.Image:
    """
    Lightweight PIL-based fallback: paste a semi-transparent garment overlay
    onto the person photo.  Not photorealistic, but keeps the UI functional.
    """
    pw, ph = person_image.size

    # Resize garment to ~50% of person height, centred horizontally
    g_h = int(ph * 0.45)
    g_w = int(garment_image.width * g_h / garment_image.height)
    garment_resized = garment_image.convert("RGBA").resize((g_w, g_h), Image.LANCZOS)

    # Reduce garment opacity for a blended look
    r, g, b, a = garment_resized.split()
    a = a.point(lambda x: int(x * 0.75))
    garment_resized.putalpha(a)

    # Paste in the upper-centre torso region
    paste_x = (pw - g_w) // 2
    paste_y = int(ph * 0.18)

    result = person_image.convert("RGBA")
    result.paste(garment_resized, (paste_x, paste_y), garment_resized)
    return result.convert("RGB")


def run_tryon(
    person_image: Image.Image,
    garment_image: Image.Image,
    garment_description: str = "clothing item",
    denoise_steps: int = 20,
    seed: int = 42,
    use_hf_space: bool = True,
) -> tuple[Image.Image, str]:
    """
    Main entry point for virtual try-on.

    Parameters
    ----------
    person_image        : Full-body photo of the person (PIL Image).
    garment_image       : Product photo of the garment (PIL Image).
    garment_description : Short text description of the garment.
    denoise_steps       : Diffusion denoising steps (more = better quality, slower).
    seed                : Random seed for reproducibility.
    use_hf_space        : Whether to attempt the HF Space call (disable for testing).

    Returns
    -------
    (result_image, method_used)
        result_image : PIL Image showing the person wearing the garment.
        method_used  : "ootdiffusion" | "composite_fallback"
    """
    # Validate & auto-orient inputs
    person_image  = _prepare_image(person_image,  max_dim=768)
    garment_image = _prepare_image(garment_image, max_dim=768)

    if use_hf_space:
        result = _try_gradio_client(
            person_image,
            garment_image,
            garment_description,
            denoise_steps,
            seed,
        )
        if result is not None:
            return result, "ootdiffusion"

    # Fallback
    logger.info("Using composite fallback for try-on.")
    return _fallback_composite(person_image, garment_image), "composite_fallback"


def _prepare_image(image: Image.Image, max_dim: int = 768) -> Image.Image:
    """Resize so the longest edge ≤ max_dim while preserving aspect ratio."""
    w, h = image.size
    scale = min(max_dim / max(w, h), 1.0)
    if scale < 1.0:
        new_w, new_h = int(w * scale), int(h * scale)
        image = image.resize((new_w, new_h), Image.LANCZOS)
    return image.convert("RGB")


def image_to_bytes(image: Image.Image, fmt: str = "JPEG") -> bytes:
    """Convert PIL image to bytes (for API responses)."""
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return buf.getvalue()

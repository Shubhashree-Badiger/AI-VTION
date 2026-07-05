"""
Virtual Try-On Engine  (Phase 1 + 2 — Blueprint)
================================================
Primary path  : OOTDiffusion / IDM-VTON on HuggingFace Spaces via gradio_client.
                Multiple spaces are tried in order so one outage doesn't block users.

Fallback path : Landmark-guided composite using MediaPipe pose + selfie segmentation:
                  1. Remove garment background (numpy-based white-bg detection)
                  2. Scale garment to match the person's exact shoulder width / torso height
                  3. Position garment using pixel-space anchor points from pose landmarks
                  4. Blend with feathered segmentation mask for clean edges
"""

from __future__ import annotations

import io
import logging
import os
import tempfile
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter

logger = logging.getLogger(__name__)

# ── HuggingFace Spaces tried in order ────────────────────────────────────────
# All implement the same IDM-VTON /tryon API.
_HF_SPACES = [
    "yisol/IDM-VTON",          # original, most accurate
    "Nymbo/Virtual-Try-On",    # popular mirror
]
_API_NAME = "/tryon"


# ============================================================================
# Garment preprocessing helpers
# ============================================================================

def _remove_garment_background(
    garment_image: Image.Image,
    target_w: int,
    target_h: int,
    brightness_threshold: int = 240,
    saturation_threshold: int = 20,
) -> Image.Image:
    """
    Remove the white / near-white / light-gray background typical of product photos.

    Algorithm:
    1. Resize garment to target dimensions.
    2. Convert to RGBA numpy array.
    3. Mark pixels as background when:
       - All RGB channels > brightness_threshold  (near-white), OR
       - Brightness > 220  AND  max channel deviation < saturation_threshold (near-gray)
    4. Set background pixels to alpha = 0.
    5. Slightly erode the mask boundary using a small Gaussian blur to avoid
       hard edges where foreground pixels meet the detected background.

    Returns RGBA PIL Image ready for compositing.
    """
    garment_rgba = garment_image.convert("RGBA").resize(
        (target_w, target_h), Image.LANCZOS
    )
    arr = np.array(garment_rgba, dtype=np.float32)

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    # Near-white detection
    near_white = (r > brightness_threshold) & (g > brightness_threshold) & (b > brightness_threshold)

    # Near-gray (achromatic, bright) detection
    brightness  = (r + g + b) / 3.0
    max_dev     = np.maximum(np.maximum(np.abs(r - g), np.abs(r - b)), np.abs(g - b))
    near_gray   = (brightness > 220) & (max_dev < saturation_threshold)

    bg_mask = near_white | near_gray

    # Soften the mask boundary: dilate slightly then feather
    from PIL import ImageFilter as _IF
    mask_img   = Image.fromarray((bg_mask * 255).astype(np.uint8), mode="L")
    mask_blurred = mask_img.filter(_IF.GaussianBlur(radius=2))
    bg_soft    = np.array(mask_blurred).astype(np.float32) / 255.0

    # New alpha = original_alpha * (1 - bg_soft)
    orig_alpha     = arr[:, :, 3] / 255.0
    new_alpha      = np.clip(orig_alpha * (1.0 - bg_soft), 0, 1)
    arr[:, :, 3]   = (new_alpha * 255).astype(np.uint8)

    return Image.fromarray(arr.astype(np.uint8), "RGBA")


def _feather_mask(mask_array: np.ndarray, radius: int = 8) -> np.ndarray:
    """
    Apply Gaussian feathering to a binary uint8 mask.
    Returns a float32 mask in [0, 1] for smooth alpha blending.
    """
    pil_mask = Image.fromarray(mask_array.astype(np.uint8))
    pil_mask = pil_mask.filter(ImageFilter.GaussianBlur(radius=radius))
    return np.array(pil_mask).astype(np.float32) / 255.0


# ============================================================================
# Landmark-guided fallback composite  (Phase 2 blueprint)
# ============================================================================

def _landmark_guided_composite(
    person_image: Image.Image,
    garment_image: Image.Image,
    body_metadata: Optional[dict] = None,
    seg_mask: Optional[np.ndarray] = None,
) -> Image.Image:
    """
    Compose a garment onto a person using body landmark measurements for
    accurate scale and position, with optional segmentation mask blending.

    Parameters
    ----------
    person_image  : Person photo (PIL RGB).
    garment_image : Garment product photo (PIL RGB).
    body_metadata : Output of EnhancedPreprocessor.extract_body_metadata().
                    Contains pixel-space anchor points.
    seg_mask      : uint8 (H, W) person mask from segment_person(), or None.

    Returns PIL RGB composite image.
    """
    pw, ph = person_image.size

    if body_metadata and body_metadata.get("shoulder_width_px", 0) > 20:
        # ── Landmark-accurate placement ───────────────────────────────────
        shoulder_w_px = body_metadata["shoulder_width_px"]
        torso_h_px    = body_metadata["torso_height_px"]
        sc_x, sc_y    = body_metadata["shoulder_center"]  # shoulder midpoint
        hc_x, hc_y    = body_metadata["hip_center"]       # hip midpoint

        # Garment dimensions:
        #   width  = 1.3× shoulder width (allow fabric drape beyond shoulders)
        #   height = 1.45× torso height  (collar above shoulders + hem below hips)
        g_w = max(int(shoulder_w_px * 1.30), 60)
        g_h = max(int(torso_h_px   * 1.45), 80)

        # Paste position:
        #   X = centred on shoulder midpoint
        #   Y = start ~10% of torso_height above shoulder line (covers collar)
        collar_offset = max(int(torso_h_px * 0.10), 8)
        paste_x = sc_x - g_w // 2
        paste_y = max(0, sc_y - collar_offset)

    else:
        # ── Fixed-ratio fallback (no landmarks available) ─────────────────
        logger.info("No body metadata; using fixed-ratio placement.")
        g_h     = int(ph * 0.45)
        g_w     = max(int(garment_image.width * g_h / garment_image.height), 60)
        paste_x = (pw - g_w) // 2
        paste_y = int(ph * 0.18)

    # ── Remove garment background and composite ───────────────────────────
    garment_rgba = _remove_garment_background(garment_image, g_w, g_h)
    garment_arr  = np.array(garment_rgba)     # RGBA

    person_rgba  = person_image.convert("RGBA")

    # Clip paste region to image bounds
    paste_x = max(0, min(paste_x, pw - g_w))
    paste_y = max(0, min(paste_y, ph - g_h))

    # ── If segmentation mask available: apply it to garment alpha ─────────
    if seg_mask is not None:
        # Crop the mask to the garment paste region
        region_mask = seg_mask[
            paste_y : paste_y + g_h,
            paste_x : paste_x + g_w,
        ]
        # Resize if crop is smaller (edge of frame)
        actual_h, actual_w = region_mask.shape[:2]
        if actual_h < g_h or actual_w < g_w:
            region_mask = np.pad(
                region_mask,
                ((0, g_h - actual_h), (0, g_w - actual_w)),
                constant_values=0,
            )

        seg_weight = _feather_mask(region_mask, radius=6)  # float32 [0,1]

        # Multiply garment alpha by segmentation weight
        garment_alpha = garment_arr[:, :, 3].astype(np.float32) / 255.0
        blended_alpha = (garment_alpha * seg_weight * 255).astype(np.uint8)
        garment_arr[:, :, 3] = blended_alpha

    garment_final = Image.fromarray(garment_arr, "RGBA")
    person_rgba.paste(garment_final, (paste_x, paste_y), garment_final)

    return person_rgba.convert("RGB")


# ============================================================================
# HuggingFace Space caller
# ============================================================================

def _try_hf_space(
    space_id: str,
    person_image: Image.Image,
    garment_image: Image.Image,
    garment_description: str,
    denoise_steps: int,
    seed: int,
) -> Optional[Image.Image]:
    """Attempt a single HF Space call. Returns PIL Image or None on failure."""
    try:
        from gradio_client import Client, handle_file  # noqa: WPS433

        client = Client(space_id, verbose=False)

        # Write to NamedTemporaryFiles with delete=False so they survive
        # until client.predict() finishes uploading them.
        import tempfile as _tf

        person_tmp  = _tf.NamedTemporaryFile(suffix=".jpg", delete=False)
        garment_tmp = _tf.NamedTemporaryFile(suffix=".jpg", delete=False)
        try:
            person_image.convert("RGB").save(person_tmp.name,  "JPEG", quality=95)
            garment_image.convert("RGB").save(garment_tmp.name, "JPEG", quality=95)
            person_tmp.close()
            garment_tmp.close()

            result = client.predict(
                dict={
                    "background": handle_file(person_tmp.name),
                    "layers":     [],
                    "composite":  None,
                },
                garm_img=handle_file(garment_tmp.name),
                garment_des=garment_description,
                is_checked=True,
                is_checked_crop=False,
                denoise_steps=denoise_steps,
                seed=seed,
                api_name=_API_NAME,
            )
        finally:
            # Guarded cleanup — unlink failures must not mask a successful result
            for tmp_path in (person_tmp.name, garment_tmp.name):
                try:
                    if os.path.exists(tmp_path):
                        os.unlink(tmp_path)
                except OSError:
                    pass

        # result = (output_image_path, masked_image_path)
        output_path = result[0] if isinstance(result, (list, tuple)) else result
        return Image.open(output_path).convert("RGB")

    except Exception as exc:
        logger.warning("[%s] HF Space call failed: %s", space_id, exc)
        return None


def _try_all_hf_spaces(
    person_image: Image.Image,
    garment_image: Image.Image,
    garment_description: str,
    denoise_steps: int,
    seed: int,
) -> Optional[Image.Image]:
    """Try each configured HF Space in order; return first success or None."""
    for space_id in _HF_SPACES:
        logger.info("Trying HF Space: %s", space_id)
        result = _try_hf_space(
            space_id, person_image, garment_image,
            garment_description, denoise_steps, seed,
        )
        if result is not None:
            logger.info("Success with %s", space_id)
            return result
    return None


# ============================================================================
# Main public API
# ============================================================================

def run_tryon(
    person_image: Image.Image,
    garment_image: Image.Image,
    garment_description: str = "clothing item",
    denoise_steps: int = 25,
    seed: int = 42,
    use_hf_space: bool = True,
    pose_result=None,           # PoseResult from preprocessing (optional)
) -> Tuple[Image.Image, str]:
    """
    Generate a virtual try-on result.

    Priority order:
      1. OOTDiffusion / IDM-VTON via HF Spaces (photorealistic)
      2. Landmark-guided composite fallback    (accurate but not photorealistic)

    Parameters
    ----------
    person_image      : Full-body person photo (PIL Image).
    garment_image     : Garment product photo (PIL Image).
    garment_description : Short text description for the diffusion model.
    denoise_steps     : Diffusion steps — more = higher quality but slower.
    seed              : Random seed for reproducibility.
    use_hf_space      : Set False to skip the HF Space call (local fallback only).
    pose_result       : PoseResult from preprocessing.detect_pose() if available.

    Returns
    -------
    (result_image, method_used)
        result_image : PIL Image showing the garment on the person.
        method_used  : "ootdiffusion" | "landmark_composite"
    """
    # Prepare inputs
    person_image  = _prepare_image(person_image,  max_dim=768)
    garment_image = _prepare_image(garment_image, max_dim=768)

    # ── Primary: HuggingFace Spaces ──────────────────────────────────────────
    if use_hf_space:
        result = _try_all_hf_spaces(
            person_image, garment_image,
            garment_description, denoise_steps, seed,
        )
        if result is not None:
            return result, "ootdiffusion"

    # ── Fallback: landmark-guided composite ──────────────────────────────────
    logger.info("Falling back to landmark-guided composite.")

    body_metadata = None
    seg_mask      = None

    # IMPORTANT: re-derive pixel metadata using the RESIZED image dimensions.
    # Landmarks are normalised [0,1] so they can be re-projected to any size.
    # We must NOT use body_metadata from pose_result directly because it was
    # computed on the original (pre-resize) image in app.py, causing misplacement
    # for uploads larger than max_dim (768 px).
    if pose_result is not None and pose_result.landmarks is not None:
        try:
            from modules.preprocessing import _preprocessor
            body_metadata = _preprocessor.extract_body_metadata(
                pose_result.landmarks,
                person_image.size,    # ← use resized dimensions
            )
            logger.info(
                "Body metadata (resized frame): shoulder=%dpx torso=%dpx",
                body_metadata.get("shoulder_width_px", 0),
                body_metadata.get("torso_height_px", 0),
            )
        except Exception as exc:
            logger.warning("Could not re-extract body metadata: %s", exc)

    # Run segmentation for clean blending
    try:
        from modules.preprocessing import _preprocessor
        seg_mask = _preprocessor.segment_person(person_image, feather_radius=8)
    except Exception as exc:
        logger.warning("Segmentation skipped: %s", exc)

    result = _landmark_guided_composite(
        person_image, garment_image, body_metadata, seg_mask
    )
    return result, "landmark_composite"


def _prepare_image(image: Image.Image, max_dim: int = 768) -> Image.Image:
    """Resize longest edge to max_dim, preserving aspect ratio."""
    w, h  = image.size
    scale = min(max_dim / max(w, h), 1.0)
    if scale < 1.0:
        image = image.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    return image.convert("RGB")


def image_to_bytes(image: Image.Image, fmt: str = "JPEG") -> bytes:
    """Encode PIL image to bytes."""
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return buf.getvalue()

"""
Enhanced Preprocessor  (Phase 2 — Blueprint)
=============================================
Supports MediaPipe ≥ 0.10 (Tasks API only — mp.solutions was removed in 0.10.x).

Model files are downloaded once on first use and cached to data/models/.

Public interface (backward-compatible):
  detect_pose(image)          → PoseResult
  validate_garment_image(img) → (bool, str)

EnhancedPreprocessor class (blueprint):
  .detect_pose(image)             → (landmarks, confidence)
  .validate_input(lm, conf, thr)  → (bool, str)
  .extract_body_metadata(lm, sz)  → dict
  .segment_person(image)          → np.ndarray uint8 mask
"""

from __future__ import annotations

import logging
import os
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter

logger = logging.getLogger(__name__)

# ── Model URLs (Google CDN — downloaded once, cached locally) ────────────────
_MODEL_DIR = Path(__file__).parent.parent / "data" / "models"

_POSE_MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
_SEG_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"
)

_POSE_MODEL_FILE = "pose_landmarker_lite.task"
_SEG_MODEL_FILE  = "selfie_segmenter.tflite"

# ── MediaPipe landmark indices (same as legacy solutions API) ────────────────
_LEFT_SHOULDER  = 11
_RIGHT_SHOULDER = 12
_LEFT_HIP       = 23
_RIGHT_HIP      = 24
_NOSE           = 0

_REQUIRED_IDX = [_NOSE, _LEFT_SHOULDER, _RIGHT_SHOULDER, _LEFT_HIP, _RIGHT_HIP]


# ── Model download / cache helpers ───────────────────────────────────────────

def _ensure_model(url: str, filename: str) -> str:
    """Download model file if not already cached. Returns local path."""
    _MODEL_DIR.mkdir(parents=True, exist_ok=True)
    dest = _MODEL_DIR / filename
    if not dest.exists():
        logger.info("Downloading MediaPipe model: %s → %s", filename, dest)
        try:
            urllib.request.urlretrieve(url, str(dest))
            logger.info("Model downloaded (%d KB)", dest.stat().st_size // 1024)
        except Exception as exc:
            logger.error("Model download failed: %s", exc)
            if dest.exists():
                dest.unlink()   # remove partial file
            raise
    return str(dest)


# ── Lazy landmarker / segmenter singletons ───────────────────────────────────
# Created once per process, reused across calls.

_pose_landmarker  = None
_image_segmenter  = None


def _get_pose_landmarker():
    global _pose_landmarker
    if _pose_landmarker is not None:
        return _pose_landmarker

    from mediapipe.tasks.python import vision as mp_vision
    from mediapipe.tasks.python.core import base_options as mp_base

    model_path = _ensure_model(_POSE_MODEL_URL, _POSE_MODEL_FILE)
    options = mp_vision.PoseLandmarkerOptions(
        base_options=mp_base.BaseOptions(model_asset_path=model_path),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.4,
        min_pose_presence_confidence=0.4,
        min_tracking_confidence=0.4,
    )
    _pose_landmarker = mp_vision.PoseLandmarker.create_from_options(options)
    return _pose_landmarker


def _get_image_segmenter():
    global _image_segmenter
    if _image_segmenter is not None:
        return _image_segmenter

    from mediapipe.tasks.python import vision as mp_vision
    from mediapipe.tasks.python.core import base_options as mp_base

    model_path = _ensure_model(_SEG_MODEL_URL, _SEG_MODEL_FILE)
    options = mp_vision.ImageSegmenterOptions(
        base_options=mp_base.BaseOptions(model_asset_path=model_path),
        running_mode=mp_vision.RunningMode.IMAGE,
        output_confidence_masks=True,
        output_category_mask=False,
    )
    _image_segmenter = mp_vision.ImageSegmenter.create_from_options(options)
    return _image_segmenter


# ── Data class ───────────────────────────────────────────────────────────────

@dataclass
class PoseResult:
    is_valid: bool
    confidence: float
    landmarks: Optional[list] = None          # list of NormalizedLandmark (Tasks API)
    body_proportions: dict = field(default_factory=dict)
    body_metadata: dict    = field(default_factory=dict)
    validation_message: str = ""


# ============================================================================
# EnhancedPreprocessor  (Phase 2 blueprint class)
# ============================================================================

class EnhancedPreprocessor:

    # ── 1. Pose detection (Tasks API) ────────────────────────────────────────

    def detect_pose(
        self,
        image: Image.Image,
    ) -> Tuple[Optional[list], float]:
        """
        Run pose landmarker on a PIL image.

        Returns (landmark_list, confidence)
            landmark_list : list of NormalizedLandmark (Tasks API) or None.
            confidence    : mean visibility of required landmarks (0–1).
        """
        import mediapipe as mp

        img_rgb = np.array(image.convert("RGB"))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

        landmarker = _get_pose_landmarker()
        result = landmarker.detect(mp_image)

        if not result.pose_landmarks:
            return None, 0.0

        lm = result.pose_landmarks[0]   # list of NormalizedLandmark for first pose
        vis_scores = [lm[i].visibility for i in _REQUIRED_IDX]
        confidence = float(np.mean(vis_scores))
        return lm, confidence

    # ── 2. Input validation ──────────────────────────────────────────────────

    def validate_input(
        self,
        landmarks,
        confidence: float,
        threshold: float = 0.6,
    ) -> Tuple[bool, str]:
        if landmarks is None:
            return False, "No person detected — use a clear, frontal, full-body photo."

        if confidence < threshold:
            return False, (
                f"Pose confidence is low ({confidence:.0%}). "
                "Use a well-lit, unobstructed frontal photo."
            )

        low_vis = []
        lm_names = {
            _LEFT_SHOULDER:  "left shoulder",
            _RIGHT_SHOULDER: "right shoulder",
            _LEFT_HIP:       "left hip",
            _RIGHT_HIP:      "right hip",
        }
        for idx, name in lm_names.items():
            if landmarks[idx].visibility < 0.4:
                low_vis.append(name)

        if low_vis:
            return False, (
                f"Key points not visible: {', '.join(low_vis)}. "
                "Ensure your full torso is in frame."
            )

        return True, "Pose validated."

    # ── 3. Body metadata (pixel-space) ───────────────────────────────────────

    def extract_body_metadata(
        self,
        landmarks,
        image_size: Tuple[int, int],
    ) -> dict:
        w, h = image_size
        lm   = landmarks

        def px(nx, ny):
            return int(nx * w), int(ny * h)

        ls   = px(lm[_LEFT_SHOULDER].x,  lm[_LEFT_SHOULDER].y)
        rs   = px(lm[_RIGHT_SHOULDER].x, lm[_RIGHT_SHOULDER].y)
        lhip = px(lm[_LEFT_HIP].x,       lm[_LEFT_HIP].y)
        rhip = px(lm[_RIGHT_HIP].x,      lm[_RIGHT_HIP].y)

        sc_x = (ls[0] + rs[0]) // 2
        sc_y = (ls[1] + rs[1]) // 2
        hc_x = (lhip[0] + rhip[0]) // 2
        hc_y = (lhip[1] + rhip[1]) // 2

        shoulder_w = abs(rs[0] - ls[0])
        hip_w      = abs(rhip[0] - lhip[0])
        torso_h    = abs(hc_y - sc_y)

        ratio = shoulder_w / max(hip_w, 1)
        if ratio > 1.25:
            body_type = "inverted_triangle"
        elif ratio < 0.85:
            body_type = "pear"
        else:
            body_type = "rectangle"

        return {
            "shoulder_width_px":    shoulder_w,
            "torso_height_px":      torso_h,
            "shoulder_center":      (sc_x, sc_y),
            "hip_center":           (hc_x, hc_y),
            "left_shoulder_px":     ls,
            "right_shoulder_px":    rs,
            "left_hip_px":          lhip,
            "right_hip_px":         rhip,
            "body_type":            body_type,
            "shoulder_to_hip_ratio": round(ratio, 3),
            "image_width":          w,
            "image_height":         h,
        }

    # ── 4. Person segmentation (Tasks API) ───────────────────────────────────

    def segment_person(
        self,
        image: Image.Image,
        threshold: float = 0.5,
        feather_radius: int = 5,
    ) -> np.ndarray:
        """
        Returns uint8 mask (H, W): 0 = background, 255 = person.
        Falls back to all-255 (no segmentation) if model is unavailable.
        """
        import mediapipe as mp

        try:
            img_rgb = np.array(image.convert("RGB"))
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

            segmenter = _get_image_segmenter()
            result    = segmenter.segment(mp_image)

            # confidence_masks[0] = background confidence, [1] = person confidence
            # Use person confidence mask directly
            if result.confidence_masks and len(result.confidence_masks) > 1:
                person_conf = np.array(result.confidence_masks[1].numpy_view())
            elif result.confidence_masks:
                # Single-channel model — treat as person confidence directly
                person_conf = np.array(result.confidence_masks[0].numpy_view())
            else:
                raise ValueError("Segmenter returned no masks")

            binary = (person_conf > threshold).astype(np.uint8) * 255

            if feather_radius > 0:
                pil_mask = Image.fromarray(binary)
                pil_mask = pil_mask.filter(ImageFilter.GaussianBlur(radius=feather_radius))
                binary   = np.array(pil_mask)

            return binary

        except Exception as exc:
            logger.warning("segment_person failed: %s — using full mask", exc)
            w, h = image.size
            return np.ones((h, w), dtype=np.uint8) * 255


# ============================================================================
# Module-level singleton + convenience API (backward-compatible)
# ============================================================================

_preprocessor = EnhancedPreprocessor()


def detect_pose(image: Image.Image) -> PoseResult:
    """
    Module-level wrapper — maintains backward compatibility.
    Errors from model download / inference are caught; returns PoseResult
    with is_valid=False and a specific error_source so callers can decide
    whether to hard-block or soft-warn.
    """
    try:
        lm, confidence = _preprocessor.detect_pose(image)
    except Exception as exc:
        logger.warning("detect_pose failed: %s", exc)
        return PoseResult(
            is_valid=False,
            confidence=0.0,
            validation_message=f"Pose detection unavailable ({exc}).",
        )

    if lm is None:
        return PoseResult(
            is_valid=False,
            confidence=0.0,
            validation_message="No person detected — use a clear, frontal, full-body photo.",
        )

    # Use a lower threshold here (0.45) so borderline photos still proceed
    is_valid, msg = _preprocessor.validate_input(lm, confidence, threshold=0.45)

    if not is_valid:
        return PoseResult(
            is_valid=False,
            confidence=confidence,
            landmarks=lm,
            validation_message=msg,
        )

    w, h     = image.size
    metadata = _preprocessor.extract_body_metadata(lm, (w, h))

    proportions = {
        "shoulder_width_ratio": round(abs(lm[_RIGHT_SHOULDER].x - lm[_LEFT_SHOULDER].x), 3),
        "hip_width_ratio":      round(abs(lm[_RIGHT_HIP].x - lm[_LEFT_HIP].x), 3),
        "torso_height_ratio":   round(
            abs(
                (lm[_LEFT_SHOULDER].y + lm[_RIGHT_SHOULDER].y) / 2
                - (lm[_LEFT_HIP].y + lm[_RIGHT_HIP].y) / 2
            ), 3
        ),
        "shoulder_to_hip": metadata["shoulder_to_hip_ratio"],
    }

    return PoseResult(
        is_valid=True,
        confidence=confidence,
        landmarks=lm,
        body_proportions=proportions,
        body_metadata=metadata,
        validation_message=(
            f"Pose detected — {metadata['body_type'].replace('_', ' ')} build."
        ),
    )


def validate_garment_image(image: Image.Image) -> Tuple[bool, str]:
    w, h = image.size
    if w < 100 or h < 100:
        return False, "Garment image too small (min 100×100 px)."
    return True, "OK"

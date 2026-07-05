"""
Enhanced Preprocessor  (Phase 2 — Blueprint)
=============================================
Implements the EnhancedPreprocessor class with four methods as specified:

  1. detect_pose(image)        → (landmarks, confidence_score)
  2. validate_input(...)       → (is_valid, message)   [threshold = 0.6]
  3. extract_body_metadata(...)→ dict with shoulder_width, torso_length,
                                  pixel-space anchor points, body_type
  4. segment_person(image)     → binary mask (np.ndarray uint8 0/255)

The module also exposes a module-level detect_pose() function and PoseResult
dataclass for backward compatibility with the rest of the codebase.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter

logger = logging.getLogger(__name__)

# ── MediaPipe landmark indices ───────────────────────────────────────────────
_NOSE          = 0
_LEFT_EYE      = 2
_RIGHT_EYE     = 5
_LEFT_SHOULDER  = 11
_RIGHT_SHOULDER = 12
_LEFT_ELBOW    = 13
_RIGHT_ELBOW   = 14
_LEFT_WRIST    = 15
_RIGHT_WRIST   = 16
_LEFT_HIP      = 23
_RIGHT_HIP     = 24
_LEFT_KNEE     = 25
_RIGHT_KNEE    = 26
_LEFT_ANKLE    = 27
_RIGHT_ANKLE   = 28

# Landmarks that MUST be visible for try-on to work
_REQUIRED = [_NOSE, _LEFT_SHOULDER, _RIGHT_SHOULDER, _LEFT_HIP, _RIGHT_HIP]


# ── Data classes ─────────────────────────────────────────────────────────────

@dataclass
class PoseResult:
    """Structured result returned by detect_pose()."""
    is_valid: bool
    confidence: float                        # 0–1 overall visibility
    landmarks: Optional[object] = None       # raw MediaPipe NormalizedLandmarkList
    body_proportions: dict = field(default_factory=dict)
    body_metadata: dict    = field(default_factory=dict)   # pixel-space data
    validation_message: str = ""


# ── Lazy MediaPipe loader ────────────────────────────────────────────────────

def _load_mp():
    import mediapipe as mp  # noqa: WPS433
    return mp


# ============================================================================
# EnhancedPreprocessor  (Phase 2 blueprint class)
# ============================================================================

class EnhancedPreprocessor:
    """
    Wraps all preprocessing steps behind a clean interface.
    Instantiate once and call each method as needed.
    """

    # ── 1. Pose detection ────────────────────────────────────────────────────

    def detect_pose(
        self,
        image: Image.Image,
        model_complexity: int = 1,
    ) -> Tuple[Optional[object], float]:
        """
        Detect body pose using MediaPipe.

        Parameters
        ----------
        image           : PIL RGB image of the person.
        model_complexity: 0 = fast/lite, 1 = balanced, 2 = full accuracy.

        Returns
        -------
        (landmarks, confidence_score)
            landmarks        : MediaPipe NormalizedLandmarkList or None.
            confidence_score : Mean visibility of required landmarks (0–1).
        """
        try:
            mp = _load_mp()
            img_rgb = np.array(image.convert("RGB"))

            with mp.solutions.pose.Pose(
                static_image_mode=True,
                model_complexity=model_complexity,
                enable_segmentation=False,
                min_detection_confidence=0.4,
            ) as pose_model:
                results = pose_model.process(img_rgb)

            if not results.pose_landmarks:
                return None, 0.0

            lm = results.pose_landmarks.landmark
            vis_scores = [lm[i].visibility for i in _REQUIRED]
            confidence = float(np.mean(vis_scores))
            return lm, confidence

        except Exception as exc:
            logger.warning("detect_pose failed: %s", exc)
            return None, 0.0

    # ── 2. Input validation ──────────────────────────────────────────────────

    def validate_input(
        self,
        landmarks,
        confidence: float,
        threshold: float = 0.6,
    ) -> Tuple[bool, str]:
        """
        Validate that the pose is suitable for try-on.

        Rejects images where:
        - No person was detected (landmarks is None)
        - Confidence < threshold
        - Key landmarks (shoulders, hips) are not sufficiently visible

        Returns (is_valid, message).
        """
        if landmarks is None:
            return False, "No person detected. Please upload a clear, frontal photo."

        if confidence < threshold:
            return False, (
                f"Pose confidence is too low ({confidence:.0%}). "
                f"Please use a well-lit, unobstructed frontal photo."
            )

        # Check individual required landmark visibility
        low_vis = []
        lm_names = {
            _LEFT_SHOULDER: "left shoulder",
            _RIGHT_SHOULDER: "right shoulder",
            _LEFT_HIP: "left hip",
            _RIGHT_HIP: "right hip",
        }
        for idx, name in lm_names.items():
            if landmarks[idx].visibility < 0.4:
                low_vis.append(name)

        if low_vis:
            return False, (
                f"Key body points not visible: {', '.join(low_vis)}. "
                "Ensure your full torso is in frame."
            )

        return True, "Pose validated successfully."

    # ── 3. Body metadata extraction ──────────────────────────────────────────

    def extract_body_metadata(
        self,
        landmarks,
        image_size: Tuple[int, int],   # (width, height)
    ) -> dict:
        """
        Convert normalised landmark coordinates to pixel space and compute
        body measurements used for accurate garment placement.

        Returns dict with:
            shoulder_width_px   : shoulder span in pixels
            torso_height_px     : shoulder-to-hip vertical span
            shoulder_center     : (x, y) pixel midpoint of shoulders
            hip_center          : (x, y) pixel midpoint of hips
            left_shoulder_px    : (x, y) left shoulder pixel
            right_shoulder_px   : (x, y) right shoulder pixel
            left_hip_px         : (x, y) left hip pixel
            right_hip_px        : (x, y) right hip pixel
            body_type           : "inverted_triangle" | "pear" | "rectangle"
            shoulder_to_hip_ratio
        """
        w, h = image_size
        lm = landmarks

        def px(norm_x, norm_y):
            return int(norm_x * w), int(norm_y * h)

        ls  = px(lm[_LEFT_SHOULDER].x,  lm[_LEFT_SHOULDER].y)
        rs  = px(lm[_RIGHT_SHOULDER].x, lm[_RIGHT_SHOULDER].y)
        lhip = px(lm[_LEFT_HIP].x,  lm[_LEFT_HIP].y)
        rhip = px(lm[_RIGHT_HIP].x, lm[_RIGHT_HIP].y)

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
            "shoulder_width_px":   shoulder_w,
            "torso_height_px":     torso_h,
            "shoulder_center":     (sc_x, sc_y),
            "hip_center":          (hc_x, hc_y),
            "left_shoulder_px":    ls,
            "right_shoulder_px":   rs,
            "left_hip_px":         lhip,
            "right_hip_px":        rhip,
            "body_type":           body_type,
            "shoulder_to_hip_ratio": round(ratio, 3),
            "image_width":         w,
            "image_height":        h,
        }

    # ── 4. Person segmentation ───────────────────────────────────────────────

    def segment_person(
        self,
        image: Image.Image,
        threshold: float = 0.5,
        feather_radius: int = 5,
    ) -> np.ndarray:
        """
        Isolate the person from the background using MediaPipe SelfieSegmentation.

        Parameters
        ----------
        image         : PIL RGB image of the person.
        threshold     : Confidence threshold for foreground (default 0.5).
        feather_radius: Gaussian blur radius to soften mask edges.

        Returns
        -------
        np.ndarray of shape (H, W) dtype uint8, values 0 or 255.
        0 = background, 255 = person.
        """
        try:
            mp = _load_mp()
            img_rgb = np.array(image.convert("RGB"))

            with mp.solutions.selfie_segmentation.SelfieSegmentation(
                model_selection=1   # 1 = landscape model, more accurate
            ) as seg_model:
                results = seg_model.process(img_rgb)

            # segmentation_mask is float32 in [0, 1]
            raw_mask = results.segmentation_mask  # shape (H, W)
            binary   = (raw_mask > threshold).astype(np.uint8) * 255

            if feather_radius > 0:
                mask_pil = Image.fromarray(binary)
                mask_pil = mask_pil.filter(ImageFilter.GaussianBlur(radius=feather_radius))
                binary   = np.array(mask_pil)

            return binary

        except Exception as exc:
            logger.warning("segment_person failed: %s", exc)
            # Return all-ones mask (no segmentation available)
            w, h = image.size
            return np.ones((h, w), dtype=np.uint8) * 255


# ============================================================================
# Module-level convenience functions  (backward-compatible API)
# ============================================================================

_preprocessor = EnhancedPreprocessor()


def detect_pose(image: Image.Image) -> PoseResult:
    """
    Module-level wrapper — maintains backward compatibility.
    Runs full pose detection + validation + metadata extraction.
    """
    lm, confidence = _preprocessor.detect_pose(image)

    if lm is None:
        return PoseResult(
            is_valid=False,
            confidence=0.0,
            validation_message="No person detected. Upload a clear, frontal photo.",
        )

    is_valid, msg = _preprocessor.validate_input(lm, confidence, threshold=0.5)

    if not is_valid:
        return PoseResult(
            is_valid=False,
            confidence=confidence,
            landmarks=lm,
            validation_message=msg,
        )

    w, h = image.size
    metadata = _preprocessor.extract_body_metadata(lm, (w, h))

    # Legacy proportions dict for backward compat
    proportions = {
        "shoulder_width_ratio": round(
            abs(lm[_RIGHT_SHOULDER].x - lm[_LEFT_SHOULDER].x), 3
        ),
        "hip_width_ratio": round(
            abs(lm[_RIGHT_HIP].x - lm[_LEFT_HIP].x), 3
        ),
        "torso_height_ratio": round(
            abs(
                ((lm[_LEFT_SHOULDER].y + lm[_RIGHT_SHOULDER].y) / 2)
                - ((lm[_LEFT_HIP].y + lm[_RIGHT_HIP].y) / 2)
            ),
            3,
        ),
        "shoulder_to_hip": metadata["shoulder_to_hip_ratio"],
    }

    return PoseResult(
        is_valid=True,
        confidence=confidence,
        landmarks=lm,
        body_proportions=proportions,
        body_metadata=metadata,
        validation_message=f"Pose detected — {metadata['body_type'].replace('_', ' ')} build.",
    )


def validate_garment_image(image: Image.Image) -> tuple[bool, str]:
    """Basic quality checks on a garment image."""
    w, h = image.size
    if w < 100 or h < 100:
        return False, "Garment image is too small (minimum 100×100 px)."
    if w > 4096 or h > 4096:
        return True, "Image is very large; it will be downscaled automatically."
    return True, "Garment image OK."

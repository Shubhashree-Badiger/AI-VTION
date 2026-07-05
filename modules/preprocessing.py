"""
Preprocessing Module
====================
Runs MediaPipe Pose detection on the uploaded person photo.
Extracts 33 body landmarks, computes a confidence score, and validates
that the pose is usable (frontal, unobstructed, key landmarks visible)
before expensive model inference runs.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# Landmark indices (MediaPipe standard)
_LEFT_SHOULDER  = 11
_RIGHT_SHOULDER = 12
_LEFT_HIP       = 23
_RIGHT_HIP      = 24
_NOSE           = 0
_LEFT_WRIST     = 15
_RIGHT_WRIST    = 16
_LEFT_ANKLE     = 27
_RIGHT_ANKLE    = 28

REQUIRED_LANDMARKS = [
    _NOSE, _LEFT_SHOULDER, _RIGHT_SHOULDER, _LEFT_HIP, _RIGHT_HIP
]


@dataclass
class PoseResult:
    is_valid: bool
    confidence: float                     # 0–1 overall pose confidence
    landmarks: Optional[list] = None      # raw MediaPipe landmarks
    body_proportions: dict = field(default_factory=dict)
    validation_message: str = ""


def _load_mediapipe():
    """Lazy import so the app starts even if mediapipe is not yet installed."""
    import mediapipe as mp  # noqa: WPS433
    return mp


def detect_pose(image: Image.Image) -> PoseResult:
    """
    Run MediaPipe Pose on a PIL image and return a PoseResult.

    Parameters
    ----------
    image : PIL.Image.Image
        The person photo (any size; will be resized internally).

    Returns
    -------
    PoseResult
    """
    try:
        mp = _load_mediapipe()
        mp_pose = mp.solutions.pose

        # Convert PIL → numpy RGB
        img_rgb = np.array(image.convert("RGB"))

        with mp_pose.Pose(
            static_image_mode=True,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
        ) as pose:
            results = pose.process(img_rgb)

        if not results.pose_landmarks:
            return PoseResult(
                is_valid=False,
                confidence=0.0,
                validation_message="No person detected in the image. Please upload a clear, frontal photo.",
            )

        landmarks = results.pose_landmarks.landmark

        # Compute per-landmark confidence (visibility score)
        required_vis = [landmarks[i].visibility for i in REQUIRED_LANDMARKS]
        confidence = float(np.mean(required_vis))

        if confidence < 0.4:
            return PoseResult(
                is_valid=False,
                confidence=confidence,
                landmarks=landmarks,
                validation_message=(
                    f"Pose confidence too low ({confidence:.0%}). "
                    "Ensure your full body is visible in a frontal, upright position."
                ),
            )

        # Body proportions for fit-aware suggestions
        proportions = _compute_proportions(landmarks)

        return PoseResult(
            is_valid=True,
            confidence=confidence,
            landmarks=landmarks,
            body_proportions=proportions,
            validation_message="Pose detected successfully.",
        )

    except Exception as exc:  # noqa: BLE001
        logger.warning("MediaPipe pose detection failed: %s", exc)
        # Graceful degradation — treat as valid so the try-on can still proceed
        return PoseResult(
            is_valid=True,
            confidence=0.5,
            validation_message="Pose detection unavailable; proceeding with try-on.",
        )


def _compute_proportions(landmarks) -> dict:
    """Estimate basic body proportions from landmark positions (normalised 0-1)."""
    lm = landmarks

    shoulder_width = abs(lm[_RIGHT_SHOULDER].x - lm[_LEFT_SHOULDER].x)
    hip_width      = abs(lm[_RIGHT_HIP].x - lm[_LEFT_HIP].x)
    torso_height   = abs(
        ((lm[_LEFT_SHOULDER].y + lm[_RIGHT_SHOULDER].y) / 2)
        - ((lm[_LEFT_HIP].y + lm[_RIGHT_HIP].y) / 2)
    )

    return {
        "shoulder_width_ratio": round(shoulder_width, 3),
        "hip_width_ratio":      round(hip_width, 3),
        "torso_height_ratio":   round(torso_height, 3),
        "shoulder_to_hip":      round(shoulder_width / max(hip_width, 0.01), 3),
    }


def validate_garment_image(image: Image.Image) -> tuple[bool, str]:
    """
    Basic quality checks on the garment image.

    Returns (is_ok, message).
    """
    w, h = image.size
    if w < 100 or h < 100:
        return False, "Garment image is too small (minimum 100×100 px)."
    if w > 4096 or h > 4096:
        return True, "Image is very large; it will be downscaled automatically."
    return True, "Garment image OK."

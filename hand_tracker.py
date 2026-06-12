"""
hand_tracker.py
===============
Thin wrapper around MediaPipe Tasks (the new API in MediaPipe >= 0.10.20).

The old `mp.solutions.hands` API was removed in newer MediaPipe releases.
This module uses `mediapipe.tasks.vision.HandLandmarker` instead, which
requires an on-disk `.task` model file. On first use, the model is
downloaded automatically from Google's official storage into a local
`models/` directory next to this file.

Returns landmarks in the same `(id, x_px, y_px, z_norm)` tuple format
that `gesture_recognizer.py` expects, so the rest of the system is
unaffected by the underlying API change.
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from typing import List, Optional, Tuple


# ---------------------------------------------------------------------------
# Hand-detection landmarks are connected as in the old API. The new API
# exposes them via `HandLandmarksConnection`, but listing them explicitly
# keeps us from depending on a particular sub-module name.
# ---------------------------------------------------------------------------
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),            # index
    (5, 9), (9, 10), (10, 11), (11, 12),       # middle
    (9, 13), (13, 14), (14, 15), (15, 16),     # ring
    (13, 17), (17, 18), (18, 19), (19, 20),    # pinky
    (0, 17),                                   # palm
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class HandTrackerConfig:
    max_num_hands: int = 1
    min_hand_detection_confidence: float = 0.5
    min_hand_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    model_filename: str = "hand_landmarker.task"
    model_url: str = (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
    )


# ---------------------------------------------------------------------------
# Model download helper
# ---------------------------------------------------------------------------
def _ensure_model(config: HandTrackerConfig, cache_dir: str) -> str:
    """Download the .task file once, then reuse from disk."""
    os.makedirs(cache_dir, exist_ok=True)
    model_path = os.path.join(cache_dir, config.model_filename)
    if not os.path.exists(model_path):
        print(f"[HandTracker] downloading {config.model_filename} ...")
        urllib.request.urlretrieve(config.model_url, model_path)
        print(f"[HandTracker] saved to {model_path}")
    return model_path


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------
class HandTracker:
    """
    Wraps `mediapipe.tasks.vision.HandLandmarker` and converts normalized
    landmarks into pixel-space (x, y) coordinates for the rest of the
    system.
    """

    def __init__(self, config: Optional[HandTrackerConfig] = None) -> None:
        self.config = config or HandTrackerConfig()
        self._landmarker = None
        self._init_mediapipe()

    # ------------------------------------------------------------------
    def _init_mediapipe(self) -> None:
        try:
            import mediapipe as mp  # type: ignore
        except ImportError as e:
            raise RuntimeError(
                "mediapipe is required. Install with: pip install mediapipe"
            ) from e

        cache_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "models"
        )
        model_path = _ensure_model(self.config, cache_dir)

        base_opts = mp.tasks.BaseOptions(model_asset_path=model_path)
        opts = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_opts,
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=self.config.max_num_hands,
            min_hand_detection_confidence=self.config.min_hand_detection_confidence,
            min_hand_presence_confidence=self.config.min_hand_presence_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(opts)

    # ------------------------------------------------------------------
    def process(self, frame_bgr) -> List[List[Tuple[int, float, float, float]]]:
        """
        Run hand detection on a BGR frame.

        Returns a list of hands; each hand is a list of 21 landmarks
        formatted as `(id, x_pixel, y_pixel, z_normalized)`.
        """
        import cv2
        import mediapipe as mp  # type: ignore
        import numpy as np

        h, w = frame_bgr.shape[:2]
        # Tasks API wants RGB ndarray, contiguously in memory
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        result = self._landmarker.detect(mp_image)

        if not result.hand_landmarks:
            return []

        hands: List[List[Tuple[int, float, float, float]]] = []
        for hand_landmarks in result.hand_landmarks:
            lm: List[Tuple[int, float, float, float]] = []
            for idx, p in enumerate(hand_landmarks):
                lm.append((idx, p.x * w, p.y * h, p.z))
            hands.append(lm)
        return hands

    # ------------------------------------------------------------------
    def draw(self, frame_bgr, landmarks_list) -> None:
        """Draw landmarks + connections on the frame (in-place)."""
        import cv2
        for hand_landmarks in landmarks_list:
            pts = [(int(x), int(y)) for (_, x, y, _) in hand_landmarks]
            for a, b in HAND_CONNECTIONS:
                if 0 <= a < len(pts) and 0 <= b < len(pts):
                    cv2.line(frame_bgr, pts[a], pts[b], (180, 180, 180), 1, cv2.LINE_AA)
            for (x, y) in pts:
                cv2.circle(frame_bgr, (x, y), 4, (0, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(frame_bgr, (x, y), 4, (0, 0, 0), 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    def close(self) -> None:
        if self._landmarker is not None:
            # The Tasks API does not require explicit close, but be tidy
            self._landmarker = None

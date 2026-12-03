"""Hand detection and 21-point 3D landmark extraction using MediaPipe Hands.

Supports both MediaPipe Tasks ``HandLandmarker`` (MediaPipe >= 0.10.20 / 1.x)
and legacy ``mp.solutions.hands.Hands`` when available, exposing a unified
interface that tracks left/right presence masks explicitly rather than treating
undetected hands as valid zero-valued signs.
"""

from __future__ import annotations

import logging
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol

import cv2
import mediapipe as mp
import numpy as np

from src.numbers.config import MODELS_NUMBERS_DIR
from src.numbers.frame_sampler import SampledClip

logger = logging.getLogger(__name__)

HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_HAND_LANDMARKER_PATH = MODELS_NUMBERS_DIR / "hand_landmarker.task"

# Standard 21-landmark skeleton connections for OpenCV rendering
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


@dataclass
class FrameLandmarks:
    """Extracted hand landmarks for a single RGB frame."""

    left_landmarks: Optional[np.ndarray]   # (21, 3) float32 or None
    right_landmarks: Optional[np.ndarray]  # (21, 3) float32 or None
    left_present: bool
    right_present: bool
    timestamp_s: float = 0.0


@dataclass
class LandmarkSequence:
    """Sequence of hand landmarks and detection masks across sampled frames."""

    left: np.ndarray          # (T, 21, 3) float32, NaN where undetected
    right: np.ndarray         # (T, 21, 3) float32, NaN where undetected
    left_mask: np.ndarray     # (T,) bool
    right_mask: np.ndarray    # (T,) bool
    timestamps_s: np.ndarray  # (T,) float32

    @property
    def num_frames(self) -> int:
        return int(len(self.timestamps_s))

    @property
    def num_valid_frames(self) -> int:
        return int(np.sum(self.left_mask | self.right_mask))


class LandmarkDetectorProtocol(Protocol):
    """Protocol for dependency-injected landmark detectors (real or test mock)."""

    def detect_frame(self, rgb_frame: np.ndarray, timestamp_s: float = 0.0) -> FrameLandmarks:
        ...

    def close(self) -> None:
        ...


def resolve_hand_landmarker_model(
    model_path: Optional[str | Path] = None,
    auto_download: bool = False,
) -> Path:
    """Locate (or optionally download) the MediaPipe ``hand_landmarker.task`` asset."""
    candidates: list[Path] = []
    if model_path is not None:
        candidates.append(Path(model_path).expanduser())
    env_model = os.environ.get("MEDIAPIPE_HAND_LANDMARKER_MODEL")
    if env_model:
        candidates.append(Path(env_model).expanduser())
    candidates.append(DEFAULT_HAND_LANDMARKER_PATH)

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    target = candidates[0]
    if auto_download:
        target.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading MediaPipe hand_landmarker.task to %s", target)
        urllib.request.urlretrieve(HAND_LANDMARKER_URL, str(target))
        return target

    raise FileNotFoundError(
        "MediaPipe Tasks HandLandmarker requires 'hand_landmarker.task', which was not "
        f"found at {target}. Place the model file at {DEFAULT_HAND_LANDMARKER_PATH}, "
        "set MEDIAPIPE_HAND_LANDMARKER_MODEL, or pass auto_download=True."
    )


def _landmarks_to_array(landmarks) -> np.ndarray:
    arr = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    if arr.shape != (21, 3):
        raise ValueError(f"Expected 21 hand landmarks, got {arr.shape}")
    return arr


class HandLandmarkDetector:
    """Wrapper around MediaPipe Hands supporting Tasks API and Solutions API."""

    def __init__(
        self,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_path: Optional[str | Path] = None,
        auto_download_model: bool = False,
    ) -> None:
        self.max_num_hands = max_num_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self._backend: str
        self._detector = None

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self._backend = "solutions"
            self._detector = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=max_num_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            logger.debug("Initialized MediaPipe Solutions Hands backend.")
        elif hasattr(mp, "tasks"):
            from mediapipe.tasks.python import BaseOptions, vision

            resolved_model = resolve_hand_landmarker_model(
                model_path=model_path,
                auto_download=auto_download_model,
            )
            options = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(resolved_model)),
                running_mode=vision.RunningMode.IMAGE,
                num_hands=max_num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._backend = "tasks"
            self._detector = vision.HandLandmarker.create_from_options(options)
            logger.debug("Initialized MediaPipe Tasks HandLandmarker backend.")
        else:
            raise RuntimeError("Installed mediapipe package exposes neither solutions nor tasks API.")

    def __enter__(self) -> "HandLandmarkDetector":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if self._detector is not None:
            close_fn = getattr(self._detector, "close", None)
            if callable(close_fn):
                close_fn()
            self._detector = None

    def detect_frame(self, rgb_frame: np.ndarray, timestamp_s: float = 0.0) -> FrameLandmarks:
        """Detect up to two hands and return left/right 21x3 normalized landmarks."""
        if self._detector is None:
            raise RuntimeError("HandLandmarkDetector has been closed.")
        if rgb_frame is None or rgb_frame.ndim != 3:
            raise ValueError("Expected RGB image array of shape (H, W, 3).")

        left_pts: Optional[np.ndarray] = None
        right_pts: Optional[np.ndarray] = None

        if self._backend == "solutions":
            res = self._detector.process(rgb_frame)
            multi_lms = res.multi_hand_landmarks or []
            multi_hand = res.multi_handedness or []
            for idx, hand_lms in enumerate(multi_lms):
                pts = _landmarks_to_array(hand_lms.landmark)
                label = ""
                if idx < len(multi_hand) and multi_hand[idx].classification:
                    label = multi_hand[idx].classification[0].label.lower()
                left_pts, right_pts = _assign_hand_slot(label, pts, left_pts, right_pts)
        else:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_frame))
            res = self._detector.detect(mp_image)
            multi_lms = res.hand_landmarks or []
            multi_hand = res.handedness or []
            for idx, hand_lms in enumerate(multi_lms):
                pts = _landmarks_to_array(hand_lms)
                label = ""
                if idx < len(multi_hand) and multi_hand[idx]:
                    label = (multi_hand[idx][0].category_name or "").lower()
                left_pts, right_pts = _assign_hand_slot(label, pts, left_pts, right_pts)

        return FrameLandmarks(
            left_landmarks=left_pts,
            right_landmarks=right_pts,
            left_present=left_pts is not None,
            right_present=right_pts is not None,
            timestamp_s=float(timestamp_s),
        )


def _assign_hand_slot(
    label: str,
    pts: np.ndarray,
    left_pts: Optional[np.ndarray],
    right_pts: Optional[np.ndarray],
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Assign detected hand to Left or Right slot without dropping second hand."""
    if label == "left":
        if left_pts is None:
            return pts, right_pts
        if right_pts is None:
            return left_pts, pts
    elif label == "right":
        if right_pts is None:
            return left_pts, pts
        if left_pts is None:
            return pts, right_pts
    else:
        if right_pts is None:
            return left_pts, pts
        if left_pts is None:
            return pts, right_pts
    return left_pts, right_pts


def extract_landmarks_from_clip(
    clip: SampledClip,
    detector: LandmarkDetectorProtocol,
) -> LandmarkSequence:
    """Run hand landmark extraction over all sampled frames in a clip."""
    n_frames = len(clip.frames)
    left_arr = np.full((n_frames, 21, 3), np.nan, dtype=np.float32)
    right_arr = np.full((n_frames, 21, 3), np.nan, dtype=np.float32)
    left_mask = np.zeros(n_frames, dtype=bool)
    right_mask = np.zeros(n_frames, dtype=bool)

    for idx, (frame, ts) in enumerate(zip(clip.frames, clip.timestamps_s)):
        det = detector.detect_frame(frame, timestamp_s=ts)
        if det.left_present and det.left_landmarks is not None:
            left_arr[idx] = det.left_landmarks
            left_mask[idx] = True
        if det.right_present and det.right_landmarks is not None:
            right_arr[idx] = det.right_landmarks
            right_mask[idx] = True

    return LandmarkSequence(
        left=left_arr,
        right=right_arr,
        left_mask=left_mask,
        right_mask=right_mask,
        timestamps_s=np.asarray(clip.timestamps_s, dtype=np.float32),
    )


def draw_landmarks_on_bgr(
    bgr_frame: np.ndarray,
    frame_landmarks: FrameLandmarks,
) -> np.ndarray:
    """Draw detected left/right hand landmarks and skeleton lines on a BGR frame."""
    canvas = bgr_frame.copy()
    height, width = canvas.shape[:2]

    for pts, color in (
        (frame_landmarks.left_landmarks, (0, 200, 255)),
        (frame_landmarks.right_landmarks, (80, 230, 80)),
    ):
        if pts is None:
            continue
        pixel_pts = [
            (int(np.clip(x, 0.0, 1.0) * width), int(np.clip(y, 0.0, 1.0) * height))
            for x, y, _ in pts
        ]
        for start_i, end_i in HAND_CONNECTIONS:
            cv2.line(canvas, pixel_pts[start_i], pixel_pts[end_i], color, 2)
        for px, py in pixel_pts:
            cv2.circle(canvas, (px, py), 4, (255, 255, 255), -1)
            cv2.circle(canvas, (px, py), 2, color, -1)

    return canvas

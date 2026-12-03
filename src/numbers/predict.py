"""Stable, reusable prediction interface for ISL Numbers recognition.

Exposes ``predict_sign(...)`` and ``NumberSequenceRecognizer`` so downstream
application modules (Member 3) can classify single sign clips/features or
accumulate sequential signs and compose Indian-system numbers via
``src.numbers.composition_rules.compose`` only after sequence validation.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import joblib
import numpy as np

from src.numbers.config import MODELS_NUMBERS_DIR, NumbersCVConfig
from src.numbers.feature_extraction import (
    DTW_FRAME_DIM,
    SUMMARY_DIM,
    ClipFeatures,
    extract_clip_features,
)
from src.numbers.frame_sampler import SampledClip, sample_frame_sequence, sample_video_frames
from src.numbers.hand_landmarks import (
    HandLandmarkDetector,
    LandmarkDetectorProtocol,
    LandmarkSequence,
    extract_landmarks_from_clip,
)
from src.numbers.sequence_recognition import SignSequenceTracker
from src.numbers.video_reader import inspect_video

logger = logging.getLogger(__name__)

InputLike = Union[
    str,
    Path,
    SampledClip,
    LandmarkSequence,
    ClipFeatures,
    np.ndarray,
    Sequence[np.ndarray],
]


def _default_model_path(models_dir: Path = MODELS_NUMBERS_DIR, prefer_dtw: bool = False) -> Path:
    if prefer_dtw:
        dtw_p = models_dir / "dtw_model.joblib"
        if dtw_p.exists():
            return dtw_p
    best_p = models_dir / "best_model.joblib"
    if best_p.exists():
        return best_p
    for fallback in ("random_forest_pipeline.joblib", "knn_pipeline.joblib"):
        p = models_dir / fallback
        if p.exists():
            return p
    return best_p


class NumberSequenceRecognizer:
    """Stateful recognizer supporting single-sign and multi-sign number composition."""

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        config: Optional[NumbersCVConfig] = None,
        detector: Optional[LandmarkDetectorProtocol] = None,
        prefer_dtw: bool = False,
    ) -> None:
        self.config = config or NumbersCVConfig()
        self.model_path = (
            Path(model_path)
            if model_path is not None
            else _default_model_path(self.config.models_dir, prefer_dtw=prefer_dtw)
        )
        self.model: Any = joblib.load(self.model_path) if self.model_path.exists() else None
        self._detector = detector
        self._owns_detector = False
        self.tracker = SignSequenceTracker(
            confidence_threshold=self.config.confidence_threshold,
            stable_count=self.config.stable_window_frames,
            idle_pause_seconds=self.config.idle_pause_seconds,
        )

    def close(self) -> None:
        if self._owns_detector and self._detector is not None:
            self._detector.close()
            self._detector = None

    def reset_sequence(self) -> None:
        """Reset accumulated tokens and composed number."""
        self.tracker.reset()

    def complete_sequence(self) -> dict:
        """Validate accumulated tokens and return final composed number if valid."""
        step = self.tracker.finalize()
        return {
            "status": "success" if step.sequence_complete else "error",
            "predicted_sign": step.recognized_sequence[-1] if step.recognized_sequence else None,
            "confidence": (
                round(float(np.mean(self.tracker.token_confidences)), 4)
                if self.tracker.token_confidences
                else 0.0
            ),
            "recognized_sequence": step.recognized_sequence,
            "composed_number": step.composed_number,
            "sequence_complete": step.sequence_complete,
            "message": step.message,
        }

    def _get_detector(self) -> LandmarkDetectorProtocol:
        if self._detector is None:
            self._detector = HandLandmarkDetector(
                max_num_hands=self.config.max_num_hands,
                min_detection_confidence=self.config.min_detection_confidence,
                min_tracking_confidence=self.config.min_tracking_confidence,
                model_path=self.config.hand_landmarker_model_path,
            )
            self._owns_detector = True
        return self._detector

    def _prepare_representation(
        self,
        sequence_or_features: InputLike,
        source_fps: float = 25.0,
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray], bool]:
        """Convert supported input types into ``(summary_vector, dtw_sequence, hand_present)``."""
        if isinstance(sequence_or_features, (str, Path)):
            meta = inspect_video(sequence_or_features)
            if not meta.readable:
                raise IOError(meta.error or f"Unreadable video: {sequence_or_features}")
            sampled = sample_video_frames(
                sequence_or_features,
                sample_fps=self.config.sample_fps,
                max_frames=self.config.max_frames_per_clip,
                target_size=self.config.target_frame_size,
                rgb=True,
            )
            lm_seq = extract_landmarks_from_clip(sampled, detector=self._get_detector())
            clip_feats = extract_clip_features(
                lm_seq.left, lm_seq.right, lm_seq.left_mask, lm_seq.right_mask, lm_seq.timestamps_s
            )
            return clip_feats.summary_vector, clip_feats.dtw_sequence, clip_feats.num_valid_frames > 0

        if isinstance(sequence_or_features, SampledClip):
            lm_seq = extract_landmarks_from_clip(sequence_or_features, detector=self._get_detector())
            clip_feats = extract_clip_features(
                lm_seq.left, lm_seq.right, lm_seq.left_mask, lm_seq.right_mask, lm_seq.timestamps_s
            )
            return clip_feats.summary_vector, clip_feats.dtw_sequence, clip_feats.num_valid_frames > 0

        if isinstance(sequence_or_features, LandmarkSequence):
            clip_feats = extract_clip_features(
                sequence_or_features.left,
                sequence_or_features.right,
                sequence_or_features.left_mask,
                sequence_or_features.right_mask,
                sequence_or_features.timestamps_s,
            )
            return clip_feats.summary_vector, clip_feats.dtw_sequence, clip_feats.num_valid_frames > 0

        if isinstance(sequence_or_features, ClipFeatures):
            return (
                sequence_or_features.summary_vector,
                sequence_or_features.dtw_sequence,
                sequence_or_features.num_valid_frames > 0,
            )

        if isinstance(sequence_or_features, np.ndarray):
            arr = np.asarray(sequence_or_features, dtype=np.float32)
            if arr.ndim == 1 and arr.shape[0] == SUMMARY_DIM:
                return arr, None, bool(np.any(np.isfinite(arr)))
            if arr.ndim == 2 and arr.shape == (1, SUMMARY_DIM):
                vec = arr.reshape(-1)
                return vec, None, bool(np.any(np.isfinite(vec)))
            if arr.ndim == 2 and arr.shape[1] == DTW_FRAME_DIM:
                return None, arr, len(arr) > 0
            raise ValueError(
                f"Unsupported numpy array shape {arr.shape}; expected ({SUMMARY_DIM},) "
                f"summary vector or (T, {DTW_FRAME_DIM}) DTW sequence."
            )

        if isinstance(sequence_or_features, Sequence) and len(sequence_or_features) > 0:
            first = sequence_or_features[0]
            if isinstance(first, np.ndarray) and first.ndim == 3:
                sampled = sample_frame_sequence(
                    sequence_or_features,
                    source_fps=source_fps,
                    sample_fps=self.config.sample_fps,
                    max_frames=self.config.max_frames_per_clip,
                    target_size=self.config.target_frame_size,
                    already_rgb=True,
                )
                lm_seq = extract_landmarks_from_clip(sampled, detector=self._get_detector())
                clip_feats = extract_clip_features(
                    lm_seq.left, lm_seq.right, lm_seq.left_mask, lm_seq.right_mask, lm_seq.timestamps_s
                )
                return clip_feats.summary_vector, clip_feats.dtw_sequence, clip_feats.num_valid_frames > 0

        raise TypeError(f"Unsupported input type for prediction: {type(sequence_or_features).__name__}")

    def predict(
        self,
        sequence_or_features: InputLike,
        timestamp_s: float = 0.0,
        update_sequence: bool = False,
        finalize_sequence: bool = False,
        source_fps: float = 25.0,
    ) -> dict:
        """Predict an individual sign and optionally update/compose a sequence."""
        if self.model is None:
            return {
                "status": "model_missing",
                "predicted_sign": None,
                "confidence": 0.0,
                "recognized_sequence": list(self.tracker.recognized_sequence),
                "composed_number": None,
                "sequence_complete": False,
                "message": (
                    f"Trained model not found at {self.model_path}. "
                    "Run dataset_builder.py and train_model.py first."
                ),
            }

        try:
            summary_vec, dtw_seq, hand_present = self._prepare_representation(
                sequence_or_features, source_fps=source_fps
            )
        except Exception as exc:
            return {
                "status": "error",
                "predicted_sign": None,
                "confidence": 0.0,
                "recognized_sequence": list(self.tracker.recognized_sequence),
                "composed_number": None,
                "sequence_complete": False,
                "message": str(exc),
            }

        if not hand_present:
            if update_sequence:
                step = self.tracker.update(None, 0.0, timestamp_s=timestamp_s, hand_present=False)
                return {
                    "status": "no_hand",
                    "predicted_sign": None,
                    "confidence": 0.0,
                    "recognized_sequence": step.recognized_sequence,
                    "composed_number": step.composed_number,
                    "sequence_complete": step.sequence_complete,
                    "message": step.message,
                }
            return {
                "status": "no_hand",
                "predicted_sign": None,
                "confidence": 0.0,
                "recognized_sequence": list(self.tracker.recognized_sequence),
                "composed_number": None,
                "sequence_complete": False,
                "message": "No hand landmarks detected in input.",
            }

        is_dtw_model = hasattr(self.model, "_templates")
        if is_dtw_model:
            if dtw_seq is None or len(dtw_seq) == 0:
                return {
                    "status": "error",
                    "predicted_sign": None,
                    "confidence": 0.0,
                    "recognized_sequence": list(self.tracker.recognized_sequence),
                    "composed_number": None,
                    "sequence_complete": False,
                    "message": "Loaded DTW model requires a landmark sequence input.",
                }
            probs = self.model.predict_proba([dtw_seq])[0]
        else:
            if summary_vec is None:
                return {
                    "status": "error",
                    "predicted_sign": None,
                    "confidence": 0.0,
                    "recognized_sequence": list(self.tracker.recognized_sequence),
                    "composed_number": None,
                    "sequence_complete": False,
                    "message": "Tabular model requires clip/video/frame-sequence or 452-dim feature vector.",
                }
            probs = self.model.predict_proba(summary_vec.reshape(1, -1))[0]

        classes = [str(c) for c in self.model.classes_]
        best_idx = int(np.argmax(probs))
        predicted_sign = classes[best_idx]
        confidence = float(probs[best_idx])
        is_confident = confidence >= self.config.confidence_threshold
        status = "success" if is_confident else "uncertain"

        if update_sequence:
            step = self.tracker.update(
                predicted_sign if is_confident else None,
                confidence,
                timestamp_s=timestamp_s,
                hand_present=True,
            )
            if finalize_sequence and not step.sequence_complete:
                step = self.tracker.finalize()
            return {
                "status": status,
                "predicted_sign": predicted_sign,
                "confidence": round(confidence, 4),
                "recognized_sequence": step.recognized_sequence,
                "composed_number": step.composed_number,
                "sequence_complete": step.sequence_complete,
                "message": (
                    step.message
                    if is_confident
                    else f"Low confidence ({confidence:.2f} < {self.config.confidence_threshold:.2f})."
                ),
            }

        return {
            "status": status,
            "predicted_sign": predicted_sign,
            "confidence": round(confidence, 4),
            "recognized_sequence": list(self.tracker.recognized_sequence),
            "composed_number": None,
            "sequence_complete": False,
            "message": (
                "Prediction confident."
                if is_confident
                else f"Low confidence ({confidence:.2f} < {self.config.confidence_threshold:.2f})."
            ),
        }


def predict_sign(
    sequence_or_features: InputLike,
    model_path: Optional[str | Path] = None,
    config: Optional[NumbersCVConfig] = None,
    detector: Optional[LandmarkDetectorProtocol] = None,
    prefer_dtw: bool = False,
) -> dict:
    """Stateless convenience function for single-clip/feature sign prediction.

    Returns a dictionary containing ``status``, ``predicted_sign``,
    ``confidence``, ``recognized_sequence``, ``composed_number`` (always ``None``
    for a single isolated sign unless ``NumberSequenceRecognizer.complete_sequence``
    is called), ``sequence_complete``, and ``message``.
    """
    recognizer = NumberSequenceRecognizer(
        model_path=model_path,
        config=config,
        detector=detector,
        prefer_dtw=prefer_dtw,
    )
    try:
        return recognizer.predict(sequence_or_features, update_sequence=False)
    finally:
        recognizer.close()

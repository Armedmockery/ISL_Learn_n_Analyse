"""Frame-level active-hold pose matcher for accurate live webcam recognition.

Member 2's clip-level Random Forest summarizes an entire 3-5s studio video into
one 452-dim vector (1-2 samples per class), which degrades on short live webcam
windows. This module builds a mirror-invariant bank of peak active-hold frames
across all 14 canonical ISLRTC signs and matches live rolling landmark windows
via standardized cosine similarity.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from src.app.components.data_loader import CANONICAL_REFERENCE_FILES, resolve_or_fetch_video_path
from src.numbers import SIGN_CLASSES
from src.numbers.config import MODELS_NUMBERS_DIR, NumbersCVConfig
from src.numbers.feature_extraction import extract_single_hand_features
from src.numbers.frame_sampler import sample_video_frames
from src.numbers.hand_landmarks import HandLandmarkDetector, LandmarkSequence, extract_landmarks_from_clip
from src.numbers.sequence_recognition import SignSequenceTracker

LIVE_BANK_FILENAME = "live_reference_bank.npz"


def build_frame_pose_vector(
    landmarks: np.ndarray,
    two_hands: bool,
    mirror: bool = False,
) -> Optional[np.ndarray]:
    """Compute an 82-dim pose vector emphasizing finger shape & curl geometry."""
    pts = np.asarray(landmarks, dtype=np.float32).copy()
    if pts.shape != (21, 3) or not np.all(np.isfinite(pts)):
        return None
    if mirror:
        pts[:, 0] = -pts[:, 0]

    feat78, _ = extract_single_hand_features(pts)
    if not np.all(np.isfinite(feat78)):
        return None

    coords = feat78[:60] * 0.6
    tips = feat78[60:65] * 2.5
    curls = feat78[65:70] * 3.5
    spreads = feat78[70:75] * 2.5
    # Mirror-safe palm orientation magnitude on x
    normal = np.array([abs(feat78[75]), feat78[76], feat78[77]], dtype=np.float32)
    two_flag = np.array([3.0 if two_hands else 0.0], dtype=np.float32)
    return np.concatenate([coords, tips, curls, spreads, normal, two_flag]).astype(np.float32)


def build_reference_bank_from_clips(
    clip_sequences: dict[str, LandmarkSequence],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build standardized L2-normalized active-hold pose bank from reference clips."""
    bank_vecs: list[np.ndarray] = []
    bank_labels: list[str] = []

    for label, lm_seq in clip_sequences.items():
        valid = [
            i
            for i in range(lm_seq.num_frames)
            if bool(lm_seq.left_mask[i]) or bool(lm_seq.right_mask[i])
        ]
        if not valid:
            continue
        # Peak hold segment: middle 40% of valid frames (skips raise/lower transitions)
        lo = int(len(valid) * 0.30)
        hi = max(lo + 1, int(len(valid) * 0.70))
        for i in valid[lo:hi]:
            has_l = bool(lm_seq.left_mask[i])
            has_r = bool(lm_seq.right_mask[i])
            primary = lm_seq.right[i] if has_r else lm_seq.left[i]
            two_h = has_l and has_r
            for mir in (False, True):
                vec = build_frame_pose_vector(primary, two_hands=two_h, mirror=mir)
                if vec is not None:
                    bank_vecs.append(vec)
                    bank_labels.append(str(label))

    if not bank_vecs:
        raise RuntimeError("No valid hand landmarks found in reference clips.")

    X_raw = np.vstack(bank_vecs).astype(np.float32)
    mu = X_raw.mean(axis=0).astype(np.float32)
    raw_sd = X_raw.std(axis=0)
    sd = np.where(raw_sd > 1e-4, raw_sd, 1.0).astype(np.float32)
    X_std = (X_raw - mu) / sd
    norms = np.linalg.norm(X_std, axis=1, keepdims=True)
    X_norm = (X_std / np.where(norms > 1e-6, norms, 1.0)).astype(np.float32)
    y_bank = np.array(bank_labels)
    return X_norm, mu, sd, y_bank


def ensure_live_reference_bank(
    data_root: Optional[Path] = None,
    models_dir: Path = MODELS_NUMBERS_DIR,
    auto_fetch: bool = True,
    detector: Optional[HandLandmarkDetector] = None,
) -> Path:
    """Load or build & cache ``models/numbers/live_reference_bank.npz``."""
    models_dir.mkdir(parents=True, exist_ok=True)
    bank_path = models_dir / LIVE_BANK_FILENAME
    if bank_path.exists():
        return bank_path

    own_detector = detector is None
    det = detector or HandLandmarkDetector(
        max_num_hands=2,
        min_detection_confidence=0.35,
        min_tracking_confidence=0.35,
        auto_download_model=True,
    )
    clip_sequences: dict[str, LandmarkSequence] = {}
    try:
        for token in SIGN_CLASSES:
            fname = CANONICAL_REFERENCE_FILES[token]
            rel_path = "Z/Zero.mp4" if token == "0" else f"Numbers/{fname}"
            vp = resolve_or_fetch_video_path(rel_path, data_root=data_root, auto_fetch=auto_fetch)
            if vp is None or not vp.exists():
                continue
            sampled = sample_video_frames(
                vp, sample_fps=10.0, target_size=(640, 360), rgb=True
            )
            clip_sequences[token] = extract_landmarks_from_clip(sampled, detector=det)
    finally:
        if own_detector:
            det.close()

    if not clip_sequences:
        raise FileNotFoundError(
            "No reference videos available locally or via Google Drive to build live pose bank."
        )

    X_norm, mu, sd, y_bank = build_reference_bank_from_clips(clip_sequences)
    np.savez_compressed(bank_path, X_norm=X_norm, mu=mu, sd=sd, y_bank=y_bank)
    return bank_path


class LiveSignMatcher:
    """Fast, mirror-invariant live webcam sign matcher for all 14 canonical signs."""

    def __init__(
        self,
        bank_path: Path,
        confidence_threshold: float = 0.45,
        stable_count: int = 3,
        temperature: float = 0.05,
    ) -> None:
        data = np.load(bank_path, allow_pickle=False)
        self.X_norm: np.ndarray = data["X_norm"].astype(np.float32)
        self.mu: np.ndarray = data["mu"].astype(np.float32)
        self.sd: np.ndarray = data["sd"].astype(np.float32)
        self.y_bank: np.ndarray = data["y_bank"].astype(str)
        self.classes: list[str] = sorted(set(self.y_bank.tolist()))
        self.class_masks: dict[str, np.ndarray] = {
            c: (self.y_bank == c) for c in self.classes
        }
        self.confidence_threshold = confidence_threshold
        self.temperature = max(1e-3, float(temperature))
        self.tracker = SignSequenceTracker(
            confidence_threshold=confidence_threshold,
            stable_count=stable_count,
            idle_pause_seconds=float("inf"),
        )

    def predict_window(
        self,
        lm_seq: LandmarkSequence,
        timestamp_s: float = 0.0,
        update_sequence: bool = False,
    ) -> dict:
        """Predict the sign for a rolling ``LandmarkSequence`` window."""
        frame_scores: dict[str, list[float]] = {c: [] for c in self.classes}
        valid_count = 0

        for i in range(lm_seq.num_frames):
            has_l = bool(lm_seq.left_mask[i])
            has_r = bool(lm_seq.right_mask[i])
            if not has_l and not has_r:
                continue
            primary = lm_seq.right[i] if has_r else lm_seq.left[i]
            vec = build_frame_pose_vector(primary, two_hands=(has_l and has_r), mirror=False)
            if vec is None:
                continue
            vn = (vec - self.mu) / self.sd
            norm = float(np.linalg.norm(vn))
            if norm <= 1e-6:
                continue
            vn = (vn / norm).astype(np.float32)
            sims = self.X_norm @ vn
            valid_count += 1
            for c, mask in self.class_masks.items():
                cs = sims[mask]
                if len(cs):
                    frame_scores[c].append(float(np.max(cs)))

        if valid_count == 0:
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
                "message": "No hand landmarks detected in live frame window.",
            }

        agg = np.array(
            [float(np.mean(frame_scores[c])) if frame_scores[c] else -1.0 for c in self.classes],
            dtype=np.float64,
        )
        exps = np.exp((agg - np.max(agg)) / self.temperature)
        probs = exps / np.sum(exps)
        best_idx = int(np.argmax(probs))
        pred = self.classes[best_idx]
        conf = float(probs[best_idx])
        is_confident = conf >= self.confidence_threshold
        status = "success" if is_confident else "uncertain"

        if update_sequence:
            step = self.tracker.update(
                pred if is_confident else None,
                conf,
                timestamp_s=timestamp_s,
                hand_present=True,
            )
            return {
                "status": status,
                "predicted_sign": pred,
                "confidence": round(conf, 4),
                "recognized_sequence": step.recognized_sequence,
                "composed_number": step.composed_number,
                "sequence_complete": step.sequence_complete,
                "message": (
                    step.message
                    if is_confident
                    else f"Low confidence ({conf:.2f} < {self.confidence_threshold:.2f})."
                ),
            }

        return {
            "status": status,
            "predicted_sign": pred,
            "confidence": round(conf, 4),
            "recognized_sequence": list(self.tracker.recognized_sequence),
            "composed_number": None,
            "sequence_complete": False,
            "message": (
                "Prediction confident."
                if is_confident
                else f"Low confidence ({conf:.2f} < {self.confidence_threshold:.2f})."
            ),
        }

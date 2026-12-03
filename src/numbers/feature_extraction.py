"""Feature engineering from 21-point 3D MediaPipe hand landmarks.

Computes wrist-relative, hand-size-normalized spatial features, finger curl
angles, fingertip spread, palm orientation normals, two-hand relative geometry,
and inter-frame motion features while explicitly preserving missing-hand state.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np

# MediaPipe 21-landmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGERTIPS = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)
FINGER_JOINTS = (
    (THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP),
    (INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
    (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
    (RING_MCP, RING_PIP, RING_DIP, RING_TIP),
    (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
)

SINGLE_HAND_DIM = 78  # 20*3 normalized coords + 15 distances/angles + 3 palm normal
TWO_HAND_REL_DIM = 4  # relative wrist dx, dy, dz + distance
PRESENCE_DIM = 2      # left_present, right_present
FRAME_STATIC_DIM = SINGLE_HAND_DIM * 2 + TWO_HAND_REL_DIM + PRESENCE_DIM  # 162
FRAME_MOTION_DIM = 8  # left_wrist_v(3), left_tip_speed(1), right_wrist_v(3), right_tip_speed(1)
FRAME_FULL_DIM = FRAME_STATIC_DIM + FRAME_MOTION_DIM  # 170

# Compact per-frame sequence representation used by temporal DTW matching
DTW_FRAME_DIM = 21 * 3 * 2 + 2  # left norm(63) + right norm(63) + presence(2) = 128


@dataclass
class ClipFeatures:
    """Extracted sequence and clip-level summary features for one clip."""

    frame_features: np.ndarray        # (T, FRAME_FULL_DIM), float32
    dtw_sequence: np.ndarray          # (T_valid, DTW_FRAME_DIM), float32
    summary_vector: np.ndarray        # (SUMMARY_DIM,), float32
    valid_frame_mask: np.ndarray      # (T,), bool
    left_detection_rate: float
    right_detection_rate: float
    valid_frame_ratio: float
    num_frames: int
    num_valid_frames: int


def _safe_norm(vec: np.ndarray, eps: float = 1e-6) -> float:
    return float(np.linalg.norm(vec) + eps)


def _cosine_angle(v1: np.ndarray, v2: np.ndarray, eps: float = 1e-6) -> float:
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < eps or n2 < eps:
        return 0.0
    cos_val = float(np.dot(v1, v2) / (n1 * n2))
    return float(np.clip(cos_val, -1.0, 1.0))


def normalize_hand_landmarks(landmarks: np.ndarray) -> tuple[np.ndarray, float]:
    """Translate landmarks relative to wrist and scale by palm size.

    Returns ``(normalized_21x3, palm_scale)``. Orientation is intentionally
    preserved so signs differing in palm direction remain distinguishable.
    """
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.shape != (21, 3):
        raise ValueError(f"Expected landmarks shape (21, 3), got {pts.shape}")
    if not np.all(np.isfinite(pts)):
        raise ValueError("Landmarks contain NaN or Inf values.")

    rel = pts - pts[WRIST]
    scale = float(np.linalg.norm(rel[MIDDLE_MCP]))
    if scale < 1e-5:
        dists = np.linalg.norm(rel[1:], axis=1)
        scale = float(np.max(dists)) if len(dists) else 1.0
        if scale < 1e-5:
            scale = 1.0
    return (rel / scale).astype(np.float32), scale


def extract_single_hand_features(landmarks: Optional[np.ndarray]) -> tuple[np.ndarray, float]:
    """Extract 78-dim normalized spatial, shape, and orientation features.

    When ``landmarks`` is ``None`` or non-finite, returns NaNs and scale 0.0
    so missing detections are never silently treated as a valid zeroed sign.
    """
    if landmarks is None:
        return np.full(SINGLE_HAND_DIM, np.nan, dtype=np.float32), 0.0

    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.shape != (21, 3) or not np.all(np.isfinite(pts)):
        return np.full(SINGLE_HAND_DIM, np.nan, dtype=np.float32), 0.0

    norm_pts, scale = normalize_hand_landmarks(pts)

    # 1. Wrist-relative normalized coordinates for landmarks 1..20 (60 dims)
    coords_flat = norm_pts[1:].reshape(-1)

    # 2. Fingertip-to-wrist distances (5 dims)
    tip_dists = np.array(
        [np.linalg.norm(norm_pts[idx]) for idx in FINGERTIPS],
        dtype=np.float32,
    )

    # 3. Finger joint curl cosines at PIP/MCP bend (5 dims)
    curl_cosines = np.array(
        [
            _cosine_angle(norm_pts[j1] - norm_pts[j0], norm_pts[j3] - norm_pts[j2])
            for (j0, j1, j2, j3) in FINGER_JOINTS
        ],
        dtype=np.float32,
    )

    # 4. Adjacent fingertip spreads + thumb-to-pinky-MCP spread (5 dims)
    spreads = np.array(
        [
            np.linalg.norm(norm_pts[THUMB_TIP] - norm_pts[INDEX_TIP]),
            np.linalg.norm(norm_pts[INDEX_TIP] - norm_pts[MIDDLE_TIP]),
            np.linalg.norm(norm_pts[MIDDLE_TIP] - norm_pts[RING_TIP]),
            np.linalg.norm(norm_pts[RING_TIP] - norm_pts[PINKY_TIP]),
            np.linalg.norm(norm_pts[THUMB_TIP] - norm_pts[PINKY_MCP]),
        ],
        dtype=np.float32,
    )

    # 5. Palm orientation normal vector (3 dims)
    v_index = norm_pts[INDEX_MCP]
    v_pinky = norm_pts[PINKY_MCP]
    palm_cross = np.cross(v_index, v_pinky)
    palm_normal = (palm_cross / _safe_norm(palm_cross, eps=1e-6)).astype(np.float32)

    features = np.concatenate([coords_flat, tip_dists, curl_cosines, spreads, palm_normal])
    return features.astype(np.float32), scale


def extract_frame_static_features(
    left_landmarks: Optional[np.ndarray],
    right_landmarks: Optional[np.ndarray],
) -> np.ndarray:
    """Combine left hand, right hand, two-hand relation, and presence flags (162 dims)."""
    left_feat, left_scale = extract_single_hand_features(left_landmarks)
    right_feat, right_scale = extract_single_hand_features(right_landmarks)

    left_present = 1.0 if left_scale > 0.0 else 0.0
    right_present = 1.0 if right_scale > 0.0 else 0.0

    if left_present and right_present:
        avg_scale = 0.5 * (left_scale + right_scale)
        delta_wrist = (
            np.asarray(right_landmarks, dtype=np.float32)[WRIST]
            - np.asarray(left_landmarks, dtype=np.float32)[WRIST]
        ) / max(avg_scale, 1e-5)
        wrist_dist = np.array([np.linalg.norm(delta_wrist)], dtype=np.float32)
        two_hand = np.concatenate([delta_wrist.astype(np.float32), wrist_dist])
    else:
        two_hand = np.full(TWO_HAND_REL_DIM, np.nan, dtype=np.float32)

    presence = np.array([left_present, right_present], dtype=np.float32)
    return np.concatenate([left_feat, right_feat, two_hand, presence]).astype(np.float32)


def _compute_motion_sequence(
    left_seq: np.ndarray,
    right_seq: np.ndarray,
    left_mask: np.ndarray,
    right_mask: np.ndarray,
    timestamps_s: np.ndarray,
) -> np.ndarray:
    """Compute per-frame wrist velocity and fingertip speed between consecutive detections."""
    n_frames = len(timestamps_s)
    motion = np.full((n_frames, FRAME_MOTION_DIM), np.nan, dtype=np.float32)

    for i in range(1, n_frames):
        dt = float(timestamps_s[i] - timestamps_s[i - 1])
        if dt <= 1e-5:
            dt = 1.0

        if left_mask[i] and left_mask[i - 1]:
            l_prev = left_seq[i - 1]
            l_curr = left_seq[i]
            _, l_scale = normalize_hand_landmarks(l_curr)
            scale = max(l_scale, 1e-4)
            wrist_v = (l_curr[WRIST] - l_prev[WRIST]) / (scale * dt)
            tip_disp = np.linalg.norm(
                (l_curr[list(FINGERTIPS)] - l_curr[WRIST])
                - (l_prev[list(FINGERTIPS)] - l_prev[WRIST]),
                axis=1,
            ) / (scale * dt)
            motion[i, 0:3] = wrist_v
            motion[i, 3] = float(np.mean(tip_disp))

        if right_mask[i] and right_mask[i - 1]:
            r_prev = right_seq[i - 1]
            r_curr = right_seq[i]
            _, r_scale = normalize_hand_landmarks(r_curr)
            scale = max(r_scale, 1e-4)
            wrist_v = (r_curr[WRIST] - r_prev[WRIST]) / (scale * dt)
            tip_disp = np.linalg.norm(
                (r_curr[list(FINGERTIPS)] - r_curr[WRIST])
                - (r_prev[list(FINGERTIPS)] - r_prev[WRIST]),
                axis=1,
            ) / (scale * dt)
            motion[i, 4:7] = wrist_v
            motion[i, 7] = float(np.mean(tip_disp))

    return motion


def build_dtw_sequence(
    left_seq: np.ndarray,
    right_seq: np.ndarray,
    left_mask: np.ndarray,
    right_mask: np.ndarray,
) -> np.ndarray:
    """Build normalized per-frame sequence for temporal DTW matching.

    Only frames with at least one detected hand are included; undetected hands
    are zeroed *only* alongside explicit binary presence indicators.
    """
    valid_idx = np.where(left_mask | right_mask)[0]
    if len(valid_idx) == 0:
        return np.zeros((0, DTW_FRAME_DIM), dtype=np.float32)

    rows = []
    for i in valid_idx:
        if left_mask[i]:
            l_norm, _ = normalize_hand_landmarks(left_seq[i])
            l_flat = l_norm.reshape(-1)
        else:
            l_flat = np.zeros(21 * 3, dtype=np.float32)

        if right_mask[i]:
            r_norm, _ = normalize_hand_landmarks(right_seq[i])
            r_flat = r_norm.reshape(-1)
        else:
            r_flat = np.zeros(21 * 3, dtype=np.float32)

        pres = np.array([float(left_mask[i]), float(right_mask[i])], dtype=np.float32)
        rows.append(np.concatenate([l_flat, r_flat, pres]))

    return np.vstack(rows).astype(np.float32)


def get_summary_feature_names() -> list[str]:
    """Return deterministic column names for the clip-level summary vector."""
    names: list[str] = []
    for stat in ("mean", "std"):
        for idx in range(FRAME_FULL_DIM):
            names.append(f"f{idx}_{stat}")
    # Temporal third-of-clip means for compact pose/motion evolution (3 * 36 = 108)
    # 18 per hand: 5 fingertip dists + 5 curls + 5 spreads + 3 palm normal
    compact_labels = (
        [f"tip_{k}" for k in range(5)]
        + [f"curl_{k}" for k in range(5)]
        + [f"spread_{k}" for k in range(5)]
        + ["palm_nx", "palm_ny", "palm_nz"]
    )
    for part in ("early", "mid", "late"):
        for side in ("L", "R"):
            for lbl in compact_labels:
                names.append(f"{part}_{side}_{lbl}")
    names.extend(["left_det_rate", "right_det_rate", "valid_frame_ratio", "both_hands_rate"])
    return names


SUMMARY_DIM = FRAME_FULL_DIM * 2 + 3 * 36 + 4  # 340 + 108 + 4 = 452


def summarize_clip_features(
    frame_features: np.ndarray,
    valid_mask: np.ndarray,
    left_mask: np.ndarray,
    right_mask: np.ndarray,
) -> np.ndarray:
    """Aggregate temporal frame features into a fixed-size tabular vector (452 dims).

    Computes global mean/std over valid frames plus early/middle/late third
    posture means so temporal ordering is preserved for static ML baselines.
    Missing hands remain NaN in hand-specific columns so downstream pipelines
    can impute them consistently without confusing them with zeroed landmarks.
    """
    n_frames = len(frame_features)
    if n_frames == 0 or not np.any(valid_mask):
        return np.full(SUMMARY_DIM, np.nan, dtype=np.float32)

    valid_feats = frame_features[valid_mask]
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean_vec = np.nanmean(valid_feats, axis=0)
        std_vec = np.nanstd(valid_feats, axis=0)

        # Indices inside SINGLE_HAND_DIM (78): last 18 entries are tips/curls/spreads/palm_normal
        l_compact_slice = slice(60, 78)
        r_compact_slice = slice(SINGLE_HAND_DIM + 60, SINGLE_HAND_DIM + 78)

        chunks = np.array_split(valid_feats, 3)
        temporal_parts = []
        for chunk in chunks:
            if len(chunk) == 0:
                temporal_parts.append(np.full(36, np.nan, dtype=np.float32))
            else:
                l_mean = np.nanmean(chunk[:, l_compact_slice], axis=0)
                r_mean = np.nanmean(chunk[:, r_compact_slice], axis=0)
                temporal_parts.append(np.concatenate([l_mean, r_mean]))

    rates = np.array(
        [
            float(np.mean(left_mask)),
            float(np.mean(right_mask)),
            float(np.mean(valid_mask)),
            float(np.mean(left_mask & right_mask)),
        ],
        dtype=np.float32,
    )

    summary = np.concatenate([mean_vec, std_vec, *temporal_parts, rates]).astype(np.float32)
    return summary


def extract_clip_features(
    left_seq: np.ndarray,
    right_seq: np.ndarray,
    left_mask: np.ndarray,
    right_mask: np.ndarray,
    timestamps_s: np.ndarray,
) -> ClipFeatures:
    """Extract frame-level, DTW-sequence, and summary features from landmark arrays.

    Args:
        left_seq: ``(T, 21, 3)`` array for left hand (NaN where undetected).
        right_seq: ``(T, 21, 3)`` array for right hand (NaN where undetected).
        left_mask: ``(T,)`` boolean mask for left hand detections.
        right_mask: ``(T,)`` boolean mask for right hand detections.
        timestamps_s: ``(T,)`` frame timestamps in seconds.
    """
    left_arr = np.asarray(left_seq, dtype=np.float32)
    right_arr = np.asarray(right_seq, dtype=np.float32)
    l_mask = np.asarray(left_mask, dtype=bool)
    r_mask = np.asarray(right_mask, dtype=bool)
    ts = np.asarray(timestamps_s, dtype=np.float32)

    n_frames = len(ts)
    if n_frames == 0:
        empty_ff = np.zeros((0, FRAME_FULL_DIM), dtype=np.float32)
        return ClipFeatures(
            frame_features=empty_ff,
            dtw_sequence=np.zeros((0, DTW_FRAME_DIM), dtype=np.float32),
            summary_vector=np.full(SUMMARY_DIM, np.nan, dtype=np.float32),
            valid_frame_mask=np.zeros(0, dtype=bool),
            left_detection_rate=0.0,
            right_detection_rate=0.0,
            valid_frame_ratio=0.0,
            num_frames=0,
            num_valid_frames=0,
        )

    static_rows = [
        extract_frame_static_features(
            left_arr[i] if l_mask[i] else None,
            right_arr[i] if r_mask[i] else None,
        )
        for i in range(n_frames)
    ]
    static_mat = np.vstack(static_rows).astype(np.float32)
    motion_mat = _compute_motion_sequence(left_arr, right_arr, l_mask, r_mask, ts)
    frame_features = np.hstack([static_mat, motion_mat]).astype(np.float32)

    valid_mask = l_mask | r_mask
    dtw_seq = build_dtw_sequence(left_arr, right_arr, l_mask, r_mask)
    summary = summarize_clip_features(frame_features, valid_mask, l_mask, r_mask)

    return ClipFeatures(
        frame_features=frame_features,
        dtw_sequence=dtw_seq,
        summary_vector=summary,
        valid_frame_mask=valid_mask,
        left_detection_rate=float(np.mean(l_mask)),
        right_detection_rate=float(np.mean(r_mask)),
        valid_frame_ratio=float(np.mean(valid_mask)),
        num_frames=n_frames,
        num_valid_frames=int(np.sum(valid_mask)),
    )

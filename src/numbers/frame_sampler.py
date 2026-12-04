"""Time-based, reproducible frame sampling for ISL Numbers videos.

Because the ISLRTC dataset mixes frame rates (24, 25, 30, 50, 60 fps) and
resolutions (e.g. 1920x1080, 1280x720, 720x576), frames are sampled by
timestamp (``sample_fps``) rather than raw frame index step, and resized
consistently when requested.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np
import pandas as pd

from src.numbers.config import ACTIVE_WINDOWS_PATH, NUMBER_SEGMENTS_PATH
from src.numbers.video_reader import open_video_capture

logger = logging.getLogger(__name__)


@dataclass
class SampledClip:
    """Sampled RGB frames and timing metadata for a video or segment."""

    frames: list[np.ndarray]
    timestamps_s: list[float]
    frame_indices: list[int]
    source_fps: float
    duration_s: float
    start_s: float
    end_s: float


def load_active_windows(
    active_windows_path: str | Path = ACTIVE_WINDOWS_PATH,
) -> dict[str, tuple[float, float]]:
    """Load Member 1's ``active_windows.csv`` keyed by ``item_id``."""
    path = Path(active_windows_path)
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    windows: dict[str, tuple[float, float]] = {}
    for row in df.itertuples(index=False):
        if pd.notna(row.active_start_s) and pd.notna(row.active_end_s):
            windows[str(row.item_id)] = (float(row.active_start_s), float(row.active_end_s))
    return windows


def load_number_segments(
    segments_path: str | Path = NUMBER_SEGMENTS_PATH,
) -> pd.DataFrame:
    """Load annotated multi-sign token segments from ``number_segments.csv``."""
    path = Path(segments_path)
    if not path.exists():
        return pd.DataFrame(columns=["file_name", "token", "start_s", "end_s", "note"])
    df = pd.read_csv(path)
    # Ignore placeholder rows with zero-length windows (e.g. start_s == end_s == 0.0)
    valid = df[(df["end_s"] > df["start_s"]) & df["token"].notna()].copy()
    return valid.reset_index(drop=True)


def compute_sample_indices(
    total_frames: int,
    source_fps: float,
    sample_fps: float = 10.0,
    start_s: float = 0.0,
    end_s: Optional[float] = None,
    max_frames: Optional[int] = 80,
) -> list[int]:
    """Compute deterministic frame indices for time-based uniform sampling."""
    if total_frames <= 0:
        return []

    fps = source_fps if source_fps > 0 else 25.0
    clip_duration = total_frames / fps

    clamped_start = max(0.0, float(start_s))
    clamped_end = clip_duration if end_s is None else min(clip_duration, float(end_s))
    if clamped_end <= clamped_start:
        clamped_start = 0.0
        clamped_end = clip_duration

    start_idx = max(0, min(total_frames - 1, int(np.floor(clamped_start * fps))))
    end_idx = max(start_idx, min(total_frames - 1, int(np.ceil(clamped_end * fps)) - 1))

    if sample_fps <= 0:
        raise ValueError(f"sample_fps must be positive, got {sample_fps}")

    duration_window = max(1.0 / fps, (end_idx - start_idx + 1) / fps)
    desired_count = max(1, int(round(duration_window * sample_fps)))
    if max_frames is not None and max_frames > 0:
        desired_count = min(desired_count, max_frames)

    if desired_count == 1 or end_idx == start_idx:
        return [start_idx]

    indices = np.linspace(start_idx, end_idx, num=desired_count)
    unique_indices = sorted(set(int(round(idx)) for idx in indices))
    return unique_indices


def sample_video_frames(
    video_path: str | Path,
    sample_fps: float = 10.0,
    start_s: float = 0.0,
    end_s: Optional[float] = None,
    max_frames: Optional[int] = 80,
    target_size: Optional[tuple[int, int]] = (640, 360),
    rgb: bool = True,
) -> SampledClip:
    """Read and sample frames reproducibly from a video file.

    Args:
        video_path: Path to the video file.
        sample_fps: Desired temporal sampling rate (frames per second).
        start_s: Optional window start in seconds.
        end_s: Optional window end in seconds.
        max_frames: Optional cap on sampled frames per clip.
        target_size: Optional ``(width, height)`` resize target.
        rgb: Convert BGR OpenCV frames to RGB when True.
    """
    cap = open_video_capture(video_path)
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0:
            fps = 25.0
        total_frames = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        if total_frames <= 0:
            # Fallback for containers missing frame count metadata
            all_frames: list[np.ndarray] = []
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                all_frames.append(frame)
            total_frames = len(all_frames)
            if total_frames == 0:
                raise ValueError(f"No readable frames in video: {video_path}")
            return sample_frame_sequence(
                frames=all_frames,
                source_fps=fps,
                sample_fps=sample_fps,
                start_s=start_s,
                end_s=end_s,
                max_frames=max_frames,
                target_size=target_size,
                already_rgb=False,
                output_rgb=rgb,
            )

        target_indices = compute_sample_indices(
            total_frames=total_frames,
            source_fps=fps,
            sample_fps=sample_fps,
            start_s=start_s,
            end_s=end_s,
            max_frames=max_frames,
        )
        if not target_indices:
            raise ValueError(f"No frames selected for sampling from {video_path}")

        target_set = set(target_indices)
        max_target = target_indices[-1]
        min_target = target_indices[0]

        frames: list[np.ndarray] = []
        timestamps: list[float] = []
        sampled_indices: list[int] = []

        idx = 0
        if min_target > 10:
            # Seek slightly earlier than min_target to keep sequential grab fast and accurate
            seek_idx = max(0, min_target - 5)
            if cap.set(cv2.CAP_PROP_POS_FRAMES, seek_idx):
                idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES) or seek_idx)

        while idx <= max_target:
            ok = cap.grab()
            if not ok:
                break
            if idx in target_set:
                ok_ret, frame = cap.retrieve()
                if not ok_ret or frame is None:
                    logger.warning("Failed to retrieve frame %d from %s", idx, video_path)
                    idx += 1
                    continue
                if target_size is not None:
                    frame = cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)
                if rgb:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
                timestamps.append(round(idx / fps, 4))
                sampled_indices.append(idx)
            idx += 1

        if not frames:
            raise ValueError(f"Failed to decode sampled frames from {video_path}")

        duration_s = round(total_frames / fps, 4)
        eff_start = timestamps[0]
        eff_end = timestamps[-1]
        return SampledClip(
            frames=frames,
            timestamps_s=timestamps,
            frame_indices=sampled_indices,
            source_fps=fps,
            duration_s=duration_s,
            start_s=eff_start,
            end_s=eff_end,
        )
    finally:
        cap.release()


def sample_frame_sequence(
    frames: Sequence[np.ndarray],
    source_fps: float = 25.0,
    sample_fps: float = 10.0,
    start_s: float = 0.0,
    end_s: Optional[float] = None,
    max_frames: Optional[int] = 80,
    target_size: Optional[tuple[int, int]] = None,
    already_rgb: bool = True,
    output_rgb: bool = True,
) -> SampledClip:
    """Reproducibly sample from an in-memory sequence of frames."""
    total_frames = len(frames)
    if total_frames == 0:
        raise ValueError("Cannot sample from an empty frame sequence.")

    fps = source_fps if source_fps > 0 else 25.0
    indices = compute_sample_indices(
        total_frames=total_frames,
        source_fps=fps,
        sample_fps=sample_fps,
        start_s=start_s,
        end_s=end_s,
        max_frames=max_frames,
    )

    out_frames: list[np.ndarray] = []
    timestamps: list[float] = []
    for idx in indices:
        frame = frames[idx]
        if target_size is not None:
            frame = cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)
        if already_rgb and not output_rgb:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        elif not already_rgb and output_rgb:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        out_frames.append(frame)
        timestamps.append(round(idx / fps, 4))

    return SampledClip(
        frames=out_frames,
        timestamps_s=timestamps,
        frame_indices=indices,
        source_fps=fps,
        duration_s=round(total_frames / fps, 4),
        start_s=timestamps[0],
        end_s=timestamps[-1],
    )

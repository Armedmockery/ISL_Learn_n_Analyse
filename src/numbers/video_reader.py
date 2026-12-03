"""Video reading and metadata inspection using OpenCV.

Handles corrupted, missing, or unreadable video files gracefully and records
extraction failures rather than crashing the pipeline.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Optional

import cv2
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class VideoMetadata:
    """Structured metadata extracted from a video file."""

    video_path: str
    readable: bool
    fps: float = 0.0
    frame_count: int = 0
    width: int = 0
    height: int = 0
    resolution: str = "0x0"
    duration_s: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


def open_video_capture(video_path: str | Path) -> cv2.VideoCapture:
    """Open an OpenCV ``VideoCapture`` and verify that it is readable."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Video path is not a file: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise IOError(f"OpenCV could not open video file: {path}")
    return cap


def inspect_video(video_path: str | Path) -> VideoMetadata:
    """Extract FPS, resolution, frame count, and duration from a video file.

    Attempts to decode at least one frame so header-only or truncated corrupt
    files are flagged as ``readable=False`` with an informative error message.
    """
    path = Path(video_path)
    if not path.exists():
        msg = f"File not found: {path}"
        logger.warning(msg)
        return VideoMetadata(video_path=str(path), readable=False, error=msg)
    if not path.is_file():
        msg = f"Path is not a file: {path}"
        logger.warning(msg)
        return VideoMetadata(video_path=str(path), readable=False, error=msg)

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        msg = f"Failed to open video stream: {path}"
        logger.warning(msg)
        return VideoMetadata(video_path=str(path), readable=False, error=msg)

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        raw_frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            msg = f"Video opened but failed to decode first frame: {path}"
            logger.warning(msg)
            return VideoMetadata(
                video_path=str(path),
                readable=False,
                fps=fps,
                frame_count=max(0, int(round(raw_frames))),
                width=width,
                height=height,
                resolution=f"{width}x{height}",
                error=msg,
            )

        if width <= 0 or height <= 0:
            height, width = first_frame.shape[:2]

        frame_count = int(round(raw_frames)) if raw_frames > 0 else 0
        if frame_count == 0:
            # Count remaining frames when container metadata omits frame_count
            counted = 1
            while cap.grab():
                counted += 1
            frame_count = counted

        duration_s = round(frame_count / fps, 4) if fps > 0 and frame_count > 0 else 0.0
        if fps <= 0:
            logger.warning("Video has non-positive FPS (%.3f): %s", fps, path)

        return VideoMetadata(
            video_path=str(path),
            readable=True,
            fps=fps,
            frame_count=frame_count,
            width=width,
            height=height,
            resolution=f"{width}x{height}",
            duration_s=duration_s,
            error=None,
        )
    except Exception as exc:
        msg = f"Unexpected error inspecting {path}: {exc}"
        logger.exception(msg)
        return VideoMetadata(video_path=str(path), readable=False, error=msg)
    finally:
        cap.release()


def inspect_video_batch(
    video_paths: Iterable[str | Path],
    failure_log_path: Optional[str | Path] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Inspect a collection of video paths and separate valid vs. failed files."""
    records = [inspect_video(p).to_dict() for p in video_paths]
    df = pd.DataFrame(records)
    if df.empty:
        failures = df.copy()
    else:
        failures = df[~df["readable"]].reset_index(drop=True)

    if failure_log_path is not None and not failures.empty:
        out = Path(failure_log_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        failures.to_csv(out, index=False)
        logger.info("Recorded %d video inspection failures to %s", len(failures), out)

    return df, failures

"""Tests for video reading, time-based sampling, feature engineering, and dataset building."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.numbers.config import NumbersCVConfig
from src.numbers.dataset_builder import SampleSource, build_numbers_dataset, plan_dataset_sources
from src.numbers.feature_extraction import (
    FRAME_FULL_DIM,
    SUMMARY_DIM,
    extract_clip_features,
    extract_single_hand_features,
    get_summary_feature_names,
)
from src.numbers.frame_sampler import sample_video_frames
from src.numbers.hand_landmarks import FrameLandmarks
from src.numbers.video_reader import inspect_video, inspect_video_batch


def _write_synthetic_video(path: Path, fps: float = 25.0, n_frames: int = 30, size: tuple[int, int] = (320, 240)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, size)
    assert writer.isOpened(), f"Could not create synthetic video at {path}"
    try:
        for i in range(n_frames):
            frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
            cv2.circle(frame, (40 + i * 3, 120), 20, (0, 255, 0), -1)
            writer.write(frame)
    finally:
        writer.release()


def _make_hand_landmarks(shift: tuple[float, float, float] = (0.0, 0.0, 0.0), scale: float = 1.0) -> np.ndarray:
    base = np.zeros((21, 3), dtype=np.float32)
    base[0] = [0.5, 0.8, 0.0]
    # Thumb
    base[1:5] = [[0.45, 0.72, 0.0], [0.40, 0.65, 0.0], [0.36, 0.58, 0.0], [0.33, 0.52, 0.0]]
    # Index, Middle, Ring, Pinky
    for f_idx, x_pos in enumerate([0.46, 0.50, 0.54, 0.58]):
        start = 5 + f_idx * 4
        base[start : start + 4] = [
            [x_pos, 0.62, 0.0],
            [x_pos, 0.52, 0.0],
            [x_pos, 0.44, 0.0],
            [x_pos, 0.36, 0.0],
        ]
    wrist = base[0:1].copy()
    scaled = (base - wrist) * scale + wrist
    return (scaled + np.array(shift, dtype=np.float32)).astype(np.float32)


class _MockDetector:
    def __init__(self, drop_every: int = 0) -> None:
        self._count = 0
        self._drop_every = drop_every

    def detect_frame(self, rgb_frame: np.ndarray, timestamp_s: float = 0.0) -> FrameLandmarks:
        self._count += 1
        if self._drop_every and (self._count % self._drop_every == 0):
            return FrameLandmarks(None, None, False, False, timestamp_s=timestamp_s)
        dx = 0.01 * self._count
        return FrameLandmarks(
            left_landmarks=None,
            right_landmarks=_make_hand_landmarks(shift=(dx, 0.0, 0.0)),
            left_present=False,
            right_present=True,
            timestamp_s=timestamp_s,
        )

    def close(self) -> None:
        pass


def test_video_reader_valid_missing_and_corrupt(tmp_path: Path):
    good = tmp_path / "good.mp4"
    corrupt = tmp_path / "corrupt.mp4"
    missing = tmp_path / "missing.mp4"

    _write_synthetic_video(good, fps=25.0, n_frames=25, size=(320, 240))
    corrupt.write_bytes(b"not a valid video stream")

    meta_good = inspect_video(good)
    assert meta_good.readable is True
    assert meta_good.fps == 25.0
    assert meta_good.frame_count == 25
    assert meta_good.resolution == "320x240"
    assert abs(meta_good.duration_s - 1.0) < 0.05

    fail_log = tmp_path / "failures.csv"
    df_all, df_fail = inspect_video_batch([good, corrupt, missing], failure_log_path=fail_log)
    assert len(df_all) == 3
    assert len(df_fail) == 2
    assert fail_log.exists()


def test_time_based_frame_sampler_consistent_across_fps(tmp_path: Path):
    vid_24 = tmp_path / "v24.mp4"
    vid_48 = tmp_path / "v48.mp4"
    _write_synthetic_video(vid_24, fps=24.0, n_frames=48)  # 2.0s
    _write_synthetic_video(vid_48, fps=48.0, n_frames=96)  # 2.0s

    c24 = sample_video_frames(vid_24, sample_fps=5.0, target_size=(160, 120))
    c48 = sample_video_frames(vid_48, sample_fps=5.0, target_size=(160, 120))
    assert len(c24.frames) == len(c48.frames) == 10
    assert c24.frames[0].shape == (120, 160, 3)


def test_feature_extraction_normalization_and_missing_hands():
    h1 = _make_hand_landmarks(shift=(0.0, 0.0, 0.0), scale=1.0)
    h2 = _make_hand_landmarks(shift=(0.2, -0.15, 0.05), scale=2.2)

    f1, s1 = extract_single_hand_features(h1)
    f2, s2 = extract_single_hand_features(h2)
    assert s1 > 0 and s2 > 0
    np.testing.assert_allclose(f1, f2, atol=1e-4)

    # Missing hand produces NaN rather than valid zero vector
    f_none, s_none = extract_single_hand_features(None)
    assert s_none == 0.0
    assert np.all(np.isnan(f_none))

    # Clip sequence with 1 missing frame
    T = 5
    left = np.full((T, 21, 3), np.nan, dtype=np.float32)
    right = np.stack([_make_hand_landmarks(shift=(0.02 * i, 0.0, 0.0)) for i in range(T)], axis=0)
    right[2] = np.nan
    l_mask = np.zeros(T, dtype=bool)
    r_mask = np.array([True, True, False, True, True], dtype=bool)
    ts = np.linspace(0.0, 0.4, T, dtype=np.float32)

    clip = extract_clip_features(left, right, l_mask, r_mask, ts)
    assert clip.frame_features.shape == (T, FRAME_FULL_DIM)
    assert clip.summary_vector.shape == (SUMMARY_DIM,)
    assert len(get_summary_feature_names()) == SUMMARY_DIM
    assert clip.num_valid_frames == 4
    assert clip.dtw_sequence.shape[0] == 4


def test_dataset_builder_pipeline_and_deduplication(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    _write_synthetic_video(raw_dir / "Numbers" / "1_One.mp4", fps=25.0, n_frames=25)
    _write_synthetic_video(raw_dir / "Numbers" / "2_Two.mp4", fps=25.0, n_frames=25)

    sources = [
        SampleSource("ISL_1__full", "ISL_1", "1_One.mp4", "Numbers/1_One.mp4", "1", "1_One", "single_video"),
        SampleSource("ISL_1__full", "ISL_1", "1_One.mp4", "Numbers/1_One.mp4", "1", "1_One", "single_video"),  # dup
        SampleSource("ISL_2__full", "ISL_2", "2_Two.mp4", "Numbers/2_Two.mp4", "2", "2_Two", "single_video"),
        SampleSource("ISL_BAD__full", "ISL_BAD", "bad.mp4", "Numbers/bad.mp4", "3", "3_Three", "single_video"),
    ]

    cfg = NumbersCVConfig(
        data_root=raw_dir,
        processed_dir=tmp_path / "processed",
        models_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
        sample_fps=5.0,
    )
    summary = build_numbers_dataset(config=cfg, detector=_MockDetector(), sources=sources)
    assert summary["extracted_samples"] == 2
    assert summary["failed_samples"] == 1

    df_feat = pd.read_csv(cfg.processed_dir / "numbers_features.csv")
    assert len(df_feat) == 2
    df_fail = pd.read_csv(cfg.processed_dir / "extraction_failures.csv")
    assert len(df_fail) == 1
    assert (cfg.processed_dir / "numbers_sequences.npz").exists()


def test_plan_dataset_sources_reads_member1_manifests():
    planned = plan_dataset_sources(label_mode="canonical14")
    labels = {s.sign_label for s in planned}
    assert {"0", "1", "2", "9", "Hundred", "Thousand"}.issubset(labels)

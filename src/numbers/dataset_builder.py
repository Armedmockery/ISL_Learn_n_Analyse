"""Build labelled feature and sequence datasets from ISL Numbers videos.

Combines Member 1's metadata manifests (``numbers_manifest.csv``,
``dataset_manifest.csv``, ``active_windows.csv``, ``number_segments.csv``)
with the CV pipeline to produce deduplicated, reproducible feature datasets
under ``data/processed/numbers/`` without modifying original metadata CSVs.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.numbers.composition_rules import ALIASES, SIGN_CLASSES
from src.numbers.config import (
    ACTIVE_WINDOWS_PATH,
    DATASET_MANIFEST_PATH,
    NUMBER_SEGMENTS_PATH,
    NUMBERS_MANIFEST_PATH,
    NumbersCVConfig,
    configure_logging,
)
from src.numbers.feature_extraction import (
    extract_clip_features,
    get_summary_feature_names,
)
from src.numbers.frame_sampler import (
    load_active_windows,
    load_number_segments,
    sample_video_frames,
)
from src.numbers.hand_landmarks import (
    HandLandmarkDetector,
    LandmarkDetectorProtocol,
    extract_landmarks_from_clip,
)
from src.numbers.video_reader import inspect_video

logger = logging.getLogger(__name__)

# Single-video mappings to canonical 14 SIGN_CLASSES (excluding multi-sign compounds like 30, 500, 2000, 1 Lakh)
SINGLE_VIDEO_TO_CANONICAL: dict[str, str] = {
    "1_One.mp4": "1",
    "2_Two.mp4": "2",
    "3_Three.mp4": "3",
    "4_Four.mp4": "4",
    "5_Five.mp4": "5",
    "6_Six.mp4": "6",
    "7_Seven.mp4": "7",
    "8_Eight.mp4": "8",
    "9_Nine.mp4": "9",
    "100_Hundred.mp4": "Hundred",
    "1000_Thousand.mp4": "Thousand",
    "Zero.mp4": "0",
}


@dataclass
class SampleSource:
    """One video or time-bounded segment scheduled for feature extraction."""

    sample_id: str
    video_id: str
    file_name: str
    rel_path: str
    sign_label: str
    raw_label: str
    source_type: str  # "single_video", "zero_video", "segment", "custom"
    start_s: float = 0.0
    end_s: Optional[float] = None


def canonicalize_sign_label(raw_token: str) -> str:
    """Normalize aliases (e.g. 'Zero' -> '0', 'One' -> '1') to canonical token."""
    token = str(raw_token).strip()
    return ALIASES.get(token, token)


def plan_dataset_sources(
    label_mode: str = "canonical14",
    use_active_windows: bool = True,
    numbers_manifest_path: str | Path = NUMBERS_MANIFEST_PATH,
    dataset_manifest_path: str | Path = DATASET_MANIFEST_PATH,
    active_windows_path: str | Path = ACTIVE_WINDOWS_PATH,
    segments_path: str | Path = NUMBER_SEGMENTS_PATH,
) -> list[SampleSource]:
    """Build a deduplicated list of clips/segments to extract from manifests.

    Modes:
    - ``canonical14``: Maps standalone 1–9, 100 (Hundred), 1000 (Thousand),
      ``Z/Zero.mp4`` (0), and valid ``number_segments.csv`` tokens into the
      14 ``SIGN_CLASSES``. Multi-sign standalone clips (e.g. 30, 500, 1 Lakh)
      are only included via their segmented tokens in ``number_segments.csv``.
    - ``all_single``: Includes all 32 ``single_number_sign`` clips + ``Zero.mp4``
      + valid segments, keeping each clip's own label when not in ``SIGN_CLASSES``.
    """
    if label_mode not in {"canonical14", "all_single"}:
        raise ValueError(f"Unsupported label_mode: {label_mode}")

    nums_df = pd.read_csv(numbers_manifest_path)
    windows = load_active_windows(active_windows_path) if use_active_windows else {}
    sources: dict[str, SampleSource] = {}

    # 1. Single-number videos from numbers_manifest.csv
    single_df = nums_df[nums_df["number_role"] == "single_number_sign"]
    for row in single_df.itertuples(index=False):
        fname = str(row.file_name)
        canonical = SINGLE_VIDEO_TO_CANONICAL.get(fname)
        if label_mode == "canonical14" and canonical is None:
            continue
        label = canonical if canonical is not None else str(row.number_word).strip()
        win_start, win_end = windows.get(str(row.item_id), (0.0, None))
        sample_id = f"{row.item_id}__full"
        sources[sample_id] = SampleSource(
            sample_id=sample_id,
            video_id=str(row.item_id),
            file_name=fname,
            rel_path=str(row.rel_path),
            sign_label=label,
            raw_label=str(row.label_original),
            source_type="single_video",
            start_s=float(win_start),
            end_s=float(win_end) if win_end is not None else None,
        )

    # 2. Z/Zero.mp4 from dataset_manifest.csv (per Member 1 findings, '0' lives in Z/)
    ds_path = Path(dataset_manifest_path)
    if ds_path.exists():
        ds_df = pd.read_csv(ds_path)
        zero_rows = ds_df[ds_df["file_name"].astype(str).str.lower() == "zero.mp4"]
        for row in zero_rows.itertuples(index=False):
            win_start, win_end = windows.get(str(row.item_id), (0.0, None))
            sample_id = f"{row.item_id}__zero"
            sources[sample_id] = SampleSource(
                sample_id=sample_id,
                video_id=str(row.item_id),
                file_name=str(row.file_name),
                rel_path=str(row.rel_path),
                sign_label="0",
                raw_label=str(row.label_original),
                source_type="zero_video",
                start_s=float(win_start),
                end_s=float(win_end) if win_end is not None else None,
            )

    # 3. Multi-sign annotated segments from number_segments.csv
    seg_df = load_number_segments(segments_path)
    if not seg_df.empty:
        file_lookup = {
            str(r.file_name): (str(r.item_id), str(r.rel_path))
            for r in nums_df.itertuples(index=False)
        }
        for idx, row in enumerate(seg_df.itertuples(index=False)):
            fname = str(row.file_name)
            if fname not in file_lookup:
                logger.warning("Segment references unknown file_name: %s", fname)
                continue
            token = canonicalize_sign_label(str(row.token))
            if label_mode == "canonical14" and token not in SIGN_CLASSES:
                logger.info("Skipping segment token %r not in SIGN_CLASSES", token)
                continue
            item_id, rel_path = file_lookup[fname]
            start_s = float(row.start_s)
            end_s = float(row.end_s)
            sample_id = f"{item_id}__seg_{token}_{start_s:.2f}_{end_s:.2f}"
            if sample_id in sources:
                sample_id = f"{sample_id}_{idx}"
            sources[sample_id] = SampleSource(
                sample_id=sample_id,
                video_id=item_id,
                file_name=fname,
                rel_path=rel_path,
                sign_label=token,
                raw_label=str(row.token),
                source_type="segment",
                start_s=start_s,
                end_s=end_s,
            )

    return sorted(sources.values(), key=lambda s: s.sample_id)


def build_numbers_dataset(
    config: Optional[NumbersCVConfig] = None,
    label_mode: str = "canonical14",
    detector: Optional[LandmarkDetectorProtocol] = None,
    sources: Optional[list[SampleSource]] = None,
    auto_download_landmarker: bool = False,
) -> dict:
    """Run the CV pipeline across scheduled video clips and save processed datasets.

    Writes:
    - ``numbers_features.csv``: Metadata + 452 summary features per sample.
    - ``numbers_sequences.npz``: Per-frame sequence arrays for temporal/DTW models.
    - ``extraction_failures.csv``: Missing, corrupt, or low-detection failures.
    - ``dataset_summary.json``: Counts, parameters, and class distribution.
    """
    cfg = config or NumbersCVConfig()
    cfg.ensure_output_dirs()

    planned = (
        sources
        if sources is not None
        else plan_dataset_sources(
            label_mode=label_mode,
            use_active_windows=cfg.use_active_windows,
        )
    )

    own_detector = detector is None
    if own_detector:
        detector = HandLandmarkDetector(
            max_num_hands=cfg.max_num_hands,
            min_detection_confidence=cfg.min_detection_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
            model_path=cfg.hand_landmarker_model_path,
            auto_download_model=auto_download_landmarker,
        )

    feature_names = get_summary_feature_names()
    rows: list[dict] = []
    failures: list[dict] = []
    dtw_sequences: dict[str, np.ndarray] = {}
    frame_sequences: dict[str, np.ndarray] = {}
    seen_ids: set[str] = set()

    try:
        for src in planned:
            if src.sample_id in seen_ids:
                logger.warning("Skipping duplicate sample_id: %s", src.sample_id)
                continue
            seen_ids.add(src.sample_id)

            video_path = cfg.data_root / src.rel_path
            meta = inspect_video(video_path)
            if not meta.readable:
                failures.append(
                    {
                        "sample_id": src.sample_id,
                        "video_id": src.video_id,
                        "file_name": src.file_name,
                        "rel_path": src.rel_path,
                        "sign_label": src.sign_label,
                        "stage": "video_read",
                        "reason": meta.error or "Unreadable video",
                    }
                )
                continue

            try:
                sampled = sample_video_frames(
                    video_path=video_path,
                    sample_fps=cfg.sample_fps,
                    start_s=src.start_s,
                    end_s=src.end_s,
                    max_frames=cfg.max_frames_per_clip,
                    target_size=cfg.target_frame_size,
                    rgb=True,
                )
                lm_seq = extract_landmarks_from_clip(sampled, detector=detector)
                clip_feats = extract_clip_features(
                    left_seq=lm_seq.left,
                    right_seq=lm_seq.right,
                    left_mask=lm_seq.left_mask,
                    right_mask=lm_seq.right_mask,
                    timestamps_s=lm_seq.timestamps_s,
                )
            except Exception as exc:
                logger.exception("Extraction failed for %s: %s", src.sample_id, exc)
                failures.append(
                    {
                        "sample_id": src.sample_id,
                        "video_id": src.video_id,
                        "file_name": src.file_name,
                        "rel_path": src.rel_path,
                        "sign_label": src.sign_label,
                        "stage": "landmark_extraction",
                        "reason": str(exc),
                    }
                )
                continue

            if clip_feats.num_valid_frames == 0 or clip_feats.valid_frame_ratio < cfg.min_valid_frame_ratio:
                failures.append(
                    {
                        "sample_id": src.sample_id,
                        "video_id": src.video_id,
                        "file_name": src.file_name,
                        "rel_path": src.rel_path,
                        "sign_label": src.sign_label,
                        "stage": "hand_detection_quality",
                        "reason": (
                            f"Insufficient hand detections: {clip_feats.num_valid_frames}/"
                            f"{clip_feats.num_frames} valid frames "
                            f"(ratio={clip_feats.valid_frame_ratio:.2f} < {cfg.min_valid_frame_ratio:.2f})"
                        ),
                    }
                )
                continue

            record = {
                "sample_id": src.sample_id,
                "video_id": src.video_id,
                "file_name": src.file_name,
                "rel_path": src.rel_path,
                "sign_label": src.sign_label,
                "raw_label": src.raw_label,
                "source_type": src.source_type,
                "fps": meta.fps,
                "resolution": meta.resolution,
                "duration_s": meta.duration_s,
                "window_start_s": sampled.start_s,
                "window_end_s": sampled.end_s,
                "num_sampled_frames": clip_feats.num_frames,
                "num_valid_frames": clip_feats.num_valid_frames,
                "valid_frame_ratio": round(clip_feats.valid_frame_ratio, 4),
                "left_detection_rate": round(clip_feats.left_detection_rate, 4),
                "right_detection_rate": round(clip_feats.right_detection_rate, 4),
            }
            for col_name, val in zip(feature_names, clip_feats.summary_vector.tolist()):
                record[col_name] = val
            rows.append(record)

            dtw_sequences[src.sample_id] = clip_feats.dtw_sequence
            frame_sequences[src.sample_id] = clip_feats.frame_features
    finally:
        if own_detector and detector is not None:
            detector.close()

    features_path = cfg.processed_dir / "numbers_features.csv"
    failures_path = cfg.processed_dir / "extraction_failures.csv"
    sequences_path = cfg.processed_dir / "numbers_sequences.npz"
    summary_path = cfg.processed_dir / "dataset_summary.json"

    df_features = pd.DataFrame(rows)
    if not df_features.empty:
        df_features = df_features.drop_duplicates(subset=["sample_id"]).reset_index(drop=True)
    df_features.to_csv(features_path, index=False)

    df_failures = pd.DataFrame(
        failures,
        columns=["sample_id", "video_id", "file_name", "rel_path", "sign_label", "stage", "reason"],
    )
    df_failures.to_csv(failures_path, index=False)

    if rows:
        np.savez_compressed(
            sequences_path,
            sample_ids=np.array([r["sample_id"] for r in rows]),
            video_ids=np.array([r["video_id"] for r in rows]),
            labels=np.array([r["sign_label"] for r in rows]),
            **{f"dtw__{k}": v for k, v in dtw_sequences.items()},
            **{f"frame__{k}": v for k, v in frame_sequences.items()},
        )

    class_counts = (
        df_features["sign_label"].value_counts().sort_index().to_dict()
        if not df_features.empty
        else {}
    )
    summary = {
        "label_mode": label_mode,
        "data_root": str(cfg.data_root),
        "data_root_exists": cfg.data_root.exists(),
        "planned_samples": len(planned),
        "extracted_samples": int(len(df_features)),
        "failed_samples": int(len(df_failures)),
        "unique_videos": int(df_features["video_id"].nunique()) if not df_features.empty else 0,
        "class_counts": class_counts,
        "sample_fps": cfg.sample_fps,
        "random_state": cfg.random_state,
        "outputs": {
            "features_csv": str(features_path),
            "sequences_npz": str(sequences_path) if rows else None,
            "failures_csv": str(failures_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Dataset build complete: %d extracted, %d failed (data_root=%s)",
        summary["extracted_samples"],
        summary["failed_samples"],
        cfg.data_root,
    )
    return summary


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Build labelled Numbers CV feature dataset.")
    parser.add_argument("--data-root", type=str, default=None, help="Path to ISL_Dataset root.")
    parser.add_argument(
        "--label-mode",
        choices=["canonical14", "all_single"],
        default="canonical14",
        help="Target label set mapping.",
    )
    parser.add_argument("--sample-fps", type=float, default=10.0, help="Sampling rate in FPS.")
    parser.add_argument("--no-active-windows", action="store_true", help="Disable active_windows trimming.")
    parser.add_argument(
        "--download-landmarker",
        action="store_true",
        help="Download MediaPipe hand_landmarker.task if missing.",
    )
    args = parser.parse_args()

    cfg = NumbersCVConfig(
        data_root=NumbersCVConfig().data_root if args.data_root is None else Path(args.data_root).expanduser().resolve(),
        sample_fps=args.sample_fps,
        use_active_windows=not args.no_active_windows,
    )
    summary = build_numbers_dataset(
        config=cfg,
        label_mode=args.label_mode,
        auto_download_landmarker=args.download_landmarker,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

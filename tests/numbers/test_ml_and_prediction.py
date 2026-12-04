"""Tests for ML training, video-level evaluation, sequence recognition, prediction, and webcam errors."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.numbers.config import NumbersCVConfig
from src.numbers.evaluate_model import evaluate_models
from src.numbers.feature_extraction import DTW_FRAME_DIM, SUMMARY_DIM, get_summary_feature_names
from src.numbers.predict import NumberSequenceRecognizer, predict_sign
from src.numbers.sequence_recognition import SignSequenceTracker, dtw_distance
from src.numbers.train_model import check_video_split_feasibility, make_video_splits, train_baseline_models
from src.numbers.webcam_demo import run_webcam_demo


def _write_synthetic_feature_dataset(
    processed_dir: Path,
    videos_per_class: int = 4,
    classes: tuple[str, ...] = ("1", "2", "Thousand"),
) -> tuple[Path, Path]:
    processed_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    feat_names = get_summary_feature_names()
    rows = []
    dtw_map = {}

    for c_idx, cls in enumerate(classes):
        for v_idx in range(videos_per_class):
            vid = f"VID_{cls}_{v_idx}"
            sid = f"{vid}__full"
            vec = rng.normal(loc=c_idx * 4.0, scale=0.35, size=SUMMARY_DIM).astype(np.float32)
            # Leave left-hand columns NaN to also test SimpleImputer(keep_empty_features=True)
            vec[0:78] = np.nan
            row = {
                "sample_id": sid,
                "video_id": vid,
                "file_name": f"{vid}.mp4",
                "rel_path": f"Numbers/{vid}.mp4",
                "sign_label": cls,
                "raw_label": cls,
                "source_type": "synthetic",
                "fps": 25.0,
                "resolution": "1920x1080",
                "duration_s": 3.0,
                "window_start_s": 0.5,
                "window_end_s": 2.5,
                "num_sampled_frames": 20,
                "num_valid_frames": 18,
                "valid_frame_ratio": 0.9,
                "left_detection_rate": 0.0,
                "right_detection_rate": 0.9,
            }
            for col, val in zip(feat_names, vec.tolist()):
                row[col] = val
            rows.append(row)

            seq = rng.normal(loc=c_idx * 3.0, scale=0.25, size=(12, DTW_FRAME_DIM)).astype(np.float32)
            dtw_map[f"dtw__{sid}"] = seq

    feat_csv = processed_dir / "numbers_features.csv"
    seq_npz = processed_dir / "numbers_sequences.npz"
    pd.DataFrame(rows).to_csv(feat_csv, index=False)
    np.savez_compressed(seq_npz, **dtw_map)
    return feat_csv, seq_npz


def test_single_video_per_class_is_reported_honestly(tmp_path: Path):
    cfg = NumbersCVConfig(
        processed_dir=tmp_path / "processed",
        models_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
    )
    feat_csv, seq_npz = _write_synthetic_feature_dataset(cfg.processed_dir, videos_per_class=1)
    res = train_baseline_models(config=cfg, features_csv=feat_csv, sequences_npz=seq_npz)
    assert res["status"] == "insufficient_data_for_split"
    assert res["feasibility"]["feasible_train_test"] is False


def test_video_level_training_evaluation_and_prediction(tmp_path: Path):
    cfg = NumbersCVConfig(
        processed_dir=tmp_path / "processed",
        models_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
        confidence_threshold=0.4,
    )
    feat_csv, seq_npz = _write_synthetic_feature_dataset(cfg.processed_dir, videos_per_class=5)

    df = pd.read_csv(feat_csv)
    feas = check_video_split_feasibility(df["sign_label"].to_numpy(), df["video_id"].to_numpy())
    assert feas["feasible_train_val_test"] is True

    splits = make_video_splits(
        df[get_summary_feature_names()].to_numpy(),
        df["sign_label"].to_numpy(),
        df["video_id"].to_numpy(),
    )
    assert set(df.iloc[splits["train"]]["video_id"]).isdisjoint(set(df.iloc[splits["test"]]["video_id"]))

    train_res = train_baseline_models(config=cfg, features_csv=feat_csv, sequences_npz=seq_npz)
    assert train_res["status"] == "trained"
    assert (cfg.models_dir / "knn_pipeline.joblib").exists()
    assert (cfg.models_dir / "random_forest_pipeline.joblib").exists()
    assert (cfg.models_dir / "dtw_model.joblib").exists()
    assert (cfg.models_dir / "best_model.joblib").exists()

    eval_res = evaluate_models(config=cfg, features_csv=feat_csv, sequences_npz=seq_npz)
    assert eval_res["status"] == "evaluated"
    assert (cfg.reports_dir / "model_comparison.csv").exists()
    assert (cfg.reports_dir / "classification_report.txt").exists()
    assert (cfg.reports_dir / "confusion_matrix_knn.png").exists()
    assert (cfg.reports_dir / "confusion_matrix_random_forest.png").exists()
    assert (cfg.reports_dir / "confusion_matrix_dtw.png").exists()

    # Predict single sign via predict_sign()
    sample_vec = df[get_summary_feature_names()].iloc[0].to_numpy(dtype=np.float32)
    pred = predict_sign(sample_vec, config=cfg)
    assert pred["status"] == "success"
    assert pred["predicted_sign"] in {"1", "2", "Thousand"}
    assert pred["composed_number"] is None  # never compose incomplete single sign

    # Predict with DTW model
    npz = np.load(seq_npz)
    dtw_pred = predict_sign(npz[f"dtw__{df['sample_id'].iloc[0]}"], config=cfg, prefer_dtw=True)
    assert dtw_pred["status"] == "success"


def test_sequence_tracker_and_dtw_distance():
    a = np.zeros((10, 4), dtype=np.float32)
    b = np.zeros((12, 4), dtype=np.float32)
    assert dtw_distance(a, b) == 0.0

    tracker = SignSequenceTracker(confidence_threshold=0.6, stable_count=2, idle_pause_seconds=0.8)
    # Incomplete sequence must NOT compose
    s1 = tracker.update("1", 0.9, timestamp_s=0.1, hand_present=True)
    assert s1.composed_number is None
    s2 = tracker.update("1", 0.9, timestamp_s=0.2, hand_present=True)
    assert s2.token_added == "1"
    assert s2.composed_number is None

    # Transition then next token
    tracker.update(None, 0.2, timestamp_s=0.3, hand_present=False)
    tracker.update("0", 0.95, timestamp_s=0.4, hand_present=True)
    tracker.update("0", 0.95, timestamp_s=0.5, hand_present=True)
    tracker.update(None, 0.1, timestamp_s=0.6, hand_present=False)
    tracker.update("Thousand", 0.92, timestamp_s=0.7, hand_present=True)
    tracker.update("Thousand", 0.92, timestamp_s=0.8, hand_present=True)

    # Sustained idle gap triggers completion & composition: ['1', '0', 'Thousand'] -> 10000
    tracker.update(None, 0.0, timestamp_s=1.0, hand_present=False)
    done = tracker.update(None, 0.0, timestamp_s=2.0, hand_present=False)
    assert done.sequence_complete is True
    assert done.recognized_sequence == ["1", "0", "Thousand"]
    assert done.composed_number == 10000


def test_missing_model_and_missing_webcam_handling(tmp_path: Path):
    cfg = NumbersCVConfig(models_dir=tmp_path / "no_models")
    rec = NumberSequenceRecognizer(config=cfg)
    out = rec.predict(np.zeros(SUMMARY_DIM, dtype=np.float32))
    assert out["status"] == "model_missing"

    cam_res = run_webcam_demo(camera_index=99, model_path=tmp_path / "missing.joblib")
    assert cam_res["status"] == "model_missing"

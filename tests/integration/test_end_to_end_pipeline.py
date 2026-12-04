"""End-to-end integration tests connecting Member 1, 2, 3, and 4 modules."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from src.analytics import (
    audit_composition_tests,
    compute_learning_analytics,
    load_dataset_explorer_summary,
    load_model_evaluation_summary,
    load_numbers_dataset_summary,
)
from src.analytics.charts import (
    build_accuracy_trend_chart,
    build_active_ratio_chart,
    build_canonical_coverage_chart,
    build_collection_bar_chart,
    build_composition_audit_chart,
    build_confusion_heatmap,
    build_duration_summary_chart,
    build_fps_chart,
    build_learning_activity_chart,
    build_letter_distribution_chart,
    build_model_comparison_chart,
    build_numbers_roles_chart,
    build_per_class_f1_chart,
    build_quality_flags_chart,
    build_quiz_mode_chart,
    build_resolution_chart,
    build_tag_types_chart,
    build_top_signs_chart,
)
from src.analytics.model_metrics import extract_per_class_metrics
from src.app.components.event_logger import load_learning_events, log_learning_event
from src.numbers import compose, predict_sign
from src.numbers.config import NumbersCVConfig, PROJECT_ROOT
from src.numbers.evaluate_model import evaluate_models
from src.numbers.feature_extraction import DTW_FRAME_DIM, SUMMARY_DIM, get_summary_feature_names
from src.numbers.train_model import train_baseline_models


def _create_synthetic_cv_bundle(base_dir: Path) -> NumbersCVConfig:
    cfg = NumbersCVConfig(
        processed_dir=base_dir / "processed",
        models_dir=base_dir / "models",
        reports_dir=base_dir / "reports",
        confidence_threshold=0.4,
    )
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    feat_names = get_summary_feature_names()
    classes = ("1", "0", "Thousand")
    rows = []
    dtw_map = {}

    for c_idx, cls in enumerate(classes):
        for v_idx in range(4):
            vid = f"INT_{cls}_{v_idx}"
            sid = f"{vid}__full"
            vec = rng.normal(loc=c_idx * 4.0, scale=0.25, size=SUMMARY_DIM).astype(np.float32)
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
                "window_start_s": 0.4,
                "window_end_s": 2.4,
                "num_sampled_frames": 20,
                "num_valid_frames": 20,
                "valid_frame_ratio": 1.0,
                "left_detection_rate": 0.0,
                "right_detection_rate": 1.0,
            }
            for col, val in zip(feat_names, vec.tolist()):
                row[col] = val
            rows.append(row)
            dtw_map[f"dtw__{sid}"] = rng.normal(
                loc=c_idx * 3.0, scale=0.2, size=(10, DTW_FRAME_DIM)
            ).astype(np.float32)

    pd.DataFrame(rows).to_csv(cfg.processed_dir / "numbers_features.csv", index=False)
    np.savez_compressed(cfg.processed_dir / "numbers_sequences.npz", **dtw_map)
    return cfg


def test_cross_module_data_ml_composition_and_analytics(tmp_path: Path):
    # 1. Member 1 EDA & Composition verification + Plotly chart builders
    eda = load_dataset_explorer_summary()
    assert eda.status == "ready"
    assert len(build_collection_bar_chart(eda.videos_per_collection).data) > 0
    assert len(build_letter_distribution_chart(eda.videos_per_letter).data) > 0
    assert len(build_duration_summary_chart(eda.duration_by_collection).data) > 0
    assert len(build_fps_chart(eda.fps_counts).data) > 0
    assert len(build_resolution_chart(eda.resolution_counts).data) > 0
    assert len(build_quality_flags_chart(eda.quality_flags).data) > 0
    assert len(build_tag_types_chart(eda.tag_types).data) > 0

    comp_audit = audit_composition_tests()
    assert comp_audit.exact_match_rate == 100.0
    assert len(build_composition_audit_chart(comp_audit.error_breakdown).data) > 0

    # 2. Member 2 train -> evaluate -> predict -> compose
    cfg = _create_synthetic_cv_bundle(tmp_path)
    train_res = train_baseline_models(config=cfg)
    assert train_res["status"] == "trained"
    eval_res = evaluate_models(config=cfg)
    assert eval_res["status"] == "evaluated"

    # Member 4 analytics loaders & charts consume Member 2 outputs
    model_summary = load_model_evaluation_summary(
        models_dir=cfg.models_dir,
        reports_dir=cfg.reports_dir,
    )
    assert model_summary.status == "evaluated"
    assert not model_summary.model_comparison.empty
    assert len(build_model_comparison_chart(model_summary.model_comparison).data) > 0

    per_cls = extract_per_class_metrics(model_summary.evaluation_summary, "random_forest")
    assert len(build_per_class_f1_chart(per_cls).data) > 0
    cm = model_summary.evaluation_summary["details"]["random_forest"]["confusion_matrix"]
    assert len(build_confusion_heatmap(cm, per_cls["sign_class"].tolist(), "random_forest").data) > 0

    num_summary = load_numbers_dataset_summary(processed_dir=cfg.processed_dir)
    assert num_summary.extraction_status == "ready"
    assert not num_summary.extracted_features_meta.empty
    assert len(build_numbers_roles_chart(num_summary.role_counts).data) > 0
    assert len(build_canonical_coverage_chart(num_summary.canonical_coverage).data) > 0
    assert len(build_active_ratio_chart(num_summary.active_windows_numbers).data) > 0

    # Predict a single feature vector via Member 2 public API
    feat_df = pd.read_csv(cfg.processed_dir / "numbers_features.csv")
    vec = feat_df[get_summary_feature_names()].iloc[0].to_numpy(dtype=np.float32)
    pred = predict_sign(vec, config=cfg)
    assert pred["status"] == "success"
    assert pred["predicted_sign"] in {"1", "0", "Thousand"}

    # 3. Member 3 event logger -> Member 4 learning analytics & charts
    events_path = tmp_path / "learning_events.csv"
    assert log_learning_event(
        enabled=True,
        session_id="int_sess_1",
        event_type="quiz",
        question_type="webcam_challenge",
        expected_answer="1",
        learner_answer="Yes",
        model_prediction=pred["predicted_sign"] or "",
        model_confidence=pred["confidence"],
        model_status=pred["status"],
        is_correct=(pred["predicted_sign"] == "1"),
        attempt_number=1,
        events_path=events_path,
    )
    assert log_learning_event(
        enabled=True,
        session_id="int_sess_1",
        event_type="composition",
        question_type="number_builder",
        expected_answer="10000",
        learner_answer="1,0,Thousand",
        model_prediction=str(compose(["1", "0", "Thousand"])),
        is_correct=True,
        attempt_number=2,
        events_path=events_path,
    )

    loaded_events = load_learning_events(events_path)
    la_summary = compute_learning_analytics(loaded_events)
    assert la_summary.total_events == 2
    assert la_summary.unique_sessions == 1
    assert la_summary.quiz_attempts == 1
    assert la_summary.composition_attempts == 1
    assert la_summary.retry_events == 1
    assert len(build_learning_activity_chart(la_summary.events_by_type).data) > 0
    assert len(build_quiz_mode_chart(la_summary.quiz_by_mode).data) > 0
    assert len(build_accuracy_trend_chart(la_summary.accuracy_trend).data) > 0
    assert len(build_top_signs_chart(la_summary.top_practiced_signs).data) > 0


def test_streamlit_pages_syntax_and_imports():
    app_dir = PROJECT_ROOT / "src" / "app"
    pages = [
        app_dir / "Home.py",
        app_dir / "pages" / "1_Learn.py",
        app_dir / "pages" / "2_Practice.py",
        app_dir / "pages" / "3_Build_Number.py",
        app_dir / "pages" / "4_Quiz.py",
        app_dir / "pages" / "5_Progress.py",
        app_dir / "pages" / "6_Dashboard.py",
    ]
    for page_path in pages:
        assert page_path.is_file(), f"Missing Streamlit page: {page_path}"
        source = page_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(page_path))
        assert len(tree.body) > 0
        compile(tree, str(page_path), "exec")

"""Tests for model evaluation loaders and number composition audit."""

import json
from pathlib import Path

import pandas as pd

from src.analytics import parse_expected_number
from src.analytics.composition_metrics import audit_composition_tests, classify_composition_error
from src.analytics.model_metrics import (
    extract_confusion_pairs,
    extract_per_class_metrics,
    load_model_evaluation_summary,
)


def test_composition_audit_passes_all_verified_cases():
    audit = audit_composition_tests()
    assert audit.status == "ready"
    assert audit.total_cases == 9
    assert audit.exact_matches == 9
    assert audit.exact_match_rate == 100.0
    assert audit.video_verified_cases == 6


def test_classify_composition_error_categories():
    assert classify_composition_error([], 10, None, None) == "empty_sequence"
    assert classify_composition_error(["1", "000"], 1000, None, "Unknown sign: 000") == "unknown_token"
    assert classify_composition_error(["1", "0"], 100, 10, None) == "value_mismatch"
    assert classify_composition_error(["1", "0"], 10, 10, None) == "exact_match"


def test_parse_expected_number_supports_plain_and_indian_commas():
    assert parse_expected_number("345200") == 345200
    assert parse_expected_number("  3,45,200 ") == 345200
    assert parse_expected_number("1,00,00,000") == 10000000
    assert parse_expected_number("10,000") == 10000
    assert parse_expected_number("345,200") == 345200
    assert parse_expected_number("0") == 0
    assert parse_expected_number("") is None
    assert parse_expected_number("   ") is None
    assert parse_expected_number(None) is None
    assert parse_expected_number("12,34") is None
    assert parse_expected_number(",100") is None
    assert parse_expected_number("100,") is None
    assert parse_expected_number("1,,000") is None
    assert parse_expected_number("-500") is None
    assert parse_expected_number("abc") is None


def test_model_evaluation_handles_missing_and_skipped_states(tmp_path: Path):
    empty_res = load_model_evaluation_summary(
        models_dir=tmp_path / "m_missing",
        reports_dir=tmp_path / "r_missing",
    )
    assert empty_res.status == "not_trained"

    mdir = tmp_path / "models"
    rdir = tmp_path / "reports"
    mdir.mkdir()
    rdir.mkdir()
    (mdir / "model_metadata.json").write_text(
        json.dumps({"status": "trained", "evaluation_status": "prototype_only_insufficient_videos"}),
        encoding="utf-8",
    )
    (rdir / "evaluation_summary.json").write_text(
        json.dumps({"status": "evaluation_skipped_insufficient_videos", "reason": "Only 1 video per class."}),
        encoding="utf-8",
    )
    proto_res = load_model_evaluation_summary(models_dir=mdir, reports_dir=rdir)
    assert proto_res.status == "prototype_only"
    assert "1 video" in proto_res.status_message


def test_model_evaluation_parses_evaluated_summary_and_confusion_pairs(tmp_path: Path):
    mdir = tmp_path / "models"
    rdir = tmp_path / "reports"
    mdir.mkdir()
    rdir.mkdir()

    (mdir / "model_metadata.json").write_text(
        json.dumps(
            {
                "status": "trained",
                "evaluation_status": "split_ready",
                "class_labels": ["1", "2"],
                "best_tabular_model": "random_forest",
            }
        ),
        encoding="utf-8",
    )
    (mdir / "split_indices.json").write_text(
        json.dumps({"train_sample_ids": ["a", "b"], "val_sample_ids": ["c"], "test_sample_ids": ["d", "e"]}),
        encoding="utf-8",
    )
    pd.DataFrame(
        [{"model": "random_forest", "accuracy": 0.75, "macro_precision": 0.8, "macro_recall": 0.75, "macro_f1": 0.74, "weighted_f1": 0.74, "n_test_samples": 4}]
    ).to_csv(rdir / "model_comparison.csv", index=False)

    eval_payload = {
        "status": "evaluated",
        "n_test_videos": 2,
        "n_test_samples": 4,
        "details": {
            "random_forest": {
                "per_class": {
                    "1": {"precision": 1.0, "recall": 0.5, "f1-score": 0.67, "support": 2},
                    "2": {"precision": 0.67, "recall": 1.0, "f1-score": 0.8, "support": 2},
                    "accuracy": 0.75,
                },
                "confusion_matrix": [[1, 1], [0, 2]],
            }
        },
    }
    (rdir / "evaluation_summary.json").write_text(json.dumps(eval_payload), encoding="utf-8")

    res = load_model_evaluation_summary(models_dir=mdir, reports_dir=rdir)
    assert res.status == "evaluated"
    assert res.split_counts == {"train": 2, "val": 1, "test": 2}

    per_cls = extract_per_class_metrics(res.evaluation_summary, "random_forest")
    assert list(per_cls["sign_class"]) == ["1", "2"]

    pairs = extract_confusion_pairs(res.evaluation_summary, "random_forest", ["1", "2"])
    assert len(pairs) == 1
    assert pairs.iloc[0]["true_sign"] == "1"
    assert pairs.iloc[0]["predicted_sign"] == "2"
    assert int(pairs.iloc[0]["count"]) == 1

"""Tests for learning event normalization and analytics calculations."""

import pandas as pd

from src.analytics.composition_metrics import summarize_logged_compositions
from src.analytics.learning_metrics import (
    compute_learning_analytics,
    normalize_learning_events,
    parse_optional_bool,
)


def test_parse_optional_bool_avoids_string_false_bug():
    assert parse_optional_bool("True") is True
    assert parse_optional_bool("False") is False
    assert parse_optional_bool(False) is False
    assert pd.isna(parse_optional_bool(""))
    assert pd.isna(parse_optional_bool(None))


def test_compute_learning_analytics_metrics_and_retries():
    raw = pd.DataFrame(
        [
            {
                "event_id": "e1",
                "timestamp_utc": "2026-12-04T10:00:00+00:00",
                "session_id": "s1",
                "event_type": "quiz",
                "question_type": "video_to_label",
                "expected_answer": "5",
                "learner_answer": "4",
                "model_prediction": "",
                "model_confidence": None,
                "model_status": "",
                "is_correct": "False",
                "attempt_number": 1,
            },
            {
                "event_id": "e2",
                "timestamp_utc": "2026-12-04T10:01:00+00:00",
                "session_id": "s1",
                "event_type": "quiz",
                "question_type": "video_to_label",
                "expected_answer": "5",
                "learner_answer": "5",
                "model_prediction": "",
                "model_confidence": None,
                "model_status": "",
                "is_correct": "True",
                "attempt_number": 2,
            },
            {
                "event_id": "e3",
                "timestamp_utc": "2026-12-04T10:02:00+00:00",
                "session_id": "s2",
                "event_type": "practice",
                "question_type": "single_sign",
                "expected_answer": "3",
                "learner_answer": "3",
                "model_prediction": "",
                "model_confidence": None,
                "model_status": "no_hand",
                "is_correct": "",
                "attempt_number": 1,
            },
            {
                "event_id": "e4",
                "timestamp_utc": "2026-12-04T10:03:00+00:00",
                "session_id": "s2",
                "event_type": "composition",
                "question_type": "number_builder",
                "expected_answer": "1200",
                "learner_answer": "1,Thousand,2,Hundred",
                "model_prediction": "",
                "model_confidence": 0.9,
                "model_status": "",
                "is_correct": "True",
                "attempt_number": 1,
            },
        ]
    )

    summary = compute_learning_analytics(raw)
    assert summary.total_events == 4
    assert summary.unique_sessions == 2
    assert summary.quiz_attempts == 2
    assert summary.quiz_accuracy_pct == 50.0  # 1 True, 1 False
    assert summary.practice_attempts == 1
    assert summary.composition_attempts == 1
    assert summary.retry_events == 1
    assert summary.retry_rate_pct == 25.0
    assert summary.mean_model_confidence == 0.9
    assert len(summary.accuracy_trend) == 2

    comp_sum = summarize_logged_compositions(normalize_learning_events(raw))
    assert comp_sum["total_attempts"] == 1
    assert comp_sum["exact_matches"] == 1
    assert comp_sum["match_rate"] == 100.0


def test_compute_learning_analytics_empty():
    summary = compute_learning_analytics(pd.DataFrame())
    assert summary.total_events == 0
    assert summary.quiz_accuracy_pct == 0.0
    assert summary.events_by_type.empty

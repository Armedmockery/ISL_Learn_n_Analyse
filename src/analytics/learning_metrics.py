"""Learning event normalization and analytics metric computation (Member 4)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


def parse_optional_bool(val: Any) -> object:
    """Safely parse mixed CSV boolean strings without turning 'False' into True."""
    if val is None or (isinstance(val, float) and pd.isna(val)) or pd.isna(val):
        return pd.NA
    if isinstance(val, bool):
        return val
    text = str(val).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return pd.NA


def normalize_learning_events(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize data types on ``learning_events.csv`` for safe analytics aggregation."""
    if df is None or df.empty:
        return pd.DataFrame(
            columns=[
                "event_id",
                "timestamp_utc",
                "session_id",
                "event_type",
                "question_type",
                "expected_answer",
                "learner_answer",
                "model_prediction",
                "model_confidence",
                "model_status",
                "is_correct",
                "attempt_number",
            ]
        )

    out = df.copy()
    for col in (
        "event_id",
        "session_id",
        "event_type",
        "question_type",
        "expected_answer",
        "learner_answer",
        "model_prediction",
        "model_status",
    ):
        if col in out.columns:
            out[col] = out[col].fillna("").astype(str)
        else:
            out[col] = ""

    if "timestamp_utc" in out.columns:
        out["timestamp_dt"] = pd.to_datetime(out["timestamp_utc"], utc=True, errors="coerce")
    else:
        out["timestamp_dt"] = pd.NaT

    if "is_correct" in out.columns:
        out["is_correct"] = out["is_correct"].map(parse_optional_bool).astype("boolean")
    else:
        out["is_correct"] = pd.Series([pd.NA] * len(out), dtype="boolean")

    if "model_confidence" in out.columns:
        out["model_confidence"] = pd.to_numeric(out["model_confidence"], errors="coerce")
    else:
        out["model_confidence"] = float("nan")

    if "attempt_number" in out.columns:
        out["attempt_number"] = (
            pd.to_numeric(out["attempt_number"], errors="coerce").fillna(1).astype(int)
        )
    else:
        out["attempt_number"] = 1

    return out


@dataclass
class LearningAnalyticsSummary:
    """Aggregated analytics derived from consented local learning events."""

    total_events: int = 0
    unique_sessions: int = 0
    quiz_attempts: int = 0
    quiz_accuracy_pct: float = 0.0
    practice_attempts: int = 0
    composition_attempts: int = 0
    retry_events: int = 0
    retry_rate_pct: float = 0.0
    mean_model_confidence: float | None = None
    events_by_type: pd.DataFrame = field(default_factory=pd.DataFrame)
    quiz_by_mode: pd.DataFrame = field(default_factory=pd.DataFrame)
    activity_timeline: pd.DataFrame = field(default_factory=pd.DataFrame)
    accuracy_trend: pd.DataFrame = field(default_factory=pd.DataFrame)
    top_practiced_signs: pd.DataFrame = field(default_factory=pd.DataFrame)
    normalized_df: pd.DataFrame = field(default_factory=pd.DataFrame)


def compute_learning_analytics(raw_df: pd.DataFrame) -> LearningAnalyticsSummary:
    """Compute summary metrics and breakdown tables from learning events."""
    df = normalize_learning_events(raw_df)
    if df.empty:
        return LearningAnalyticsSummary(normalized_df=df)

    total_events = len(df)
    unique_sessions = int(df["session_id"].replace("", pd.NA).dropna().nunique())

    quiz_df = df[df["event_type"] == "quiz"]
    practice_df = df[df["event_type"] == "practice"]
    comp_df = df[df["event_type"] == "composition"]

    quiz_scored = quiz_df["is_correct"].dropna()
    quiz_acc = round(float(quiz_scored.mean()) * 100.0, 2) if not quiz_scored.empty else 0.0

    retry_events = int((df["attempt_number"] > 1).sum())
    retry_rate = round(retry_events / total_events * 100.0, 2) if total_events else 0.0

    valid_conf = df["model_confidence"].dropna()
    mean_conf = round(float(valid_conf.mean()), 4) if not valid_conf.empty else None

    events_by_type = (
        df["event_type"]
        .value_counts()
        .rename_axis("event_type")
        .reset_index(name="count")
    )

    if not quiz_df.empty:
        quiz_by_mode = (
            quiz_df.groupby("question_type", dropna=False)
            .agg(
                attempts=("event_id", "count"),
                scored=("is_correct", lambda s: int(s.notna().sum())),
                correct=("is_correct", lambda s: int(s.dropna().sum())),
                retries=("attempt_number", lambda s: int((s > 1).sum())),
            )
            .reset_index()
        )
        quiz_by_mode["accuracy_pct"] = quiz_by_mode.apply(
            lambda r: round(r["correct"] / r["scored"] * 100.0, 1) if r["scored"] > 0 else 0.0,
            axis=1,
        )
    else:
        quiz_by_mode = pd.DataFrame(
            columns=["question_type", "attempts", "scored", "correct", "retries", "accuracy_pct"]
        )

    dated = df[df["timestamp_dt"].notna()].copy()
    if not dated.empty:
        dated["date"] = dated["timestamp_dt"].dt.strftime("%Y-%m-%d")
        activity_timeline = (
            dated.groupby(["date", "event_type"])
            .size()
            .reset_index(name="count")
            .sort_values("date")
        )
    else:
        activity_timeline = pd.DataFrame(columns=["date", "event_type", "count"])

    scored_quiz_chron = quiz_df[quiz_df["is_correct"].notna()].copy()
    if not scored_quiz_chron.empty:
        if "timestamp_dt" in scored_quiz_chron.columns and scored_quiz_chron["timestamp_dt"].notna().any():
            scored_quiz_chron = scored_quiz_chron.sort_values("timestamp_dt")
        scored_quiz_chron = scored_quiz_chron.reset_index(drop=True)
        scored_quiz_chron["attempt_index"] = range(1, len(scored_quiz_chron) + 1)
        scored_quiz_chron["cumulative_accuracy_pct"] = (
            scored_quiz_chron["is_correct"].astype(float).expanding().mean() * 100.0
        ).round(2)
        accuracy_trend = scored_quiz_chron[
            ["attempt_index", "question_type", "is_correct", "cumulative_accuracy_pct"]
        ]
    else:
        accuracy_trend = pd.DataFrame(
            columns=["attempt_index", "question_type", "is_correct", "cumulative_accuracy_pct"]
        )

    sign_events = df[df["expected_answer"] != ""]
    if not sign_events.empty:
        top_signs = (
            sign_events.groupby("expected_answer")
            .agg(
                attempts=("event_id", "count"),
                correct=("is_correct", lambda s: int(s.dropna().sum())),
                scored=("is_correct", lambda s: int(s.notna().sum())),
            )
            .reset_index()
            .rename(columns={"expected_answer": "target"})
            .sort_values("attempts", ascending=False)
            .head(15)
            .reset_index(drop=True)
        )
    else:
        top_signs = pd.DataFrame(columns=["target", "attempts", "correct", "scored"])

    return LearningAnalyticsSummary(
        total_events=total_events,
        unique_sessions=unique_sessions,
        quiz_attempts=len(quiz_df),
        quiz_accuracy_pct=quiz_acc,
        practice_attempts=len(practice_df),
        composition_attempts=len(comp_df),
        retry_events=retry_events,
        retry_rate_pct=retry_rate,
        mean_model_confidence=mean_conf,
        events_by_type=events_by_type,
        quiz_by_mode=quiz_by_mode,
        activity_timeline=activity_timeline,
        accuracy_trend=accuracy_trend,
        top_practiced_signs=top_signs,
        normalized_df=df,
    )

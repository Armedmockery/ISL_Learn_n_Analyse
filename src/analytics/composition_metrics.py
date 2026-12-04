"""Number-composition verification and sequence error analytics for Member 4."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Optional

import pandas as pd

from src.numbers.composition_rules import compose
from src.numbers.config import COMPOSITION_TESTS_PATH


@dataclass
class CompositionAuditSummary:
    """Verification summary of ``composition_tests.csv`` using ``compose()``."""

    status: str  # "ready" | "missing"
    total_cases: int = 0
    exact_matches: int = 0
    exact_match_rate: float = 0.0
    video_verified_cases: int = 0
    results_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    error_breakdown: pd.DataFrame = field(default_factory=pd.DataFrame)


_PLAIN_DIGITS_RE = re.compile(r"^[0-9]+$")
_INDIAN_GROUPED_RE = re.compile(r"^[0-9]{1,2}(?:,[0-9]{2})*,[0-9]{3}$")
_WESTERN_GROUPED_RE = re.compile(r"^[0-9]{1,3}(?:,[0-9]{3})+$")


def parse_expected_number(raw_text: Optional[str]) -> Optional[int]:
    """Parse plain digits (e.g. ``345200``) or comma-formatted numbers (e.g. ``3,45,200``)."""
    text = (raw_text or "").strip()
    if not text:
        return None
    if (
        _PLAIN_DIGITS_RE.match(text)
        or _INDIAN_GROUPED_RE.match(text)
        or _WESTERN_GROUPED_RE.match(text)
    ):
        return int(text.replace(",", ""))
    return None


def classify_composition_error(
    tokens: list[str],
    expected_value: Optional[int],
    composed_value: Optional[int],
    error_text: Optional[str],
) -> str:
    """Categorize why a number-composition token sequence failed."""
    if not tokens:
        return "empty_sequence"
    if error_text:
        if "Unknown sign" in error_text:
            return "unknown_token"
        return "invalid_syntax"
    if expected_value is not None and composed_value == expected_value:
        return "exact_match"
    return "value_mismatch"


def audit_composition_tests(
    tests_path: Path = COMPOSITION_TESTS_PATH,
) -> CompositionAuditSummary:
    """Run live ``compose()`` verification against ``data/metadata/composition_tests.csv``."""
    if not tests_path.is_file():
        return CompositionAuditSummary(status="missing")

    df = pd.read_csv(tests_path)
    if df.empty:
        return CompositionAuditSummary(status="missing")

    rows = []
    for row in df.itertuples(index=False):
        raw_tokens = str(row.tokens)
        try:
            tokens = [str(t) for t in ast.literal_eval(raw_tokens)]
        except Exception:
            tokens = []

        expected = int(row.expected) if pd.notna(row.expected) else None
        got_val: Optional[int] = None
        err_msg: Optional[str] = None
        try:
            got_val = int(compose(tokens))
        except Exception as exc:
            err_msg = str(exc)

        matched = expected is not None and got_val == expected
        err_cat = classify_composition_error(tokens, expected, got_val, err_msg)
        rows.append(
            {
                "case": str(row.case),
                "tokens": " -> ".join(tokens),
                "token_count": len(tokens),
                "expected": expected,
                "live_composed": got_val,
                "source": str(row.source),
                "exact_match": matched,
                "category": err_cat,
                "error": err_msg or "",
            }
        )

    res_df = pd.DataFrame(rows)
    total = len(res_df)
    matches = int(res_df["exact_match"].sum()) if total else 0
    rate = round(matches / total * 100.0, 2) if total else 0.0
    video_n = int((res_df["source"] == "video").sum()) if "source" in res_df.columns else 0
    err_df = (
        res_df["category"]
        .value_counts()
        .rename_axis("category")
        .reset_index(name="count")
    )

    return CompositionAuditSummary(
        status="ready",
        total_cases=total,
        exact_matches=matches,
        exact_match_rate=rate,
        video_verified_cases=video_n,
        results_df=res_df,
        error_breakdown=err_df,
    )


def summarize_logged_compositions(events_df: pd.DataFrame) -> dict:
    """Summarize learner composition attempts from normalized learning events."""
    if events_df.empty or "event_type" not in events_df.columns:
        return {
            "total_attempts": 0,
            "exact_matches": 0,
            "match_rate": 0.0,
            "breakdown_by_question": pd.DataFrame(),
        }

    comp_df = events_df[
        (events_df["event_type"] == "composition")
        | (events_df["question_type"] == "composition_quiz")
    ].copy()
    if comp_df.empty:
        return {
            "total_attempts": 0,
            "exact_matches": 0,
            "match_rate": 0.0,
            "breakdown_by_question": pd.DataFrame(),
        }

    valid_bool = comp_df["is_correct"].dropna()
    matches = int(valid_bool.sum()) if not valid_bool.empty else 0
    total = len(comp_df)
    scored_total = len(valid_bool)
    rate = round(matches / scored_total * 100.0, 2) if scored_total else 0.0

    breakdown = (
        comp_df.groupby("question_type", dropna=False)
        .agg(
            attempts=("event_id", "count"),
            correct=("is_correct", lambda s: int(s.dropna().sum())),
        )
        .reset_index()
    )
    return {
        "total_attempts": total,
        "exact_matches": matches,
        "match_rate": rate,
        "breakdown_by_question": breakdown,
    }

"""Optional, consented anonymised learning-event logger for Modules 3 & 4."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
import uuid

import pandas as pd

from src.numbers.config import PROJECT_ROOT

ANALYTICS_DIR: Path = PROJECT_ROOT / "data" / "analytics"
EVENTS_CSV_PATH: Path = ANALYTICS_DIR / "learning_events.csv"

EVENT_COLUMNS: list[str] = [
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


def get_or_create_session_id(session_state: Any) -> str:
    """Return a random anonymised session identifier for the current browser session."""
    if "learner_session_id" not in session_state:
        session_state["learner_session_id"] = uuid.uuid4().hex[:10]
    return str(session_state["learner_session_id"])


def next_attempt_number(session_state: Any, attempt_key: str) -> int:
    """Increment and return the 1-based attempt counter for a given task key."""
    counters = session_state.setdefault("_attempt_counters", {})
    counters[attempt_key] = int(counters.get(attempt_key, 0)) + 1
    return counters[attempt_key]


def reset_attempt_counter(session_state: Any, attempt_key: str) -> None:
    """Reset the attempt counter when advancing to a new question/target."""
    counters = session_state.get("_attempt_counters")
    if isinstance(counters, dict):
        counters.pop(attempt_key, None)


def log_learning_event(
    enabled: bool,
    session_id: str,
    event_type: str,
    question_type: str = "",
    expected_answer: str = "",
    learner_answer: str = "",
    model_prediction: str = "",
    model_confidence: Optional[float] = None,
    model_status: str = "",
    is_correct: Optional[bool] = None,
    attempt_number: int = 1,
    events_path: Path = EVENTS_CSV_PATH,
) -> bool:
    """Append an anonymised event row only if the learner has consented."""
    if not enabled:
        return False

    events_path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "event_id": uuid.uuid4().hex[:12],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "session_id": session_id,
        "event_type": event_type,
        "question_type": question_type,
        "expected_answer": str(expected_answer),
        "learner_answer": str(learner_answer),
        "model_prediction": str(model_prediction),
        "model_confidence": (
            round(float(model_confidence), 4) if model_confidence is not None else None
        ),
        "model_status": model_status,
        "is_correct": is_correct,
        "attempt_number": int(attempt_number),
    }
    df_new = pd.DataFrame([row], columns=EVENT_COLUMNS)
    write_header = not events_path.exists()
    df_new.to_csv(events_path, mode="a", header=write_header, index=False)
    return True


STRING_COLUMNS: tuple[str, ...] = (
    "event_id",
    "timestamp_utc",
    "session_id",
    "event_type",
    "question_type",
    "expected_answer",
    "learner_answer",
    "model_prediction",
    "model_status",
)


def load_learning_events(events_path: Path = EVENTS_CSV_PATH) -> pd.DataFrame:
    """Load recorded learning events, or an empty DataFrame with the expected schema."""
    if not events_path.exists():
        return pd.DataFrame(columns=EVENT_COLUMNS)
    df = pd.read_csv(events_path, dtype={col: str for col in STRING_COLUMNS})
    for col in STRING_COLUMNS:
        if col in df.columns:
            df[col] = df[col].fillna("")
    return df


def clear_learning_events(events_path: Path = EVENTS_CSV_PATH) -> None:
    """Delete the local learning-event log if it exists."""
    if events_path.exists():
        events_path.unlink()

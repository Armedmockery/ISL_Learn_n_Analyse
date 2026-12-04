"""Unit tests for the Module 3 Learning Application."""

from src.app.components.data_loader import get_lesson_catalog
from src.app.components.event_logger import (
    load_learning_events,
    log_learning_event,
    next_attempt_number,
    reset_attempt_counter,
)
from src.numbers import SIGN_CLASSES, compose


def test_canonical_lessons_cover_all_14_classes():
    lessons = get_lesson_catalog(include_extra_numbers=False)
    tokens = [item.token for item in lessons]
    assert tokens == SIGN_CLASSES


def test_composition_examples():
    assert compose(["3", "0"]) == 30
    assert compose(["1", "0", "Thousand"]) == 10000
    assert compose(["1", "Thousand", "2", "Hundred"]) == 1200


def test_event_logger_respects_consent(tmp_path):
    log_path = tmp_path / "events.csv"
    assert log_learning_event(False, "sess1", "quiz", is_correct=True, events_path=log_path) is False
    assert not log_path.exists()

    assert (
        log_learning_event(
            True,
            "sess1",
            "quiz",
            expected_answer="5",
            learner_answer="5",
            is_correct=True,
            events_path=log_path,
        )
        is True
    )
    df = load_learning_events(log_path)
    assert len(df) == 1
    assert df.iloc[0]["expected_answer"] == "5"


def test_attempt_counter_increments_and_resets():
    state = {}
    assert next_attempt_number(state, "v2l_5") == 1
    assert next_attempt_number(state, "v2l_5") == 2
    reset_attempt_counter(state, "v2l_5")
    assert next_attempt_number(state, "v2l_5") == 1

"""Unit tests for the Module 3 Learning Application."""

import numpy as np

from src.app.components.data_loader import get_lesson_catalog
from src.app.components.event_logger import (
    load_learning_events,
    log_learning_event,
    next_attempt_number,
    reset_attempt_counter,
)
from src.app.components.inference_ui import _draw_live_hud, _open_webcam, build_landmark_window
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


def test_build_landmark_window_and_live_hud():
    zeros = [np.zeros((21, 3), dtype=np.float32) for _ in range(4)]
    lm_seq = build_landmark_window(zeros, zeros, [True] * 4, [False] * 4, [0.0, 0.1, 0.2, 0.3])
    assert lm_seq.left.shape == (4, 21, 3)
    assert lm_seq.right.shape == (4, 21, 3)

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    out = _draw_live_hud(
        frame,
        {"status": "success", "predicted_sign": "1", "confidence": 0.9, "recognized_sequence": ["1"]},
        window_ready=True,
        expected_sign="1",
        sequence_mode=True,
    )
    assert out.shape == frame.shape


def test_open_webcam_falls_back_cleanly(monkeypatch):
    class DummyCap:
        def __init__(self, ok: bool):
            self._ok = ok

        def isOpened(self) -> bool:
            return self._ok

        def release(self) -> None:
            pass

    calls = []

    def fake_capture(idx, *args):
        calls.append((idx, args))
        # Fail first backend attempt, succeed on fallback
        return DummyCap(ok=len(calls) >= 2)

    monkeypatch.setattr("src.app.components.inference_ui.cv2.VideoCapture", fake_capture)
    cap = _open_webcam(0)
    assert cap is not None and cap.isOpened()

"""Unit tests for the Module 3 Learning Application."""

import numpy as np
import pytest

from src.app.components.data_loader import get_lesson_catalog, resolve_or_fetch_video_path
from src.app.components.drive_fetcher import (
    build_islrtc_drive_index,
    extract_drive_id,
    get_drive_file_id,
    get_drive_preview_url,
    parse_drive_folder_html,
)
from src.app.components.event_logger import (
    load_learning_events,
    log_learning_event,
    next_attempt_number,
    reset_attempt_counter,
)
from src.app.components.inference_ui import _draw_live_hud, _open_webcam, build_landmark_window
from src.app.components.live_matcher import (
    LiveSignMatcher,
    build_frame_pose_vector,
    build_reference_bank_from_clips,
)
from src.numbers import SIGN_CLASSES, compose
from src.numbers.hand_landmarks import LandmarkSequence


def test_extract_drive_id_variants():
    assert (
        extract_drive_id(
            "https://drive.google.com/drive/folders/1U-Pr4r1-cupgNOOq9NH_uTsQnPSVEKco?usp=drive_link"
        )
        == "1U-Pr4r1-cupgNOOq9NH_uTsQnPSVEKco"
    )
    assert (
        extract_drive_id("https://drive.google.com/file/d/1AbCdEfGhIjK/view?usp=sharing")
        == "1AbCdEfGhIjK"
    )
    assert extract_drive_id("https://drive.google.com/open?id=1AbCdEfGhIjK") == "1AbCdEfGhIjK"
    assert extract_drive_id("1AbCdEfGhIjK") == "1AbCdEfGhIjK"
    with pytest.raises(ValueError):
        extract_drive_id("   ")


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


def test_parse_drive_folder_html_and_auto_fetch(monkeypatch, tmp_path):
    sample_root_html = (
        '<div data-id="1QBiSSz2zyV0CvaPRZo4V2jkn8FI2-jsT" aria-label="Numbers Shared folder"></div>'
        '<div data-id="1cTyPjYRqrBTG2cEHQNXd4oRGkp9HtY4M" aria-label="Z Shared folder"></div>'
    )
    parsed = parse_drive_folder_html(sample_root_html)
    assert parsed["Numbers"] == "1QBiSSz2zyV0CvaPRZo4V2jkn8FI2-jsT"
    assert parsed["Z"] == "1cTyPjYRqrBTG2cEHQNXd4oRGkp9HtY4M"

    def fake_list(folder_id: str, timeout_s: float = 20.0):
        if folder_id == "1U-Pr4r1-cupgNOOq9NH_uTsQnPSVEKco":
            return {"Numbers": "NUM_FOLDER_ID", "Z": "Z_FOLDER_ID"}
        if folder_id == "NUM_FOLDER_ID":
            return {"1_One.mp4": "FILE_ONE_ID", "30_Thirty.mp4": "FILE_THIRTY_ID"}
        if folder_id == "Z_FOLDER_ID":
            return {"Zero.mp4": "FILE_ZERO_ID"}
        return {}

    def fake_download(file_id: str, dest_path, timeout_s: float = 45.0):
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(b"fake-mp4-bytes-" + file_id.encode("ascii"))
        return dest_path

    monkeypatch.setattr("src.app.components.drive_fetcher.list_drive_folder", fake_list)
    monkeypatch.setattr("src.app.components.drive_fetcher.download_drive_file", fake_download)

    idx = build_islrtc_drive_index("1U-Pr4r1-cupgNOOq9NH_uTsQnPSVEKco", use_cache=False)
    assert idx["Numbers/1_One.mp4"] == "FILE_ONE_ID"
    assert idx["Numbers/30_Thirty.mp4"] == "FILE_THIRTY_ID"
    assert idx["Z/Zero.mp4"] == "FILE_ZERO_ID"

    fetched = resolve_or_fetch_video_path("Numbers/30_Thirty.mp4", data_root=tmp_path, auto_fetch=True)
    assert fetched is not None and fetched.exists()
    assert fetched.read_bytes() == b"fake-mp4-bytes-FILE_THIRTY_ID"


def test_live_sign_matcher_distinguishes_synthetic_poses(tmp_path):
    rng = np.random.default_rng(123)
    base_a = rng.uniform(0.1, 0.9, size=(21, 3)).astype(np.float32)
    base_b = rng.uniform(0.1, 0.9, size=(21, 3)).astype(np.float32)
    # Make distinct finger positions
    base_a[8] = [0.2, 0.05, 0.0]
    base_b[8] = [0.8, 0.85, 0.0]

    seq_a = LandmarkSequence(
        left=np.full((6, 21, 3), np.nan, dtype=np.float32),
        right=np.repeat(base_a[None, :, :], 6, axis=0),
        left_mask=np.zeros(6, dtype=bool),
        right_mask=np.ones(6, dtype=bool),
        timestamps_s=np.linspace(0.0, 0.5, 6, dtype=np.float32),
    )
    seq_b = LandmarkSequence(
        left=np.full((6, 21, 3), np.nan, dtype=np.float32),
        right=np.repeat(base_b[None, :, :], 6, axis=0),
        left_mask=np.zeros(6, dtype=bool),
        right_mask=np.ones(6, dtype=bool),
        timestamps_s=np.linspace(0.0, 0.5, 6, dtype=np.float32),
    )

    vec = build_frame_pose_vector(base_a, two_hands=False, mirror=False)
    assert vec is not None and vec.shape == (79,)

    X_norm, mu, sd, y_bank = build_reference_bank_from_clips({"1": seq_a, "4": seq_b})
    bank_path = tmp_path / "live_reference_bank.npz"
    np.savez_compressed(bank_path, X_norm=X_norm, mu=mu, sd=sd, y_bank=y_bank)

    matcher = LiveSignMatcher(bank_path)
    res_a = matcher.predict_window(seq_a, timestamp_s=0.5, update_sequence=False)
    res_b = matcher.predict_window(seq_b, timestamp_s=1.0, update_sequence=False)
    assert res_a["predicted_sign"] == "1"
    assert res_b["predicted_sign"] == "4"


def test_known_drive_ids_and_preview_url():
    fid = get_drive_file_id("Z/Zero.mp4")
    assert fid == "1ur5X53RsOtHSBXMhl3gTTQyljhzsPhdt"
    assert get_drive_preview_url(fid) == f"https://drive.google.com/file/d/{fid}/preview"

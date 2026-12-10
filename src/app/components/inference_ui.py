"""UI helpers for live webcam streaming, hand-landmark overlay, and prediction display."""

from __future__ import annotations

import os
from collections import deque
import time
from typing import Optional

import cv2
import numpy as np
import streamlit as st

from src.app.components.live_matcher import (
    LIVE_BANK_FILENAME,
    LiveSignMatcher,
    ensure_live_reference_bank,
)
from src.app.components.ui_theme import get_active_data_root
from src.numbers.config import MODELS_NUMBERS_DIR, NumbersCVConfig
from src.numbers.hand_landmarks import (
    HandLandmarkDetector,
    LandmarkSequence,
    draw_landmarks_on_bgr,
)
from src.numbers.predict import NumberSequenceRecognizer


def build_landmark_window(
    left_frames: list[np.ndarray],
    right_frames: list[np.ndarray],
    left_masks: list[bool],
    right_masks: list[bool],
    timestamps: list[float],
) -> LandmarkSequence:
    """Stack rolling deque buffers into a ``LandmarkSequence`` for prediction."""
    return LandmarkSequence(
        left=np.stack(left_frames, axis=0),
        right=np.stack(right_frames, axis=0),
        left_mask=np.array(left_masks, dtype=bool),
        right_mask=np.array(right_masks, dtype=bool),
        timestamps_s=np.array(timestamps, dtype=np.float32),
    )


def _draw_live_hud(
    bgr_frame: np.ndarray,
    result: Optional[dict],
    window_ready: bool,
    expected_sign: Optional[str] = None,
    sequence_mode: bool = False,
) -> np.ndarray:
    """Draw a compact live recognition status banner on the webcam frame."""
    canvas = bgr_frame.copy()
    h, w = canvas.shape[:2]
    bar_h = 78 if sequence_mode else 54

    overlay = canvas.copy()
    cv2.rectangle(overlay, (10, 10), (max(260, w - 10), 10 + bar_h), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)

    if not window_ready or result is None:
        line1 = "Live Camera Active - Show your signing hand clearly..."
        color = (226, 232, 240)
    else:
        status = result.get("status", "idle")
        pred = result.get("predicted_sign") or "--"
        conf = float(result.get("confidence", 0.0))
        if status == "no_hand":
            line1 = "No hand detected - keep hand inside frame"
            color = (253, 224, 71)
        elif status == "uncertain":
            line1 = f"Detecting... ({pred}, {conf * 100:.0f}%)"
            color = (253, 224, 71)
        elif expected_sign is not None and pred == expected_sign:
            line1 = f"Matched: {pred} ({conf * 100:.0f}%)"
            color = (74, 222, 128)
        else:
            line1 = f"Live Sign: {pred} ({conf * 100:.0f}%)"
            color = (96, 165, 250)

    cv2.putText(canvas, line1, (22, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.68, color, 2)
    if sequence_mode:
        seq = " + ".join((result or {}).get("recognized_sequence") or []) or "(waiting for signs)"
        cv2.putText(
            canvas,
            f"Sequence: {seq}",
            (22, 72),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (186, 230, 253),
            2,
        )
    return canvas


def render_prediction_feedback(result: dict, expected_sign: Optional[str] = None) -> None:
    """Display standardized feedback for all ``predict_sign`` status outcomes."""
    status = result.get("status", "error")
    pred = result.get("predicted_sign")
    conf = float(result.get("confidence", 0.0))
    msg = result.get("message", "")

    if status == "model_missing":
        st.info(
            "Trained CV model not loaded yet (`models/numbers/best_model.joblib`). "
            "Train Member 2's pipeline (`dataset_builder` + `train_model`) to enable live recognition."
        )
        return
    if status == "no_hand":
        st.info("No hand landmarks detected. Keep your signing hand clearly visible and well lit.")
        return
    if status == "error":
        st.error(f"Recognition error: {msg}")
        return

    col1, col2 = st.columns(2)
    col1.metric("Predicted Sign", pred or "—")
    col2.metric("Confidence", f"{conf * 100:.1f}%")
    st.progress(min(max(conf, 0.0), 1.0), text=f"Model confidence: {conf * 100:.1f}%")

    if status == "uncertain":
        st.warning(
            f"Model was uncertain ({msg}). Try signing closer to the camera with steady lighting."
        )
    elif expected_sign is not None:
        if pred == expected_sign:
            st.success(f"Matched target sign `{expected_sign}`!")
        else:
            st.info(
                f"Target was `{expected_sign}`, model predicted `{pred}`. "
                "Note: dictionary-trained models can vary with lighting, distance, or camera angle."
            )


def _open_webcam(camera_index: int) -> Optional[cv2.VideoCapture]:
    """Open webcam cleanly, trying DirectShow fallback on Windows if default fails."""
    backends: list[Optional[int]] = [cv2.CAP_DSHOW, None] if os.name == "nt" else [None]
    for backend in backends:
        cap = (
            cv2.VideoCapture(camera_index, backend)
            if backend is not None
            else cv2.VideoCapture(camera_index)
        )
        if cap.isOpened():
            return cap
        cap.release()
        time.sleep(0.15)
    return None


def run_live_camera_session(
    toggle_key: str,
    result_state_key: str,
    camera_index: int = 0,
    expected_sign: Optional[str] = None,
    sequence_mode: bool = False,
    sequence_state_key: str = "token_seq",
    window_frames: int = 8,
    predict_every_n_frames: int = 3,
) -> None:
    """Stream live webcam frames with MediaPipe skeleton & continuous sign recognition."""
    frame_slot = st.empty()
    status_slot = st.empty()

    cfg = NumbersCVConfig()
    try:
        detector = HandLandmarkDetector(
            max_num_hands=cfg.max_num_hands,
            min_detection_confidence=0.45,
            min_tracking_confidence=0.45,
            model_path=cfg.hand_landmarker_model_path,
            auto_download_model=True,
        )
    except Exception as exc:
        st.error(f"Could not initialize hand landmark detector: {exc}")
        return

    live_matcher: Optional[LiveSignMatcher] = None
    recognizer: Optional[NumberSequenceRecognizer] = None

    bank_file = MODELS_NUMBERS_DIR / LIVE_BANK_FILENAME
    try:
        if not bank_file.exists():
            with st.spinner("Preparing 14-sign live pose reference from ISLRTC clips (one-time)..."):
                bank_file = ensure_live_reference_bank(
                    data_root=get_active_data_root(),
                    auto_fetch=st.session_state.get("auto_fetch_drive", True),
                    detector=detector,
                )
        live_matcher = LiveSignMatcher(bank_file)
    except Exception:
        recognizer = NumberSequenceRecognizer(config=cfg)
        if recognizer.model is None:
            recognizer.close()
            detector.close()
            st.info(
                "Could not prepare live recognition model (no local videos/model and Drive unreachable)."
            )
            return

    cap = _open_webcam(camera_index)
    if cap is None:
        detector.close()
        if recognizer is not None:
            recognizer.close()
        st.error(
            f"Could not open Camera {camera_index}. Try Camera `0`, close other camera apps (Zoom/Teams/Camera), "
            "and ensure Windows Settings -> Privacy & security -> Camera -> 'Let desktop apps access your camera' is ON."
        )
        return

    left_buf: deque[np.ndarray] = deque(maxlen=window_frames)
    right_buf: deque[np.ndarray] = deque(maxlen=window_frames)
    lmask_buf: deque[bool] = deque(maxlen=window_frames)
    rmask_buf: deque[bool] = deque(maxlen=window_frames)
    ts_buf: deque[float] = deque(maxlen=window_frames)

    if sequence_mode:
        if live_matcher is not None:
            live_matcher.tracker.recognized_sequence = list(
                st.session_state.get(sequence_state_key, [])
            )
            live_matcher.tracker.idle_pause_seconds = float("inf")
        elif recognizer is not None:
            recognizer.tracker.recognized_sequence = list(
                st.session_state.get(sequence_state_key, [])
            )
            recognizer.tracker.idle_pause_seconds = float("inf")

    start_s = time.monotonic()
    frame_idx = 0
    last_result: Optional[dict] = None

    try:
        while st.session_state.get(toggle_key, False):
            ok, bgr_frame = cap.read()
            if not ok or bgr_frame is None:
                status_slot.warning("Failed to read a frame from the webcam.")
                break

            now_s = time.monotonic() - start_s
            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            det = detector.detect_frame(rgb_frame, timestamp_s=now_s)

            left_buf.append(
                det.left_landmarks
                if det.left_present and det.left_landmarks is not None
                else np.full((21, 3), np.nan, dtype=np.float32)
            )
            right_buf.append(
                det.right_landmarks
                if det.right_present and det.right_landmarks is not None
                else np.full((21, 3), np.nan, dtype=np.float32)
            )
            lmask_buf.append(det.left_present)
            rmask_buf.append(det.right_present)
            ts_buf.append(now_s)

            annotated_bgr = draw_landmarks_on_bgr(bgr_frame, det)
            window_ready = len(ts_buf) >= max(4, window_frames // 2)

            if window_ready and frame_idx % predict_every_n_frames == 0:
                lm_seq = build_landmark_window(
                    list(left_buf),
                    list(right_buf),
                    list(lmask_buf),
                    list(rmask_buf),
                    list(ts_buf),
                )
                if live_matcher is not None:
                    last_result = live_matcher.predict_window(
                        lm_seq,
                        timestamp_s=now_s,
                        update_sequence=sequence_mode,
                    )
                else:
                    assert recognizer is not None
                    last_result = recognizer.predict(
                        lm_seq,
                        timestamp_s=now_s,
                        update_sequence=sequence_mode,
                    )

                st.session_state[result_state_key] = last_result
                if sequence_mode:
                    st.session_state[sequence_state_key] = list(
                        last_result.get("recognized_sequence") or []
                    )

                with status_slot.container():
                    render_prediction_feedback(last_result, expected_sign=expected_sign)

            hud_bgr = _draw_live_hud(
                annotated_bgr,
                last_result,
                window_ready=window_ready,
                expected_sign=expected_sign,
                sequence_mode=sequence_mode,
            )
            frame_slot.image(
                cv2.cvtColor(hud_bgr, cv2.COLOR_BGR2RGB),
                channels="RGB",
                width="stretch",
            )
            frame_idx += 1
            time.sleep(0.03)
    finally:
        cap.release()
        detector.close()
        if recognizer is not None:
            recognizer.close()

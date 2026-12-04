"""UI helpers for webcam/video capture and Member 2 prediction display."""

from __future__ import annotations

from pathlib import Path
import tempfile
import time
from typing import Optional

import cv2
import numpy as np
import streamlit as st

from src.numbers import predict_sign


def capture_webcam_burst(
    camera_index: int = 0,
    duration_s: float = 2.0,
    target_fps: float = 10.0,
) -> tuple[list[np.ndarray], Optional[str]]:
    """Capture a short RGB burst from the local webcam using OpenCV."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        return [], (
            "Camera unavailable or permission denied. "
            "Check OS camera permissions or use the 'Upload Video Clip' tab."
        )

    frames: list[np.ndarray] = []
    interval = 1.0 / max(1.0, target_fps)
    end_time = time.time() + duration_s
    try:
        while time.time() < end_time:
            ok, bgr = cap.read()
            if ok and bgr is not None:
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            time.sleep(interval)
    finally:
        cap.release()

    if not frames:
        return [], "Camera opened, but no frames were captured."
    return frames, None


def predict_from_uploaded_video(uploaded_file) -> dict:
    """Save uploaded video temporarily and run ``predict_sign``."""
    suffix = Path(uploaded_file.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp_path = Path(tmp.name)
    try:
        return predict_sign(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)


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

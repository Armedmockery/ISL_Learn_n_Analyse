"""Optional live webcam demonstration for ISL Numbers recognition.

Disclaimer: Live webcam recognition is a practical interactive demonstration
using a rolling frame window and is NOT equivalent to offline video-level
benchmark evaluation.
"""

from __future__ import annotations

import argparse
import logging
import time
from collections import deque
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.numbers.config import NumbersCVConfig, configure_logging
from src.numbers.hand_landmarks import (
    HandLandmarkDetector,
    LandmarkSequence,
    draw_landmarks_on_bgr,
)
from src.numbers.predict import NumberSequenceRecognizer

logger = logging.getLogger(__name__)


def _draw_hud(
    frame: np.ndarray,
    result: dict,
    window_ready: bool,
) -> np.ndarray:
    """Render prediction status, sequence tokens, composed value, and controls."""
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    overlay = canvas.copy()
    cv2.rectangle(overlay, (10, 10), (min(w - 10, 620), 155), (20, 24, 32), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)

    status = result.get("status", "idle")
    sign = result.get("predicted_sign") or "--"
    conf = result.get("confidence", 0.0)
    seq = " + ".join(result.get("recognized_sequence") or []) or "(empty)"
    composed = result.get("composed_number")

    if not window_ready:
        line1 = "Buffering hand frames..."
    elif status == "no_hand":
        line1 = "Sign: No hand detected"
    elif status == "uncertain":
        line1 = f"Sign: Uncertain ({sign}, conf={conf:.2f})"
    else:
        line1 = f"Sign: {sign} (conf={conf:.2f})"

    line2 = f"Sequence: {seq}"
    line3 = (
        f"Composed Number: {composed}"
        if composed is not None
        else "Composed Number: (incomplete - press C to compose)"
    )
    line4 = "Controls: [C] Compose  [R] Reset  [Q] Quit  (Demo only)"

    cv2.putText(canvas, line1, (22, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(canvas, line2, (22, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (140, 230, 255), 2)
    cv2.putText(
        canvas,
        line3,
        (22, 106),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (100, 255, 140) if composed is not None else (210, 210, 210),
        2,
    )
    cv2.putText(canvas, line4, (22, 138), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (185, 185, 185), 1)
    return canvas


def run_webcam_demo(
    camera_index: int = 0,
    model_path: Optional[str | Path] = None,
    window_frames: int = 12,
    confidence_threshold: float = 0.55,
    auto_download_landmarker: bool = False,
) -> dict:
    """Run interactive webcam ISL number recognition demo with safe cleanup."""
    cfg = NumbersCVConfig(confidence_threshold=confidence_threshold)
    recognizer = NumberSequenceRecognizer(model_path=model_path, config=cfg)

    if recognizer.model is None:
        msg = (
            f"Missing trained model at {recognizer.model_path}. "
            "Train a model via src/numbers/train_model.py before running the webcam demo."
        )
        logger.error(msg)
        return {"status": "model_missing", "message": msg}

    try:
        detector = HandLandmarkDetector(
            max_num_hands=cfg.max_num_hands,
            min_detection_confidence=cfg.min_detection_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
            model_path=cfg.hand_landmarker_model_path,
            auto_download_model=auto_download_landmarker,
        )
    except Exception as exc:
        msg = f"Failed to initialize MediaPipe HandLandmarkDetector: {exc}"
        logger.error(msg)
        return {"status": "detector_error", "message": msg}

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        cap.release()
        detector.close()
        msg = f"Could not open webcam (camera_index={camera_index}). Check camera connection/permissions."
        logger.error(msg)
        return {"status": "camera_unavailable", "message": msg}

    logger.info(
        "Webcam demo started (practical demonstration only, not offline evaluation). "
        "Press C to compose sequence, R to reset, Q to quit."
    )

    left_buf: deque[np.ndarray] = deque(maxlen=window_frames)
    right_buf: deque[np.ndarray] = deque(maxlen=window_frames)
    lmask_buf: deque[bool] = deque(maxlen=window_frames)
    rmask_buf: deque[bool] = deque(maxlen=window_frames)
    ts_buf: deque[float] = deque(maxlen=window_frames)

    last_result: dict = {
        "status": "idle",
        "predicted_sign": None,
        "confidence": 0.0,
        "recognized_sequence": [],
        "composed_number": None,
        "sequence_complete": False,
    }
    start_time = time.monotonic()

    try:
        while True:
            ok, bgr_frame = cap.read()
            if not ok or bgr_frame is None:
                logger.warning("Failed to grab frame from webcam; exiting demo.")
                break

            now_s = time.monotonic() - start_time
            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            det = detector.detect_frame(rgb_frame, timestamp_s=now_s)

            left_buf.append(
                det.left_landmarks if det.left_present and det.left_landmarks is not None
                else np.full((21, 3), np.nan, dtype=np.float32)
            )
            right_buf.append(
                det.right_landmarks if det.right_present and det.right_landmarks is not None
                else np.full((21, 3), np.nan, dtype=np.float32)
            )
            lmask_buf.append(det.left_present)
            rmask_buf.append(det.right_present)
            ts_buf.append(now_s)

            annotated = draw_landmarks_on_bgr(bgr_frame, det)

            window_ready = len(ts_buf) >= max(4, window_frames // 2)
            if window_ready:
                lm_seq = LandmarkSequence(
                    left=np.stack(list(left_buf), axis=0),
                    right=np.stack(list(right_buf), axis=0),
                    left_mask=np.array(list(lmask_buf), dtype=bool),
                    right_mask=np.array(list(rmask_buf), dtype=bool),
                    timestamps_s=np.array(list(ts_buf), dtype=np.float32),
                )
                last_result = recognizer.predict(
                    lm_seq, timestamp_s=now_s, update_sequence=True
                )

            display = _draw_hud(annotated, last_result, window_ready=window_ready)
            cv2.imshow("ISL Numbers Live Demo (Practical Demo)", display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                recognizer.reset_sequence()
                left_buf.clear()
                right_buf.clear()
                lmask_buf.clear()
                rmask_buf.clear()
                ts_buf.clear()
                last_result = {
                    "status": "idle",
                    "predicted_sign": None,
                    "confidence": 0.0,
                    "recognized_sequence": [],
                    "composed_number": None,
                    "sequence_complete": False,
                }
            elif key in (ord("c"), 13):
                last_result = recognizer.complete_sequence()

        return {"status": "completed", "last_result": last_result}
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()
        recognizer.close()


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Live webcam demo for ISL Numbers CV module.")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default: 0).")
    parser.add_argument("--model-path", type=str, default=None, help="Optional Joblib model path.")
    parser.add_argument("--window-frames", type=int, default=12, help="Rolling buffer length.")
    parser.add_argument("--confidence-threshold", type=float, default=0.55, help="Uncertainty threshold.")
    parser.add_argument(
        "--download-landmarker",
        action="store_true",
        help="Download MediaPipe hand_landmarker.task if missing.",
    )
    args = parser.parse_args()

    res = run_webcam_demo(
        camera_index=args.camera,
        model_path=args.model_path,
        window_frames=args.window_frames,
        confidence_threshold=args.confidence_threshold,
        auto_download_landmarker=args.download_landmarker,
    )
    print(res)


if __name__ == "__main__":
    main()

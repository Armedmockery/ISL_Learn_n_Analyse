"""Practice page: perform a sign via webcam or clip upload and inspect model feedback."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from src.app.components.data_loader import get_lesson_catalog, resolve_video_path
from src.app.components.event_logger import (
    get_or_create_session_id,
    log_learning_event,
    next_attempt_number,
)
from src.app.components.inference_ui import (
    capture_webcam_burst,
    predict_from_uploaded_video,
    render_prediction_feedback,
)
from src.app.components.ui_theme import (
    apply_theme,
    get_active_data_root,
    is_model_ready,
    render_hero,
    render_sidebar_controls,
    render_status_pill,
    render_video_placeholder,
)
from src.numbers import predict_sign

st.set_page_config(page_title="Practice a Sign", page_icon="🎥", layout="wide")
apply_theme()
render_sidebar_controls()
render_hero(
    "2. Practice with Recognition Feedback",
    "Watch the reference sign on the left, perform it via webcam or uploaded clip on the right, and review model confidence.",
)

canonical = get_lesson_catalog(include_extra_numbers=False)
default_tok = st.session_state.get("selected_lesson_token", canonical[0].token)
default_idx = next((i for i, x in enumerate(canonical) if x.token == default_tok), 0)

target = st.selectbox(
    "Select target sign to practice:",
    canonical,
    index=default_idx,
    format_func=lambda x: x.display_name,
)

model_ok = is_model_ready()

col_ref, col_cam = st.columns(2)
with col_ref:
    with st.container(border=True):
        st.subheader(f"Reference: {target.display_name}")
        vp = resolve_video_path(target.rel_path, data_root=get_active_data_root())
        if vp is not None:
            st.video(str(vp))
        else:
            render_video_placeholder(
                title=target.display_name,
                rel_path=target.rel_path,
            )
        st.write("")
        st.caption(target.note)

with col_cam:
    with st.container(border=True):
        st.subheader("Your Practice Attempt")
        render_status_pill(
            "CV Model Ready" if model_ok else "CV Model Not Trained Yet",
            "green" if model_ok else "amber",
        )
        st.write("")

        tab_cam, tab_up = st.tabs(["Webcam Burst (2s)", "Upload Video Clip"])

        result = None
        with tab_cam:
            st.caption("Keep your hand centered with steady lighting, then press Capture.")
            cam_idx = st.number_input("Camera index", min_value=0, max_value=5, value=0, step=1)
            if st.button(
                "Capture 2s Practice Burst",
                type="primary",
                width="stretch",
                disabled=not model_ok,
            ):
                with st.spinner("Recording 2 seconds from webcam..."):
                    frames, err = capture_webcam_burst(camera_index=int(cam_idx), duration_s=2.0)
                if err:
                    st.error(err)
                else:
                    st.image(
                        frames[len(frames) // 2],
                        caption="Middle captured frame",
                        width="stretch",
                    )
                    result = predict_sign(frames)

        with tab_up:
            clip = st.file_uploader(
                "Upload a short signing clip (.mp4, .avi, .mov)",
                type=["mp4", "avi", "mov"],
            )
            if clip is not None and st.button(
                "Analyze Uploaded Clip",
                type="primary",
                width="stretch",
                disabled=not model_ok,
            ):
                with st.spinner("Extracting hand landmarks and predicting..."):
                    result = predict_from_uploaded_video(clip)

        if not model_ok:
            st.caption(
                "To enable live predictions, run `python -m src.numbers.dataset_builder` "
                "and `python -m src.numbers.train_model --allow-single-video-prototype`."
            )

        if result is not None:
            st.divider()
            render_prediction_feedback(result, expected_sign=target.token)
            attempt_no = next_attempt_number(st.session_state, f"practice_{target.token}")
            log_learning_event(
                enabled=st.session_state.get("save_progress", False),
                session_id=get_or_create_session_id(st.session_state),
                event_type="practice",
                question_type="single_sign",
                expected_answer=target.token,
                learner_answer=target.token,
                model_prediction=result.get("predicted_sign") or "",
                model_confidence=result.get("confidence"),
                model_status=result.get("status", ""),
                is_correct=(
                    (result.get("predicted_sign") == target.token)
                    if result.get("status") == "success"
                    else None
                ),
                attempt_number=attempt_no,
            )

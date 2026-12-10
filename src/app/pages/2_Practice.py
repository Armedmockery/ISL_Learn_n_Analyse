"""Practice page: perform a sign in front of the live webcam and inspect feedback."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from src.app.components.data_loader import get_lesson_catalog, resolve_or_fetch_video_path
from src.app.components.event_logger import (
    get_or_create_session_id,
    log_learning_event,
    next_attempt_number,
    reset_attempt_counter,
)
from src.app.components.inference_ui import (
    render_prediction_feedback,
    run_live_camera_session,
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

st.set_page_config(page_title="Practice a Sign", page_icon="🎥", layout="wide")
apply_theme()
render_sidebar_controls()
render_hero(
    "2. Live Camera Practice",
    "Watch the reference sign on the left, turn on your live camera on the right, and perform the sign in real time.",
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

if st.session_state.get("practice_last_target") != target.token:
    st.session_state["practice_last_target"] = target.token
    st.session_state.pop("practice_last_result", None)
    reset_attempt_counter(st.session_state, f"practice_{target.token}")

model_ok = is_model_ready()

col_ref, col_cam = st.columns(2)
with col_ref:
    with st.container(border=True):
        st.subheader(f"Reference: {target.display_name}")
        with st.spinner("Loading reference video..."):
            vp = resolve_or_fetch_video_path(
                target.rel_path,
                data_root=get_active_data_root(),
                auto_fetch=st.session_state.get("auto_fetch_drive", True),
            )
        if vp is not None:
            st.video(str(vp))
        else:
            render_video_placeholder(
                title=target.display_name,
                rel_path=target.rel_path,
                subtitle="Could not fetch this clip from Google Drive right now. Check your internet connection.",
            )
        st.write("")
        st.caption(target.note)

with col_cam:
    with st.container(border=True):
        st.subheader("Live Camera Practice")
        render_status_pill(
            "CV Model Ready" if model_ok else "CV Model Not Trained Yet",
            "green" if model_ok else "amber",
        )
        st.caption("Keep your hand clearly visible and well lit. Turn on Live Camera and perform the sign.")

        c_tog, c_idx = st.columns([2, 1])
        with c_tog:
            live_on = st.toggle(
                "Start Live Camera",
                key="practice_live_cam",
                disabled=not model_ok,
            )
        with c_idx:
            cam_idx = st.number_input("Camera", min_value=0, max_value=5, value=0, step=1)

        if not model_ok:
            st.caption(
                "To enable live predictions, run `python -m src.numbers.dataset_builder` "
                "and `python -m src.numbers.train_model --allow-single-video-prototype`."
            )

        if live_on and model_ok:
            run_live_camera_session(
                toggle_key="practice_live_cam",
                result_state_key="practice_last_result",
                camera_index=int(cam_idx),
                expected_sign=target.token,
                sequence_mode=False,
            )

        last_res = st.session_state.get("practice_last_result")
        if last_res is not None and not live_on:
            st.divider()
            render_prediction_feedback(last_res, expected_sign=target.token)
            if st.button("Save Practice Attempt", type="primary", width="stretch"):
                attempt_no = next_attempt_number(st.session_state, f"practice_{target.token}")
                saved = log_learning_event(
                    enabled=st.session_state.get("save_progress", False),
                    session_id=get_or_create_session_id(st.session_state),
                    event_type="practice",
                    question_type="single_sign",
                    expected_answer=target.token,
                    learner_answer=target.token,
                    model_prediction=last_res.get("predicted_sign") or "",
                    model_confidence=last_res.get("confidence"),
                    model_status=last_res.get("status", ""),
                    is_correct=(
                        (last_res.get("predicted_sign") == target.token)
                        if last_res.get("status") == "success"
                        else None
                    ),
                    attempt_number=attempt_no,
                )
                if saved:
                    st.toast("Practice attempt saved!")
                else:
                    st.info("Enable 'Save anonymised progress' in the sidebar to record attempts.")

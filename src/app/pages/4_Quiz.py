"""Quiz page: test sign recognition and number composition across 4 modes."""

import random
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
    reset_attempt_counter,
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
    render_token_strip,
    render_video_placeholder,
)
from src.numbers import SIGN_CLASSES, compose, predict_sign

st.set_page_config(page_title="ISL Quiz", page_icon="📝", layout="wide")
apply_theme()

if "quiz_score" not in st.session_state:
    st.session_state["quiz_score"] = 0
if "quiz_total" not in st.session_state:
    st.session_state["quiz_total"] = 0

render_sidebar_controls()
render_hero(
    "4. ISL Numbers Quiz",
    "Challenge yourself across Video-to-Label, Label-to-Video, Number Composition, and Webcam/Clip tasks.",
)

sc1, sc2, sc3, sc4 = st.columns(4)
total = st.session_state["quiz_total"]
score = st.session_state["quiz_score"]
acc = (score / total * 100.0) if total > 0 else 0.0
sc1.metric("Questions Answered", total)
sc2.metric("Correct", score)
sc3.metric("Session Accuracy", f"{acc:.1f}%")
with sc4:
    st.write("")
    if st.button("Reset Score", width="stretch"):
        st.session_state["quiz_score"] = 0
        st.session_state["quiz_total"] = 0
        st.rerun()

canonical = get_lesson_catalog(include_extra_numbers=False)
active_root = get_active_data_root()
model_ok = is_model_ready()

mode = st.radio(
    "Quiz Mode:",
    [
        "Composition Challenge",
        "Video-to-Label",
        "Label-to-Video",
        "Webcam / Clip Challenge",
    ],
    horizontal=True,
)


def _record_score(is_correct: bool) -> None:
    st.session_state["quiz_total"] += 1
    if is_correct:
        st.session_state["quiz_score"] += 1


if mode == "Video-to-Label":
    if "quiz_v2l_target" not in st.session_state:
        st.session_state["quiz_v2l_target"] = random.choice(canonical)
    target = st.session_state["quiz_v2l_target"]

    with st.container(border=True):
        c_vid, c_q = st.columns([3, 2])
        with c_vid:
            vp = resolve_video_path(target.rel_path, data_root=active_root)
            if vp is not None:
                st.video(str(vp))
            else:
                render_video_placeholder(
                    title="Mystery Sign Clip",
                    rel_path=target.rel_path,
                    subtitle=(
                        f"Clip duration: {target.duration_s or '?'} s | "
                        "Connect your local ISLRTC folder in the sidebar to play this clip."
                    ),
                )
        with c_q:
            choice = st.selectbox("Which sign is shown?", SIGN_CLASSES)
            b1, b2 = st.columns(2)
            if b1.button("Submit Answer", type="primary", width="stretch"):
                correct = choice == target.token
                _record_score(correct)
                if correct:
                    st.success(f"Correct! The sign is `{target.display_name}`.")
                else:
                    st.error(
                        f"Incorrect — you chose `{choice}`, expected `{target.display_name}`."
                    )
                st.caption(target.note)
                attempt_no = next_attempt_number(st.session_state, f"v2l_{target.token}")
                log_learning_event(
                    enabled=st.session_state.get("save_progress", False),
                    session_id=get_or_create_session_id(st.session_state),
                    event_type="quiz",
                    question_type="video_to_label",
                    expected_answer=target.token,
                    learner_answer=choice,
                    is_correct=correct,
                    attempt_number=attempt_no,
                )
            if b2.button("Next Question", width="stretch"):
                reset_attempt_counter(st.session_state, f"v2l_{target.token}")
                st.session_state["quiz_v2l_target"] = random.choice(canonical)
                st.rerun()

elif mode == "Label-to-Video":
    if "quiz_l2v_options" not in st.session_state:
        picked_items = random.sample(canonical, k=3)
        st.session_state["quiz_l2v_options"] = picked_items
        st.session_state["quiz_l2v_target"] = random.choice(picked_items)

    options = st.session_state["quiz_l2v_options"]
    target = st.session_state["quiz_l2v_target"]

    st.subheader(f"Find the matching reference video for: **{target.display_name}**")
    opt_cols = st.columns(3)
    labels = ["Option A", "Option B", "Option C"]
    for idx, item in enumerate(options):
        with opt_cols[idx]:
            with st.container(border=True):
                st.markdown(f"**{labels[idx]}**")
                vp = resolve_video_path(item.rel_path, data_root=active_root)
                if vp is not None:
                    st.video(str(vp))
                else:
                    render_video_placeholder(
                        title=labels[idx],
                        rel_path=item.rel_path,
                        subtitle=f"Duration: {item.duration_s or '?'} s | Set video folder in sidebar to preview.",
                    )

    chosen_label = st.radio("Select the matching option:", labels, horizontal=True)
    chosen_item = options[labels.index(chosen_label)]

    b1, b2 = st.columns(2)
    if b1.button("Submit Selection", type="primary", width="stretch"):
        correct = chosen_item.token == target.token
        _record_score(correct)
        if correct:
            st.success(f"Correct! {chosen_label} matches `{target.display_name}`.")
        else:
            right_label = labels[next(i for i, o in enumerate(options) if o.token == target.token)]
            st.error(
                f"Not quite — {chosen_label} is `{chosen_item.display_name}`. "
                f"The matching sign was **{right_label}**."
            )
        attempt_no = next_attempt_number(st.session_state, f"l2v_{target.token}")
        log_learning_event(
            enabled=st.session_state.get("save_progress", False),
            session_id=get_or_create_session_id(st.session_state),
            event_type="quiz",
            question_type="label_to_video",
            expected_answer=target.token,
            learner_answer=chosen_item.token,
            is_correct=correct,
            attempt_number=attempt_no,
        )
    if b2.button("New Label-to-Video Question", width="stretch"):
        reset_attempt_counter(st.session_state, f"l2v_{target.token}")
        picked_items = random.sample(canonical, k=3)
        st.session_state["quiz_l2v_options"] = picked_items
        st.session_state["quiz_l2v_target"] = random.choice(picked_items)
        st.rerun()

elif mode == "Composition Challenge":
    challenges = [
        (30, ["3", "0"]),
        (500, ["5", "Hundred"]),
        (2000, ["2", "Thousand"]),
        (10000, ["1", "0", "Thousand"]),
        (1200, ["1", "Thousand", "2", "Hundred"]),
        (100000, ["1", "Lakh"]),
    ]
    if "quiz_comp_idx" not in st.session_state:
        st.session_state["quiz_comp_idx"] = 0
    if "quiz_comp_tokens" not in st.session_state:
        st.session_state["quiz_comp_tokens"] = []

    target_val, expected_tokens = challenges[st.session_state["quiz_comp_idx"] % len(challenges)]

    with st.container(border=True):
        st.subheader(f"Compose the number: **{target_val:,}**")
        render_token_strip(st.session_state["quiz_comp_tokens"])

        dcols = st.columns(7)
        for idx, tok in enumerate(SIGN_CLASSES):
            if dcols[idx % 7].button(tok, key=f"qpad_{tok}", width="stretch"):
                st.session_state["quiz_comp_tokens"].append(tok)
                st.rerun()

        a1, a2, a3, a4 = st.columns(4)
        if a1.button("Undo", width="stretch") and st.session_state["quiz_comp_tokens"]:
            st.session_state["quiz_comp_tokens"].pop()
            st.rerun()
        if a2.button("Clear", width="stretch"):
            st.session_state["quiz_comp_tokens"] = []
            st.rerun()
        if a3.button("Check Composition", type="primary", width="stretch"):
            tokens = st.session_state["quiz_comp_tokens"]
            if not tokens:
                st.warning("Add at least one sign token before checking.")
            else:
                try:
                    val = compose(tokens)
                    correct = val == target_val
                    _record_score(correct)
                    if correct:
                        st.success(
                            f"Correct! `{tokens}` composes to **{val:,}** "
                            f"(canonical example: `{expected_tokens}`)."
                        )
                    else:
                        st.error(
                            f"`{tokens}` composes to **{val:,}**, expected **{target_val:,}**. "
                            f"Hint: try `{expected_tokens}`."
                        )
                    attempt_no = next_attempt_number(st.session_state, f"comp_quiz_{target_val}")
                    log_learning_event(
                        enabled=st.session_state.get("save_progress", False),
                        session_id=get_or_create_session_id(st.session_state),
                        event_type="quiz",
                        question_type="composition_quiz",
                        expected_answer=str(target_val),
                        learner_answer=",".join(tokens),
                        is_correct=correct,
                        attempt_number=attempt_no,
                    )
                except ValueError as exc:
                    st.error(f"Invalid token sequence: {exc}")
        if a4.button("Next Challenge", width="stretch"):
            reset_attempt_counter(st.session_state, f"comp_quiz_{target_val}")
            st.session_state["quiz_comp_idx"] += 1
            st.session_state["quiz_comp_tokens"] = []
            st.rerun()

else:
    if "quiz_cam_target" not in st.session_state:
        st.session_state["quiz_cam_target"] = random.choice(canonical)
    target = st.session_state["quiz_cam_target"]

    with st.container(border=True):
        st.subheader(f"Perform the sign for: **{target.display_name}**")
        render_status_pill(
            "CV Model Ready" if model_ok else "CV Model Not Trained Yet",
            "green" if model_ok else "amber",
        )
        st.caption(
            "Model predictions are logged separately from your own self-check so a camera/model mistake is not silently counted as a learner error."
        )

        result = None
        c_cam, c_up = st.columns(2)
        with c_cam:
            if st.button(
                "Capture 2s Challenge Burst",
                type="primary",
                width="stretch",
                disabled=not model_ok,
            ):
                frames, err = capture_webcam_burst(duration_s=2.0)
                if err:
                    st.error(err)
                else:
                    result = predict_sign(frames)
        with c_up:
            up = st.file_uploader(
                "Or upload challenge clip",
                type=["mp4", "avi", "mov"],
                disabled=not model_ok,
            )
            if up is not None and st.button(
                "Check Uploaded Challenge",
                width="stretch",
                disabled=not model_ok,
            ):
                result = predict_from_uploaded_video(up)

        if result is not None:
            st.session_state["quiz_cam_last_result"] = result
            if result.get("status") == "success":
                _record_score(result.get("predicted_sign") == target.token)

        pending_res = st.session_state.get("quiz_cam_last_result")
        if pending_res is not None:
            st.divider()
            render_prediction_feedback(pending_res, expected_sign=target.token)
            self_confirm = st.radio(
                "Self-check: did you perform the target sign accurately?",
                ["Yes", "No", "Unsure"],
                horizontal=True,
                key="quiz_cam_self_confirm",
            )
            if st.button("Save Challenge Attempt", type="primary"):
                attempt_no = next_attempt_number(st.session_state, f"cam_quiz_{target.token}")
                saved = log_learning_event(
                    enabled=st.session_state.get("save_progress", False),
                    session_id=get_or_create_session_id(st.session_state),
                    event_type="quiz",
                    question_type="webcam_challenge",
                    expected_answer=target.token,
                    learner_answer=self_confirm,
                    model_prediction=pending_res.get("predicted_sign") or "",
                    model_confidence=pending_res.get("confidence"),
                    model_status=pending_res.get("status", ""),
                    is_correct=(
                        (pending_res.get("predicted_sign") == target.token)
                        if pending_res.get("status") == "success"
                        else None
                    ),
                    attempt_number=attempt_no,
                )
                if saved:
                    st.toast("Challenge attempt saved!")
                else:
                    st.info("Enable 'Save anonymised progress' in the sidebar to record attempts.")
        if st.button("New Target Sign"):
            reset_attempt_counter(st.session_state, f"cam_quiz_{target.token}")
            st.session_state.pop("quiz_cam_last_result", None)
            st.session_state["quiz_cam_target"] = random.choice(canonical)
            st.rerun()

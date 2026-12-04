"""Build a Number page: compose multi-sign ISL number sequences."""

import sys
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from src.app.components.data_loader import load_composition_tests
from src.app.components.event_logger import (
    get_or_create_session_id,
    log_learning_event,
    next_attempt_number,
)
from src.app.components.inference_ui import capture_webcam_burst
from src.app.components.ui_theme import (
    apply_theme,
    is_model_ready,
    render_hero,
    render_sidebar_controls,
    render_status_pill,
    render_token_strip,
)
from src.numbers import NumberSequenceRecognizer, SIGN_CLASSES, compose

st.set_page_config(page_title="Build a Number", page_icon="🔢", layout="wide")
apply_theme()
render_sidebar_controls()
render_hero(
    "3. Build a Number (Composition)",
    "Assemble multi-sign ISL numbers with the sign keypad or sequence recognizer and verify Indian place-value composition.",
)

if "token_seq" not in st.session_state:
    st.session_state["token_seq"] = []

presets = [30, 500, 1200, 10000, 100000, 345200]
pcol1, pcol2 = st.columns([2, 1])
with pcol1:
    target_num = st.number_input(
        "Target number to build (for self-check):", min_value=0, value=1200, step=1
    )
with pcol2:
    preset_choice = st.selectbox("Quick target examples:", ["Custom"] + [str(p) for p in presets])
    if preset_choice != "Custom":
        target_num = int(preset_choice)

model_ok = is_model_ready()

col_left, col_right = st.columns(2)
with col_left:
    with st.container(border=True):
        st.subheader("Sign Token Keypad")
        st.caption("Tap digits and place-value signs in signing order:")

        digit_cols = st.columns(5)
        for idx, tok in enumerate(SIGN_CLASSES[:10]):
            if digit_cols[idx % 5].button(tok, key=f"pad_{tok}", width="stretch"):
                st.session_state["token_seq"].append(tok)

        place_cols = st.columns(4)
        for idx, tok in enumerate(SIGN_CLASSES[10:]):
            if place_cols[idx].button(
                tok, key=f"pad_{tok}", width="stretch", type="secondary"
            ):
                st.session_state["token_seq"].append(tok)

        b1, b2 = st.columns(2)
        if b1.button("Undo Last", width="stretch") and st.session_state["token_seq"]:
            st.session_state["token_seq"].pop()
        if b2.button("Clear All", width="stretch"):
            st.session_state["token_seq"] = []

    with st.container(border=True):
        st.subheader("Or Recognize via CV")
        render_status_pill(
            "CV Model Ready" if model_ok else "CV Model Not Trained Yet",
            "green" if model_ok else "amber",
        )
        st.write("")
        if st.button(
            "Capture 2s Sign & Append",
            type="primary",
            width="stretch",
            disabled=not model_ok,
        ):
            frames, err = capture_webcam_burst(duration_s=2.0)
            if err:
                st.error(err)
            else:
                rec = NumberSequenceRecognizer()
                try:
                    step = rec.predict(frames, update_sequence=False)
                finally:
                    rec.close()
                if step["status"] in ("success", "uncertain") and step["predicted_sign"]:
                    st.session_state["token_seq"].append(step["predicted_sign"])
                    st.info(
                        f"Appended `{step['predicted_sign']}` ({step['confidence'] * 100:.1f}%)"
                    )
                else:
                    st.warning(step["message"])

        seq_clips = st.file_uploader(
            "Upload ordered clips (one clip per sign)",
            type=["mp4", "avi", "mov"],
            accept_multiple_files=True,
            disabled=not model_ok,
        )
        if seq_clips and st.button(
            "Recognize Uploaded Sequence",
            width="stretch",
            disabled=not model_ok,
        ):
            rec = NumberSequenceRecognizer()
            tokens = []
            try:
                for idx, f in enumerate(seq_clips):
                    with tempfile.NamedTemporaryFile(
                        delete=False, suffix=Path(f.name).suffix
                    ) as tmp:
                        tmp.write(f.getbuffer())
                        p = Path(tmp.name)
                    try:
                        res = rec.predict(p, timestamp_s=float(idx), update_sequence=False)
                        if res.get("predicted_sign"):
                            tokens.append(res["predicted_sign"])
                    finally:
                        p.unlink(missing_ok=True)
            finally:
                rec.close()
            st.session_state["token_seq"] = tokens

        if not model_ok:
            st.caption("Use the Sign Token Keypad above, or train Member 2's CV model to unlock webcam recognition.")

with col_right:
    with st.container(border=True):
        st.subheader("Live Token Sequence & Composed Value")
        tokens = st.session_state["token_seq"]
        render_token_strip(tokens)

        if tokens:
            try:
                composed = compose(tokens)
                m1, m2 = st.columns(2)
                m1.metric("Composed Number", f"{composed:,}")
                m2.metric("Target Number", f"{int(target_num):,}")
                matched = composed == int(target_num)
                if matched:
                    st.success(f"Exact match with target `{int(target_num):,}`!")
                else:
                    st.info(
                        f"Current value is `{composed:,}`; target is `{int(target_num):,}`."
                    )
                if st.button("Record Composition Attempt", type="primary", width="stretch"):
                    attempt_no = next_attempt_number(st.session_state, f"comp_builder_{int(target_num)}")
                    saved = log_learning_event(
                        enabled=st.session_state.get("save_progress", False),
                        session_id=get_or_create_session_id(st.session_state),
                        event_type="composition",
                        question_type="number_builder",
                        expected_answer=str(int(target_num)),
                        learner_answer=",".join(tokens),
                        model_prediction=str(composed),
                        is_correct=matched,
                        attempt_number=attempt_no,
                    )
                    if saved:
                        st.toast("Composition attempt saved!")
                    else:
                        st.info("Enable 'Save anonymised progress' in the sidebar to record attempts.")
            except ValueError as exc:
                st.error(f"Invalid composition sequence: {exc}")

with st.expander("Verified ISLRTC Composition Examples (`composition_tests.csv`)"):
    st.dataframe(load_composition_tests(), width="stretch")

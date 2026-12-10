"""Home page for the ISL Numbers Learning & Analysis App (Module 3)."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from src.app.components.ui_theme import (
    apply_theme,
    get_active_data_root,
    is_model_ready,
    render_hero,
    render_sidebar_controls,
    render_status_pill,
    render_token_strip,
)
from src.numbers import SIGN_CLASSES
from src.numbers.config import NUMBERS_MANIFEST_PATH

st.set_page_config(
    page_title="ISL Learn & Analyse",
    page_icon="🤟",
    layout="wide",
)

apply_theme()
render_sidebar_controls()
render_hero(
    "Indian Sign Language — Number Learning Studio",
    "Explore ISLRTC reference signs, practice with webcam or video recognition, compose multi-sign Indian numbers, and test your mastery.",
)

st.subheader("Learning Modules")
c1, c2, c3, c4 = st.columns(4)
with c1:
    with st.container(border=True):
        st.markdown("### 1. Learn")
        st.caption("Watch ISLRTC reference videos and study the 14 canonical signs.")
        st.page_link("pages/1_Learn.py", label="Open Lessons", icon="📘")
with c2:
    with st.container(border=True):
        st.markdown("### 2. Practice")
        st.caption("Perform signs in front of your live camera for instant CV feedback.")
        st.page_link("pages/2_Practice.py", label="Start Practice", icon="🎥")
with c3:
    with st.container(border=True):
        st.markdown("### 3. Build Numbers")
        st.caption("Combine digits and place-value signs into Indian numbers.")
        st.page_link("pages/3_Build_Number.py", label="Open Builder", icon="🔢")
with c4:
    with st.container(border=True):
        st.markdown("### 4. Quiz")
        st.caption("Test yourself across Video, Label, Composition, and Webcam modes.")
        st.page_link("pages/4_Quiz.py", label="Take Quiz", icon="📝")

with st.container(border=True):
    d1, d2 = st.columns([3, 1])
    with d1:
        st.markdown("### 5. Integrated Analytics Dashboard & Learner Progress")
        st.caption(
            "Inspect whole-dataset EDA (Member 1), Numbers CV evaluation (Member 2), number-composition audits, and consented learning analytics (Members 3 & 4)."
        )
    with d2:
        st.page_link("pages/6_Dashboard.py", label="Open Analytics Dashboard", icon="📊")
        st.page_link("pages/5_Progress.py", label="View My Progress", icon="📈")

st.divider()
col_rules, col_status = st.columns([3, 2])

with col_rules:
    with st.container(border=True):
        st.subheader("14 Core Signs & Composition Rule")
        st.caption("Verified from ISLRTC Numbers videos (no separate '00' or '000' signs):")
        render_token_strip(SIGN_CLASSES)
        st.markdown(
            """
            - **Digits (`0`–`9`)** join left-to-right, and **place-value signs** (`Hundred`, `Thousand`, `Lakh`, `Crore`) multiply or bank each section.
            - **Examples:** `3` + `0` = **30** &nbsp;|&nbsp; `5` + `Hundred` = **500** &nbsp;|&nbsp; `1` + `0` + `Thousand` = **10,000**.
            """
        )

with col_status:
    with st.container(border=True):
        st.subheader("System Status")
        active_root = get_active_data_root()
        vid_ok = active_root.exists() and (active_root / "Numbers").exists()
        model_ok = is_model_ready()
        manifest_ok = NUMBERS_MANIFEST_PATH.exists()

        s1, s2 = st.columns(2)
        with s1:
            st.caption("Manifests")
            render_status_pill("Loaded" if manifest_ok else "Missing", "green" if manifest_ok else "amber")
        with s2:
            st.caption("CV Model")
            render_status_pill("Ready" if model_ok else "Not trained", "green" if model_ok else "blue")

        st.write("")
        st.caption("Reference Videos")
        auto_drive = st.session_state.get("auto_fetch_drive", True)
        render_status_pill(
            "Connected (Local)" if vid_ok else ("Google Drive Auto-Fetch Ready" if auto_drive else "Offline / Local Only"),
            "green" if (vid_ok or auto_drive) else "blue",
        )
        st.caption(
            "Sign videos stream & cache automatically from the ISLRTC Google Drive dataset when needed."
        )

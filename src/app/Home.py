"""Home page for the ISL Numbers Learning & Analysis App (Module 3)."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from src.app.components.ui_theme import (
    apply_theme,
    render_hero,
    render_sidebar_controls,
    render_token_strip,
)
from src.numbers import SIGN_CLASSES, resolve_data_root
from src.numbers.config import MODELS_NUMBERS_DIR, NUMBERS_MANIFEST_PATH

st.set_page_config(
    page_title="ISL Learn & Analyse",
    page_icon="🤟",
    layout="wide",
)

apply_theme()
render_sidebar_controls()
render_hero(
    "Indian Sign Language — Number Learning Studio",
    "Interactive reference lessons, webcam/clip practice, Indian number composition, and quizzes powered by ISLRTC videos.",
)

st.subheader("Start Learning")
c1, c2, c3, c4 = st.columns(4)
with c1:
    with st.container(border=True):
        st.markdown("### 1. Learn")
        st.caption("Watch ISLRTC reference videos and study the 14 core number signs.")
        st.page_link("pages/1_Learn.py", label="Open Lessons", icon="📘")
with c2:
    with st.container(border=True):
        st.markdown("### 2. Practice")
        st.caption("Sign in front of your webcam or upload a clip for instant CV feedback.")
        st.page_link("pages/2_Practice.py", label="Start Practice", icon="🎥")
with c3:
    with st.container(border=True):
        st.markdown("### 3. Build Numbers")
        st.caption("Combine digits and Indian place-value signs into full numbers.")
        st.page_link("pages/3_Build_Number.py", label="Open Builder", icon="🔢")
with c4:
    with st.container(border=True):
        st.markdown("### 4. Quiz")
        st.caption("Test yourself across video, label, composition, and webcam challenges.")
        st.page_link("pages/4_Quiz.py", label="Take Quiz", icon="📝")

st.divider()
col_rules, col_status = st.columns([3, 2])

with col_rules:
    st.subheader("14 Core Signs & Composition Convention")
    st.caption("Verified from ISLRTC Numbers videos (no separate '00' or '000' signs):")
    render_token_strip(SIGN_CLASSES)
    st.markdown(
        """
        - **Digits (`0`–`9`)** combine left-to-right, and **place-value signs** (`Hundred`, `Thousand`, `Lakh`, `Crore`) multiply or bank each section.
        - **Examples:** `3` + `0` = **30** &nbsp;|&nbsp; `5` + `Hundred` = **500** &nbsp;|&nbsp; `1` + `0` + `Thousand` = **10,000**.
        """
    )

with col_status:
    st.subheader("Workspace Readiness")
    data_root = resolve_data_root()
    model_ready = (MODELS_NUMBERS_DIR / "best_model.joblib").exists()
    manifest_ready = NUMBERS_MANIFEST_PATH.exists()
    with st.container(border=True):
        st.write(f"**Numbers Manifest:** {'Loaded' if manifest_ready else 'Missing'}")
        st.write(
            f"**Dataset Videos (`ISL_DATA_ROOT`):** "
            f"{'Connected' if data_root.exists() else 'Metadata-only mode'}"
        )
        st.caption(f"Path: `{data_root}`")
        st.write(
            f"**Trained CV Model (`best_model.joblib`):** "
            f"{'Ready' if model_ready else 'Not trained yet'}"
        )

st.info(
    "**Attribution & Scope:** Source dataset by ISLRTC (Government of India). "
    "This system focuses on isolated number signs and number composition — it is an educational prototype, not a certified ISL translator."
)

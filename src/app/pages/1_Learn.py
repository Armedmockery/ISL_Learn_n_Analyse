"""Learn page: browse ISLRTC reference videos and number conventions."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from src.app.components.data_loader import get_lesson_catalog, resolve_or_fetch_video_path
from src.app.components.ui_theme import (
    apply_theme,
    get_active_data_root,
    render_hero,
    render_sidebar_controls,
    render_status_pill,
    render_video_placeholder,
)

st.set_page_config(page_title="Learn a Sign", page_icon="📘", layout="wide")
apply_theme()
render_sidebar_controls()
render_hero(
    "1. Learn a Number Sign",
    "Browse the 14 canonical model signs or explore ISLRTC composite single-clip reference numbers.",
)

scope = st.radio(
    "Lesson Group:",
    ["14 Core Model Signs (0–9, Place Values)", "All Single-Clip ISLRTC Numbers"],
    horizontal=True,
)
include_extra = scope.startswith("All")
catalog = get_lesson_catalog(include_extra_numbers=include_extra)

if "selected_lesson_token" not in st.session_state:
    st.session_state["selected_lesson_token"] = catalog[0].token

if not include_extra:
    st.caption("Select any sign below:")
    cols = st.columns(7)
    for idx, item in enumerate(catalog):
        with cols[idx % 7]:
            btn_type = (
                "primary"
                if st.session_state["selected_lesson_token"] == item.token
                else "secondary"
            )
            if st.button(
                item.token,
                key=f"learn_btn_{item.token}",
                width="stretch",
                type=btn_type,
            ):
                st.session_state["selected_lesson_token"] = item.token
                st.rerun()
    lesson = next(
        (i for i in catalog if i.token == st.session_state["selected_lesson_token"]),
        catalog[0],
    )
else:
    labels = [item.display_name for item in catalog]
    selected_label = st.selectbox("Choose a number lesson:", labels)
    lesson = next(item for item in catalog if item.display_name == selected_label)

st.divider()
col_video, col_info = st.columns([3, 2])
with col_video:
    with st.container(border=True):
        with st.spinner("Loading sign video..."):
            video_path = resolve_or_fetch_video_path(
                lesson.rel_path,
                data_root=get_active_data_root(),
                auto_fetch=st.session_state.get("auto_fetch_drive", True),
            )
        if video_path is not None:
            st.video(str(video_path))
        else:
            render_video_placeholder(
                title=f"Sign Reference: {lesson.display_name}",
                rel_path=lesson.rel_path,
                subtitle="Could not fetch this clip from Google Drive right now. Check your internet connection.",
            )

with col_info:
    with st.container(border=True):
        st.subheader(lesson.display_name)
        render_status_pill(
            "Canonical Model Class" if lesson.is_canonical else "Composite ISLRTC Clip",
            "green" if lesson.is_canonical else "blue",
        )
        st.write("")
        m1, m2 = st.columns(2)
        m1.metric("Duration", f"{lesson.duration_s:.2f} s" if lesson.duration_s is not None else "—")
        m2.metric("Resolution", lesson.resolution)
        st.write(f"**Token / Value:** `{lesson.token}`")
        st.write(f"**Dataset Path:** `{lesson.rel_path}`")
        st.info(lesson.note)
        st.page_link("pages/2_Practice.py", label="Practice this sign now", icon="🎥")

"""Progress page: displays consented local practice and quiz activity."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from src.app.components.event_logger import clear_learning_events, load_learning_events
from src.app.components.ui_theme import apply_theme, render_hero, render_sidebar_controls

st.set_page_config(page_title="My Progress", page_icon="📈", layout="wide")
apply_theme()
render_sidebar_controls()
render_hero(
    "5. Learner Progress",
    "Review your recorded practice attempts, number-composition checks, and quiz accuracy.",
)

if not st.session_state.get("save_progress", False):
    st.info(
        "Progress saving is currently OFF. Toggle **Save anonymised progress locally** in the sidebar to record new attempts."
    )

df = load_learning_events()
if df.empty:
    st.write("No recorded attempts yet. Complete a practice or quiz attempt with progress saving enabled.")
else:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Recorded Attempts", len(df))

    quiz_df = df[df["event_type"] == "quiz"]
    has_scored = not quiz_df.empty and quiz_df["is_correct"].notna().any()
    acc = quiz_df["is_correct"].dropna().astype(bool).mean() * 100 if has_scored else 0.0
    c2.metric("Quiz Attempts", len(quiz_df))
    c3.metric("Quiz Accuracy", f"{acc:.1f}%")

    comp_df = df[df["event_type"] == "composition"]
    c4.metric("Composition Checks", len(comp_df))

    st.divider()
    col_chart, col_actions = st.columns([3, 1])
    with col_chart:
        st.subheader("Activity by Type")
        counts = df["event_type"].value_counts()
        st.bar_chart(counts)
    with col_actions:
        st.subheader("Manage Data")
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Progress CSV",
            data=csv_bytes,
            file_name="isl_learning_events.csv",
            mime="text/csv",
            use_container_width=True,
        )
        if st.button("Clear Saved Progress", use_container_width=True):
            clear_learning_events()
            st.success("Cleared local progress log.")
            st.rerun()

    st.subheader("Recent Attempts")
    st.dataframe(df.sort_values("timestamp_utc", ascending=False), use_container_width=True)

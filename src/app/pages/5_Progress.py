"""Progress page: displays consented local practice and quiz activity."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from src.analytics.learning_metrics import compute_learning_analytics
from src.app.components.event_logger import clear_learning_events, load_learning_events
from src.app.components.ui_theme import (
    apply_theme,
    render_hero,
    render_sidebar_controls,
    render_status_pill,
)

st.set_page_config(page_title="My Progress", page_icon="📈", layout="wide")
apply_theme()
render_sidebar_controls()
render_hero(
    "5. Learner Progress",
    "Review your recorded practice attempts, number-composition checks, and quiz accuracy.",
)

saving_on = st.session_state.get("save_progress", False)
render_status_pill(
    "Progress Logging: ON" if saving_on else "Progress Logging: OFF (toggle in sidebar)",
    "green" if saving_on else "blue",
)
st.write("")

df = load_learning_events()
if df.empty:
    with st.container(border=True):
        st.subheader("No Recorded Attempts Yet")
        st.caption(
            "Turn on **Save anonymised progress** in the sidebar, then complete a quiz or number-composition check to see your activity here."
        )
        st.page_link("pages/6_Dashboard.py", label="Open Full Analytics Dashboard", icon="📊")
else:
    summary = compute_learning_analytics(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Recorded Attempts", summary.total_events)
    c2.metric("Quiz Attempts", summary.quiz_attempts)
    c3.metric("Quiz Accuracy", f"{summary.quiz_accuracy_pct:.1f}%")
    c4.metric("Composition Checks", summary.composition_attempts)

    st.divider()
    col_chart, col_actions = st.columns([3, 1])
    with col_chart:
        with st.container(border=True):
            st.subheader("Activity by Type")
            counts = summary.normalized_df["event_type"].value_counts()
            st.bar_chart(counts)
    with col_actions:
        with st.container(border=True):
            st.subheader("Manage Data")
            csv_bytes = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Progress CSV",
                data=csv_bytes,
                file_name="isl_learning_events.csv",
                mime="text/csv",
                width="stretch",
            )
            if st.button("Clear Saved Progress", width="stretch"):
                clear_learning_events()
                st.success("Cleared local progress log.")
                st.rerun()
            st.page_link("pages/6_Dashboard.py", label="Open Full Analytics Dashboard", icon="📊")

    st.subheader("Recent Attempts")
    st.dataframe(df.sort_values("timestamp_utc", ascending=False), width="stretch")

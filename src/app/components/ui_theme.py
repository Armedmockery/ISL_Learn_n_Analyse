"""Shared styling, sidebar controls, and visual components for Module 3."""

from __future__ import annotations

import html
from typing import Sequence

import streamlit as st

from src.app.components.event_logger import get_or_create_session_id

_CUSTOM_CSS = """
<style>
.isl-hero {
    padding: 1.35rem 1.6rem;
    border-radius: 14px;
    background: linear-gradient(135deg, rgba(37, 99, 235, 0.14), rgba(16, 185, 129, 0.12));
    border: 1px solid rgba(120, 140, 180, 0.28);
    margin-bottom: 1.1rem;
}
.isl-hero h1 {
    margin: 0 0 0.35rem 0;
    font-size: 1.95rem;
    line-height: 1.2;
}
.isl-hero p {
    margin: 0;
    opacity: 0.9;
    font-size: 1.02rem;
}
.isl-token-strip {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem;
    padding: 0.75rem 0.9rem;
    border-radius: 10px;
    background: rgba(128, 128, 128, 0.08);
    border: 1px dashed rgba(128, 128, 128, 0.35);
    margin: 0.5rem 0 0.9rem 0;
}
.isl-token-chip {
    display: inline-block;
    padding: 0.28rem 0.7rem;
    border-radius: 999px;
    font-weight: 600;
    font-size: 0.95rem;
    background: rgba(37, 99, 235, 0.18);
    border: 1px solid rgba(37, 99, 235, 0.45);
}
.isl-token-arrow {
    opacity: 0.65;
    font-weight: 600;
}
.isl-badge {
    display: inline-block;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    background: rgba(16, 185, 129, 0.15);
    border: 1px solid rgba(16, 185, 129, 0.4);
}
</style>
"""


def apply_theme() -> None:
    """Inject consistent custom CSS into the current Streamlit page."""
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)


def render_hero(title: str, subtitle: str) -> None:
    """Render a clean styled banner header."""
    safe_title = html.escape(title)
    safe_sub = html.escape(subtitle)
    st.markdown(
        f"""
        <div class="isl-hero">
            <h1>{safe_title}</h1>
            <p>{safe_sub}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_token_strip(tokens: Sequence[str]) -> None:
    """Render a visual chip sequence for composed ISL number tokens."""
    if not tokens:
        st.caption("No tokens selected yet. Use the keypad or recognition controls to build a number.")
        return
    parts: list[str] = []
    for idx, tok in enumerate(tokens):
        if idx > 0:
            parts.append('<span class="isl-token-arrow">&rarr;</span>')
        parts.append(f'<span class="isl-token-chip">{html.escape(str(tok))}</span>')
    st.markdown(f'<div class="isl-token-strip">{"".join(parts)}</div>', unsafe_allow_html=True)


def render_sidebar_controls() -> None:
    """Render consistent privacy toggle and session info across all pages."""
    with st.sidebar:
        st.header("Privacy & Session")
        if "save_progress" not in st.session_state:
            st.session_state["save_progress"] = False
        st.session_state["save_progress"] = st.checkbox(
            "Save anonymised progress locally",
            value=st.session_state["save_progress"],
            help="Logs derived predictions & quiz outcomes to data/analytics/learning_events.csv (never raw webcam video).",
        )
        sid = get_or_create_session_id(st.session_state)
        st.caption(f"Session ID: `{sid}`")

        if "quiz_total" in st.session_state and st.session_state["quiz_total"] > 0:
            score = st.session_state.get("quiz_score", 0)
            total = st.session_state["quiz_total"]
            st.metric("Session Quiz Score", f"{score} / {total}")

        st.divider()
        st.caption(
            "Source: ISLRTC Indian Sign Language Dictionary (Govt. of India). "
            "Educational prototype — not a certified ISL assessment."
        )

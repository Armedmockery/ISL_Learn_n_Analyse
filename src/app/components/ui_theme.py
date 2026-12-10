"""Shared styling, sidebar controls, and visual components for Module 3."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Optional, Sequence

import streamlit as st
import streamlit.components.v1 as components

from src.app.components.event_logger import get_or_create_session_id
from src.numbers import resolve_data_root
from src.numbers.config import MODELS_NUMBERS_DIR

ISLRTC_DRIVE_URL = (
    "https://drive.google.com/drive/folders/1U-Pr4r1-cupgNOOq9NH_uTsQnPSVEKco"
)

_CUSTOM_CSS = """
<style>
/* Tighten default Streamlit top whitespace */
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.75rem;
    max-width: 1280px;
}

/* Sidebar polish */
section[data-testid="stSidebar"] {
    border-right: 1px solid #E2E8F0;
    background-color: #FFFFFF;
}

/* Hero banner */
.isl-hero {
    padding: 1.5rem 1.85rem;
    border-radius: 16px;
    background: linear-gradient(125deg, #EFF6FF 0%, #F0FDF4 55%, #ECFEFF 100%);
    border: 1px solid #CBD5E1;
    box-shadow: 0 6px 18px rgba(15, 23, 42, 0.05);
    margin-bottom: 1.35rem;
}
.isl-hero h1 {
    margin: 0 0 0.35rem 0;
    font-size: 1.85rem;
    font-weight: 700;
    color: #0F172A;
    letter-spacing: -0.02em;
}
.isl-hero p {
    margin: 0;
    color: #334155;
    font-size: 1.0rem;
    line-height: 1.55;
}

/* Card & button polish */
div[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 14px !important;
    border-color: #E2E8F0 !important;
    background-color: #FFFFFF;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
}
.stButton > button {
    border-radius: 10px;
    font-weight: 600;
    transition: transform 0.12s ease, box-shadow 0.12s ease;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 10px rgba(37, 99, 235, 0.14);
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%);
    border: 1px solid #E2E8F0;
    border-top: 3px solid #2563EB;
    border-radius: 12px;
    padding: 0.85rem 1.05rem;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03);
}

/* Modern pill tabs for dashboard navigation */
button[data-baseweb="tab"] {
    border-radius: 10px 10px 0 0 !important;
    padding: 0.55rem 1.05rem !important;
    font-weight: 600 !important;
    color: #475569 !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #1D4ED8 !important;
    background-color: #EFF6FF !important;
}

/* Data-source banner inside dashboard tabs */
.isl-source-banner {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    padding: 0.65rem 1rem;
    border-radius: 10px;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-left: 4px solid #2563EB;
    margin-bottom: 1rem;
    font-size: 0.88rem;
    color: #334155;
}
.isl-source-banner strong {
    color: #0F172A;
}

/* Token chips */
.isl-token-strip {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem;
    padding: 0.85rem 1rem;
    border-radius: 12px;
    background: #F8FAFC;
    border: 1px dashed #CBD5E1;
    margin: 0.5rem 0 1rem 0;
}
.isl-token-chip {
    display: inline-block;
    padding: 0.3rem 0.78rem;
    border-radius: 999px;
    font-weight: 600;
    font-size: 0.92rem;
    color: #1E40AF;
    background: #DBEAFE;
    border: 1px solid #93C5FD;
}
.isl-token-arrow {
    color: #64748B;
    font-weight: 600;
}

/* Status pills */
.isl-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.22rem 0.68rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
}
.isl-pill-green {
    color: #065F46;
    background: #D1FAE5;
    border: 1px solid #A7F3D0;
}
.isl-pill-blue {
    color: #1E40AF;
    background: #DBEAFE;
    border: 1px solid #BFDBFE;
}
.isl-pill-amber {
    color: #92400E;
    background: #FEF3C7;
    border: 1px solid #FDE68A;
}

/* Clean 16:9 video placeholder when raw Drive videos aren't connected yet */
.isl-video-placeholder {
    aspect-ratio: 16 / 9;
    border-radius: 12px;
    background: linear-gradient(145deg, #0F172A 0%, #1E293B 100%);
    color: #F8FAFC;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 1.5rem;
    border: 1px solid #334155;
}
.isl-video-placeholder .isl-vp-title {
    font-size: 1.25rem;
    font-weight: 700;
    margin-bottom: 0.4rem;
}
.isl-video-placeholder .isl-vp-sub {
    font-size: 0.9rem;
    color: #CBD5E1;
    max-width: 440px;
    line-height: 1.45;
}
.isl-video-placeholder code {
    background: rgba(255, 255, 255, 0.12);
    color: #93C5FD;
    padding: 0.12rem 0.4rem;
    border-radius: 6px;
}
</style>
"""


def apply_theme() -> None:
    """Inject consistent custom CSS into the current Streamlit page."""
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)


def get_active_data_root() -> Path:
    """Return user-configured dataset path from session state, or default resolution."""
    custom = st.session_state.get("custom_data_root", "").strip()
    if custom:
        return Path(custom).expanduser()
    return resolve_data_root()


def is_model_ready() -> bool:
    """Return True if live pose matcher, trained CV model, or Drive auto-fetch is ready."""
    return (
        (MODELS_NUMBERS_DIR / "live_reference_bank.npz").exists()
        or (MODELS_NUMBERS_DIR / "best_model.joblib").exists()
        or bool(st.session_state.get("auto_fetch_drive", True))
    )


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


def render_status_pill(text: str, tone: str = "blue") -> None:
    """Render a compact pill badge ('green', 'blue', or 'amber')."""
    cls = {
        "green": "isl-pill isl-pill-green",
        "amber": "isl-pill isl-pill-amber",
    }.get(tone, "isl-pill isl-pill-blue")
    st.markdown(f'<span class="{cls}">{html.escape(text)}</span>', unsafe_allow_html=True)


def render_source_banner(source_label: str, scope_note: str) -> None:
    """Display clear data-source attribution inside each dashboard analytical tab."""
    st.markdown(
        f"""
        <div class="isl-source-banner">
            <div><strong>Data Source:</strong> {html.escape(source_label)}</div>
            <div>{html.escape(scope_note)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_video_placeholder(
    title: str,
    rel_path: str,
    subtitle: Optional[str] = None,
) -> None:
    """Render a clean dark media card instead of a loud warning banner."""
    sub = subtitle or (
        "Connect your downloaded ISLRTC folder in the left sidebar to stream this clip locally."
    )
    st.markdown(
        f"""
        <div class="isl-video-placeholder">
            <div class="isl-vp-title">{html.escape(title)}</div>
            <div class="isl-vp-sub">
                {html.escape(sub)}<br/><br/>
                Expected clip: <code>{html.escape(rel_path)}</code>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_reference_video(
    rel_path: str,
    title: str,
    data_root: Optional[Path] = None,
    auto_fetch: bool = True,
    height: int = 360,
    fallback_subtitle: Optional[str] = None,
) -> None:
    """Play clip from local disk, Drive download, or Google Drive's embedded preview player."""
    from src.app.components.data_loader import resolve_or_fetch_video_path
    from src.app.components.drive_fetcher import get_drive_file_id, get_drive_preview_url

    vp = resolve_or_fetch_video_path(rel_path, data_root=data_root, auto_fetch=auto_fetch)
    if vp is not None:
        st.video(str(vp))
        return

    if auto_fetch:
        file_id = get_drive_file_id(rel_path)
        if file_id:
            components.iframe(get_drive_preview_url(file_id), height=height)
            st.caption("Streaming directly from Google Drive player")
            return

    render_video_placeholder(
        title=title,
        rel_path=rel_path,
        subtitle=fallback_subtitle,
    )


def render_token_strip(tokens: Sequence[str]) -> None:
    """Render a visual chip sequence for composed ISL number tokens."""
    if not tokens:
        st.caption("No tokens selected yet. Tap signs on the keypad or use recognition.")
        return
    parts: list[str] = []
    for idx, tok in enumerate(tokens):
        if idx > 0:
            parts.append('<span class="isl-token-arrow">&rarr;</span>')
        parts.append(f'<span class="isl-token-chip">{html.escape(str(tok))}</span>')
    st.markdown(f'<div class="isl-token-strip">{"".join(parts)}</div>', unsafe_allow_html=True)


def render_sidebar_controls() -> None:
    """Render Google Drive sync controls, privacy toggle, and status in the sidebar."""
    with st.sidebar:
        st.subheader("Video Source (Google Drive)")
        if "auto_fetch_drive" not in st.session_state:
            st.session_state["auto_fetch_drive"] = True
        st.session_state["auto_fetch_drive"] = st.toggle(
            "Auto-fetch videos from Google Drive",
            value=st.session_state["auto_fetch_drive"],
            help="Automatically fetches each ISLRTC sign video on demand from the root Google Drive dataset link.",
        )

        default_root = str(resolve_data_root())
        if "custom_data_root" not in st.session_state:
            st.session_state["custom_data_root"] = default_root

        active_root = get_active_data_root()
        cached_count = sum(
            1
            for rel in (
                "Z/Zero.mp4",
                "Numbers/1_One.mp4",
                "Numbers/2_Two.mp4",
                "Numbers/3_Three.mp4",
                "Numbers/4_Four.mp4",
                "Numbers/5_Five.mp4",
                "Numbers/6_Six.mp4",
                "Numbers/7_Seven.mp4",
                "Numbers/8_Eight.mp4",
                "Numbers/9_Nine.mp4",
                "Numbers/100_Hundred.mp4",
                "Numbers/1000_Thousand.mp4",
                "Numbers/100000_One_Lakh.mp4",
                "Numbers/10000000_One_Crore.mp4",
            )
            if (active_root / rel).exists()
        )
        model_ok = is_model_ready()
        vid_label = (
            f"Drive Auto-Fetch ({cached_count}/14 cached)"
            if st.session_state["auto_fetch_drive"]
            else f"Local Only ({cached_count}/14 ready)"
        )
        st.caption(
            f"Videos: {vid_label}  |  CV Model: {'Ready' if model_ok else 'Not trained'}"
        )

        if st.button("Sync All 14 Core Videos from Drive", width="stretch"):
            from src.app.components.drive_fetcher import fetch_all_canonical_videos

            try:
                with st.spinner("Fetching 14 sign videos from ISLRTC Google Drive..."):
                    paths = fetch_all_canonical_videos(data_root=active_root)
                st.success(f"Synced {len(paths)}/14 sign videos!")
                st.rerun()
            except Exception as exc:
                if "quota" in str(exc).lower():
                    st.info(
                        "Google Drive's anonymous download quota is temporarily full; "
                        "videos will stream directly via the embedded Drive player instead."
                    )
                else:
                    st.error(f"Drive sync failed: {exc}")

        with st.expander("Advanced: Local Cache Folder", expanded=False):
            st.session_state["custom_data_root"] = st.text_input(
                "Cache / Dataset Folder",
                value=st.session_state["custom_data_root"],
                placeholder=r"data\raw",
                help="Where Drive-fetched clips are cached locally.",
            )
            st.caption(f"[Open ISLRTC Drive Dataset]({ISLRTC_DRIVE_URL})")

        st.divider()
        st.subheader("Privacy & Session")
        if "save_progress" not in st.session_state:
            st.session_state["save_progress"] = False
        st.session_state["save_progress"] = st.toggle(
            "Save anonymised progress",
            value=st.session_state["save_progress"],
            help="Saves quiz & practice outcomes locally to data/analytics/learning_events.csv (never raw video).",
        )
        sid = get_or_create_session_id(st.session_state)
        st.caption(f"Session ID: `{sid}`")

        if "quiz_total" in st.session_state and st.session_state["quiz_total"] > 0:
            score = st.session_state.get("quiz_score", 0)
            total = st.session_state["quiz_total"]
            st.metric("Quiz Score", f"{score} / {total}")

        st.divider()
        st.caption(
            "Dataset: ISLRTC (Govt. of India). Educational prototype — not a certified ISL assessment."
        )

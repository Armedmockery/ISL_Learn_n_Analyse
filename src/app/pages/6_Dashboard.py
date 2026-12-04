"""Integrated Data Science & Learning Analytics Dashboard (Module 4)."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd
import streamlit as st

from src.analytics import (
    audit_composition_tests,
    classify_composition_error,
    compute_learning_analytics,
    extract_confusion_pairs,
    extract_per_class_metrics,
    filter_dataset_manifest,
    load_dataset_explorer_summary,
    load_dataset_manifest,
    load_model_evaluation_summary,
    load_numbers_dataset_summary,
    summarize_logged_compositions,
)
from src.analytics.charts import (
    build_accuracy_trend_chart,
    build_active_ratio_chart,
    build_canonical_coverage_chart,
    build_collection_bar_chart,
    build_composition_audit_chart,
    build_confusion_heatmap,
    build_duration_summary_chart,
    build_fps_chart,
    build_learning_activity_chart,
    build_letter_distribution_chart,
    build_model_comparison_chart,
    build_numbers_roles_chart,
    build_per_class_f1_chart,
    build_quality_flags_chart,
    build_quiz_mode_chart,
    build_resolution_chart,
    build_tag_types_chart,
    build_top_signs_chart,
)
from src.app.components.event_logger import load_learning_events
from src.app.components.ui_theme import (
    apply_theme,
    render_hero,
    render_sidebar_controls,
    render_source_banner,
    render_status_pill,
    render_token_strip,
)
from src.numbers import SIGN_CLASSES, compose

st.set_page_config(page_title="Analytics Dashboard", page_icon="📊", layout="wide")
apply_theme()
render_sidebar_controls()
render_hero(
    "Integrated ISL Analytics Dashboard",
    "Unified analytical workspace connecting whole-dataset EDA (Part A), Numbers CV & Model Evaluation (Part B), Verified Number Composition, and Consented Learning Analytics (Parts C & D).",
)


@st.cache_data(show_spinner=False)
def _cached_dataset_explorer():
    return load_dataset_explorer_summary()


@st.cache_data(show_spinner=False)
def _cached_full_manifest() -> pd.DataFrame:
    return load_dataset_manifest()


@st.cache_data(show_spinner=False)
def _cached_numbers_summary():
    return load_numbers_dataset_summary()


with st.spinner("Loading project datasets and evaluation summaries..."):
    explorer = _cached_dataset_explorer()
    numbers_sum = _cached_numbers_summary()
    model_eval = load_model_evaluation_summary()
    comp_audit = audit_composition_tests()
    raw_events = load_learning_events()
    learning_sum = compute_learning_analytics(raw_events)

# Top-level cross-module health strip
k1, k2, k3, k4 = st.columns(4)
total_files = int(explorer.kpis.get("Total video files", 0))
k1.metric("ISLRTC Dictionary Files", f"{total_files:,}" if total_files else "—")
k2.metric(
    "Numbers Folder Clips",
    f"{len(numbers_sum.numbers_manifest)}" if not numbers_sum.numbers_manifest.empty else "—",
    delta=f"{len(SIGN_CLASSES)} canonical model signs",
)
eval_label_map = {
    "evaluated": "Evaluated",
    "prototype_only": "Prototype Only",
    "insufficient_data": "Split Blocked",
    "not_trained": "Not Trained Yet",
}
k3.metric("CV Model Status", eval_label_map.get(model_eval.status, model_eval.status))
k4.metric(
    "Learning Events Logged",
    f"{learning_sum.total_events}",
    delta=f"{learning_sum.quiz_accuracy_pct:.1f}% quiz acc" if learning_sum.quiz_attempts else "Opt-in logging",
)

st.write("")

tab_eda, tab_num, tab_eval, tab_comp, tab_learn = st.tabs(
    [
        "1. Dataset Explorer",
        "2. Numbers Dataset",
        "3. Model Evaluation",
        "4. Number Composition",
        "5. Learning Analytics",
    ]
)

# =====================================================================
# TAB 1: DATASET EXPLORER (Member 1 Whole-Dataset EDA)
# =====================================================================
with tab_eda:
    render_source_banner(
        "Member 1 Whole-Dataset EDA (reports/tables/, reports/figures/, data/metadata/dataset_manifest.csv)",
        "Descriptive statistics across the full ISLRTC dictionary — separate from Numbers CV metrics.",
    )

    if explorer.status == "missing":
        st.warning("Member 1 EDA tables were not found under `reports/tables/`.")
    else:
        if explorer.status == "partial":
            st.info(f"Some EDA tables are missing: {', '.join(explorer.missing_sources)}")

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Unique Videos", f"{int(explorer.kpis.get('Unique videos (exact copies removed)', 0)):,}")
        m2.metric("Distinct Labels", f"{int(explorer.kpis.get('Distinct labels', 0)):,}")
        m3.metric("Total Hours", f"{explorer.kpis.get('Total hours of video', 0.0):.1f} h")
        m4.metric("Median Duration", f"{explorer.kpis.get('Median duration (s)', 0.0):.2f} s")
        m5.metric("Exact Duplicates", f"{int(explorer.kpis.get('Exact duplicate copies', 0)):,}")

        st.write("")
        c_col, c_let = st.columns([1, 1.35])
        with c_col:
            if not explorer.videos_per_collection.empty:
                with st.container(border=True):
                    st.plotly_chart(
                        build_collection_bar_chart(explorer.videos_per_collection),
                        width="stretch",
                    )
        with c_let:
            if not explorer.videos_per_letter.empty:
                with st.container(border=True):
                    st.plotly_chart(
                        build_letter_distribution_chart(explorer.videos_per_letter),
                        width="stretch",
                    )

        c_dur, c_qual = st.columns([1.3, 1])
        with c_dur:
            if not explorer.duration_by_collection.empty:
                with st.container(border=True):
                    st.plotly_chart(
                        build_duration_summary_chart(explorer.duration_by_collection),
                        width="stretch",
                    )
        with c_qual:
            if not explorer.quality_flags.empty:
                with st.container(border=True):
                    st.plotly_chart(
                        build_quality_flags_chart(explorer.quality_flags),
                        width="stretch",
                    )

        c_fps, c_res, c_tag = st.columns(3)
        with c_fps:
            if not explorer.fps_counts.empty:
                with st.container(border=True):
                    st.plotly_chart(build_fps_chart(explorer.fps_counts), width="stretch")
        with c_res:
            if not explorer.resolution_counts.empty:
                with st.container(border=True):
                    st.plotly_chart(build_resolution_chart(explorer.resolution_counts), width="stretch")
        with c_tag:
            if not explorer.tag_types.empty:
                with st.container(border=True):
                    st.plotly_chart(build_tag_types_chart(explorer.tag_types), width="stretch")

        with st.container(border=True):
            st.subheader("Interactive Manifest Explorer (`dataset_manifest.csv`)")
            manifest_df = _cached_full_manifest()
            if manifest_df.empty:
                st.info("`data/metadata/dataset_manifest.csv` is not available.")
            else:
                f1, f2, f3, f4 = st.columns([1.2, 1.2, 1.8, 0.8])
                col_opts = ["All"] + sorted(manifest_df["collection"].dropna().astype(str).unique().tolist())
                flag_opts = ["All"] + sorted(manifest_df["quality_flag"].dropna().astype(str).unique().tolist())
                sel_col = f1.selectbox("Collection / Letter", col_opts, key="eda_col_filter")
                sel_flag = f2.selectbox("Quality Flag", flag_opts, key="eda_flag_filter")
                search_q = f3.text_input("Search label or filename", placeholder="e.g. Zero, Degree, Body", key="eda_search")
                reg_only = f4.checkbox("Regional only", key="eda_regional")

                filtered = filter_dataset_manifest(
                    manifest_df,
                    collection=sel_col,
                    quality_flag=sel_flag,
                    search_query=search_q,
                    regional_only=reg_only,
                )
                st.caption(f"Showing **{min(len(filtered), 250):,}** of **{len(filtered):,}** matching records (full dataset: {len(manifest_df):,}).")
                display_cols = [
                    c
                    for c in (
                        "item_id",
                        "collection",
                        "file_name",
                        "label_original",
                        "duration_s",
                        "fps",
                        "resolution",
                        "quality_flag",
                        "is_regional",
                    )
                    if c in filtered.columns
                ]
                st.dataframe(filtered[display_cols].head(250), width="stretch", hide_index=True)

        with st.expander("Member 1 EDA Figures & Written Findings (`reports/findings.md`)"):
            if explorer.figure_paths:
                eda_figs = {k: v for k, v in explorer.figure_paths.items() if not k.startswith("motion_")}
                fig_cols = st.columns(2)
                for idx, (stem, path) in enumerate(eda_figs.items()):
                    with fig_cols[idx % 2]:
                        st.image(str(path), caption=stem, width="stretch")
            if explorer.findings_markdown:
                st.markdown(explorer.findings_markdown)

# =====================================================================
# TAB 2: NUMBERS DATASET (Member 1 Numbers Subset + Member 2 Features)
# =====================================================================
with tab_num:
    render_source_banner(
        "Member 1 Numbers Manifests (numbers_manifest.csv, number_segments.csv, active_windows.csv) + Member 2 Processed Dataset",
        "Focused computer-vision subset: 43 Numbers folder videos + Z/Zero.mp4 mapped to 14 canonical classes.",
    )

    if numbers_sum.manifest_status == "missing":
        st.warning("`data/metadata/numbers_manifest.csv` was not found.")
    else:
        total_num = len(numbers_sum.numbers_manifest)
        singles_n = int(
            (numbers_sum.numbers_manifest["number_role"] == "single_number_sign").sum()
        )
        compilations_n = int(
            (numbers_sum.numbers_manifest["number_role"] == "compilation").sum()
        )
        non_num_n = int(
            (numbers_sum.numbers_manifest["number_role"] == "not_a_number_sign").sum()
        )
        extracted_n = numbers_sum.extraction_summary.get("extracted_samples", 0)

        n1, n2, n3, n4, n5 = st.columns(5)
        n1.metric("Numbers Folder Clips", total_num)
        n2.metric("Single Number Signs", singles_n)
        n3.metric("Compilations", compilations_n)
        n4.metric("Valid Annotated Segments", numbers_sum.valid_segments_count)
        n5.metric(
            "Extracted CV Samples",
            extracted_n if numbers_sum.extraction_status == "ready" else "Not Run",
        )

        if numbers_sum.extraction_status == "not_run":
            st.info(
                "Member 2 feature extraction (`data/processed/numbers/`) has not been executed locally yet because raw Drive videos are external. "
                "Manifest coverage and active-window analytics below reflect Member 1's verified metadata; run `python -m src.numbers.dataset_builder --download-landmarker` once videos are connected."
            )

        c_role, c_cov = st.columns([1, 1.6])
        with c_role:
            if not numbers_sum.role_counts.empty:
                with st.container(border=True):
                    st.plotly_chart(build_numbers_roles_chart(numbers_sum.role_counts), width="stretch")
        with c_cov:
            if not numbers_sum.canonical_coverage.empty:
                with st.container(border=True):
                    st.plotly_chart(build_canonical_coverage_chart(numbers_sum.canonical_coverage), width="stretch")

        c_aw, c_tbl = st.columns([1.15, 1])
        with c_aw:
            if not numbers_sum.active_windows_numbers.empty:
                with st.container(border=True):
                    st.plotly_chart(
                        build_active_ratio_chart(numbers_sum.active_windows_numbers),
                        width="stretch",
                    )
        with c_tbl:
            with st.container(border=True):
                st.subheader("14-Class Coverage & Dataset Limitation")
                st.caption(
                    "Each standalone ISLRTC number sign has only 1 video; additional samples come from segmenting compilations in `number_segments.csv`."
                )
                st.dataframe(numbers_sum.canonical_coverage, width="stretch", hide_index=True)

                st.subheader("Annotated Multi-Sign Segments (`number_segments.csv`)")
                st.dataframe(numbers_sum.number_segments, width="stretch", hide_index=True)

        if numbers_sum.extraction_status == "ready":
            with st.container(border=True):
                st.subheader("Member 2 Hand-Landmark Extraction Quality")
                if not numbers_sum.extracted_features_meta.empty:
                    st.dataframe(numbers_sum.extracted_features_meta, width="stretch", hide_index=True)
                if not numbers_sum.extraction_failures.empty:
                    st.warning(f"{len(numbers_sum.extraction_failures)} extraction failure(s) recorded:")
                    st.dataframe(numbers_sum.extraction_failures, width="stretch", hide_index=True)
                else:
                    st.success("0 extraction failures recorded in `extraction_failures.csv`.")

        with st.expander("Full `numbers_manifest.csv` & Motion Analysis Figures"):
            st.dataframe(numbers_sum.numbers_manifest, width="stretch", hide_index=True)
            if numbers_sum.motion_figures:
                mcols = st.columns(2)
                for idx, (stem, path) in enumerate(numbers_sum.motion_figures.items()):
                    with mcols[idx % 2]:
                        st.image(str(path), caption=stem, width="stretch")

# =====================================================================
# TAB 3: MODEL EVALUATION (Member 2 ML & DTW Outputs)
# =====================================================================
with tab_eval:
    render_source_banner(
        "Member 2 Model Artifacts (models/numbers/ & reports/numbers/)",
        "Video-level evaluation only — frame-level splitting is blocked to prevent signer/background leakage.",
    )

    tone_map = {
        "evaluated": "green",
        "prototype_only": "amber",
        "insufficient_data": "amber",
        "not_trained": "blue",
    }
    render_status_pill(f"Status: {model_eval.status.replace('_', ' ').title()}", tone_map.get(model_eval.status, "blue"))
    st.write("")

    if model_eval.status == "not_trained":
        st.info(model_eval.status_message)
        with st.container(border=True):
            st.subheader("How to Populate Real Evaluation Metrics")
            st.code(
                "python -m src.numbers.dataset_builder --label-mode canonical14 --sample-fps 10.0 --download-landmarker\n"
                "python -m src.numbers.train_model\n"
                "python -m src.numbers.evaluate_model",
                language="bash",
            )
            st.caption(
                "Note: `train_model.py` requires >= 2 unique videos per sign class for an unbiased video-level test split "
                "(or pass `--allow-single-video-prototype` for an explicitly flagged prototype demo)."
            )
    elif model_eval.status in {"prototype_only", "insufficient_data"}:
        st.warning(model_eval.status_message)
        if model_eval.feasibility:
            c_f1, c_f2, c_f3 = st.columns(3)
            c_f1.metric("Samples", model_eval.feasibility.get("n_samples", 0))
            c_f2.metric("Unique Videos", model_eval.feasibility.get("n_unique_videos", 0))
            c_f3.metric("Min Videos / Class", model_eval.feasibility.get("min_videos_per_class", 0))
            vpc = model_eval.feasibility.get("videos_per_class", {})
            if vpc:
                st.dataframe(
                    pd.DataFrame(
                        [{"sign_class": k, "unique_videos": v} for k, v in vpc.items()]
                    ),
                    width="stretch",
                    hide_index=True,
                )
        if model_eval.model_metadata.get("models"):
            with st.expander("Prototype Model Selection Metadata (Not Held-Out Evaluated)"):
                st.json(model_eval.model_metadata["models"])
    else:
        # Full evaluated view
        comp_df = model_eval.model_comparison
        best_row = comp_df.sort_values("macro_f1", ascending=False).iloc[0]
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Best Model (Macro F1)", str(best_row["model"]).upper())
        e2.metric("Test Accuracy", f"{float(best_row['accuracy']) * 100:.1f}%")
        e3.metric("Macro F1", f"{float(best_row['macro_f1']):.3f}")
        e4.metric("Test Samples / Videos", f"{int(best_row['n_test_samples'])} / {model_eval.evaluation_summary.get('n_test_videos', 0)}")

        if model_eval.split_counts:
            st.caption(
                f"Video-grouped split sizes — Train: **{model_eval.split_counts.get('train', 0)}**, "
                f"Validation: **{model_eval.split_counts.get('val', 0)}**, "
                f"Untouched Test: **{model_eval.split_counts.get('test', 0)}**."
            )

        c_mc, c_tbl = st.columns([1.25, 1])
        with c_mc:
            with st.container(border=True):
                st.plotly_chart(build_model_comparison_chart(comp_df), width="stretch")
        with c_tbl:
            with st.container(border=True):
                st.subheader("Model Comparison Summary")
                st.dataframe(comp_df, width="stretch", hide_index=True)

        available_models = comp_df["model"].astype(str).tolist()
        selected_model = st.selectbox("Inspect detailed metrics & confusion matrix for:", available_models)

        per_class_df = extract_per_class_metrics(model_eval.evaluation_summary, selected_model)
        details = model_eval.evaluation_summary.get("details", {}).get(selected_model, {})
        cm = details.get("confusion_matrix")
        labels = per_class_df["sign_class"].tolist() if not per_class_df.empty else model_eval.model_metadata.get("class_labels", [])

        c_pc, c_cm = st.columns(2)
        with c_pc:
            if not per_class_df.empty:
                with st.container(border=True):
                    st.plotly_chart(build_per_class_f1_chart(per_class_df), width="stretch")
                    st.dataframe(per_class_df, width="stretch", hide_index=True)
        with c_cm:
            if cm and labels:
                with st.container(border=True):
                    st.plotly_chart(build_confusion_heatmap(cm, labels, selected_model), width="stretch")
                    pairs_df = extract_confusion_pairs(model_eval.evaluation_summary, selected_model, labels)
                    st.subheader("Top Confused Sign Pairs")
                    if pairs_df.empty:
                        st.success("Zero off-diagonal confusions on the test split.")
                    else:
                        st.dataframe(pairs_df, width="stretch", hide_index=True)

        with st.expander("Raw Classification Report & Saved Confusion Matrix PNGs"):
            if model_eval.classification_report_text:
                st.text(model_eval.classification_report_text)
            if model_eval.confusion_matrix_images:
                img_cols = st.columns(len(model_eval.confusion_matrix_images))
                for idx, (mname, ipath) in enumerate(model_eval.confusion_matrix_images.items()):
                    with img_cols[idx]:
                        st.image(str(ipath), caption=f"Saved PNG: {mname}", width="stretch")

# =====================================================================
# TAB 4: NUMBER COMPOSITION (Rules, Test Cases & Sequence Errors)
# =====================================================================
with tab_comp:
    render_source_banner(
        "Member 1 Verified Rules (composition_tests.csv & src/numbers/composition_rules.py) + Logged App Compositions",
        "Evaluates Indian place-value sequence composition (0–9, Hundred, Thousand, Lakh, Crore).",
    )

    if comp_audit.status == "missing":
        st.warning("`data/metadata/composition_tests.csv` was not found.")
    else:
        ca1, ca2, ca3, ca4 = st.columns(4)
        ca1.metric("Verified Test Cases", comp_audit.total_cases)
        ca2.metric("Exact Matches", comp_audit.exact_matches)
        ca3.metric("Exact Match Rate", f"{comp_audit.exact_match_rate:.1f}%")
        ca4.metric("Video-Verified Cases", comp_audit.video_verified_cases)

        c_audit, c_err = st.columns([1.6, 1])
        with c_audit:
            with st.container(border=True):
                st.subheader("Live Audit of `composition_tests.csv`")
                st.dataframe(comp_audit.results_df, width="stretch", hide_index=True)
        with c_err:
            with st.container(border=True):
                st.plotly_chart(
                    build_composition_audit_chart(comp_audit.error_breakdown),
                    width="stretch",
                )

    with st.container(border=True):
        st.subheader("Interactive Sequence Composition Validator")
        st.caption(
            "Test any comma-separated sign token sequence against `compose()` and inspect error categorization."
        )
        sc1, sc2 = st.columns([2, 1])
        seq_input = sc1.text_input(
            "Token sequence (comma-separated)",
            value="3, Lakh, 4, 5, Thousand, 2, Hundred",
            key="comp_sandbox_seq",
        )
        exp_input = sc2.text_input("Optional expected number", value="345200", key="comp_sandbox_exp")

        tokens = [t.strip() for t in seq_input.split(",") if t.strip()]
        render_token_strip(tokens)
        expected_val = int(exp_input.strip()) if exp_input.strip().isdigit() else None
        composed_val = None
        err_text = None
        try:
            if tokens:
                composed_val = int(compose(tokens))
        except Exception as exc:
            err_text = str(exc)

        category = classify_composition_error(tokens, expected_val, composed_val, err_text)
        r1, r2, r3 = st.columns(3)
        r1.metric("Composed Result", f"{composed_val:,}" if composed_val is not None else "Error")
        r2.metric("Expected Number", f"{expected_val:,}" if expected_val is not None else "—")
        r3.metric("Sequence Outcome", category)
        if err_text:
            st.error(f"Composition rejected ({category}): {err_text}")

    logged_comp = summarize_logged_compositions(learning_sum.normalized_df)
    with st.container(border=True):
        st.subheader("Learner Composition Activity (From `learning_events.csv`)")
        if logged_comp["total_attempts"] == 0:
            st.caption("No learner composition attempts recorded yet. Try **Build a Number** or **Quiz → Composition Challenge** with progress logging enabled.")
        else:
            lc1, lc2, lc3 = st.columns(3)
            lc1.metric("Logged Composition Attempts", logged_comp["total_attempts"])
            lc2.metric("Exact Number Matches", logged_comp["exact_matches"])
            lc3.metric("Learner Match Rate", f"{logged_comp['match_rate']:.1f}%")
            if not logged_comp["breakdown_by_question"].empty:
                st.dataframe(logged_comp["breakdown_by_question"], width="stretch", hide_index=True)

# =====================================================================
# TAB 5: LEARNING ANALYTICS (Member 3 App Event Logs)
# =====================================================================
with tab_learn:
    render_source_banner(
        "Member 3 Interactive App Logs (data/analytics/learning_events.csv)",
        "Opt-in anonymised activity only — measures app engagement and quiz performance, not certified ISL proficiency.",
    )

    if learning_sum.total_events == 0:
        with st.container(border=True):
            st.subheader("No Consented Learning Events Recorded Yet")
            st.info(
                "Turn on **Save anonymised progress** in the left sidebar, then try Practice, Build a Number, or Quiz to populate live learning analytics."
            )
            l1, l2, l3 = st.columns(3)
            l1.page_link("pages/2_Practice.py", label="Go to Practice", icon="🎥")
            l2.page_link("pages/3_Build_Number.py", label="Go to Build Number", icon="🔢")
            l3.page_link("pages/4_Quiz.py", label="Go to Quiz", icon="📝")
    else:
        la1, la2, la3, la4, la5 = st.columns(5)
        la1.metric("Total Events", learning_sum.total_events)
        la2.metric("Unique Sessions", learning_sum.unique_sessions)
        la3.metric("Quiz Accuracy", f"{learning_sum.quiz_accuracy_pct:.1f}%")
        la4.metric("Retry Rate", f"{learning_sum.retry_rate_pct:.1f}%", delta=f"{learning_sum.retry_events} retries")
        la5.metric(
            "Avg CV Confidence",
            f"{learning_sum.mean_model_confidence * 100:.1f}%"
            if learning_sum.mean_model_confidence is not None
            else "—",
        )

        c_act, c_mode = st.columns(2)
        with c_act:
            if not learning_sum.events_by_type.empty:
                with st.container(border=True):
                    st.plotly_chart(
                        build_learning_activity_chart(learning_sum.events_by_type),
                        width="stretch",
                    )
        with c_mode:
            if not learning_sum.quiz_by_mode.empty:
                with st.container(border=True):
                    st.plotly_chart(
                        build_quiz_mode_chart(learning_sum.quiz_by_mode),
                        width="stretch",
                    )

        c_trend, c_top = st.columns(2)
        with c_trend:
            with st.container(border=True):
                if not learning_sum.accuracy_trend.empty:
                    st.plotly_chart(
                        build_accuracy_trend_chart(learning_sum.accuracy_trend),
                        width="stretch",
                    )
                else:
                    st.caption("Complete scored quiz questions to plot the cumulative accuracy trend.")
        with c_top:
            with st.container(border=True):
                if not learning_sum.top_practiced_signs.empty:
                    st.plotly_chart(
                        build_top_signs_chart(learning_sum.top_practiced_signs),
                        width="stretch",
                    )
                else:
                    st.caption("No target sign attempts recorded yet.")

        with st.container(border=True):
            st.subheader("Event Log Explorer (`learning_events.csv`)")
            ndf = learning_sum.normalized_df
            ev_types = ["All"] + sorted(ndf["event_type"].unique().tolist())
            sel_ev = st.selectbox("Filter by event type", ev_types, key="la_ev_filter")
            view_df = ndf if sel_ev == "All" else ndf[ndf["event_type"] == sel_ev]
            st.dataframe(
                view_df.sort_values("timestamp_utc", ascending=False).drop(columns=["timestamp_dt"], errors="ignore"),
                width="stretch",
                hide_index=True,
            )
            st.download_button(
                "Download Normalized Events CSV",
                data=view_df.drop(columns=["timestamp_dt"], errors="ignore").to_csv(index=False).encode("utf-8"),
                file_name="isl_learning_events_filtered.csv",
                mime="text/csv",
            )

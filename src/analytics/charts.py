"""Reusable Plotly chart builders for Member 4's Integrated Analytics Dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

PALETTE = [
    "#2563EB",  # Primary Cobalt Blue
    "#0EA5E9",  # Sky Blue
    "#10B981",  # Emerald
    "#F59E0B",  # Amber
    "#6366F1",  # Indigo
    "#EC4899",  # Rose
    "#14B8A6",  # Teal
    "#64748B",  # Slate
]


def _style_figure(fig: go.Figure, title: str, height: int = 360) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#0F172A")),
        height=height,
        margin=dict(l=16, r=16, t=48, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#1E293B", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#F1F5F9", linecolor="#CBD5E1")
    return fig


def build_collection_bar_chart(df: pd.DataFrame) -> go.Figure:
    ordered = df.sort_values("count", ascending=True)
    fig = px.bar(
        ordered,
        x="count",
        y="group",
        orientation="h",
        text="count",
        color_discrete_sequence=[PALETTE[0]],
    )
    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig.update_layout(xaxis_title="Unique Videos", yaxis_title="")
    return _style_figure(fig, "Unique Videos by Collection", height=320)


def build_letter_distribution_chart(df: pd.DataFrame) -> go.Figure:
    fig = px.bar(
        df,
        x="collection",
        y="count",
        color="count",
        color_continuous_scale=["#93C5FD", "#2563EB", "#1E3A8A"],
    )
    fig.update_layout(
        xaxis_title="Alphabet Folder (A–Z)",
        yaxis_title="Video Count",
        coloraxis_showscale=False,
    )
    return _style_figure(fig, "A–Z Dictionary Folder Distribution", height=340)


def build_duration_summary_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    ordered = df.sort_values("50%", ascending=True)
    for _, row in ordered.iterrows():
        fig.add_trace(
            go.Box(
                name=str(row["group"]),
                q1=[float(row["25%"])],
                median=[float(row["50%"])],
                q3=[float(row["75%"])],
                lowerfence=[float(row["min"])],
                upperfence=[float(row["max"])],
                mean=[float(row["mean"])],
                orientation="h",
                marker_color=PALETTE[1],
                boxmean=True,
                showlegend=False,
            )
        )
    fig.update_layout(xaxis_title="Duration (seconds)", yaxis_title="")
    return _style_figure(fig, "Duration Spread by Collection (Min / Q1 / Median / Q3 / Max)", height=360)


def build_fps_chart(df: pd.DataFrame) -> go.Figure:
    ordered = df.copy()
    ordered["fps_label"] = ordered["fps"].astype(str) + " fps"
    fig = px.bar(
        ordered,
        x="fps_label",
        y="count",
        text="count",
        color_discrete_sequence=[PALETTE[2]],
    )
    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig.update_layout(xaxis_title="Frame Rate", yaxis_title="Videos")
    return _style_figure(fig, "Frame Rate Distribution", height=310)


def build_resolution_chart(df: pd.DataFrame) -> go.Figure:
    ordered = df.sort_values("count", ascending=True)
    fig = px.bar(
        ordered,
        x="count",
        y="resolution",
        orientation="h",
        text="count",
        color_discrete_sequence=[PALETTE[4]],
    )
    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig.update_layout(xaxis_title="Videos", yaxis_title="Resolution")
    return _style_figure(fig, "Video Resolution Distribution", height=310)


def build_quality_flags_chart(df: pd.DataFrame) -> go.Figure:
    fig = px.pie(
        df,
        names="quality_flag",
        values="count",
        hole=0.52,
        color_discrete_sequence=[PALETTE[2], PALETTE[3], PALETTE[5]],
    )
    fig.update_traces(textinfo="percent+label")
    return _style_figure(fig, "Dataset Quality Flags", height=320)


def build_tag_types_chart(df: pd.DataFrame) -> go.Figure:
    ordered = df.sort_values("count", ascending=True)
    fig = px.bar(
        ordered,
        x="count",
        y="tag_type",
        orientation="h",
        text="count",
        color_discrete_sequence=[PALETTE[1]],
    )
    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig.update_layout(xaxis_title="Videos", yaxis_title="")
    return _style_figure(fig, "Filename Qualifier & Variant Tags", height=320)


def build_numbers_roles_chart(df: pd.DataFrame) -> go.Figure:
    fig = px.pie(
        df,
        names="number_role",
        values="count",
        hole=0.5,
        color_discrete_sequence=[PALETTE[0], PALETTE[3], PALETTE[6]],
    )
    fig.update_traces(textinfo="value+label")
    return _style_figure(fig, "Numbers Folder Composition (43 Videos)", height=320)


def build_canonical_coverage_chart(df: pd.DataFrame) -> go.Figure:
    melt_cols = ["standalone_clips", "annotated_segments"]
    if "extracted_samples" in df.columns and df["extracted_samples"].notna().any():
        melt_cols.append("extracted_samples")
    melted = df.melt(
        id_vars="sign_class",
        value_vars=melt_cols,
        var_name="source",
        value_name="count",
    )
    melted["count"] = melted["count"].fillna(0)
    fig = px.bar(
        melted,
        x="sign_class",
        y="count",
        color="source",
        barmode="group",
        color_discrete_sequence=[PALETTE[0], PALETTE[2], PALETTE[3]],
    )
    fig.update_layout(xaxis_title="Canonical Sign Class (14)", yaxis_title="Clips / Samples")
    return _style_figure(fig, "Canonical 14-Class Availability & Extracted Samples", height=340)


def build_active_ratio_chart(df: pd.DataFrame) -> go.Figure:
    ordered = df.sort_values("active_ratio", ascending=True)
    fig = px.bar(
        ordered,
        x="active_ratio",
        y="file_name",
        orientation="h",
        color="active_ratio",
        color_continuous_scale=["#FDE68A", "#38BDF8", "#2563EB"],
    )
    fig.update_layout(
        xaxis_title="Active Signing Ratio (0–1)",
        yaxis_title="",
        coloraxis_showscale=False,
    )
    return _style_figure(fig, "Active Signing Proportion in Numbers Clips", height=520)


def build_model_comparison_chart(df: pd.DataFrame) -> go.Figure:
    metrics = [c for c in ("accuracy", "macro_precision", "macro_recall", "macro_f1") if c in df.columns]
    melted = df.melt(id_vars="model", value_vars=metrics, var_name="metric", value_name="score")
    fig = px.bar(
        melted,
        x="model",
        y="score",
        color="metric",
        barmode="group",
        color_discrete_sequence=PALETTE[: len(metrics)],
    )
    fig.update_layout(xaxis_title="Model", yaxis_title="Score (0–1)", yaxis_range=[0, 1.05])
    return _style_figure(fig, "Baseline Model Comparison (Video-Level Test Split)", height=360)


def build_per_class_f1_chart(df: pd.DataFrame) -> go.Figure:
    ordered = df.sort_values("f1_score", ascending=True)
    fig = px.bar(
        ordered,
        x="f1_score",
        y="sign_class",
        orientation="h",
        text="f1_score",
        hover_data=["precision", "recall", "support"],
        color_discrete_sequence=[PALETTE[0]],
    )
    fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    fig.update_layout(xaxis_title="F1-Score", yaxis_title="Sign Class", xaxis_range=[0, 1.12])
    return _style_figure(fig, "Per-Class F1 Score & Support", height=400)


def build_confusion_heatmap(cm: list[list[int]], labels: list[str], model_name: str) -> go.Figure:
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            colorscale="Blues",
            text=cm,
            texttemplate="%{text}",
            hovertemplate="True: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        xaxis_title="Predicted Sign",
        yaxis_title="True Sign",
        yaxis=dict(autorange="reversed"),
    )
    return _style_figure(fig, f"Confusion Matrix — {model_name.upper()}", height=430)


def build_composition_audit_chart(df: pd.DataFrame) -> go.Figure:
    fig = px.bar(
        df,
        x="category",
        y="count",
        text="count",
        color="category",
        color_discrete_sequence=[PALETTE[2], PALETTE[3], PALETTE[5], PALETTE[7]],
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(xaxis_title="Verification Outcome", yaxis_title="Cases", showlegend=False)
    return _style_figure(fig, "Composition Rule Verification Breakdown", height=300)


def build_learning_activity_chart(df: pd.DataFrame) -> go.Figure:
    fig = px.bar(
        df,
        x="event_type",
        y="count",
        text="count",
        color="event_type",
        color_discrete_sequence=[PALETTE[0], PALETTE[2], PALETTE[4]],
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(xaxis_title="Activity Type", yaxis_title="Events", showlegend=False)
    return _style_figure(fig, "Recorded Learning Activity by Type", height=320)


def build_quiz_mode_chart(df: pd.DataFrame) -> go.Figure:
    fig = px.bar(
        df,
        x="question_type",
        y="accuracy_pct",
        text="accuracy_pct",
        hover_data=["attempts", "scored", "correct", "retries"],
        color_discrete_sequence=[PALETTE[2]],
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(xaxis_title="Quiz Mode", yaxis_title="Accuracy (%)", yaxis_range=[0, 112])
    return _style_figure(fig, "Quiz Accuracy by Question Mode", height=320)


def build_accuracy_trend_chart(df: pd.DataFrame) -> go.Figure:
    fig = px.line(
        df,
        x="attempt_index",
        y="cumulative_accuracy_pct",
        markers=True,
        color_discrete_sequence=[PALETTE[0]],
    )
    fig.update_layout(
        xaxis_title="Scored Quiz Attempt #",
        yaxis_title="Cumulative Accuracy (%)",
        yaxis_range=[0, 105],
    )
    return _style_figure(fig, "Cumulative Quiz Accuracy Trend", height=320)


def build_top_signs_chart(df: pd.DataFrame) -> go.Figure:
    ordered = df.sort_values("attempts", ascending=True)
    fig = px.bar(
        ordered,
        x="attempts",
        y="target",
        orientation="h",
        text="attempts",
        hover_data=["correct", "scored"],
        color_discrete_sequence=[PALETTE[1]],
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(xaxis_title="Attempts", yaxis_title="Target Sign / Number")
    return _style_figure(fig, "Most Practiced / Tested Targets", height=340)

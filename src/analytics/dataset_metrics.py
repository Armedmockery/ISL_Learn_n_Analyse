"""Data loaders and metric builders for Member 1 EDA & Member 2 Numbers dataset."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from src.numbers.composition_rules import SIGN_CLASSES
from src.numbers.config import (
    ACTIVE_WINDOWS_PATH,
    DATASET_MANIFEST_PATH,
    NUMBER_SEGMENTS_PATH,
    NUMBERS_MANIFEST_PATH,
    PROCESSED_NUMBERS_DIR,
    PROJECT_ROOT,
)

REPORTS_DIR: Path = PROJECT_ROOT / "reports"


def _resolve_existing_subdir(base: Path, nested_name: str) -> Path:
    """Support both ``reports/tables/tables`` (Colab extract) and ``reports/tables``."""
    nested = base / nested_name / nested_name
    if nested.is_dir():
        return nested
    flat = base / nested_name
    if flat.is_dir():
        return flat
    return nested


def get_eda_tables_dir(reports_dir: Path = REPORTS_DIR) -> Path:
    """Return directory containing Member 1's exported EDA CSV tables."""
    return _resolve_existing_subdir(reports_dir, "tables")


def get_eda_figures_dir(reports_dir: Path = REPORTS_DIR) -> Path:
    """Return directory containing Member 1's exported EDA PNG figures."""
    return _resolve_existing_subdir(reports_dir, "figures")


def _safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


@dataclass
class DatasetExplorerSummary:
    """Aggregated whole-dataset EDA outputs from Member 1."""

    status: str  # "ready" | "partial" | "missing"
    kpis: dict[str, float] = field(default_factory=dict)
    videos_per_collection: pd.DataFrame = field(default_factory=pd.DataFrame)
    videos_per_letter: pd.DataFrame = field(default_factory=pd.DataFrame)
    duration_by_collection: pd.DataFrame = field(default_factory=pd.DataFrame)
    fps_counts: pd.DataFrame = field(default_factory=pd.DataFrame)
    resolution_counts: pd.DataFrame = field(default_factory=pd.DataFrame)
    quality_flags: pd.DataFrame = field(default_factory=pd.DataFrame)
    tag_types: pd.DataFrame = field(default_factory=pd.DataFrame)
    active_windows_az: pd.DataFrame = field(default_factory=pd.DataFrame)
    figure_paths: dict[str, Path] = field(default_factory=dict)
    missing_sources: list[str] = field(default_factory=list)
    findings_markdown: str = ""


def load_dataset_manifest(
    manifest_path: Path = DATASET_MANIFEST_PATH,
) -> pd.DataFrame:
    """Load the full ISLRTC dataset manifest safely."""
    return _safe_read_csv(manifest_path)


def filter_dataset_manifest(
    df: pd.DataFrame,
    collection: Optional[str] = None,
    quality_flag: Optional[str] = None,
    search_query: Optional[str] = None,
    regional_only: bool = False,
) -> pd.DataFrame:
    """Filter ``dataset_manifest.csv`` rows without mutating source data."""
    if df.empty:
        return df

    filtered = df
    if collection and collection != "All" and "collection" in filtered.columns:
        filtered = filtered[filtered["collection"].astype(str) == collection]

    if quality_flag and quality_flag != "All" and "quality_flag" in filtered.columns:
        filtered = filtered[filtered["quality_flag"].astype(str) == quality_flag]

    if regional_only and "is_regional" in filtered.columns:
        filtered = filtered[filtered["is_regional"].fillna(False).astype(bool)]

    if search_query and search_query.strip():
        q = search_query.strip().lower()
        cols = [c for c in ("label_original", "label_clean", "file_name", "qualifier") if c in filtered.columns]
        if cols:
            mask = pd.Series(False, index=filtered.index)
            for col in cols:
                mask = mask | filtered[col].astype(str).str.lower().str.contains(q, regex=False)
            filtered = filtered[mask]

    return filtered.reset_index(drop=True)


def load_dataset_explorer_summary(
    reports_dir: Path = REPORTS_DIR,
    active_windows_path: Path = ACTIVE_WINDOWS_PATH,
) -> DatasetExplorerSummary:
    """Load Member 1's whole-dataset EDA tables, figures, and findings."""
    tables_dir = get_eda_tables_dir(reports_dir)
    figures_dir = get_eda_figures_dir(reports_dir)
    missing: list[str] = []

    table_files = {
        "kpis": "kpis.csv",
        "videos_per_collection": "videos_per_collection.csv",
        "videos_per_letter": "videos_per_letter.csv",
        "duration_by_collection": "duration_by_collection.csv",
        "fps_counts": "fps_counts.csv",
        "resolution_counts": "resolution_counts.csv",
        "quality_flags": "quality_flags.csv",
        "tag_types": "tag_types.csv",
    }
    loaded: dict[str, pd.DataFrame] = {}
    for key, fname in table_files.items():
        path = tables_dir / fname
        df = _safe_read_csv(path)
        if df.empty:
            missing.append(str(path))
        loaded[key] = df

    kpis: dict[str, float] = {}
    kpi_df = loaded["kpis"]
    if not kpi_df.empty and kpi_df.shape[1] >= 2:
        name_col = kpi_df.columns[0]
        val_col = kpi_df.columns[1]
        for row in kpi_df.itertuples(index=False):
            metric_name = str(getattr(row, name_col) if hasattr(row, name_col) else row[0]).strip()
            raw_val = row[1]
            if metric_name and pd.notna(raw_val):
                try:
                    kpis[metric_name] = float(raw_val)
                except (TypeError, ValueError):
                    pass

    aw_df = _safe_read_csv(active_windows_path)
    aw_az = (
        aw_df[aw_df["group"].astype(str) != "Numbers"].reset_index(drop=True)
        if not aw_df.empty and "group" in aw_df.columns
        else pd.DataFrame()
    )

    fig_paths: dict[str, Path] = {}
    if figures_dir.is_dir():
        for png in sorted(figures_dir.glob("*.png")):
            fig_paths[png.stem] = png

    findings_path = reports_dir / "findings.md"
    findings_md = findings_path.read_text(encoding="utf-8") if findings_path.is_file() else ""

    if len(missing) == len(table_files):
        status = "missing"
    elif missing:
        status = "partial"
    else:
        status = "ready"

    return DatasetExplorerSummary(
        status=status,
        kpis=kpis,
        videos_per_collection=loaded["videos_per_collection"],
        videos_per_letter=loaded["videos_per_letter"],
        duration_by_collection=loaded["duration_by_collection"],
        fps_counts=loaded["fps_counts"],
        resolution_counts=loaded["resolution_counts"],
        quality_flags=loaded["quality_flags"],
        tag_types=loaded["tag_types"],
        active_windows_az=aw_az,
        figure_paths=fig_paths,
        missing_sources=missing,
        findings_markdown=findings_md,
    )


@dataclass
class NumbersDatasetSummary:
    """Combined Member 1 Numbers manifest + Member 2 extraction analytics."""

    manifest_status: str  # "ready" | "missing"
    extraction_status: str  # "ready" | "not_run"
    numbers_manifest: pd.DataFrame = field(default_factory=pd.DataFrame)
    role_counts: pd.DataFrame = field(default_factory=pd.DataFrame)
    active_windows_numbers: pd.DataFrame = field(default_factory=pd.DataFrame)
    number_segments: pd.DataFrame = field(default_factory=pd.DataFrame)
    valid_segments_count: int = 0
    canonical_coverage: pd.DataFrame = field(default_factory=pd.DataFrame)
    extraction_summary: dict[str, Any] = field(default_factory=dict)
    extracted_features_meta: pd.DataFrame = field(default_factory=pd.DataFrame)
    extraction_failures: pd.DataFrame = field(default_factory=pd.DataFrame)
    motion_figures: dict[str, Path] = field(default_factory=dict)


def load_numbers_dataset_summary(
    numbers_manifest_path: Path = NUMBERS_MANIFEST_PATH,
    dataset_manifest_path: Path = DATASET_MANIFEST_PATH,
    active_windows_path: Path = ACTIVE_WINDOWS_PATH,
    segments_path: Path = NUMBER_SEGMENTS_PATH,
    processed_dir: Path = PROCESSED_NUMBERS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> NumbersDatasetSummary:
    """Load Numbers subset metadata and any Member 2 extracted dataset artifacts."""
    num_df = _safe_read_csv(numbers_manifest_path)
    manifest_status = "ready" if not num_df.empty else "missing"

    role_counts = (
        num_df["number_role"]
        .value_counts()
        .rename_axis("number_role")
        .reset_index(name="count")
        if not num_df.empty and "number_role" in num_df.columns
        else pd.DataFrame(columns=["number_role", "count"])
    )

    aw_df = _safe_read_csv(active_windows_path)
    aw_num = (
        aw_df[aw_df["group"].astype(str) == "Numbers"].reset_index(drop=True)
        if not aw_df.empty and "group" in aw_df.columns
        else pd.DataFrame()
    )

    seg_df = _safe_read_csv(segments_path)
    valid_seg_count = 0
    if not seg_df.empty and {"start_s", "end_s"}.issubset(seg_df.columns):
        valid_seg_count = int((seg_df["end_s"] > seg_df["start_s"]).sum())

    # Check raw canonical 14 class availability in manifests (Zero.mp4 in dataset_manifest + 11 in Numbers/)
    ds_df = _safe_read_csv(dataset_manifest_path)
    zero_count = (
        int((ds_df["file_name"].astype(str).str.lower() == "zero.mp4").sum())
        if not ds_df.empty and "file_name" in ds_df.columns
        else 0
    )

    file_to_token = {
        "1_One.mp4": "1",
        "2_Two.mp4": "2",
        "3_Three.mp4": "3",
        "4_Four.mp4": "4",
        "5_Five.mp4": "5",
        "6_Six.mp4": "6",
        "7_Seven.mp4": "7",
        "8_Eight.mp4": "8",
        "9_Nine.mp4": "9",
        "100_Hundred.mp4": "Hundred",
        "1000_Thousand.mp4": "Thousand",
    }
    raw_counts = {tok: 0 for tok in SIGN_CLASSES}
    raw_counts["0"] = zero_count
    if not num_df.empty and "file_name" in num_df.columns:
        for fname in num_df["file_name"].astype(str):
            tok = file_to_token.get(fname)
            if tok:
                raw_counts[tok] += 1

    seg_counts = {tok: 0 for tok in SIGN_CLASSES}
    if not seg_df.empty and {"token", "start_s", "end_s"}.issubset(seg_df.columns):
        valid_segs = seg_df[seg_df["end_s"] > seg_df["start_s"]]
        for tok in valid_segs["token"].astype(str).str.strip():
            if tok in seg_counts:
                seg_counts[tok] += 1

    # Load Member 2 processed dataset outputs if available
    summary_json_path = processed_dir / "dataset_summary.json"
    features_csv_path = processed_dir / "numbers_features.csv"
    failures_csv_path = processed_dir / "extraction_failures.csv"

    extraction_summary: dict[str, Any] = {}
    if summary_json_path.is_file():
        try:
            extraction_summary = json.loads(summary_json_path.read_text(encoding="utf-8"))
        except Exception:
            extraction_summary = {}

    feat_meta = pd.DataFrame()
    if features_csv_path.is_file():
        raw_feat = _safe_read_csv(features_csv_path)
        meta_cols = [
            c
            for c in (
                "sample_id",
                "video_id",
                "file_name",
                "sign_label",
                "source_type",
                "fps",
                "resolution",
                "duration_s",
                "num_sampled_frames",
                "num_valid_frames",
                "valid_frame_ratio",
                "left_detection_rate",
                "right_detection_rate",
            )
            if c in raw_feat.columns
        ]
        feat_meta = raw_feat[meta_cols].copy() if meta_cols else raw_feat.copy()

    failures_df = _safe_read_csv(failures_csv_path)
    extraction_status = "ready" if (extraction_summary or not feat_meta.empty) else "not_run"

    extracted_counts = extraction_summary.get("class_counts", {}) if isinstance(extraction_summary, dict) else {}

    coverage_rows = []
    for tok in SIGN_CLASSES:
        raw_n = raw_counts.get(tok, 0)
        seg_n = seg_counts.get(tok, 0)
        ext_n = int(extracted_counts.get(tok, 0)) if extracted_counts else 0
        coverage_rows.append(
            {
                "sign_class": tok,
                "standalone_clips": raw_n,
                "annotated_segments": seg_n,
                "total_manifest_sources": raw_n + seg_n,
                "extracted_samples": ext_n if extraction_status == "ready" else None,
            }
        )
    canonical_coverage = pd.DataFrame(coverage_rows)

    figures_dir = get_eda_figures_dir(reports_dir)
    motion_figs: dict[str, Path] = {}
    if figures_dir.is_dir():
        for png in sorted(figures_dir.glob("motion_*.png")):
            motion_figs[png.stem] = png

    return NumbersDatasetSummary(
        manifest_status=manifest_status,
        extraction_status=extraction_status,
        numbers_manifest=num_df,
        role_counts=role_counts,
        active_windows_numbers=aw_num,
        number_segments=seg_df,
        valid_segments_count=valid_seg_count,
        canonical_coverage=canonical_coverage,
        extraction_summary=extraction_summary,
        extracted_features_meta=feat_meta,
        extraction_failures=failures_df,
        motion_figures=motion_figs,
    )

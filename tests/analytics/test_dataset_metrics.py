"""Tests verifying Member 4 dataset analytics match Member 1 source CSVs."""

from pathlib import Path

import pandas as pd

from src.analytics.dataset_metrics import (
    filter_dataset_manifest,
    load_dataset_explorer_summary,
    load_dataset_manifest,
    load_numbers_dataset_summary,
)


def test_dataset_explorer_matches_member1_kpis_and_tables():
    summary = load_dataset_explorer_summary()
    assert summary.status == "ready"
    assert summary.kpis["Total video files"] == 15393.0
    assert summary.kpis["Unique videos (exact copies removed)"] == 15184.0
    assert summary.kpis["Distinct labels"] == 13410.0
    assert summary.kpis["Unreadable files"] == 0.0

    # Totals in collection and quality tables should match source CSVs
    assert int(summary.videos_per_collection["count"].sum()) == 15184
    assert int(summary.quality_flags["count"].sum()) == 15393
    assert len(summary.videos_per_letter) == 26
    assert "01_videos_per_collection" in summary.figure_paths
    assert len(summary.active_windows_az) == 138
    assert "Dataset Findings" in summary.findings_markdown


def test_dataset_manifest_filtering():
    df = load_dataset_manifest()
    assert not df.empty
    zero_rows = filter_dataset_manifest(df, collection="Z", search_query="Zero")
    assert (zero_rows["file_name"] == "Zero.mp4").any()

    dups = filter_dataset_manifest(df, quality_flag="duplicate_file")
    assert len(dups) == 209


def test_numbers_dataset_summary_without_processed_dir(tmp_path: Path):
    summary = load_numbers_dataset_summary(processed_dir=tmp_path / "nonexistent")
    assert summary.manifest_status == "ready"
    assert summary.extraction_status == "not_run"
    assert len(summary.numbers_manifest) == 43
    assert len(summary.active_windows_numbers) == 32
    assert len(summary.canonical_coverage) == 14

    # 12 canonical standalone clips exist (0 in Z/ + 1-9 + 100 + 1000)
    standalone_total = int(summary.canonical_coverage["standalone_clips"].sum())
    assert standalone_total == 12
    assert summary.valid_segments_count == 4


def test_numbers_dataset_summary_with_processed_artifacts(tmp_path: Path):
    proc = tmp_path / "processed"
    proc.mkdir()
    (proc / "dataset_summary.json").write_text(
        '{"extracted_samples": 12, "failed_samples": 0, "unique_videos": 12, "class_counts": {"0": 1, "1": 1}}',
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {
                "sample_id": "ISL_1__full",
                "video_id": "ISL_1",
                "file_name": "1_One.mp4",
                "sign_label": "1",
                "source_type": "single_video",
                "valid_frame_ratio": 0.95,
                "f0_mean": 0.123,
            }
        ]
    ).to_csv(proc / "numbers_features.csv", index=False)
    pd.DataFrame(columns=["sample_id", "video_id", "file_name", "rel_path", "sign_label", "stage", "reason"]).to_csv(
        proc / "extraction_failures.csv", index=False
    )

    summary = load_numbers_dataset_summary(processed_dir=proc)
    assert summary.extraction_status == "ready"
    assert summary.extraction_summary["extracted_samples"] == 12
    assert "f0_mean" not in summary.extracted_features_meta.columns
    row_1 = summary.canonical_coverage[summary.canonical_coverage["sign_class"] == "1"].iloc[0]
    assert int(row_1["extracted_samples"]) == 1

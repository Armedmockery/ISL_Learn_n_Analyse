"""Loaders and metric extractors for Member 2's CV/ML training and evaluation outputs."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from src.numbers.config import MODELS_NUMBERS_DIR, REPORTS_NUMBERS_DIR


def _safe_load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


@dataclass
class ModelEvaluationSummary:
    """Structured snapshot of Member 2's model training and evaluation artifacts."""

    status: str  # "evaluated" | "prototype_only" | "insufficient_data" | "not_trained"
    status_message: str
    model_metadata: dict[str, Any] = field(default_factory=dict)
    split_counts: dict[str, int] = field(default_factory=dict)
    evaluation_summary: dict[str, Any] = field(default_factory=dict)
    model_comparison: pd.DataFrame = field(default_factory=pd.DataFrame)
    classification_report_text: str = ""
    confusion_matrix_images: dict[str, Path] = field(default_factory=dict)
    feasibility: dict[str, Any] = field(default_factory=dict)


def extract_per_class_metrics(
    evaluation_summary: dict[str, Any],
    model_name: str,
) -> pd.DataFrame:
    """Convert ``details[model_name]['per_class']`` from ``evaluation_summary.json`` into a table."""
    details = evaluation_summary.get("details", {})
    model_info = details.get(model_name, {}) if isinstance(details, dict) else {}
    per_class = model_info.get("per_class", {}) if isinstance(model_info, dict) else {}
    if not per_class:
        return pd.DataFrame(columns=["sign_class", "precision", "recall", "f1_score", "support"])

    skip_keys = {"accuracy", "macro avg", "weighted avg"}
    rows = []
    for label, vals in per_class.items():
        if label in skip_keys or not isinstance(vals, dict):
            continue
        rows.append(
            {
                "sign_class": str(label),
                "precision": round(float(vals.get("precision", 0.0)), 4),
                "recall": round(float(vals.get("recall", 0.0)), 4),
                "f1_score": round(float(vals.get("f1-score", 0.0)), 4),
                "support": int(vals.get("support", 0)),
            }
        )
    return pd.DataFrame(rows)


def extract_confusion_pairs(
    evaluation_summary: dict[str, Any],
    model_name: str,
    class_labels: list[str],
    top_n: int = 10,
) -> pd.DataFrame:
    """Return top off-diagonal confusion pairs from a model's confusion matrix."""
    details = evaluation_summary.get("details", {})
    model_info = details.get(model_name, {}) if isinstance(details, dict) else {}
    cm = model_info.get("confusion_matrix")
    if not cm or not class_labels:
        return pd.DataFrame(columns=["true_sign", "predicted_sign", "count"])

    rows = []
    n = min(len(cm), len(class_labels))
    for i in range(n):
        row = cm[i]
        for j in range(min(len(row), n)):
            if i != j and int(row[j]) > 0:
                rows.append(
                    {
                        "true_sign": class_labels[i],
                        "predicted_sign": class_labels[j],
                        "count": int(row[j]),
                    }
                )
    if not rows:
        return pd.DataFrame(columns=["true_sign", "predicted_sign", "count"])
    df = pd.DataFrame(rows).sort_values("count", ascending=False).head(top_n).reset_index(drop=True)
    return df


def load_model_evaluation_summary(
    models_dir: Path = MODELS_NUMBERS_DIR,
    reports_dir: Path = REPORTS_NUMBERS_DIR,
) -> ModelEvaluationSummary:
    """Load Member 2's saved model metadata, split manifests, and evaluation outputs."""
    meta_path = models_dir / "model_metadata.json"
    split_path = models_dir / "split_indices.json"
    eval_json_path = reports_dir / "evaluation_summary.json"
    comp_csv_path = reports_dir / "model_comparison.csv"
    report_txt_path = reports_dir / "classification_report.txt"

    model_meta = _safe_load_json(meta_path)
    split_data = _safe_load_json(split_path)
    eval_summary = _safe_load_json(eval_json_path)

    split_counts: dict[str, int] = {}
    if split_data:
        split_counts = {
            "train": len(split_data.get("train_sample_ids", [])),
            "val": len(split_data.get("val_sample_ids", [])),
            "test": len(split_data.get("test_sample_ids", [])),
        }

    comp_df = pd.DataFrame()
    if comp_csv_path.is_file():
        try:
            comp_df = pd.read_csv(comp_csv_path)
        except Exception:
            comp_df = pd.DataFrame()

    report_txt = (
        report_txt_path.read_text(encoding="utf-8") if report_txt_path.is_file() else ""
    )

    cm_images: dict[str, Path] = {}
    if reports_dir.is_dir():
        for img in sorted(reports_dir.glob("confusion_matrix_*.png")):
            key = img.stem.replace("confusion_matrix_", "")
            cm_images[key] = img

    feasibility = model_meta.get("feasibility") or eval_summary.get("feasibility") or {}

    if not model_meta and not eval_summary:
        return ModelEvaluationSummary(
            status="not_trained",
            status_message=(
                "No trained models or evaluation reports found yet under models/numbers/ and reports/numbers/. "
                "Run Member 2's dataset_builder, train_model, and evaluate_model pipeline to populate these metrics."
            ),
        )

    if eval_summary.get("status") == "evaluated" and not comp_df.empty:
        return ModelEvaluationSummary(
            status="evaluated",
            status_message=(
                f"Evaluated on {eval_summary.get('n_test_samples', 0)} untouched test samples across "
                f"{eval_summary.get('n_test_videos', 0)} held-out videos."
            ),
            model_metadata=model_meta,
            split_counts=split_counts,
            evaluation_summary=eval_summary,
            model_comparison=comp_df,
            classification_report_text=report_txt,
            confusion_matrix_images=cm_images,
            feasibility=feasibility,
        )

    if (
        model_meta.get("evaluation_status") == "prototype_only_insufficient_videos"
        or eval_summary.get("status") == "evaluation_skipped_insufficient_videos"
    ):
        reason = eval_summary.get(
            "reason",
            "Prototype model was fit on single-video-per-class data; held-out evaluation was skipped to avoid leakage.",
        )
        return ModelEvaluationSummary(
            status="prototype_only",
            status_message=reason,
            model_metadata=model_meta,
            split_counts=split_counts,
            evaluation_summary=eval_summary,
            model_comparison=comp_df,
            classification_report_text=report_txt,
            confusion_matrix_images=cm_images,
            feasibility=feasibility,
        )

    if model_meta.get("status") == "insufficient_data_for_split" or eval_summary.get("status") == "cannot_evaluate":
        msg = model_meta.get("message") or eval_summary.get("reason") or "Insufficient data for video-level split."
        return ModelEvaluationSummary(
            status="insufficient_data",
            status_message=msg,
            model_metadata=model_meta,
            split_counts=split_counts,
            evaluation_summary=eval_summary,
            feasibility=feasibility,
        )

    return ModelEvaluationSummary(
        status="not_trained",
        status_message=(
            "Models are trained without a completed evaluation report yet. Run `python -m src.numbers.evaluate_model`."
            if model_meta.get("status") == "trained"
            else "No completed model evaluation found."
        ),
        model_metadata=model_meta,
        split_counts=split_counts,
        evaluation_summary=eval_summary,
        model_comparison=comp_df,
        classification_report_text=report_txt,
        confusion_matrix_images=cm_images,
        feasibility=feasibility,
    )

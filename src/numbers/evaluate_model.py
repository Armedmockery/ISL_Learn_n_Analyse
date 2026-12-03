"""Evaluate trained Numbers ML and DTW models on an untouched video-level test split.

Generates classification reports, confusion matrix visualizations, per-class
support metrics, and model comparison summaries under ``reports/numbers/``
without modifying any existing Member 1 reports.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Optional

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.numbers.config import NumbersCVConfig, configure_logging
from src.numbers.train_model import load_feature_dataset

logger = logging.getLogger(__name__)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict:
    acc = float(accuracy_score(y_true, y_pred))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    report_dict = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(prec_macro), 4),
        "macro_recall": round(float(rec_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "weighted_precision": round(float(prec_weighted), 4),
        "weighted_recall": round(float(rec_weighted), 4),
        "weighted_f1": round(float(f1_weighted), 4),
        "n_test_samples": int(len(y_true)),
        "per_class": report_dict,
        "confusion_matrix": cm.tolist(),
    }


def _save_confusion_matrix_plot(
    cm: np.ndarray,
    labels: list[str],
    title: str,
    out_path: Path,
) -> None:
    fig_size = max(6, int(round(len(labels) * 0.65)))
    plt.figure(figsize=(fig_size, fig_size * 0.85))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
    )
    plt.title(title)
    plt.xlabel("Predicted Sign")
    plt.ylabel("True Sign")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def evaluate_models(
    config: Optional[NumbersCVConfig] = None,
    features_csv: Optional[str | Path] = None,
    sequences_npz: Optional[str | Path] = None,
) -> dict:
    """Evaluate KNN, Random Forest, and optional DTW on the untouched test split."""
    cfg = config or NumbersCVConfig()
    cfg.ensure_output_dirs()

    meta_path = cfg.models_dir / "model_metadata.json"
    split_path = cfg.models_dir / "split_indices.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Model metadata not found at {meta_path}. Run train_model.py first.")

    model_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if model_meta.get("status") != "trained":
        summary = {
            "status": "cannot_evaluate",
            "reason": model_meta.get("message", "No trained models available."),
            "model_metadata": model_meta,
        }
        (cfg.reports_dir / "evaluation_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        return summary

    if model_meta.get("evaluation_status") == "prototype_only_insufficient_videos" or not split_path.exists():
        summary = {
            "status": "evaluation_skipped_insufficient_videos",
            "reason": (
                "Dataset has fewer than 2 unique videos per sign class, so no held-out "
                "video-level test split exists. Evaluating on training data would produce "
                "misleadingly inflated scores."
            ),
            "feasibility": model_meta.get("feasibility"),
        }
        (cfg.reports_dir / "evaluation_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        logger.warning(summary["reason"])
        return summary

    splits = json.loads(split_path.read_text(encoding="utf-8"))
    test_ids = set(splits.get("test_sample_ids", []))
    if not test_ids:
        raise ValueError("split_indices.json contains an empty test split.")

    feat_path = Path(features_csv) if features_csv else cfg.processed_dir / "numbers_features.csv"
    seq_path = Path(sequences_npz) if sequences_npz else cfg.processed_dir / "numbers_sequences.npz"
    df, X, y, groups, dtw_seqs = load_feature_dataset(feat_path, seq_path)

    test_mask = df["sample_id"].astype(str).isin(test_ids).to_numpy()
    train_mask = df["sample_id"].astype(str).isin(set(splits.get("train_sample_ids", []))).to_numpy()
    if not np.any(test_mask):
        raise ValueError("No test samples matched current dataset CSV.")

    # Verify zero video overlap before scoring
    train_vids = set(groups[train_mask].tolist())
    test_vids = set(groups[test_mask].tolist())
    if not train_vids.isdisjoint(test_vids):
        raise RuntimeError(f"Video leakage detected between train and test: {train_vids & test_vids}")

    X_test, y_test = X[test_mask], y[test_mask]
    labels = sorted(set(model_meta["class_labels"]) | set(y_test.tolist()))

    comparison_rows: list[dict] = []
    results: dict[str, dict] = {}
    text_reports: list[str] = []

    for model_name, filename in (
        ("knn", "knn_pipeline.joblib"),
        ("random_forest", "random_forest_pipeline.joblib"),
    ):
        mpath = cfg.models_dir / filename
        if not mpath.exists():
            continue
        model = joblib.load(mpath)
        y_pred = model.predict(X_test)
        metrics = _compute_metrics(y_test, y_pred, labels)
        results[model_name] = metrics
        comparison_rows.append(
            {
                "model": model_name,
                "accuracy": metrics["accuracy"],
                "macro_precision": metrics["macro_precision"],
                "macro_recall": metrics["macro_recall"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
                "n_test_samples": metrics["n_test_samples"],
            }
        )
        _save_confusion_matrix_plot(
            np.array(metrics["confusion_matrix"]),
            labels,
            title=f"Confusion Matrix — {model_name.upper()} (Video-Level Test Split)",
            out_path=cfg.reports_dir / f"confusion_matrix_{model_name}.png",
        )
        cls_txt = classification_report(y_test, y_pred, labels=labels, zero_division=0)
        text_reports.append(f"=== {model_name.upper()} ===\n{cls_txt}")

    dtw_path = cfg.models_dir / "dtw_model.joblib"
    if dtw_path.exists() and dtw_seqs is not None:
        test_indices = np.where(test_mask)[0]
        test_seqs = [dtw_seqs[i] for i in test_indices]
        if all(len(s) > 0 for s in test_seqs):
            dtw_model = joblib.load(dtw_path)
            y_pred_dtw = dtw_model.predict(test_seqs)
            metrics_dtw = _compute_metrics(y_test, y_pred_dtw, labels)
            results["dtw"] = metrics_dtw
            comparison_rows.append(
                {
                    "model": "dtw",
                    "accuracy": metrics_dtw["accuracy"],
                    "macro_precision": metrics_dtw["macro_precision"],
                    "macro_recall": metrics_dtw["macro_recall"],
                    "macro_f1": metrics_dtw["macro_f1"],
                    "weighted_f1": metrics_dtw["weighted_f1"],
                    "n_test_samples": metrics_dtw["n_test_samples"],
                }
            )
            _save_confusion_matrix_plot(
                np.array(metrics_dtw["confusion_matrix"]),
                labels,
                title="Confusion Matrix — DTW Sequence Model (Video-Level Test Split)",
                out_path=cfg.reports_dir / "confusion_matrix_dtw.png",
            )
            cls_txt = classification_report(y_test, y_pred_dtw, labels=labels, zero_division=0)
            text_reports.append(f"=== DTW ===\n{cls_txt}")

    comp_df = pd.DataFrame(comparison_rows).sort_values("macro_f1", ascending=False)
    comp_df.to_csv(cfg.reports_dir / "model_comparison.csv", index=False)

    (cfg.reports_dir / "classification_report.txt").write_text(
        "\n\n".join(text_reports), encoding="utf-8"
    )

    class_support = pd.Series(y_test).value_counts().sort_index().to_dict()
    summary = {
        "status": "evaluated",
        "test_videos": sorted(test_vids),
        "n_test_videos": len(test_vids),
        "n_test_samples": int(len(y_test)),
        "class_support": {str(k): int(v) for k, v in class_support.items()},
        "model_comparison": comparison_rows,
        "details": results,
    }
    (cfg.reports_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    logger.info("Evaluation reports saved to %s", cfg.reports_dir)
    return summary


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Evaluate trained Numbers models.")
    parser.add_argument("--features-csv", type=str, default=None, help="Path to numbers_features.csv.")
    parser.add_argument("--sequences-npz", type=str, default=None, help="Path to numbers_sequences.npz.")
    args = parser.parse_args()

    res = evaluate_models(features_csv=args.features_csv, sequences_npz=args.sequences_npz)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

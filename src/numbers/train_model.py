"""Train baseline Scikit-learn models (KNN, Random Forest) and optional DTW.

Enforces video-level splitting (never splitting frames of the same video
across train/validation/test), handles class imbalance, stores Joblib
pipelines (imputer + scaler + classifier) under ``models/numbers/``, and
honestly reports dataset-size limitations when a class has only one video.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.numbers.config import NumbersCVConfig, configure_logging
from src.numbers.feature_extraction import get_summary_feature_names
from src.numbers.sequence_recognition import DTWSequenceClassifier

logger = logging.getLogger(__name__)


def load_feature_dataset(
    features_csv: str | Path,
    sequences_npz: Optional[str | Path] = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, Optional[list[np.ndarray]]]:
    """Load extracted summary features, labels, video groups, and optional DTW sequences."""
    df = pd.read_csv(features_csv)
    if df.empty:
        raise ValueError(f"Feature dataset is empty: {features_csv}")

    feature_cols = [c for c in get_summary_feature_names() if c in df.columns]
    if not feature_cols:
        raise ValueError("No expected feature columns found in dataset CSV.")

    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df["sign_label"].astype(str).to_numpy()
    groups = df["video_id"].astype(str).to_numpy()

    dtw_seqs: Optional[list[np.ndarray]] = None
    if sequences_npz is not None and Path(sequences_npz).exists():
        npz = np.load(sequences_npz, allow_pickle=False)
        loaded: list[np.ndarray] = []
        ok = True
        for sid in df["sample_id"].astype(str):
            key = f"dtw__{sid}"
            if key not in npz:
                ok = False
                break
            loaded.append(npz[key])
        if ok:
            dtw_seqs = loaded

    return df, X, y, groups, dtw_seqs


def check_video_split_feasibility(y: np.ndarray, groups: np.ndarray) -> dict:
    """Assess whether independent video counts per class permit train/val/test splits."""
    frame = pd.DataFrame({"label": y, "video_id": groups})
    videos_per_class = frame.groupby("label")["video_id"].nunique().to_dict()
    samples_per_class = frame["label"].value_counts().to_dict()
    min_videos = min(videos_per_class.values()) if videos_per_class else 0

    feasible_train_test = len(videos_per_class) >= 2 and min_videos >= 2
    feasible_train_val_test = len(videos_per_class) >= 2 and min_videos >= 3

    warnings: list[str] = []
    if min_videos < 2:
        warnings.append(
            "At least one sign class has only 1 unique video_id. Video-level "
            "train/test splitting is NOT valid because held-out classes would be "
            "unseen in training (and splitting frames of the same video leaks identity/background)."
        )
    elif min_videos < 3:
        warnings.append(
            "Minimum unique videos per class is 2; train/test split is possible, "
            "but a separate 3-way train/val/test split requires >= 3 videos per class."
        )

    return {
        "n_samples": int(len(y)),
        "n_classes": int(len(videos_per_class)),
        "n_unique_videos": int(frame["video_id"].nunique()),
        "videos_per_class": {k: int(v) for k, v in sorted(videos_per_class.items())},
        "samples_per_class": {k: int(v) for k, v in sorted(samples_per_class.items())},
        "min_videos_per_class": int(min_videos),
        "feasible_train_test": bool(feasible_train_test),
        "feasible_train_val_test": bool(feasible_train_val_test),
        "warnings": warnings,
    }


def make_video_splits(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    test_size: float = 0.25,
    val_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, np.ndarray]:
    """Create strict video-level train / val / test index arrays.

    Ensures every class present in ``y`` appears in train, and whenever
    possible in val and test, without ever placing two samples from the
    same ``video_id`` in different splits.
    """
    feasibility = check_video_split_feasibility(y, groups)
    if not feasibility["feasible_train_test"]:
        raise ValueError("Insufficient unique videos per class for video-level split: " + " ".join(feasibility["warnings"]))

    n_samples = len(y)
    all_idx = np.arange(n_samples)

    # First hold out untouched test set stratified by class at video level where possible
    gss_test = GroupShuffleSplit(n_splits=25, test_size=test_size, random_state=random_state)
    trainval_idx, test_idx = None, None
    expected_classes = set(y.tolist())
    for cand_tv, cand_test in gss_test.split(X, y, groups=groups):
        if set(y[cand_tv].tolist()) == expected_classes and set(y[cand_test].tolist()) == expected_classes:
            trainval_idx, test_idx = cand_tv, cand_test
            break

    if trainval_idx is None:
        # Fallback: greedy video-level assignment guaranteeing >=1 video per class in train & test
        trainval_idx, test_idx = _class_aware_video_split(y, groups, test_ratio=test_size, seed=random_state)

    if feasibility["feasible_train_val_test"]:
        tv_y = y[trainval_idx]
        tv_groups = groups[trainval_idx]
        rel_val_size = val_size / max(1e-6, (1.0 - test_size))
        gss_val = GroupShuffleSplit(n_splits=25, test_size=rel_val_size, random_state=random_state + 1)
        sub_tr, sub_val = None, None
        for cand_tr, cand_val in gss_val.split(X[trainval_idx], tv_y, groups=tv_groups):
            if set(tv_y[cand_tr].tolist()) == expected_classes and set(tv_y[cand_val].tolist()) == expected_classes:
                sub_tr, sub_val = cand_tr, cand_val
                break
        if sub_tr is None:
            sub_tr, sub_val = _class_aware_video_split(tv_y, tv_groups, test_ratio=rel_val_size, seed=random_state + 1)
        train_idx = trainval_idx[sub_tr]
        val_idx = trainval_idx[sub_val]
    else:
        train_idx = trainval_idx
        val_idx = np.array([], dtype=int)

    # Safety assertion: zero video overlap across splits
    tr_vids = set(groups[train_idx].tolist())
    val_vids = set(groups[val_idx].tolist())
    te_vids = set(groups[test_idx].tolist())
    assert tr_vids.isdisjoint(te_vids), "Video leakage between train and test!"
    assert tr_vids.isdisjoint(val_vids), "Video leakage between train and val!"
    assert val_vids.isdisjoint(te_vids), "Video leakage between val and test!"

    return {"train": train_idx, "val": val_idx, "test": test_idx, "all": all_idx}


def _class_aware_video_split(
    y: np.ndarray,
    groups: np.ndarray,
    test_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic class-aware video-level split fallback."""
    rng = np.random.default_rng(seed)
    vid_to_indices: dict[str, list[int]] = {}
    vid_to_label: dict[str, str] = {}
    for idx, (lbl, vid) in enumerate(zip(y, groups)):
        vid_to_indices.setdefault(str(vid), []).append(idx)
        vid_to_label[str(vid)] = str(lbl)

    label_to_vids: dict[str, list[str]] = {}
    for vid, lbl in vid_to_label.items():
        label_to_vids.setdefault(lbl, []).append(vid)

    train_idx: list[int] = []
    test_idx: list[int] = []
    for lbl, vids in sorted(label_to_vids.items()):
        shuffled = list(vids)
        rng.shuffle(shuffled)
        n_test = max(1, int(round(len(shuffled) * test_ratio))) if len(shuffled) >= 2 else 0
        if n_test >= len(shuffled):
            n_test = len(shuffled) - 1
        test_vids = shuffled[:n_test]
        train_vids = shuffled[n_test:]
        for v in train_vids:
            train_idx.extend(vid_to_indices[v])
        for v in test_vids:
            test_idx.extend(vid_to_indices[v])

    return np.array(sorted(train_idx), dtype=int), np.array(sorted(test_idx), dtype=int)


def _build_knn_pipeline(n_neighbors: int) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=n_neighbors, weights="distance")),
        ]
    )


def _build_rf_pipeline(n_estimators: int, max_depth: Optional[int], random_state: int) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    class_weight="balanced_subsample",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def train_baseline_models(
    config: Optional[NumbersCVConfig] = None,
    features_csv: Optional[str | Path] = None,
    sequences_npz: Optional[str | Path] = None,
    allow_single_video_prototype: bool = False,
) -> dict:
    """Train KNN, Random Forest, and (if available) DTW models and persist via Joblib.

    Refuses to fabricate train/test splits when classes only have 1 video unless
    ``allow_single_video_prototype=True`` is explicitly requested (in which case
    it fits prototype models on the full dataset and clearly records the
    non-evaluated status).
    """
    cfg = config or NumbersCVConfig()
    cfg.ensure_output_dirs()

    feat_path = Path(features_csv) if features_csv else cfg.processed_dir / "numbers_features.csv"
    seq_path = Path(sequences_npz) if sequences_npz else cfg.processed_dir / "numbers_sequences.npz"

    df, X, y, groups, dtw_seqs = load_feature_dataset(feat_path, seq_path)
    feasibility = check_video_split_feasibility(y, groups)
    feature_names = [c for c in get_summary_feature_names() if c in df.columns]
    class_labels = sorted(set(y.tolist()))

    if not feasibility["feasible_train_test"] and not allow_single_video_prototype:
        report = {
            "status": "insufficient_data_for_split",
            "feasibility": feasibility,
            "message": (
                "Training aborted to avoid invalid cross-frame splitting or misleading metrics. "
                "Add segmented clips in number_segments.csv or additional videos per sign so each "
                "class has >= 2 unique videos, or pass --allow-single-video-prototype for a "
                "non-evaluated prototype fit."
            ),
        }
        (cfg.models_dir / "model_metadata.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.warning(report["message"])
        return report

    if feasibility["feasible_train_test"]:
        splits = make_video_splits(X, y, groups, random_state=cfg.random_state)
        train_idx = splits["train"]
        val_idx = splits["val"]
        test_idx = splits["test"]
        eval_split_name = "val" if len(val_idx) > 0 else "train"
        select_idx = val_idx if len(val_idx) > 0 else train_idx
        evaluation_status = "split_ready"
    else:
        train_idx = np.arange(len(y))
        val_idx = np.array([], dtype=int)
        test_idx = np.array([], dtype=int)
        select_idx = train_idx
        eval_split_name = "none_single_video_prototype"
        evaluation_status = "prototype_only_insufficient_videos"

    X_train, y_train = X[train_idx], y[train_idx]
    X_select, y_select = X[select_idx], y[select_idx]

    # 1. KNN hyperparameter selection (bound k <= n_train)
    best_knn_pipe = None
    best_knn_score = -1.0
    best_k = 1
    for k in (1, 3, 5, 7):
        if k > len(X_train):
            continue
        pipe = _build_knn_pipeline(n_neighbors=k)
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_select)
        score = float(f1_score(y_select, preds, average="macro", zero_division=0))
        if score > best_knn_score:
            best_knn_score = score
            best_knn_pipe = pipe
            best_k = k

    # 2. Random Forest hyperparameter selection
    best_rf_pipe = None
    best_rf_score = -1.0
    best_rf_params: dict = {}
    for n_est in (100, 200):
        for depth in (None, 10):
            pipe = _build_rf_pipeline(n_estimators=n_est, max_depth=depth, random_state=cfg.random_state)
            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_select)
            score = float(f1_score(y_select, preds, average="macro", zero_division=0))
            if score > best_rf_score:
                best_rf_score = score
                best_rf_pipe = pipe
                best_rf_params = {"n_estimators": n_est, "max_depth": depth}

    # 3. Optional DTW sequence model
    dtw_score = None
    dtw_model = None
    if dtw_seqs is not None and all(len(dtw_seqs[i]) > 0 for i in train_idx):
        train_seqs = [dtw_seqs[i] for i in train_idx]
        select_seqs = [dtw_seqs[i] for i in select_idx]
        dtw_model = DTWSequenceClassifier(n_neighbors=min(3, len(train_seqs)), target_len=cfg.sequence_target_len)
        dtw_model.fit(train_seqs, y_train.tolist())
        dtw_preds = dtw_model.predict(select_seqs)
        dtw_score = float(f1_score(y_select, dtw_preds, average="macro", zero_division=0))
        joblib.dump(dtw_model, cfg.models_dir / "dtw_model.joblib")

    # Persist KNN, Random Forest, and selected best tabular pipeline
    knn_path = cfg.models_dir / "knn_pipeline.joblib"
    rf_path = cfg.models_dir / "random_forest_pipeline.joblib"
    best_path = cfg.models_dir / "best_model.joblib"

    joblib.dump(best_knn_pipe, knn_path)
    joblib.dump(best_rf_pipe, rf_path)

    best_tabular_name = "random_forest" if best_rf_score >= best_knn_score else "knn"
    best_tabular_pipe = best_rf_pipe if best_tabular_name == "random_forest" else best_knn_pipe
    joblib.dump(best_tabular_pipe, best_path)

    # Save reproducible video-level split indices for evaluate_model.py
    split_manifest_path = cfg.models_dir / "split_indices.json"
    split_manifest = {
        "train_sample_ids": df.iloc[train_idx]["sample_id"].astype(str).tolist(),
        "val_sample_ids": df.iloc[val_idx]["sample_id"].astype(str).tolist(),
        "test_sample_ids": df.iloc[test_idx]["sample_id"].astype(str).tolist(),
    }
    split_manifest_path.write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")

    metadata = {
        "status": "trained",
        "evaluation_status": evaluation_status,
        "selection_split": eval_split_name,
        "class_labels": class_labels,
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "feasibility": feasibility,
        "models": {
            "knn": {
                "path": str(knn_path),
                "n_neighbors": best_k,
                "selection_macro_f1": round(best_knn_score, 4),
                "classes": [str(c) for c in best_knn_pipe.classes_],
            },
            "random_forest": {
                "path": str(rf_path),
                **best_rf_params,
                "selection_macro_f1": round(best_rf_score, 4),
                "classes": [str(c) for c in best_rf_pipe.classes_],
            },
            "dtw": (
                {
                    "path": str(cfg.models_dir / "dtw_model.joblib"),
                    "selection_macro_f1": round(dtw_score, 4) if dtw_score is not None else None,
                    "classes": [str(c) for c in dtw_model.classes_],
                }
                if dtw_model is not None
                else None
            ),
        },
        "best_tabular_model": best_tabular_name,
        "best_model_path": str(best_path),
        "random_state": cfg.random_state,
    }
    (cfg.models_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info(
        "Training complete (%s): best_tabular=%s (KNN F1=%.3f, RF F1=%.3f)",
        evaluation_status,
        best_tabular_name,
        best_knn_score,
        best_rf_score,
    )
    return metadata


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Train Numbers baseline ML models.")
    parser.add_argument("--features-csv", type=str, default=None, help="Path to numbers_features.csv.")
    parser.add_argument("--sequences-npz", type=str, default=None, help="Path to numbers_sequences.npz.")
    parser.add_argument(
        "--allow-single-video-prototype",
        action="store_true",
        help="Allow fitting prototype weights even if classes have only 1 video.",
    )
    args = parser.parse_args()

    res = train_baseline_models(
        features_csv=args.features_csv,
        sequences_npz=args.sequences_npz,
        allow_single_video_prototype=args.allow_single_video_prototype,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

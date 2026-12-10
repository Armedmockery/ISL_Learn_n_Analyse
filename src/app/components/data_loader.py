"""Dataset manifest and reference-video loaders for the Learning App."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from src.numbers import SIGN_CLASSES, resolve_data_root
from src.numbers.config import (
    COMPOSITION_TESTS_PATH,
    DATASET_MANIFEST_PATH,
    NUMBERS_MANIFEST_PATH,
)

# Canonical 14 sign classes mapped to ISLRTC reference file names
CANONICAL_REFERENCE_FILES: dict[str, str] = {
    "0": "Zero.mp4",
    "1": "1_One.mp4",
    "2": "2_Two.mp4",
    "3": "3_Three.mp4",
    "4": "4_Four.mp4",
    "5": "5_Five.mp4",
    "6": "6_Six.mp4",
    "7": "7_Seven.mp4",
    "8": "8_Eight.mp4",
    "9": "9_Nine.mp4",
    "Hundred": "100_Hundred.mp4",
    "Thousand": "1000_Thousand.mp4",
    "Lakh": "100000_One_Lakh.mp4",
    "Crore": "10000000_One_Crore.mp4",
}

LESSON_NOTES: dict[str, str] = {
    "0": "Located in the Z/ folder of the ISLRTC dictionary (Zero.mp4). Used as a digit in multi-digit numbers like 30 (3, 0) and 10,000 (1, 0, Thousand).",
    "Hundred": "Place-value multiplier (x100). Example: [5, Hundred] -> 500.",
    "Thousand": "Place-value bank (x1,000). Example: [1, 0, Thousand] -> 10,000.",
    "Lakh": "Indian numbering unit (x1,00,000). Example: [1, Lakh] -> 1,00,000.",
    "Crore": "Indian numbering unit (x1,00,00,000). Example: [1, Crore] -> 1,00,00,000.",
}


@dataclass(frozen=True)
class LessonItem:
    """Metadata and reference-video descriptor for a single sign lesson."""

    token: str
    display_name: str
    rel_path: str
    duration_s: Optional[float]
    resolution: str
    note: str
    is_canonical: bool


def load_numbers_manifest() -> pd.DataFrame:
    """Load Member 1's ``numbers_manifest.csv`` if present."""
    if not NUMBERS_MANIFEST_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(NUMBERS_MANIFEST_PATH)


def load_composition_tests() -> pd.DataFrame:
    """Load verified number-composition test cases from ``composition_tests.csv``."""
    if not COMPOSITION_TESTS_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(COMPOSITION_TESTS_PATH)


def _find_zero_row() -> Optional[pd.Series]:
    if not DATASET_MANIFEST_PATH.exists():
        return None
    df = pd.read_csv(DATASET_MANIFEST_PATH)
    match = df[df["file_name"].astype(str) == "Zero.mp4"]
    return match.iloc[0] if not match.empty else None


def get_lesson_catalog(include_extra_numbers: bool = True) -> list[LessonItem]:
    """Build lesson items for the 14 canonical signs plus optional single-number clips."""
    num_df = load_numbers_manifest()
    zero_row = _find_zero_row()
    items: list[LessonItem] = []

    for token in SIGN_CLASSES:
        fname = CANONICAL_REFERENCE_FILES[token]
        if token == "0":
            rel_path = str(zero_row["rel_path"]) if zero_row is not None else "Z/Zero.mp4"
            dur = (
                float(zero_row["duration_s"])
                if zero_row is not None and pd.notna(zero_row["duration_s"])
                else None
            )
            res = str(zero_row["resolution"]) if zero_row is not None else "unknown"
            items.append(
                LessonItem(token, "0 (Zero)", rel_path, dur, res, LESSON_NOTES["0"], True)
            )
            continue

        row = (
            num_df[num_df["file_name"].astype(str) == fname]
            if not num_df.empty
            else pd.DataFrame()
        )
        if not row.empty:
            r = row.iloc[0]
            items.append(
                LessonItem(
                    token=token,
                    display_name=f"{token} ({r['number_word']})",
                    rel_path=str(r["rel_path"]),
                    duration_s=float(r["duration_s"]) if pd.notna(r["duration_s"]) else None,
                    resolution=str(r["resolution"]),
                    note=LESSON_NOTES.get(
                        token, f"Canonical digit sign '{token}' from ISLRTC Numbers."
                    ),
                    is_canonical=True,
                )
            )
        else:
            items.append(
                LessonItem(
                    token=token,
                    display_name=token,
                    rel_path=f"Numbers/{fname}",
                    duration_s=None,
                    resolution="unknown",
                    note=LESSON_NOTES.get(token, f"Canonical sign '{token}'."),
                    is_canonical=True,
                )
            )

    if include_extra_numbers and not num_df.empty:
        canonical_files = set(CANONICAL_REFERENCE_FILES.values())
        singles = num_df[num_df["number_role"] == "single_number_sign"]
        for _, r in singles.iterrows():
            if str(r["file_name"]) in canonical_files:
                continue
            val = int(r["number_value"]) if pd.notna(r["number_value"]) else r["label_original"]
            items.append(
                LessonItem(
                    token=str(val),
                    display_name=f"{val} ({r['number_word']})",
                    rel_path=str(r["rel_path"]),
                    duration_s=float(r["duration_s"]) if pd.notna(r["duration_s"]) else None,
                    resolution=str(r["resolution"]),
                    note="ISLRTC single-clip reference number (not one of the 14 base model tokens).",
                    is_canonical=False,
                )
            )
    return items


def resolve_video_path(rel_path: str, data_root: Optional[Path] = None) -> Optional[Path]:
    """Return local video path if ``ISL_DATA_ROOT`` contains the file, else ``None``."""
    root = data_root or resolve_data_root()
    candidate = root / rel_path
    return candidate if candidate.exists() else None


def resolve_or_fetch_video_path(
    rel_path: str,
    data_root: Optional[Path] = None,
    auto_fetch: bool = True,
) -> Optional[Path]:
    """Return local video path, automatically fetching from ISLRTC Google Drive if missing."""
    local = resolve_video_path(rel_path, data_root=data_root)
    if local is not None:
        return local
    if not auto_fetch:
        return None
    try:
        from src.app.components.drive_fetcher import ensure_drive_video

        return ensure_drive_video(rel_path, data_root=data_root)
    except Exception:
        return None

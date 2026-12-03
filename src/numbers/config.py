"""Configuration and path resolution for the Numbers Computer-Vision module.

All dataset and output paths are resolved relative to the repository root or
overridden via environment variables (e.g. ``ISL_DATA_ROOT``). No personal or
machine-specific absolute paths are hardcoded.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


def get_project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[2]


PROJECT_ROOT: Path = get_project_root()

# Existing Member 1 metadata (read-only)
DATA_METADATA_DIR: Path = PROJECT_ROOT / "data" / "metadata"
DATASET_MANIFEST_PATH: Path = DATA_METADATA_DIR / "dataset_manifest.csv"
NUMBERS_MANIFEST_PATH: Path = DATA_METADATA_DIR / "numbers_manifest.csv"
ACTIVE_WINDOWS_PATH: Path = DATA_METADATA_DIR / "active_windows.csv"
NUMBER_SEGMENTS_PATH: Path = DATA_METADATA_DIR / "number_segments.csv"
COMPOSITION_TESTS_PATH: Path = DATA_METADATA_DIR / "composition_tests.csv"

# Member 2 output directories
PROCESSED_NUMBERS_DIR: Path = PROJECT_ROOT / "data" / "processed" / "numbers"
MODELS_NUMBERS_DIR: Path = PROJECT_ROOT / "models" / "numbers"
REPORTS_NUMBERS_DIR: Path = PROJECT_ROOT / "reports" / "numbers"

DEFAULT_RAW_DATA_DIR: Path = PROJECT_ROOT / "data" / "raw"


def resolve_data_root(data_root: Optional[str | Path] = None) -> Path:
    """Resolve the raw ISL dataset root directory.

    Precedence:
    1. Explicit ``data_root`` argument.
    2. ``ISL_DATA_ROOT`` environment variable.
    3. ``<repo>/data/raw`` default directory.
    """
    if data_root is not None:
        return Path(data_root).expanduser().resolve()
    env_path = os.environ.get("ISL_DATA_ROOT")
    if env_path:
        return Path(env_path).expanduser().resolve()
    return DEFAULT_RAW_DATA_DIR


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure consistent logging for the ``src.numbers`` package."""
    logger = logging.getLogger("src.numbers")
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


@dataclass
class NumbersCVConfig:
    """Configurable hyperparameters for the Numbers CV & ML pipeline."""

    data_root: Path = field(default_factory=resolve_data_root)
    processed_dir: Path = PROCESSED_NUMBERS_DIR
    models_dir: Path = MODELS_NUMBERS_DIR
    reports_dir: Path = REPORTS_NUMBERS_DIR

    # Frame sampling (time-based to normalize across 24/25/30/50/60 fps videos)
    sample_fps: float = 10.0
    max_frames_per_clip: int = 80
    use_active_windows: bool = True
    target_frame_size: tuple[int, int] = (640, 360)

    # MediaPipe Hands parameters
    max_num_hands: int = 2
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    hand_landmarker_model_path: Optional[Path] = None

    # Feature & quality thresholds
    min_valid_frame_ratio: float = 0.2
    sequence_target_len: int = 20

    # Inference & sequence segmentation thresholds
    confidence_threshold: float = 0.55
    stable_window_frames: int = 6
    idle_pause_seconds: float = 0.8
    sequence_timeout_seconds: float = 2.5

    # Reproducibility
    random_state: int = 42

    def ensure_output_dirs(self) -> None:
        """Create Member 2 output directories if they do not already exist."""
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

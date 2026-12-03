"""Numbers Computer-Vision Module for ISL_Learn_n_Analyse.

Preserves Member 1's ``composition_rules`` and provides video inspection,
time-based frame sampling, MediaPipe hand landmark extraction, feature
engineering, dataset building, baseline ML training/evaluation, temporal
sequence recognition, a reusable ``predict_sign`` API, and an optional
live webcam demo.
"""

from src.numbers.composition_rules import SIGN_CLASSES, compose
from src.numbers.config import NumbersCVConfig, resolve_data_root
from src.numbers.predict import NumberSequenceRecognizer, predict_sign

__all__ = [
    "NumbersCVConfig",
    "NumberSequenceRecognizer",
    "SIGN_CLASSES",
    "compose",
    "predict_sign",
    "resolve_data_root",
]

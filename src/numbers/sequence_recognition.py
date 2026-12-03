"""Temporal sequence matching (DTW) and multi-sign sequence state machine.

Handles two temporal levels required by ISL Numbers:
1. Within-sign temporal matching via Dynamic Time Warping (DTW) on normalized
   hand landmark sequences, distinguishing signs that involve motion over time
   (such as Thousand, Lakh, Crore, or dynamic digits).
2. Across-sign sequential state tracking to separate individual signs,
   inter-sign transitions, and sequence completion before invoking
   ``composition_rules.compose()``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

import numpy as np

from src.numbers.composition_rules import SIGN_CLASSES, compose

logger = logging.getLogger(__name__)


def resample_sequence(seq: np.ndarray, target_len: int = 20) -> np.ndarray:
    """Linearly resample a `(T, D)` sequence along time to `(target_len, D)`."""
    arr = np.asarray(seq, dtype=np.float32)
    if arr.ndim != 2 or len(arr) == 0:
        raise ValueError("Expected non-empty 2D sequence array (T, D).")
    if len(arr) == target_len:
        return arr.copy()
    if len(arr) == 1:
        return np.repeat(arr, target_len, axis=0)

    old_t = np.linspace(0.0, 1.0, num=len(arr))
    new_t = np.linspace(0.0, 1.0, num=target_len)
    out = np.empty((target_len, arr.shape[1]), dtype=np.float32)
    for col in range(arr.shape[1]):
        out[:, col] = np.interp(new_t, old_t, arr[:, col])
    return out


def dtw_distance(seq_a: np.ndarray, seq_b: np.ndarray, band_ratio: float = 0.25) -> float:
    """Compute normalized Dynamic Time Warping distance between two 2D sequences.

    Uses Sakoe-Chiba band constraint for speed and robustness against
    unrealistic temporal stretching, normalized by ``len(seq_a) + len(seq_b)``.
    """
    a = np.asarray(seq_a, dtype=np.float32)
    b = np.asarray(seq_b, dtype=np.float32)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError(f"Incompatible sequence shapes for DTW: {a.shape} vs {b.shape}")
    if len(a) == 0 or len(b) == 0:
        return float("inf")

    n, m = len(a), len(b)
    band = max(abs(n - m), int(np.ceil(max(n, m) * band_ratio)))

    # Pairwise Euclidean frame cost matrix
    diff = a[:, None, :] - b[None, :, :]
    cost = np.sqrt(np.sum(diff * diff, axis=-1))

    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0

    for i in range(1, n + 1):
        j_start = max(1, i - band)
        j_end = min(m, i + band)
        for j in range(j_start, j_end + 1):
            dp[i, j] = cost[i - 1, j - 1] + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])

    return float(dp[n, m] / (n + m))


class DTWSequenceClassifier:
    """1-NN / K-NN Dynamic Time Warping classifier for landmark sequences."""

    def __init__(self, n_neighbors: int = 3, target_len: int = 24, temperature: float = 1.0) -> None:
        self.n_neighbors = max(1, int(n_neighbors))
        self.target_len = target_len
        self.temperature = max(1e-3, float(temperature))
        self.classes_: np.ndarray = np.array([], dtype=object)
        self._templates: list[np.ndarray] = []
        self._labels: list[str] = []

    def fit(self, sequences: Sequence[np.ndarray], labels: Sequence[str]) -> "DTWSequenceClassifier":
        if len(sequences) != len(labels) or len(sequences) == 0:
            raise ValueError("DTWSequenceClassifier requires non-empty sequences and matching labels.")
        self._templates = [
            resample_sequence(np.nan_to_num(s, nan=0.0), target_len=self.target_len)
            for s in sequences
        ]
        self._labels = [str(lbl) for lbl in labels]
        self.classes_ = np.array(sorted(set(self._labels)), dtype=object)
        return self

    def predict_proba(self, sequences: Sequence[np.ndarray]) -> np.ndarray:
        if not self._templates:
            raise RuntimeError("DTWSequenceClassifier is not fitted.")
        k = min(self.n_neighbors, len(self._templates))
        class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        probs = np.zeros((len(sequences), len(self.classes_)), dtype=np.float64)

        for row_idx, seq in enumerate(sequences):
            clean = resample_sequence(np.nan_to_num(seq, nan=0.0), target_len=self.target_len)
            dists = np.array([dtw_distance(clean, tpl) for tpl in self._templates], dtype=np.float64)

            # Aggregate best (minimum) distance per class over top-k overall neighbors
            top_idx = np.argsort(dists)[:k]
            class_scores = np.zeros(len(self.classes_), dtype=np.float64)
            for idx in top_idx:
                weight = float(np.exp(-dists[idx] / self.temperature))
                class_scores[class_to_idx[self._labels[idx]]] += weight

            total = float(np.sum(class_scores))
            if total > 0:
                probs[row_idx] = class_scores / total
            else:
                probs[row_idx] = 1.0 / len(self.classes_)
        return probs

    def predict(self, sequences: Sequence[np.ndarray]) -> np.ndarray:
        probs = self.predict_proba(sequences)
        return self.classes_[np.argmax(probs, axis=1)]


@dataclass
class SequenceStepResult:
    """State snapshot returned after processing one recognition step."""

    state: str  # "idle" | "signing" | "transition" | "complete"
    token_added: Optional[str]
    recognized_sequence: list[str]
    sequence_complete: bool
    composed_number: Optional[int]
    message: str = ""


class SignSequenceTracker:
    """Tracks consecutive sign predictions to build and validate multi-sign numbers.

    Distinguishes:
    - Individual stable sign recognition (requires ``stable_count`` consecutive
      matching confident predictions before committing a token).
    - Transition between signs (hand absence or unconfident frames reset the
      candidate stability buffer without discarding committed tokens).
    - Sequence completion (either explicit ``finalize()`` call or sustained idle
      gap >= ``idle_pause_seconds`` once at least one token has been committed).

    Composition via ``composition_rules.compose()`` is *only* executed once
    ``sequence_complete`` is True and the token sequence is valid.
    """

    def __init__(
        self,
        confidence_threshold: float = 0.55,
        stable_count: int = 4,
        idle_pause_seconds: float = 1.0,
        allow_repeat_after_transition: bool = True,
        valid_tokens: Optional[Iterable[str]] = None,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.stable_count = max(1, int(stable_count))
        self.idle_pause_seconds = idle_pause_seconds
        self.allow_repeat_after_transition = allow_repeat_after_transition
        self.valid_tokens = set(valid_tokens) if valid_tokens is not None else set(SIGN_CLASSES)

        self.recognized_sequence: list[str] = []
        self.token_confidences: list[float] = []
        self._candidate_label: Optional[str] = None
        self._candidate_hits: int = 0
        self._candidate_confs: list[float] = []
        self._in_transition: bool = True
        self._idle_since_s: Optional[float] = None
        self._completed: bool = False
        self._composed_number: Optional[int] = None

    def reset(self) -> None:
        """Clear all sequence state for a fresh number entry."""
        self.recognized_sequence.clear()
        self.token_confidences.clear()
        self._candidate_label = None
        self._candidate_hits = 0
        self._candidate_confs.clear()
        self._in_transition = True
        self._idle_since_s = None
        self._completed = False
        self._composed_number = None

    def update(
        self,
        predicted_sign: Optional[str],
        confidence: float,
        timestamp_s: float,
        hand_present: bool = True,
    ) -> SequenceStepResult:
        """Advance the sequence state machine with one window/frame prediction."""
        if self._completed:
            return SequenceStepResult(
                state="complete",
                token_added=None,
                recognized_sequence=list(self.recognized_sequence),
                sequence_complete=True,
                composed_number=self._composed_number,
                message="Sequence already completed; call reset() for a new number.",
            )

        # Handle missing hands or low-confidence transition frames
        if not hand_present or predicted_sign is None or confidence < self.confidence_threshold:
            self._candidate_label = None
            self._candidate_hits = 0
            self._candidate_confs.clear()
            self._in_transition = True

            if not hand_present and self.recognized_sequence:
                if self._idle_since_s is None:
                    self._idle_since_s = float(timestamp_s)
                elif (float(timestamp_s) - self._idle_since_s) >= self.idle_pause_seconds:
                    return self.finalize()

            state = "transition" if self.recognized_sequence else "idle"
            msg = "No hand detected." if not hand_present else "Uncertain / transition between signs."
            return SequenceStepResult(
                state=state,
                token_added=None,
                recognized_sequence=list(self.recognized_sequence),
                sequence_complete=False,
                composed_number=None,
                message=msg,
            )

        # Active confident detection resets the idle pause timer
        self._idle_since_s = None

        if predicted_sign == self._candidate_label:
            self._candidate_hits += 1
            self._candidate_confs.append(float(confidence))
        else:
            self._candidate_label = predicted_sign
            self._candidate_hits = 1
            self._candidate_confs = [float(confidence)]

        token_added: Optional[str] = None
        if self._candidate_hits >= self.stable_count:
            is_duplicate_hold = (
                len(self.recognized_sequence) > 0
                and self.recognized_sequence[-1] == predicted_sign
                and not (self.allow_repeat_after_transition and self._in_transition)
            )
            if not is_duplicate_hold:
                if predicted_sign in self.valid_tokens:
                    self.recognized_sequence.append(predicted_sign)
                    self.token_confidences.append(float(np.mean(self._candidate_confs)))
                    token_added = predicted_sign
                    self._in_transition = False
                else:
                    logger.warning("Ignoring non-composable sign token %r", predicted_sign)
            # Keep candidate hits capped so continuous holding doesn't double-fire
            self._candidate_hits = self.stable_count

        return SequenceStepResult(
            state="signing",
            token_added=token_added,
            recognized_sequence=list(self.recognized_sequence),
            sequence_complete=False,
            composed_number=None,
            message=(
                f"Committed token '{token_added}'."
                if token_added is not None
                else f"Tracking sign '{predicted_sign}'."
            ),
        )

    def finalize(self) -> SequenceStepResult:
        """Validate the accumulated sequence and compute the composed number."""
        if not self.recognized_sequence:
            return SequenceStepResult(
                state="idle",
                token_added=None,
                recognized_sequence=[],
                sequence_complete=False,
                composed_number=None,
                message="Cannot compose an empty sign sequence.",
            )

        try:
            composed = compose(self.recognized_sequence)
        except ValueError as exc:
            return SequenceStepResult(
                state="transition",
                token_added=None,
                recognized_sequence=list(self.recognized_sequence),
                sequence_complete=False,
                composed_number=None,
                message=f"Invalid sequence for number composition: {exc}",
            )

        self._completed = True
        self._composed_number = int(composed)
        return SequenceStepResult(
            state="complete",
            token_added=None,
            recognized_sequence=list(self.recognized_sequence),
            sequence_complete=True,
            composed_number=self._composed_number,
            message="Sequence completed and composed.",
        )

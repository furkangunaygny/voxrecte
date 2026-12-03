"""Phoneme error classifier: feature rows from the GOP evidence and the trained model.

The features are shared by training (scripts/train_error_classifier.py) and use
(scripts/compare_pronunciation.py and the evaluations), so both build them in the same way.
Per reference phoneme:

  - GOP features from the model's frame posteriors (voxrecte/gop.py): how probable the expected
    sound is, how strong the best competitor is, durations;
  - context: the phoneme, stress, position in the word, the margins of the neighbouring phonemes
    and the recording's overall level (speakers and recording conditions differ);
  - what the step 5 comparison did with the phoneme (match, accepted, substitution, deletion).
"""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from voxrecte.alignment import align
from voxrecte.evaluation import FLAGGED_KINDS
from voxrecte.gop import PhoneEvidence, phone_evidence
from voxrecte.paths import models_dir
from voxrecte.phonemes import PHONEMES
from voxrecte.rules import ReferencePhone

SYSTEM_KINDS = ("match", "accepted", "substitution", "deletion")
WORD_POSITIONS = ("single", "first", "middle", "last")
NUMERIC_FEATURES = [
    "accepted_mean", "accepted_peak", "own_peak", "competitor_peak", "margin", "blank_mean", "frames", "window",
    "prev_margin", "next_margin", "utt_margin_median", "utt_flag_rate",
]
CATEGORICAL_FEATURES = ["phoneme", "system", "stress", "word_position"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
DEFAULT_TARGET = "majority_wrong"  # >= 3 of 5 experts scored 0 (step 6 main definition)
TARGETS = ("majority_wrong", "majority_not_correct", "any_wrong")  # keys of evaluation.DEFINITIONS
DEFAULT_THRESHOLD = "best_f1"


def model_file(target: str = DEFAULT_TARGET, turkish: bool = False) -> str:
    """File name of the classifier trained for `target` under data/models/; turkish=True for the
    classifier adapted with the Turkish expert labels (train_turkish_classifier.py)."""
    name = "error_classifier_turkish" if turkish else "error_classifier"
    return f"{name}.joblib" if target == DEFAULT_TARGET else f"{name}_{target}.joblib"


MODEL_FILE = model_file()


def positions_in_word(reference: Sequence[ReferencePhone], word_lengths: Sequence[int]) -> list[str]:
    """'single' / 'first' / 'middle' / 'last' for every reference phoneme."""
    positions, seen = [], defaultdict(int)
    for ref in reference:
        index, length = seen[ref.word_index], word_lengths[ref.word_index]
        seen[ref.word_index] += 1
        positions.append("single" if length == 1 else "first" if index == 0
                         else "last" if index == length - 1 else "middle")
    return positions


def system_kinds(reference: Sequence[ReferencePhone], heard: Sequence[str]) -> list[str]:
    """Step 5 comparison outcome of every reference phoneme (match, accepted, substitution, deletion)."""
    kinds = [None] * len(reference)
    for pair in align(reference, heard):
        if pair.ref_index is not None:
            kinds[pair.ref_index] = pair.kind
    return kinds


def feature_rows(evidence: Sequence[PhoneEvidence], reference: Sequence[ReferencePhone],
                 word_lengths: Sequence[int], systems: Sequence[str]) -> list[list[float]]:
    """One FEATURES row per reference phoneme of a recording."""
    margins = [e.margin for e in evidence]
    utt_margin = float(np.median(margins))
    utt_flag_rate = float(np.mean([s in FLAGGED_KINDS for s in systems]))
    position = positions_in_word(reference, word_lengths)
    rows = []
    for k, (ev, ref, system) in enumerate(zip(evidence, reference, systems)):
        rows.append([
            ev.accepted_mean, ev.accepted_peak, ev.own_peak, ev.competitor_peak, ev.margin, ev.blank_mean,
            ev.frames, ev.window,
            margins[k - 1] if k else utt_margin, margins[k + 1] if k + 1 < len(margins) else utt_margin,
            utt_margin, utt_flag_rate,
            PHONEMES.index(ref.phoneme), SYSTEM_KINDS.index(system),
            -1 if ref.stress is None else ref.stress, WORD_POSITIONS.index(position[k]),
        ])
    return rows


@dataclass
class ErrorClassifier:
    """Trained model with its decision thresholds (see train_error_classifier.py)."""
    model: object
    thresholds: dict[str, float]
    target: str = DEFAULT_TARGET

    @classmethod
    def load(cls, path: Path | None = None) -> "ErrorClassifier":
        """Load data/models/error_classifier.joblib (written by train_error_classifier.py)."""
        import joblib
        path = path or models_dir() / MODEL_FILE
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run scripts/train_error_classifier.py first")
        saved = joblib.load(path)
        if saved["features"] != FEATURES:
            raise ValueError(f"{path} was trained with other features; retrain it")
        return cls(saved["model"], saved["thresholds"], saved.get("target", DEFAULT_TARGET))

    def error_probabilities(self, class_scores: np.ndarray, reference: Sequence[ReferencePhone],
                            word_lengths: Sequence[int], systems: Sequence[str]) -> np.ndarray | None:
        """Error probability of every reference phoneme; None if the forced alignment fails."""
        evidence = phone_evidence(class_scores, reference)
        if evidence is None:
            return None
        rows = np.asarray(feature_rows(evidence, reference, word_lengths, systems), dtype=np.float64)
        return self.model.predict_proba(rows)[:, 1]

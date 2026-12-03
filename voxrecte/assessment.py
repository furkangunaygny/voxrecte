"""One recording against its target sentence: model output, step 5 comparison and error classifier.

The model runs once per recording. Its frame posteriors give both the greedy phoneme output
(used by the step 5 comparison) and the class scores the error classifier needs.
"""

from dataclasses import dataclass

import numpy as np

from voxrecte.classifier import ErrorClassifier, system_kinds
from voxrecte.gop import class_log_scores, class_membership
from voxrecte.phonemes import ipa_to_common
from voxrecte.rules import ReferencePhone, build_reference


@dataclass(frozen=True)
class Assessment:
    """Model output and decisions for every reference phoneme of a recording."""
    ipa: str  # greedy model output
    reference: list[ReferencePhone]
    systems: list[str]  # step 5 outcome per reference phoneme
    error_probabilities: np.ndarray | None  # classifier output; None if no classifier or alignment failed
    class_scores: np.ndarray  # frame-level log class scores (voxrecte/gop.py), for further classifiers


class Assessor:
    """Recognizer, symbol-to-class pooling and (optionally) the error classifier, loaded once."""

    def __init__(self, recognizer, classifier: ErrorClassifier | None = None):
        """recognizer: voxrecte.recognizer.PhonemeRecognizer."""
        self.recognizer = recognizer
        self.classifier = classifier
        self.membership = class_membership(recognizer.tokens, recognizer.special_ids)

    def assess(self, audio: np.ndarray, words: list[dict], variants: dict | None = None) -> Assessment:
        """Run the model on `audio` and score the target `words` ({'text', 'phones'})."""
        log_posteriors = self.recognizer.log_posteriors(audio)
        ipa = self.recognizer.decode(log_posteriors)
        reference = build_reference(words, variants)
        systems = system_kinds(reference, ipa_to_common(ipa))
        class_scores = class_log_scores(log_posteriors, self.membership)
        probabilities = None
        if self.classifier is not None:
            probabilities = self.classifier.error_probabilities(
                class_scores, reference, [len(w["phones"]) for w in words], systems)
        return Assessment(ipa, reference, systems, probabilities, class_scores)

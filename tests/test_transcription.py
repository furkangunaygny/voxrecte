"""Labels from narrow IPA transcriptions (voxrecte/transcription.py), the lexicon supplement and the
classifier's feature rows (voxrecte/classifier.py)."""

import unittest

from voxrecte.classifier import FEATURES, SYSTEM_KINDS, positions_in_word, system_kinds
from voxrecte.lexicon import load_lexicon
from voxrecte.rules import build_reference
from voxrecte.transcription import (
    is_labelled_error, reduce_transcription_word, transcription_labels, transcription_to_common,
)


def reference(*words):
    """Reference phonemes of (word, 'PH ON ES') pairs."""
    return build_reference([{"text": w, "phones": p.split()} for w, p in words])


class Reduction(unittest.TestCase):
    """Diacritics and modifiers are accent detail, not phonemes."""

    def test_diacritics_removed(self):
        self.assertEqual(reduce_transcription_word("spũ̞nsː"), "spuns")
        self.assertEqual(reduce_transcription_word("d̪ɪs"), "dɪs")
        self.assertEqual(reduce_transcription_word("sku̞p˺"), "skup")

    def test_phonemes(self):
        self.assertEqual(transcription_to_common("ʧiz̥"), ["CH", "IY", "Z"])
        self.assertEqual(transcription_to_common("steɪʃʌ̃n"), ["S", "T", "EY", "SH", "AH", "N"])
        self.assertEqual(transcription_to_common("βi"), ["V", "IY"])
        self.assertEqual(transcription_to_common("sneɪkʰ snek"), ["S", "N", "EY", "K", "S", "N", "EY", "K"])


class Labels(unittest.TestCase):
    """Alignment of the transcription with the reference."""

    def test_turkish_th_and_z(self):
        ref = reference(("THINGS", "TH IH1 NG Z"))
        labels = transcription_labels("tʰiŋks", ref)
        self.assertEqual([kind for kind, _ in labels], ["substitution", "substitution", "match", "substitution"])
        self.assertEqual(labels[0][1], "T")
        self.assertEqual([is_labelled_error(kind) for kind, _ in labels], [True, True, False, True])

    def test_devoicing_mark_and_tap_are_not_errors(self):
        ref = reference(("BRING", "B R IH1 NG"), ("PEAS", "P IY1 Z"))
        labels = transcription_labels("bɾɪŋ piz̥", ref)
        self.assertFalse(any(is_labelled_error(kind) for kind, _ in labels))

    def test_deletion(self):
        ref = reference(("AND", "AH0 N D"))
        self.assertEqual([kind for kind, _ in transcription_labels("æn", ref)][2], "deletion")


class LexiconSupplement(unittest.TestCase):
    """Words of the Speech Accent Archive paragraph missing from speechocean762."""

    def test_supplement_words(self):
        lexicon = load_lexicon()
        self.assertEqual(lexicon["STELLA"], ["S T EH1 L AH0"])
        self.assertTrue(lexicon["THE"])  # main lexicon still there


class FeatureRows(unittest.TestCase):
    """Context features shared by training and use."""

    def test_positions_and_systems(self):
        ref = reference(("A", "AH0"), ("CAT", "K AE1 T"))
        self.assertEqual(positions_in_word(ref, [1, 3]), ["single", "first", "middle", "last"])
        self.assertEqual(system_kinds(ref, ["AH", "K", "EH"]), ["match", "match", "substitution", "deletion"])
        self.assertEqual(SYSTEM_KINDS, ("match", "accepted", "substitution", "deletion"))
        self.assertEqual(len(FEATURES), 16)


if __name__ == "__main__":
    unittest.main()

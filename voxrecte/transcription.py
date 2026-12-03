"""Phoneme error labels from a phonetician's narrow IPA transcription (Speech Accent Archive).

The transcription is reduced to the common phoneme set and aligned with the reference
pronunciation of the read text, using the same alignment and acceptable-variant rules as the
comparison tool (voxrecte/alignment.py). A reference phoneme is labelled an error when the
transcriber wrote another phoneme (substitution) or none (deletion).

Reduction
---------
Narrow transcriptions mark many details that are accent rather than error: diacritics
(devoicing, dental place, nasalisation, unreleased stops, aspiration) and length marks are
removed before the lookup; a monophthong e is read as EY. A tap (ɾ, DX) written for a
reference R counts as R; for T or D it is the usual flap (rule R3).
What remains is the phoneme the transcriber heard; e.g. Turkish speakers' "tiŋks" for THINGS
gives TH -> T, and "βi" for WE gives W -> V.
"""

import unicodedata

from voxrecte.alignment import ACCEPTED, DELETION, SUBSTITUTION, align
from voxrecte.phonemes import IPA_TO_COMMON, UNKNOWN
from voxrecte.rules import ReferencePhone

# eSpeak-Mandarin entries of IPA_TO_COMMON that would misread a narrow English transcription.
_MANDARIN_ONLY = {"ph", "th", "kh", "ts.h", "tɕh", "iɛ", "iɑ", "iou", "uo", "ua", "uei", "onɡ"}
# Symbols of narrow transcriptions that eSpeak does not use.
_EXTRA = {
    "ʧ": ["CH"], "ʤ": ["JH"], "ɝ": ["ER"], "ɜ": ["ER"], "ʍ": ["W"], "β": ["V"], "ʋ": ["V"], "ɣ": ["G"],
    "χ": ["HH"], "ɦ": ["HH"], "ɨ": ["IH"], "ɘ": ["AH"], "ɵ": ["AH"], "ɞ": ["AH"], "ɤ": ["AH"],
    "ɯ": ["UW"], "ɒ": ["AA"], "ä": ["AA"], "e": ["EY"], "ʀ": ["R"], "ʁ": ["R"], "ɽ": ["R"], "ɺ": ["R"],
    "ʟ": ["L"], "ɬ": ["L"],
}
TABLE = {key: value for key, value in IPA_TO_COMMON.items() if key not in _MANDARIN_ONLY} | _EXTRA
_LONGEST_KEY = max(len(key) for key in TABLE)
_MODIFIERS = set("ːˑ˺ʰʲʷˠˤ˞ʼ̚ˀ'ˈˌ.‿")  # length, release, secondary articulation, stress, linking
_LIGATURES = {"g": "ɡ", "ʦ": "ts", "ʣ": "dz"}


def reduce_transcription_word(word: str) -> str:
    """Drop diacritics and modifier letters: 'spũ̞nsː' -> 'spuns', 'd̪ɪs' -> 'dɪs'."""
    base = "".join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c))
    base = "".join(_LIGATURES.get(c, c) for c in base if c not in _MODIFIERS)
    return unicodedata.normalize("NFC", base)


def transcription_to_common(transcription: str) -> list[str]:
    """Narrow IPA text -> common phonemes, by longest match per word; UNKNOWN for unknown symbols."""
    phonemes = []
    for word in transcription.split():
        text, i = reduce_transcription_word(word), 0
        while i < len(text):
            for length in range(min(_LONGEST_KEY, len(text) - i), 0, -1):
                if text[i:i + length] in TABLE:
                    phonemes += TABLE[text[i:i + length]]
                    i += length
                    break
            else:
                if not text[i].isspace() and text[i] not in "()[]/|,-":
                    phonemes.append(UNKNOWN)
                i += 1
    return phonemes


def transcription_labels(transcription: str, reference: list[ReferencePhone]) -> list[tuple[str, str | None]]:
    """Per reference phoneme: (alignment outcome, transcribed phoneme or None for a deletion).

    Outcomes: match, accepted, substitution, deletion."""
    heard = transcription_to_common(transcription)
    labels: list[tuple[str, str | None]] = [("deletion", None)] * len(reference)
    for pair in align(reference, heard):
        if pair.ref_index is None:
            continue
        written = heard[pair.hyp_index] if pair.hyp_index is not None else None
        tapped_r = pair.kind == SUBSTITUTION and reference[pair.ref_index].phoneme == "R" and written == "DX"
        labels[pair.ref_index] = (ACCEPTED if tapped_r else pair.kind, written)
    return labels


def is_labelled_error(kind: str) -> bool:
    """The transcriber wrote another phoneme or none."""
    return kind in (SUBSTITUTION, DELETION)

"""Turkish speaker study (steps 8-10): recording plan, file names, expert label sheets, votes.

Layout under data/turkish/ (not tracked by git; holds personal data, see docs/kayit_protokolu.md):

    speakers.csv                 pseudonymised speaker metadata (no names)
    session_plan.csv             what every speaker reads, in which order, under which file name
    reading_lists/<speaker>.txt  the sentences to read, one per line, in session order
    recordings/<speaker>/<speaker>_<sentence>.wav
    labels/<expert>.xlsx         one label workbook per expert (make_labeling_sheets.py)

Speaker ids: T01, T02, ... (main study), P01, ... (pilot). Sentence codes: C01-C20 are the core
sentences of step 3 (outputs/sentence_selection.csv, by rank), C21-C25 the backups.

Expert scores per target phoneme follow speechocean762: 2 correct, 1 right sound with a heavy
accent, 0 incorrect or missed. Inserted sounds are written in a separate column.
"""

import csv
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from voxrecte.lexicon import load_lexicon, target_words
from voxrecte.paths import DATA_DIR, OUTPUTS_DIR
from voxrecte.phonemes import strip_stress

CORRECT, ACCENTED, WRONG = 2, 1, 0
SCORES = (CORRECT, ACCENTED, WRONG)
SELECTION_PATH = OUTPUTS_DIR / "sentence_selection.csv"

# IPA shown next to the ARPAbet symbol in the label sheets (General American / RP-neutral where possible).
ARPABET_TO_IPA = {
    "AA": "ɑ", "AE": "æ", "AH": "ʌ / ə", "AO": "ɔ", "AW": "aʊ", "AY": "aɪ", "EH": "ɛ", "ER": "ɜr / ər",
    "EY": "eɪ", "IH": "ɪ", "IY": "i", "OW": "oʊ", "OY": "ɔɪ", "UH": "ʊ", "UW": "u",
    "B": "b", "CH": "tʃ", "D": "d", "DH": "ð", "F": "f", "G": "g", "HH": "h", "JH": "dʒ", "K": "k", "L": "l",
    "M": "m", "N": "n", "NG": "ŋ", "P": "p", "R": "r", "S": "s", "SH": "ʃ", "T": "t", "TH": "θ", "V": "v",
    "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ",
}


def study_dir(data_dir: Path = DATA_DIR) -> Path:
    """Root folder of the Turkish speaker study."""
    return data_dir / "turkish"


def sentence_code(rank: int) -> str:
    """Rank in sentence_selection.csv -> 'C01'."""
    return f"C{rank:02d}"


def recording_name(speaker: str, sentence: str) -> str:
    """('T01', 'C01') -> 'T01_C01.wav'."""
    return f"{speaker}_{sentence}.wav"


def speaker_ids(prefix: str, count: int) -> list[str]:
    """('T', 3) -> ['T01', 'T02', 'T03']."""
    return [f"{prefix}{i:02d}" for i in range(1, count + 1)]


@dataclass(frozen=True)
class Sentence:
    """A selected sentence of step 3."""
    code: str
    text: str
    role: str  # core / backup
    pilot: bool


def load_sentences(path: Path = SELECTION_PATH) -> list[Sentence]:
    """Sentences of outputs/sentence_selection.csv in rank order."""
    with open(path, encoding="utf-8") as f:
        return [Sentence(sentence_code(int(row["rank"])), row["text"], row["role"], bool(row["pilot_rank"]))
                for row in csv.DictReader(f)]


def session_plan(speakers: Sequence[str], sentences: Sequence[Sentence], seed: int = 0) -> list[dict]:
    """Reading order of every speaker: the sentences in a speaker-specific random order, so that
    fatigue and practice effects do not always fall on the same sentences."""
    plan = []
    for index, speaker in enumerate(speakers):
        order = list(sentences)
        random.Random(seed * 1000 + index).shuffle(order)
        plan += [{"speaker": speaker, "order": position, "sentence": s.code, "text": s.text,
                  "file": recording_name(speaker, s.code)} for position, s in enumerate(order, 1)]
    return plan


def target_phonemes(text: str, lexicon: dict | None = None) -> list[dict]:
    """Rows of the label sheet for one sentence: word index, word, phoneme index in the sentence, phoneme."""
    words, _ = target_words(text, lexicon or load_lexicon())
    rows, k = [], 0
    for w, word in enumerate(words):
        for phoneme in strip_stress(word["phones"]):
            rows.append({"word_index": w, "word": word["text"], "phoneme_index": k, "phoneme": phoneme})
            k += 1
    return rows


def label_key(file: str, phoneme_index: int) -> str:
    """Row key of a target phoneme in the label sheets: 'T01_C01.wav#3'."""
    return f"{file}#{phoneme_index}"


def majority_wrong(votes: Sequence[int]) -> bool:
    """Main error definition: more than half of the experts scored the phoneme 0."""
    return 2 * list(votes).count(WRONG) > len(votes)


def fleiss_kappa(ratings: Sequence[Sequence[int]], categories: Sequence[int] = SCORES) -> float:
    """Fleiss' kappa of items rated by the same number of raters (ratings: one list of category values per item)."""
    n_items, n_raters = len(ratings), len(ratings[0])
    if n_items == 0 or n_raters < 2:
        return float("nan")
    counts = [[list(item).count(c) for c in categories] for item in ratings]
    agreement = sum((sum(n * n for n in row) - n_raters) / (n_raters * (n_raters - 1)) for row in counts) / n_items
    shares = [sum(row[j] for row in counts) / (n_items * n_raters) for j in range(len(categories))]
    chance = sum(p * p for p in shares)
    return (agreement - chance) / (1 - chance) if chance < 1 else float("nan")

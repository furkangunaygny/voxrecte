"""Turkish study tools: plan, label workbooks, votes and agreement (voxrecte/study.py, voxrecte/labels.py),
recording checks (scripts/check_recordings.py)."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from voxrecte.evaluation import DetectionScores
from voxrecte.labels import read_workbook, recording_order, write_workbook
from voxrecte.study import (
    Sentence, fleiss_kappa, label_key, majority_wrong, recording_name, session_plan, speaker_ids, target_phonemes,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from check_recordings import check_audio  # noqa: E402

LEXICON = {"NOT": ["N AA1 T"], "HERE": ["HH IH1 R"]}
SENTENCES = [Sentence(f"C0{i}", text, "core", False) for i, text in enumerate(["NOT HERE", "HERE", "NOT"], 1)]


class Plan(unittest.TestCase):
    """Session plan and names."""

    def test_names(self):
        self.assertEqual(speaker_ids("T", 2), ["T01", "T02"])
        self.assertEqual(recording_name("T01", "C07"), "T01_C07.wav")
        self.assertEqual(label_key("T01_C07.wav", 3), "T01_C07.wav#3")

    def test_every_speaker_reads_every_sentence_once(self):
        plan = session_plan(["T01", "T02"], SENTENCES)
        for speaker in ("T01", "T02"):
            own = [row for row in plan if row["speaker"] == speaker]
            self.assertEqual(sorted(row["sentence"] for row in own), ["C01", "C02", "C03"])
            self.assertEqual([row["order"] for row in own], [1, 2, 3])
        self.assertEqual(plan, session_plan(["T01", "T02"], SENTENCES))  # reproducible

    def test_target_phonemes(self):
        rows = target_phonemes("NOT HERE", LEXICON)
        self.assertEqual([(r["word"], r["phoneme"], r["phoneme_index"]) for r in rows],
                         [("NOT", "N", 0), ("NOT", "AA", 1), ("NOT", "T", 2),
                          ("HERE", "HH", 3), ("HERE", "IH", 4), ("HERE", "R", 5)])


class Votes(unittest.TestCase):
    """Error definition and agreement."""

    def test_majority(self):
        self.assertTrue(majority_wrong((0, 0, 2)))
        self.assertFalse(majority_wrong((0, 1, 2)))
        self.assertFalse(majority_wrong((0, 0, 2, 2)))  # a tie is not a majority

    def test_fleiss_kappa(self):
        self.assertAlmostEqual(fleiss_kappa([(2, 2, 2), (0, 0, 0), (1, 1, 1)]), 1.0)
        # Fleiss (1971)-style check: two items, raters split evenly -> below chance
        self.assertLess(fleiss_kappa([(0, 2), (2, 0)], (0, 2)), 0)

    def test_detection_scores_from_decisions(self):
        scores = DetectionScores.from_decisions([True, True, False, False], [True, False, True, False])
        self.assertEqual((scores.true_positives, scores.false_negatives, scores.false_positives,
                          scores.true_negatives), (1, 1, 1, 1))


class Workbook(unittest.TestCase):
    """Label workbooks are written and read back by key."""

    def test_round_trip(self):
        from openpyxl import load_workbook
        recordings = [{"file": "T01_C01.wav", "text": "NOT HERE", "phonemes": target_phonemes("NOT HERE", LEXICON)}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "E1.xlsx"
            write_workbook(path, recordings, lambda f: f"../recordings/T01/{f}")
            book = load_workbook(path)
            sheet = book["Puanlama"]
            self.assertEqual(sheet["B2"].hyperlink.target, "../recordings/T01/T01_C01.wav")
            sheet["G2"], sheet["G3"], sheet["H3"], sheet["G4"] = 2, "0", "ə", 1.0
            book.save(path)
            labels = read_workbook(path)
            self.assertEqual(labels["T01_C01.wav#0"]["score"], 2)
            self.assertEqual(labels["T01_C01.wav#1"], {"score": 0, "insertion": "ə", "note": ""})
            self.assertEqual(labels["T01_C01.wav#2"]["score"], 1)
            self.assertIsNone(labels["T01_C01.wav#5"]["score"])
            sheet["G5"] = 3
            book.save(path)
            with self.assertRaises(ValueError):
                read_workbook(path)

    def test_order_differs_per_expert_but_is_reproducible(self):
        files = [f"T01_C{i:02d}.wav" for i in range(1, 21)]
        self.assertNotEqual(recording_order(files, 1), recording_order(files, 2))
        self.assertEqual(recording_order(files, 1), recording_order(files, 1))
        self.assertEqual(sorted(recording_order(files, 1)), files)


class RecordingCheck(unittest.TestCase):
    """Level, clipping, duration and silence checks on synthetic audio."""

    rate = 16_000

    def speech(self, level=0.3, seconds=2.0, pad=0.5):
        t = np.arange(int(seconds * self.rate)) / self.rate
        tone = level * np.sin(2 * np.pi * 220 * t)
        silence = np.zeros(int(pad * self.rate))
        return np.concatenate([silence, tone, silence]).astype(np.float32)

    def test_good_recording(self):
        problems, measured = check_audio(self.speech(), self.rate)
        self.assertEqual(problems, [])
        self.assertAlmostEqual(measured["duration_s"], 3.0)

    def test_problems(self):
        self.assertIn("too_quiet", check_audio(self.speech(level=0.005), self.rate)[0])
        self.assertIn("clipping", check_audio(np.clip(self.speech(level=2.0), -1, 1), self.rate)[0])
        self.assertIn("no_silence", check_audio(self.speech(pad=0.0), self.rate)[0])
        self.assertIn("duration", check_audio(self.speech(seconds=0.2, pad=0.2), self.rate)[0])
        self.assertIn("sample_rate", check_audio(self.speech(), 8000)[0])


if __name__ == "__main__":
    unittest.main()

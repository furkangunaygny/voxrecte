"""Phone recording import: decoding, cutting at pauses, sentence identification (voxrecte/importing.py)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from voxrecte.importing import SAMPLE_RATE, Match, decode_audio, identify, mismatch, split_on_pauses, write_wav

SENTENCES = {
    "C01": [{"text": "NOT", "phones": ["N", "AA1", "T"]}, {"text": "HERE", "phones": ["HH", "IH1", "R"]}],
    "C02": [{"text": "THINK", "phones": ["TH", "IH1", "NG", "K"]}],
}


def tone(seconds: float, level: float = 0.3) -> np.ndarray:
    """A sine stretch standing in for speech."""
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (level * np.sin(2 * np.pi * 200 * t)).astype(np.float32)


def silence(seconds: float) -> np.ndarray:
    """Quiet stretch with a little noise."""
    return np.random.default_rng(0).normal(0, 1e-4, int(seconds * SAMPLE_RATE)).astype(np.float32)


class Cutting(unittest.TestCase):
    """Long recordings are cut at pauses between sentences, not inside them."""

    def test_three_sentences(self):
        audio = np.concatenate([silence(1), tone(2), silence(1.5), tone(1.5), silence(0.4), tone(1),
                                silence(1.5), tone(2), silence(1)])
        ranges = split_on_pauses(audio, min_pause_s=1.0)
        self.assertEqual(len(ranges), 3)  # the 0.4 s pause stays inside the second sentence
        durations = [(end - start) / SAMPLE_RATE for start, end in ranges]
        self.assertAlmostEqual(durations[1], 1.5 + 0.4 + 1 + 2 * 0.5, delta=0.1)

    def test_short_click_dropped(self):
        audio = np.concatenate([silence(1), tone(0.1), silence(1.5), tone(2), silence(1)])
        self.assertEqual(len(split_on_pauses(audio)), 1)


class Identification(unittest.TestCase):
    """A piece is matched to the sentence the model output fits best."""

    def test_best_sentence(self):
        match = identify(["N", "AA", "T", "HH", "IH", "R"], SENTENCES)
        self.assertEqual((match.sentence, match.mismatch, match.runner_up), ("C01", 0.0, "C02"))
        self.assertTrue(match.confident)

    def test_other_sentence_is_not_plausible(self):
        self.assertFalse(Match("C01", 0.72, "C02", 0.80).plausible)  # nothing stands out
        self.assertTrue(identify(["T", "IH", "NG", "K"], SENTENCES).plausible)

    def test_accented_reading_still_matches(self):
        match = identify(["T", "IH", "NG", "K"], SENTENCES)  # TH -> T
        self.assertEqual(match.sentence, "C02")
        self.assertAlmostEqual(mismatch(["T", "IH", "NG", "K"], SENTENCES["C02"]), 0.25)


class Decoding(unittest.TestCase):
    """WAV at another rate and compressed phone formats are read as 16 kHz mono."""

    def test_wav_round_trip_and_resampling(self):
        import soundfile as sf
        with tempfile.TemporaryDirectory() as tmp:
            stereo = np.stack([tone(1), tone(1)], axis=1)
            sf.write(Path(tmp) / "a.wav", np.repeat(stereo, 3, axis=0), 48_000)
            self.assertEqual(len(decode_audio(Path(tmp) / "a.wav")), SAMPLE_RATE)
            write_wav(Path(tmp) / "b.wav", tone(1))
            info = sf.info(Path(tmp) / "b.wav")
            self.assertEqual((info.samplerate, info.channels, info.subtype), (SAMPLE_RATE, 1, "PCM_16"))

    def test_m4a(self):
        import av
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "phone.m4a"
            samples = np.tile(tone(1), 3)  # 1 s at 48 kHz
            with av.open(str(path), "w") as container:
                stream = container.add_stream("aac", rate=48_000)
                stream.layout = "mono"
                frame = av.AudioFrame.from_ndarray(samples.reshape(1, -1), format="flt", layout="mono")
                frame.rate = 48_000
                for packet in list(stream.encode(frame)) + list(stream.encode(None)):
                    container.mux(packet)
            audio = decode_audio(path)
            self.assertAlmostEqual(len(audio) / SAMPLE_RATE, 1.0, delta=0.1)


if __name__ == "__main__":
    unittest.main()

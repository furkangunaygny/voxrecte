"""Bringing phone recordings into the study layout (scripts/import_recordings.py).

Phones save compressed audio (m4a/AAC, 3gp/AMR, mp3, ogg/opus) at 44.1 or 48 kHz. Every
recording is decoded, mixed to mono, resampled to 16 kHz and stored as 16-bit WAV.

A file may hold one sentence or a whole session. Long files are cut at pauses; each piece is
then identified by the sentence it matches best: the model's phoneme output is aligned with
every planned sentence and the one with the fewest differences per reference phoneme wins.
That makes the import independent of the reading order and of the phone's file names, and it
finds retakes (the same sentence twice: the later take is kept, as the protocol asks).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from voxrecte.alignment import ERROR_KINDS, align
from voxrecte.rules import build_reference

SAMPLE_RATE = 16_000
FRAME_S = 0.02
MIN_GAP = 0.13
AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".3gp", ".amr", ".ogg", ".opus", ".wma", ".caf", ".mp4"}


def decode_audio(path: Path) -> np.ndarray:
    """Any phone audio file -> mono float32 at 16 kHz."""
    import soundfile as sf
    try:
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
    except (RuntimeError, sf.LibsndfileError):
        return _decode_with_ffmpeg(path)
    if rate != SAMPLE_RATE:
        import librosa
        audio = librosa.resample(audio, orig_sr=rate, target_sr=SAMPLE_RATE)
    return np.ascontiguousarray(audio, dtype=np.float32)


def _decode_with_ffmpeg(path: Path) -> np.ndarray:
    """Compressed formats libsndfile cannot read (m4a, 3gp, ...), via PyAV's bundled FFmpeg."""
    import av
    chunks = []
    with av.open(str(path)) as container:
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
        for frame in container.decode(audio=0):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):  # flush
            chunks.append(out.to_ndarray().reshape(-1))
    return np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, dtype=np.float32)


def write_wav(path: Path, audio: np.ndarray) -> None:
    """16 kHz mono 16-bit PCM WAV."""
    import soundfile as sf
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.clip(audio, -1, 1), SAMPLE_RATE, subtype="PCM_16")


def split_on_pauses(audio: np.ndarray, min_pause_s: float = 1.0, min_segment_s: float = 0.6,
                    padding_s: float = 0.5) -> list[tuple[int, int]]:
    """(start, end) sample ranges of the speech stretches separated by pauses of at least min_pause_s.

    A frame is a pause when it is more than 30 dB below the speech level (95th percentile of
    20 ms frame energies). Every stretch keeps up to padding_s of the surrounding pause."""
    size = int(FRAME_S * SAMPLE_RATE)
    n_frames = len(audio) // size
    if n_frames == 0:
        return []
    frames = audio[: n_frames * size].reshape(n_frames, size)
    levels = 20 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-10)
    loud = levels > np.percentile(levels, 95) - 30

    stretches, start, quiet_run = [], None, 0
    for i, is_loud in enumerate(loud):
        if is_loud:
            if start is None:
                start = i
            quiet_run = 0
        elif start is not None:
            quiet_run += 1
            if quiet_run * FRAME_S >= min_pause_s:
                stretches.append((start, i - quiet_run + 1))
                start, quiet_run = None, 0
    if start is not None:
        stretches.append((start, n_frames - quiet_run))

    pad = int(padding_s / FRAME_S)
    ranges = []
    for first, last in stretches:
        if (last - first) * FRAME_S < min_segment_s:
            continue  # a click or a cough, not a sentence
        ranges.append((max(0, first - pad) * size, min(n_frames, last + pad) * size))
    return ranges


def mismatch(heard: Sequence[str], words: list[dict]) -> float:
    """Differences between model phonemes and a sentence's reference, per reference phoneme
    (rule-covered differences do not count)."""
    reference = build_reference(words)
    errors = sum(pair.kind in ERROR_KINDS for pair in align(reference, heard))
    return errors / len(reference)


@dataclass(frozen=True)
class Match:
    """The sentence a piece of audio was identified as."""
    sentence: str  # sentence code, e.g. C07
    mismatch: float  # differences per reference phoneme for that sentence
    runner_up: str | None  # second-best sentence
    runner_up_mismatch: float | None

    @property
    def confident(self) -> bool:
        """Clear match: few differences and clearly better than the second-best sentence."""
        return self.mismatch <= 0.6 and self.gap >= 0.2

    @property
    def plausible(self) -> bool:
        """False when the audio is most likely none of the planned sentences: no sentence stands out.
        On the first 100 phone recordings, the gap was >= 0.16 for planned and <= 0.11 for other sentences."""
        return self.gap >= MIN_GAP

    @property
    def gap(self) -> float:
        """How much better the best sentence fits than the second best."""
        return (1.0 if self.runner_up_mismatch is None else self.runner_up_mismatch) - self.mismatch


def identify(heard: Sequence[str], sentences: dict[str, list[dict]]) -> Match:
    """Best-matching sentence (code -> word entries) for the model phonemes `heard`."""
    ranked = sorted((mismatch(heard, words), code) for code, words in sentences.items())
    best, second = ranked[0], ranked[1] if len(ranked) > 1 else (None, None)
    return Match(best[1], best[0], second[1], second[0])

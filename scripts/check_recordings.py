"""Step 8: check the Turkish study recordings against the session plan.

For every planned recording (data/turkish/session_plan.csv) the file under
data/turkish/recordings/<speaker>/ is checked:

  missing        planned file not found
  unreadable     the audio cannot be read
  sample_rate    below 16 kHz (the model needs 16 kHz; higher rates are resampled)
  duration       shorter than 1 s or longer than 15 s (a sentence takes about 2-6 s)
  clipping       more than 0.1 % of the samples at full scale (recording level too high)
  too_quiet      speech level (95th percentile of 20 ms frame energies) below -35 dBFS
  no_silence     less than 0.2 s of quiet audio before or after the speech (cut too tightly)
  not_aligned    with --model: the target sentence cannot be aligned to the recording (wrong
                 sentence, long noise, or an empty file)

Files in the recordings folder that are not in the plan are listed as "unplanned".

Output: data/turkish/recording_check.csv (one row per planned recording, problems separated by ";")
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from voxrecte.files import write_dict_csv
from voxrecte.paths import DATA_DIR
from voxrecte.study import study_dir

MIN_SAMPLE_RATE = 16_000
MIN_DURATION_S, MAX_DURATION_S = 1.0, 15.0
CLIP_LEVEL, MAX_CLIPPED_SHARE = 0.999, 0.001
MIN_SPEECH_DBFS = -35.0
MIN_EDGE_SILENCE_S = 0.2
FRAME_S = 0.02


def frame_levels(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """RMS level of consecutive 20 ms frames in dBFS."""
    size = max(1, int(FRAME_S * sample_rate))
    frames = audio[: len(audio) // size * size].reshape(-1, size)
    return 20 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-10)


def check_audio(audio: np.ndarray, sample_rate: int) -> tuple[list[str], dict]:
    """Problems of one recording (mono float samples in [-1, 1]) and its measurements."""
    problems = []
    duration = len(audio) / sample_rate
    levels = frame_levels(audio, sample_rate) if len(audio) else np.array([-200.0])
    speech_level = float(np.percentile(levels, 95))
    quiet = levels < speech_level - 25  # frames well below the speech level
    loud = np.nonzero(~quiet)[0]
    lead = loud[0] * FRAME_S if len(loud) else 0.0
    trail = (len(levels) - 1 - loud[-1]) * FRAME_S if len(loud) else 0.0
    clipped = float(np.mean(np.abs(audio) >= CLIP_LEVEL)) if len(audio) else 0.0
    if sample_rate < MIN_SAMPLE_RATE:
        problems.append("sample_rate")
    if not MIN_DURATION_S <= duration <= MAX_DURATION_S:
        problems.append("duration")
    if clipped > MAX_CLIPPED_SHARE:
        problems.append("clipping")
    if speech_level < MIN_SPEECH_DBFS:
        problems.append("too_quiet")
    if min(lead, trail) < MIN_EDGE_SILENCE_S:
        problems.append("no_silence")
    return problems, {"duration_s": round(duration, 2), "sample_rate": sample_rate,
                      "speech_dbfs": round(speech_level, 1), "clipped_share": round(clipped, 5),
                      "lead_silence_s": round(lead, 2), "trail_silence_s": round(trail, 2)}


def main():
    """Check every planned recording and write recording_check.csv."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--model", action="store_true", help="also check that the sentence aligns (slower)")
    parser.add_argument("--cpu", action="store_true", help="force CPU even if CUDA is available")
    args = parser.parse_args()

    import soundfile as sf

    root = study_dir(args.data_dir)
    with open(root / "session_plan.csv", encoding="utf-8") as f:
        plan = list(csv.DictReader(f))
    recordings = root / "recordings"
    aligner = None
    if args.model:
        from voxrecte.assessment import Assessor  # imported late: loading torch is slow
        from voxrecte.classifier import ErrorClassifier
        from voxrecte.lexicon import load_lexicon, target_words
        from voxrecte.recognizer import PhonemeRecognizer, load_audio
        aligner = Assessor(PhonemeRecognizer(cpu=args.cpu), ErrorClassifier.load())
        lexicon = load_lexicon()

    rows, planned = [], set()
    for entry in plan:
        path = recordings / entry["speaker"] / entry["file"]
        planned.add(path.resolve())
        row = {"speaker": entry["speaker"], "sentence": entry["sentence"], "file": entry["file"], "problems": ""}
        if not path.exists():
            rows.append({**row, "problems": "missing"})
            continue
        try:
            audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
        except RuntimeError:
            rows.append({**row, "problems": "unreadable"})
            continue
        problems, measured = check_audio(audio.mean(axis=1), sample_rate)
        if aligner is not None:
            words, variants = target_words(entry["text"], lexicon)
            if aligner.assess(load_audio(path), words, variants).error_probabilities is None:
                problems.append("not_aligned")
        rows.append({**row, **measured, "problems": ";".join(problems)})

    unplanned = sorted(str(p.relative_to(recordings)) for p in recordings.rglob("*")
                       if p.is_file() and p.resolve() not in planned)
    write_dict_csv(root / "recording_check.csv", [{**dict.fromkeys(
        ["speaker", "sentence", "file", "duration_s", "sample_rate", "speech_dbfs", "clipped_share",
         "lead_silence_s", "trail_silence_s", "problems"], ""), **r} for r in rows])

    counts = {}
    for row in rows:
        for problem in filter(None, row["problems"].split(";")):
            counts[problem] = counts.get(problem, 0) + 1
    ok = sum(not row["problems"] for row in rows)
    print(f"{ok}/{len(rows)} planned recordings without problems; problems: {counts or 'none'}")
    if unplanned:
        print(f"unplanned files ({len(unplanned)}): {', '.join(unplanned[:10])}{' ...' if len(unplanned) > 10 else ''}")
    print(f"wrote {root / 'recording_check.csv'}")


if __name__ == "__main__":
    main()

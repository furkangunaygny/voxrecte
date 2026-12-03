"""Step 8: import a speaker's phone recordings into data/turkish/recordings/.

    python scripts/import_recordings.py "D:/telefon/ayse" --speaker T01 --dry-run
    python scripts/import_recordings.py "D:/telefon/ayse" --speaker T01
    python scripts/import_recordings.py "D:/telefon/oturum.m4a" --speaker T02

The source is one audio file or a folder of audio files (m4a, 3gp, mp3, wav, ...; voxrecte/importing.py).
Files longer than --long-s are taken to hold several sentences and are cut at pauses of at
least --min-pause-s seconds. Every piece is run through the phoneme model and identified as
the speaker's planned sentence it matches best, so neither the reading order nor the phone's
file names matter. Adjacent pieces of the same sentence (a pause inside a sentence) are joined.
If a sentence occurs more than once, the last take is kept.

Each piece is written as 16 kHz mono WAV under the planned file name (e.g. T01_C07.wav).
Existing files are not overwritten without --overwrite. Every decision is listed in
data/turkish/import_log.csv; pieces marked "check" (unclear match) and planned sentences that
were not found should be listened to before labelling. Pieces that fit
no planned sentence ("no match, skipped") are never written. Run check_recordings.py afterwards.
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from voxrecte.importing import AUDIO_SUFFIXES, SAMPLE_RATE, Match, decode_audio, identify, split_on_pauses, write_wav
from voxrecte.lexicon import load_lexicon, target_words
from voxrecte.paths import DATA_DIR
from voxrecte.phonemes import ipa_to_common
from voxrecte.study import study_dir

LOG_FIELDS = ["speaker", "source", "start_s", "end_s", "sentence", "mismatch", "runner_up", "runner_up_mismatch",
              "status", "file"]


@dataclass
class Piece:
    """A stretch of audio from one source file and the sentence it was identified as."""
    source: str
    start: int
    end: int
    whole: np.ndarray  # the decoded source file
    match: Match | None = None

    @property
    def audio(self) -> np.ndarray:
        """The piece's samples."""
        return self.whole[self.start:self.end]


def source_files(source: Path) -> list[Path]:
    """Audio files of a file or folder argument, sorted by name."""
    if source.is_file():
        return [source]
    return sorted(p for p in source.iterdir() if p.suffix.lower() in AUDIO_SUFFIXES)


def pieces_of(path: Path, long_s: float, min_pause_s: float) -> list[Piece]:
    """One piece per sentence-length file; a long file is cut at pauses."""
    audio = decode_audio(path)
    if len(audio) / SAMPLE_RATE <= long_s:
        return [Piece(path.name, 0, len(audio), audio)]
    return [Piece(path.name, start, end, audio) for start, end in split_on_pauses(audio, min_pause_s)]


def join_split_sentences(pieces: list[Piece], recognizer, sentences: dict) -> list[Piece]:
    """Join neighbouring pieces of one source file (a long pause inside a sentence) when they were
    identified as the same sentence or one of them is unclear, and the joined audio matches better."""
    joined = pieces[:1]
    for piece in pieces[1:]:
        last = joined[-1]
        related = piece.match.sentence == last.match.sentence or not (piece.match.confident and last.match.confident)
        if piece.source == last.source and related:
            merged = Piece(last.source, last.start, piece.end, last.whole)
            merged.match = identify(ipa_to_common(recognizer.transcribe(merged.audio)), sentences)
            if merged.match.mismatch < min(last.match.mismatch, piece.match.mismatch):
                joined[-1] = merged
                continue
        joined.append(piece)
    return joined


def main():
    """Decode, cut, identify and write the speaker's recordings; log every decision."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="audio file or folder of the speaker's recordings")
    parser.add_argument("--speaker", required=True, help="speaker id of the session plan, e.g. T01 or P01")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--long-s", type=float, default=15.0, help="files longer than this are cut at pauses")
    parser.add_argument("--min-pause-s", type=float, default=1.0, help="shortest pause between two sentences")
    parser.add_argument("--dry-run", action="store_true", help="only identify and log, write no audio")
    parser.add_argument("--overwrite", action="store_true", help="replace existing recordings")
    parser.add_argument("--cpu", action="store_true", help="force CPU even if CUDA is available")
    args = parser.parse_args()

    root = study_dir(args.data_dir)
    with open(root / "session_plan.csv", encoding="utf-8") as f:
        plan = {row["sentence"]: row for row in csv.DictReader(f) if row["speaker"] == args.speaker}
    if not plan:
        raise SystemExit(f"{args.speaker} is not in {root / 'session_plan.csv'}; run plan_recordings.py first")
    lexicon = load_lexicon()
    sentences = {code: target_words(row["text"], lexicon)[0] for code, row in plan.items()}

    from voxrecte.recognizer import PhonemeRecognizer  # imported late: loading torch is slow
    recognizer = PhonemeRecognizer(cpu=args.cpu)
    pieces = []
    for path in source_files(args.source):
        for piece in pieces_of(path, args.long_s, args.min_pause_s):
            piece.match = identify(ipa_to_common(recognizer.transcribe(piece.audio)), sentences)
            pieces.append(piece)
    pieces = join_split_sentences(pieces, recognizer, sentences)

    last_take = {piece.match.sentence: i for i, piece in enumerate(pieces)
                 if piece.match.plausible}  # later takes win
    out_dir = root / "recordings" / args.speaker
    log = []
    for i, piece in enumerate(pieces):
        file = plan[piece.match.sentence]["file"]
        target = out_dir / file
        if not piece.match.plausible:
            status, file = "no match, skipped", ""
        elif last_take[piece.match.sentence] != i:
            status = "earlier take, skipped"
        elif target.exists() and not args.overwrite:
            status = "exists, kept"
        else:
            status = "ok" if piece.match.confident else "check"
            if not args.dry_run:
                write_wav(target, piece.audio)
        log.append({"speaker": args.speaker, "source": piece.source, "start_s": round(piece.start / SAMPLE_RATE, 2),
                    "end_s": round(piece.end / SAMPLE_RATE, 2), "sentence": piece.match.sentence,
                    "mismatch": round(piece.match.mismatch, 3), "runner_up": piece.match.runner_up,
                    "runner_up_mismatch": (round(piece.match.runner_up_mismatch, 3)
                                           if piece.match.runner_up_mismatch is not None else ""),
                    "status": status, "file": file})
    missing = sorted(set(plan) - set(last_take))
    for code in missing:
        log.append({**dict.fromkeys(LOG_FIELDS, ""), "speaker": args.speaker, "sentence": code,
                    "status": "not found", "file": plan[code]["file"]})

    log_path = root / "import_log.csv"
    new_file = not log_path.exists()
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerows(log)

    for entry in log:
        print(f"{entry['source'] or '-':<28} {entry['start_s']!s:>7}-{entry['end_s']!s:<7} {entry['sentence']:<4} "
              f"{entry['mismatch']!s:<6} {entry['status']}")
    counts = {}
    for entry in log:
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
    print(f"{args.speaker}: {counts}{' (dry run, nothing written)' if args.dry_run else ''}; log: {log_path}")


if __name__ == "__main__":
    main()

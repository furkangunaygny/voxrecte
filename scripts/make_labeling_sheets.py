"""Step 9: label workbooks for the experts of the Turkish speaker study.

One workbook per expert (E1, E2, ...) with every recorded file of the session plan: one row per
target phoneme, a link to the audio, a 0/1/2 score column and an "inserted sound" column
(voxrecte/labels.py; scoring rules in docs/etiketleme_kilavuzu.md). The recording order is
shuffled per expert. Only recordings that exist are included; with --speakers, only those
speakers (e.g. the pilot: --speakers P01 P02 P03).

Output: data/turkish/labels/<expert>.xlsx (an existing workbook is never overwritten, because it
may already contain scores; use --suffix to make a new round, e.g. E1_pilot.xlsx)
"""

import argparse
import csv
from pathlib import Path

from voxrecte.labels import recording_order, write_workbook
from voxrecte.lexicon import load_lexicon
from voxrecte.paths import DATA_DIR
from voxrecte.study import study_dir, target_phonemes


def main():
    """Write one label workbook per expert."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--experts", type=int, default=3)
    parser.add_argument("--speakers", nargs="*", help="only these speaker ids")
    parser.add_argument("--suffix", default="", help="added to the workbook names, e.g. _pilot")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    root = study_dir(args.data_dir)
    with open(root / "session_plan.csv", encoding="utf-8") as f:
        plan = [row for row in csv.DictReader(f) if not args.speakers or row["speaker"] in args.speakers]
    lexicon = load_lexicon()
    recordings, missing = {}, []
    for row in plan:
        if (root / "recordings" / row["speaker"] / row["file"]).exists():
            recordings[row["file"]] = {"file": row["file"], "speaker": row["speaker"], "text": row["text"],
                                       "phonemes": target_phonemes(row["text"], lexicon)}
        else:
            missing.append(row["file"])
    if missing:
        print(f"{len(missing)} planned recordings not found, left out (e.g. {', '.join(missing[:5])})")
    if not recordings:
        raise SystemExit("no recordings found")

    def link(file):
        return f"../recordings/{recordings[file]['speaker']}/{file}"

    (root / "labels").mkdir(parents=True, exist_ok=True)
    for index in range(1, args.experts + 1):
        path = root / "labels" / f"E{index}{args.suffix}.xlsx"
        if path.exists():
            print(f"kept existing {path} (may contain scores)")
            continue
        order = recording_order(sorted(recordings), index, args.seed)
        write_workbook(path, [recordings[file] for file in order], link)
        print(f"wrote {path}: {len(order)} recordings, {sum(len(recordings[f]['phonemes']) for f in order)} phonemes")


if __name__ == "__main__":
    main()

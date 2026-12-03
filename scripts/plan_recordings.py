"""Step 8: recording plan of the Turkish speaker study.

Pilot: --pilot-speakers speakers (P01, ...) read the pilot sentences of step 3.
Main study: --speakers speakers (T01, ...) read the 20 core sentences; backups (C21-C25) are only
used if a core sentence has to be replaced. Every speaker gets their own random reading order
(voxrecte/study.py), so fatigue and practice effects do not always fall on the same sentences.

Outputs under data/turkish/ (not tracked by git; existing files are not overwritten):
  session_plan.csv              speaker, order, sentence code, text, file name
  reading_lists/<speaker>.txt   the sentences to read, numbered, in session order
  speakers.csv                  empty metadata sheet to fill in (pseudonymised ids only, no names)
"""

import argparse
from pathlib import Path

from voxrecte.files import write_csv, write_dict_csv
from voxrecte.paths import DATA_DIR
from voxrecte.study import load_sentences, session_plan, speaker_ids, study_dir

SPEAKER_FIELDS = ["speaker", "group", "age", "gender", "english_level_cefr", "english_onset_age",
                  "years_of_english_study", "months_abroad", "other_languages", "hometown_region",
                  "consent_form_signed", "recording_date", "recorded_by", "microphone", "room", "notes"]


QUESTION_STARTS = {"DO", "DOES", "DID", "ARE", "IS", "CAN", "COULD", "WILL", "WOULD", "WHAT", "WHERE", "WHO", "HOW"}


def reading_text(text: str) -> str:
    """'I JUST WANT TO SEE HER' -> 'I just want to see her.' (sentence case, the pronoun I kept)."""
    words = ["I" + w[1:].lower() if w == "I" or w.startswith("I'") else w.lower() for w in text.split()]
    words[0] = words[0][0].upper() + words[0][1:]
    return " ".join(words) + ("?" if text.split()[0] in QUESTION_STARTS else ".")


def write_new(path: Path, write) -> None:
    """Write a file only if it does not exist yet."""
    if path.exists():
        print(f"kept existing {path}")
        return
    write(path)
    print(f"wrote {path}")


def main():
    """Write the session plan, the reading lists and the speaker sheet."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--speakers", type=int, default=30)
    parser.add_argument("--pilot-speakers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    sentences = load_sentences()
    core = [s for s in sentences if s.role == "core"]
    pilot = [s for s in core if s.pilot]
    plan = (session_plan(speaker_ids("P", args.pilot_speakers), pilot, args.seed)
            + session_plan(speaker_ids("T", args.speakers), core, args.seed))

    root = study_dir(args.data_dir)
    (root / "reading_lists").mkdir(parents=True, exist_ok=True)
    (root / "recordings").mkdir(exist_ok=True)
    (root / "labels").mkdir(exist_ok=True)
    write_new(root / "session_plan.csv", lambda path: write_dict_csv(path, plan))
    speakers = list(dict.fromkeys(row["speaker"] for row in plan))
    write_new(root / "speakers.csv", lambda path: write_csv(
        path, SPEAKER_FIELDS, [[s, "pilot" if s.startswith("P") else "main"] + [""] * (len(SPEAKER_FIELDS) - 2)
                               for s in speakers]))
    for speaker in speakers:
        lines = [f"{row['order']:2d}. {reading_text(row['text'])}" for row in plan if row["speaker"] == speaker]
        write_new(root / "reading_lists" / f"{speaker}.txt",
                  lambda path: path.write_text(f"Konuşmacı {speaker}\n\n" + "\n".join(lines) + "\n", encoding="utf-8"))
    print(f"{len(speakers)} speakers, {len(plan)} recordings planned")


if __name__ == "__main__":
    main()

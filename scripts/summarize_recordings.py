"""Step 8: run the system on the imported Turkish recordings, before any expert labels exist.

Shows how often each detector flags a phoneme and which sounds differ most from the target.
There is no reference yet, so this says nothing about accuracy (see evaluate_turkish_recordings.py).

    python scripts/summarize_recordings.py --speakers P01 P02 P03 --suffix _pilot

Outputs: outputs/turkish_recordings<suffix>_summary.json     flag counts and rates, all speakers together
         outputs/turkish_recordings<suffix>_phonemes.csv     per target phoneme: count, flagged, most common other sound
         data/turkish/recordings<suffix>_detail.csv          one row per recording and phoneme (not tracked by git)
"""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from voxrecte.alignment import align
from voxrecte.classifier import TARGETS, ErrorClassifier, model_file
from voxrecte.evaluation import FLAGGED_KINDS
from voxrecte.files import write_dict_csv, write_json
from voxrecte.lexicon import load_lexicon, target_words
from voxrecte.paths import DATA_DIR, OUTPUTS_DIR, models_dir
from voxrecte.phonemes import ipa_to_common
from voxrecte.study import study_dir


def recording_rows(entry: dict, assessor, classifiers: dict, lexicon: dict, audio) -> list[dict]:
    """One row per target phoneme of a recording."""
    words, variants = target_words(entry["text"], lexicon)
    result = assessor.assess(audio, words, variants)
    heard = ipa_to_common(result.ipa)
    aligned = {p.ref_index: heard[p.hyp_index] for p in align(result.reference, heard)
               if p.ref_index is not None and p.hyp_index is not None}
    lengths = [len(w["phones"]) for w in words]
    flags = {"step5_comparison": [s in FLAGGED_KINDS for s in result.systems]}
    for target, classifier in classifiers.items():
        probabilities = classifier.error_probabilities(result.class_scores, result.reference, lengths, result.systems)
        for name, cut in classifier.thresholds.items():
            # as in the evaluation: a failed alignment falls back to the step 5 decision
            flags[f"classifier_{target}_{name}"] = (flags["step5_comparison"] if probabilities is None
                                                    else [bool(p >= cut) for p in probabilities])
    return [{"speaker": entry["speaker"], "sentence": entry["sentence"], "word": words[ref.word_index]["text"],
             "phoneme": ref.phoneme, "heard": aligned.get(k, ""), "system": result.systems[k],
             **{name: int(decisions[k]) for name, decisions in flags.items()}}
            for k, ref in enumerate(result.reference)]


def phoneme_table(rows: list[dict]) -> list[dict]:
    """Per target phoneme: how often it was flagged by step 5 and what was heard instead."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["phoneme"]].append(row)
    table = []
    for phoneme, group in groups.items():
        flagged = [r for r in group if r["step5_comparison"]]
        common = Counter(r["heard"] or "(silme)" for r in flagged).most_common(1)
        table.append({"phoneme": phoneme, "count": len(group), "flagged": len(flagged),
                      "flag_rate": round(len(flagged) / len(group), 3),
                      "most_common_heard": common[0][0] if common else "",
                      "most_common_count": common[0][1] if common else 0})
    return sorted(table, key=lambda t: (-t["flagged"], t["phoneme"]))


def main():
    """Run every detector on the planned recordings that exist and write the summaries."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--speakers", nargs="*", help="only these speaker ids")
    parser.add_argument("--suffix", default="", help="added to the output names, e.g. _pilot")
    parser.add_argument("--cpu", action="store_true", help="force CPU even if CUDA is available")
    args = parser.parse_args()

    root = study_dir(args.data_dir)
    with open(root / "session_plan.csv", encoding="utf-8") as f:
        plan = [r for r in csv.DictReader(f) if not args.speakers or r["speaker"] in args.speakers]
    present = [r for r in plan if (root / "recordings" / r["speaker"] / r["file"]).exists()]
    if not present:
        raise SystemExit("no planned recordings found; run import_recordings.py first")

    from voxrecte.assessment import Assessor  # imported late: loading torch is slow
    from voxrecte.recognizer import PhonemeRecognizer, load_audio
    classifiers = {t: ErrorClassifier.load(models_dir(args.data_dir) / model_file(t)) for t in TARGETS
                   if (models_dir(args.data_dir) / model_file(t)).exists()}
    assessor, lexicon = Assessor(PhonemeRecognizer(cpu=args.cpu)), load_lexicon()
    rows = [row for entry in present for row in recording_rows(
        entry, assessor, classifiers, lexicon, load_audio(root / "recordings" / entry["speaker"] / entry["file"]))]

    detectors = [k for k in rows[0] if k == "step5_comparison" or k.startswith("classifier_")]
    differences = Counter((r["phoneme"], r["heard"] or "(silme)") for r in rows if r["step5_comparison"])
    summary = {
        "note": "no expert labels yet: flag rates, not accuracy",
        "speakers": len({r["speaker"] for r in present}), "recordings": len(present), "planned": len(plan),
        "phonemes": len(rows),
        "flagged": {d: {"count": sum(r[d] for r in rows), "rate": round(sum(r[d] for r in rows) / len(rows), 4)}
                    for d in detectors},
        "most_common_differences": [{"target": t, "heard": h, "count": n}
                                    for (t, h), n in differences.most_common(10)],
    }
    write_json(OUTPUTS_DIR / f"turkish_recordings{args.suffix}_summary.json", summary)
    write_dict_csv(OUTPUTS_DIR / f"turkish_recordings{args.suffix}_phonemes.csv", phoneme_table(rows))
    write_dict_csv(root / f"recordings{args.suffix}_detail.csv", rows)
    print(f"{summary['recordings']}/{summary['planned']} recordings, {summary['phonemes']} phonemes")
    for name, value in summary["flagged"].items():
        print(f"  {name}: {value['count']} ({value['rate']:.1%})")
    print(summary["most_common_differences"])


if __name__ == "__main__":
    main()

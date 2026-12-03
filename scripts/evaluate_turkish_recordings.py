"""Step 10: the system against the Turkish experts' labels (precision, recall, F1).

Inputs under data/turkish/: session_plan.csv, recordings/, labels/E*.xlsx (filled workbooks of
make_labeling_sheets.py; --suffix selects a round, e.g. _pilot).

1. Expert labels: a recording is used when every expert scored every target phoneme and no
   expert left a note on it (notes mark broken or wrongly read recordings; they are listed).
   Agreement between the experts: Fleiss' kappa on the 0/1/2 scores and on "scored 0 or not".
2. Error definitions, with n experts (as in step 6):
     majority_wrong         more than half of the experts scored 0 (main definition)
     majority_not_correct   more than half scored 0 or 1
     any_wrong              at least one expert scored 0
3. Detectors on the same phonemes: the step 5 comparison and every speechocean762 error classifier
   at its thresholds. The classifier adapted to these labels (train_turkish_classifier.py) is
   not measured here, because it was trained on them; its scores are the out-of-fold results
   in outputs/turkish_classifier_metrics.json. Human reference: each expert against the majority of the other experts
   (ties left out), and the system against the same reference.

Outputs: outputs/turkish_evaluation_metrics.json   agreement, detection scores, human reference
         outputs/turkish_evaluation_phonemes.csv   per target phoneme: error rate, flag rates, recall
         data/turkish/evaluation_detail.csv        one row per recording and phoneme (not tracked by git)
"""

import argparse
import csv
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np

from voxrecte.classifier import TARGETS, ErrorClassifier, model_file
from voxrecte.evaluation import FLAGGED_KINDS, DetectionScores
from voxrecte.files import write_dict_csv, write_json
from voxrecte.labels import read_workbook
from voxrecte.lexicon import load_lexicon, target_words
from voxrecte.paths import DATA_DIR, OUTPUTS_DIR, models_dir
from voxrecte.phonemes import VOWELS
from voxrecte.study import CORRECT, WRONG, fleiss_kappa, label_key, majority_wrong, study_dir

DEFINITIONS: dict[str, tuple[str, Callable[[tuple[int, ...]], bool]]] = {
    "majority_wrong": ("more than half of the experts scored 0 (main definition)", majority_wrong),
    "majority_not_correct": ("more than half of the experts scored 0 or 1",
                             lambda v: 2 * (len(v) - v.count(CORRECT)) > len(v)),
    "any_wrong": ("at least one expert scored 0", lambda v: WRONG in v),
}


def expert_labels(root: Path, suffix: str, plan: list[dict]) -> tuple[list[str], dict, dict]:
    """Expert ids, votes per (file, phoneme index) for complete recordings, and excluded files with the reason."""
    paths = sorted(p for p in (root / "labels").glob(f"E*{suffix}.xlsx")
                   if p.stem[1:len(p.stem) - len(suffix)].isdigit())
    if len(paths) < 2:
        raise SystemExit(f"need at least two filled workbooks labels/E*{suffix}.xlsx, found {len(paths)}")
    experts = [p.stem for p in paths]
    workbooks = [read_workbook(p) for p in paths]
    lexicon = load_lexicon()
    votes, excluded = {}, {}
    for entry in plan:
        n_phonemes = sum(len(w["phones"]) for w in target_words(entry["text"], lexicon)[0])
        keys = [label_key(entry["file"], k) for k in range(n_phonemes)]
        if not all(keys[0] in book for book in workbooks):
            continue  # not in this labelling round
        notes = [book[keys[0]]["note"] for book in workbooks if book[keys[0]]["note"]]
        scores = [[book[key]["score"] if key in book else None for book in workbooks] for key in keys]
        if notes:
            excluded[entry["file"]] = "note: " + " | ".join(notes)
        elif any(s is None for phone in scores for s in phone):
            excluded[entry["file"]] = "incomplete scores"
        else:
            votes[entry["file"]] = [tuple(phone) for phone in scores]
    return experts, votes, excluded


def load_classifiers(data_dir: Path) -> dict[str, ErrorClassifier]:
    """Every trained classifier (target -> classifier)."""
    return {t: ErrorClassifier.load(models_dir(data_dir) / model_file(t)) for t in TARGETS
            if (models_dir(data_dir) / model_file(t)).exists()}


def detail_rows(root: Path, plan: list[dict], votes: dict, classifiers: dict, cpu: bool) -> list[dict]:
    """Run the system on every labelled recording; one row per target phoneme."""
    from voxrecte.assessment import Assessor  # imported late: loading torch is slow
    from voxrecte.recognizer import PhonemeRecognizer, load_audio

    assessor, lexicon, rows = Assessor(PhonemeRecognizer(cpu=cpu)), load_lexicon(), []
    for entry in plan:
        if entry["file"] not in votes:
            continue
        words, variants = target_words(entry["text"], lexicon)
        assessment = assessor.assess(load_audio(root / "recordings" / entry["speaker"] / entry["file"]),
                                     words, variants)
        lengths = [len(w["phones"]) for w in words]
        probabilities = {t: c.error_probabilities(assessment.class_scores, assessment.reference, lengths,
                                                  assessment.systems) for t, c in classifiers.items()}
        for k, ref in enumerate(assessment.reference):
            rows.append({"speaker": entry["speaker"], "sentence": entry["sentence"], "file": entry["file"],
                         "word": words[ref.word_index]["text"], "phoneme": ref.phoneme,
                         "vowel": ref.phoneme in VOWELS, "votes": votes[entry["file"]][k],
                         "system": assessment.systems[k],
                         **{f"probability_{t}": (float(p[k]) if p is not None else None)
                            for t, p in probabilities.items()}})
    return rows


def detectors(rows: list[dict], classifiers: dict) -> dict[str, list[bool]]:
    """Decisions of each detector; a classifier whose alignment failed falls back to the step 5 decision."""
    step5 = [r["system"] in FLAGGED_KINDS for r in rows]
    result = {"step5_comparison": step5}
    for target, classifier in classifiers.items():
        for name, cut in classifier.thresholds.items():
            result[f"classifier_{target}_{name}"] = [
                f if r[f"probability_{target}"] is None else r[f"probability_{target}"] >= cut
                for r, f in zip(rows, step5)]
    return result


def scores_for(rows: list[dict], flags: list[bool], is_error) -> dict:
    """Detection scores for all phonemes, consonants and vowels."""
    out = {}
    for subset, keep in (("all", lambda r: True), ("consonants", lambda r: not r["vowel"]),
                         ("vowels", lambda r: r["vowel"])):
        pairs = [(is_error(r["votes"]), f) for r, f in zip(rows, flags) if keep(r)]
        out[subset] = DetectionScores.from_decisions([t for t, _ in pairs], [f for _, f in pairs]).as_dict()
    return out


def human_reference(rows: list[dict], flags: dict[str, list[bool]], n_experts: int) -> dict:
    """Each expert vs. the majority of the others (0 = wrong; ties left out), and every detector vs. the same."""
    experts, systems = [], defaultdict(list)
    for e in range(n_experts):
        truth = []
        for r in rows:
            others = [v for i, v in enumerate(r["votes"]) if i != e]
            wrong = others.count(WRONG)
            truth.append(True if 2 * wrong > len(others) else False if 2 * wrong < len(others) else None)
        keep = [i for i, t in enumerate(truth) if t is not None]
        experts.append(DetectionScores.from_decisions([truth[i] for i in keep],
                                                      [rows[i]["votes"][e] == WRONG for i in keep]))
        for name, decisions in flags.items():
            systems[name].append(DetectionScores.from_decisions([truth[i] for i in keep],
                                                                [decisions[i] for i in keep]))
    mean = lambda scores, m: round(float(np.nanmean([getattr(s, m) for s in scores])), 4)
    metrics = ("precision", "recall", "f1", "false_alarm_rate")
    return {"single_expert": {m: mean(experts, m) for m in metrics},
            **{name: {m: mean(scores, m) for m in metrics} for name, scores in systems.items()}}


def phoneme_table(rows: list[dict], flags: dict[str, list[bool]]) -> list[dict]:
    """Per target phoneme: count, main-definition error rate, flag rate and recall of every detector."""
    index = defaultdict(list)
    for i, r in enumerate(rows):
        index[r["phoneme"]].append(i)
    table = []
    for phoneme, ids in sorted(index.items(), key=lambda item: -np.mean([majority_wrong(rows[i]["votes"])
                                                                          for i in item[1]])):
        errors = [i for i in ids if majority_wrong(rows[i]["votes"])]
        entry = {"phoneme": phoneme, "count": len(ids),
                 "error_rate": round(len(errors) / len(ids), 3)}
        for name, decisions in flags.items():
            entry[f"{name}_flag_rate"] = round(float(np.mean([decisions[i] for i in ids])), 3)
            entry[f"{name}_recall"] = round(float(np.mean([decisions[i] for i in errors])), 3) if errors else ""
        table.append(entry)
    return table


def main():
    """Read the expert workbooks, run the system and compare."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--suffix", default="", help="labelling round, e.g. _pilot")
    parser.add_argument("--cpu", action="store_true", help="force CPU even if CUDA is available")
    args = parser.parse_args()

    root = study_dir(args.data_dir)
    with open(root / "session_plan.csv", encoding="utf-8") as f:
        plan = list(csv.DictReader(f))
    experts, votes, excluded = expert_labels(root, args.suffix, plan)
    print(f"experts: {', '.join(experts)}; recordings used: {len(votes)}, excluded: {len(excluded)}")
    if not votes:
        raise SystemExit("no completely labelled recordings")

    classifiers = load_classifiers(args.data_dir)
    rows = detail_rows(root, plan, votes, classifiers, args.cpu)
    flags = detectors(rows, classifiers)
    all_votes = [r["votes"] for r in rows]
    metrics = {
        "experts": experts,
        "recordings": len(votes), "speakers": len({r["speaker"] for r in rows}), "phonemes": len(rows),
        "excluded_recordings": excluded,
        "agreement": {"fleiss_kappa_scores": round(fleiss_kappa(all_votes), 4),
                      "fleiss_kappa_wrong_vs_not": round(fleiss_kappa(
                          [[int(v == WRONG) for v in votes_] for votes_ in all_votes], (0, 1)), 4)},
        "error_rates": {key: round(float(np.mean([rule(v) for v in all_votes])), 4)
                        for key, (_, rule) in DEFINITIONS.items()},
        "detection": {key: {"definition": label,
                            **{name: {"flag_rate": round(float(np.mean(decisions)), 4),
                                      **scores_for(rows, decisions, rule)} for name, decisions in flags.items()}}
                      for key, (label, rule) in DEFINITIONS.items()},
        "human_reference": human_reference(rows, flags, len(experts)) if len(experts) >= 3 else None,
        "classifier_thresholds": {t: c.thresholds for t, c in classifiers.items()},
    }
    suffix = args.suffix
    write_json(OUTPUTS_DIR / f"turkish_evaluation{suffix}_metrics.json", metrics)
    write_dict_csv(OUTPUTS_DIR / f"turkish_evaluation{suffix}_phonemes.csv", phoneme_table(rows, flags))
    write_dict_csv(root / f"evaluation{suffix}_detail.csv",
                   [{**{k: v for k, v in r.items() if k != "votes"}, "votes": " ".join(map(str, r["votes"])),
                     **{name: int(decisions[i]) for name, decisions in flags.items()}}
                    for i, r in enumerate(rows)])

    main_definition = metrics["detection"]["majority_wrong"]
    print(f"agreement: {metrics['agreement']}; error rate (main definition): {metrics['error_rates']['majority_wrong']}")
    for name in flags:
        d = main_definition[name]["all"]
        print(f"  {name}: P={d['precision']:.3f} R={d['recall']:.3f} F1={d['f1']:.3f} FA={d['false_alarm_rate']:.3f}")


if __name__ == "__main__":
    main()

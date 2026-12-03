"""Adapt the phoneme error classifier to Turkish speakers with the Turkish experts' labels.

The speechocean762 classifier (train_error_classifier.py) learned Mandarin-L1 error patterns and
a threshold for the speechocean762 experts; on Turkish speakers it flags too little
(outputs/speech_accent_archive_metrics.json). Four ways to use the Turkish labels are compared:

  speechocean            the speechocean762 classifier as it is (its own threshold)
  speechocean_threshold  the same classifier, threshold chosen on Turkish data
  turkish_only           a new classifier trained on the Turkish phonemes only
  combined               a new classifier trained on speechocean762 train + Turkish phonemes; the
                         Turkish rows are weighted so that both corpora count equally

Protocol: the Turkish speakers are split into folds (GroupKFold by speaker, --folds); every
method is trained / its threshold is chosen without the speakers of the held-out fold, so every
Turkish phoneme gets an out-of-fold decision from a model that never heard its speaker.
Thresholds of the new classifiers come from an inner speaker-split cross-validation on the
training folds (best F1). The method with the best out-of-fold F1 is then fitted on all Turkish
speakers (its threshold from the out-of-fold probabilities) and saved for the comparison tool.

Inputs:  data/turkish/ (session_plan.csv, recordings/, labels/E*.xlsx; evaluate_turkish_recordings.py
         reads them the same way), the speechocean762 inputs of train_error_classifier.py
Outputs: outputs/turkish_classifier_metrics.json        out-of-fold scores of every method, choice
         outputs/turkish_classifier_phonemes.csv        per phoneme: error rate, recall and flag rate of each method
         data/models/error_classifier_turkish.joblib    adapted classifier (other targets: _<target>)
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_turkish_recordings import DEFINITIONS, expert_labels  # noqa: E402
from train_error_classifier import SEED, build_tables, candidate_models  # noqa: E402

from voxrecte.classifier import (  # noqa: E402
    DEFAULT_TARGET, FEATURES, TARGETS, ErrorClassifier, feature_rows, model_file,
)
from voxrecte.evaluation import FLAGGED_KINDS, DetectionScores  # noqa: E402
from voxrecte.files import write_dict_csv, write_json  # noqa: E402
from voxrecte.gop import phone_evidence  # noqa: E402
from voxrecte.lexicon import load_lexicon, target_words  # noqa: E402
from voxrecte.paths import DATA_DIR, OUTPUTS_DIR, models_dir  # noqa: E402
from voxrecte.phonemes import VOWELS  # noqa: E402
from voxrecte.study import study_dir  # noqa: E402

METHODS = ("speechocean", "speechocean_threshold", "turkish_only", "combined")
INNER_FOLDS = 3


def turkish_table(root: Path, plan: list[dict], votes: dict, target: str, cpu: bool) -> dict:
    """Feature rows, labels, speakers and step 5 decisions of every labelled Turkish phoneme."""
    from voxrecte.assessment import Assessor  # imported late: loading torch is slow
    from voxrecte.recognizer import PhonemeRecognizer, load_audio

    rule = DEFINITIONS[target][1]
    assessor, lexicon = Assessor(PhonemeRecognizer(cpu=cpu)), load_lexicon()
    table, skipped = defaultdict(list), []
    for entry in plan:
        if entry["file"] not in votes:
            continue
        words, variants = target_words(entry["text"], lexicon)
        assessment = assessor.assess(load_audio(root / "recordings" / entry["speaker"] / entry["file"]),
                                     words, variants)
        evidence = phone_evidence(assessment.class_scores, assessment.reference)
        if evidence is None:
            skipped.append(entry["file"])
            continue
        rows = feature_rows(evidence, assessment.reference, [len(w["phones"]) for w in words], assessment.systems)
        for ref, row, system, phone_votes in zip(assessment.reference, rows, assessment.systems,
                                                 votes[entry["file"]]):
            table["x"].append(row)
            table["y"].append(bool(rule(phone_votes)))
            table["speaker"].append(entry["speaker"])
            table["phoneme"].append(ref.phoneme)
            table["vowel"].append(ref.phoneme in VOWELS)
            table["step5"].append(system in FLAGGED_KINDS)
    out = {key: np.asarray(value) for key, value in table.items()}
    out["skipped"] = skipped
    return out


def best_f1_threshold(y: np.ndarray, probabilities: np.ndarray) -> float:
    """Probability threshold with the highest F1."""
    precision, recall, cut = precision_recall_curve(y, probabilities)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(cut[f1.argmax()])


def fit(x: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None):
    """Gradient-boosted trees, as chosen for speechocean762 (train_error_classifier.py)."""
    return candidate_models()["gradient_boosting"].fit(x, y, sample_weight=weights)


def combined_data(source: dict, x: np.ndarray, y: np.ndarray) -> tuple:
    """speechocean762 train rows + Turkish rows, the Turkish rows weighted to the same total weight."""
    weight = len(source["y"]) / max(len(y), 1)
    return (np.vstack([source["x"], x]), np.concatenate([source["y"], y]),
            np.concatenate([np.ones(len(source["y"])), np.full(len(y), weight)]))


def train_method(method: str, x, y, speakers, source: dict, base: ErrorClassifier, n_inner: int):
    """(model, threshold) of a method, using only the given Turkish rows."""
    if method == "speechocean":
        return base.model, base.thresholds["best_f1"]
    if method == "speechocean_threshold":
        return base.model, best_f1_threshold(y, base.model.predict_proba(x)[:, 1])

    def make(x_part, y_part):
        return fit(x_part, y_part) if method == "turkish_only" else fit(*combined_data(source, x_part, y_part))

    inner = np.zeros(len(y))
    for fit_idx, val_idx in GroupKFold(n_splits=n_inner).split(x, y, groups=speakers):
        inner[val_idx] = make(x[fit_idx], y[fit_idx]).predict_proba(x[val_idx])[:, 1]
    return make(x, y), best_f1_threshold(y, inner)


def scores(y, flags, keep=None) -> dict:
    """Detection scores of decisions against labels (optionally on a subset)."""
    keep = np.ones(len(y), dtype=bool) if keep is None else keep
    return DetectionScores.from_decisions(y[keep], flags[keep]).as_dict()


def main():
    """Compare the adaptation methods by speaker-split cross-validation and save the best one."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--target", choices=TARGETS, default=DEFAULT_TARGET, help="Turkish label definition")
    parser.add_argument("--suffix", default="", help="labelling round of the workbooks, e.g. _pilot")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--cpu", action="store_true", help="force CPU even if CUDA is available")
    args = parser.parse_args()

    root = study_dir(args.data_dir)
    with open(root / "session_plan.csv", encoding="utf-8") as f:
        plan = list(csv.DictReader(f))
    experts, votes, excluded = expert_labels(root, args.suffix, plan)
    data = turkish_table(root, plan, votes, args.target, args.cpu)
    x, y, speakers = data["x"], data["y"], data["speaker"]
    n_speakers = len(set(speakers))
    n_folds = min(args.folds, n_speakers)
    if n_folds < 3 or y.sum() == 0:
        raise SystemExit(f"too little data: {n_speakers} speakers, {int(y.sum())} errors")
    print(f"Turkish: {len(votes)} recordings, {n_speakers} speakers, {len(y)} phonemes, "
          f"{int(y.sum())} errors ({y.mean():.1%}); folds: {n_folds}")

    base = ErrorClassifier.load(models_dir(args.data_dir) / model_file(args.target))
    tables, _ = build_tables(args.data_dir, args.target)
    source = {"x": tables["train"].x, "y": tables["train"].y}

    probabilities = {m: np.zeros(len(y)) for m in METHODS}
    flags = {m: np.zeros(len(y), dtype=bool) for m in METHODS}
    fold_thresholds = defaultdict(list)
    for fold, (fit_idx, test_idx) in enumerate(GroupKFold(n_splits=n_folds).split(x, y, groups=speakers), 1):
        n_inner = min(INNER_FOLDS, len(set(speakers[fit_idx])))
        for method in METHODS:
            model, cut = train_method(method, x[fit_idx], y[fit_idx], speakers[fit_idx], source, base, n_inner)
            probabilities[method][test_idx] = model.predict_proba(x[test_idx])[:, 1]
            flags[method][test_idx] = probabilities[method][test_idx] >= cut
            fold_thresholds[method].append(round(cut, 4))
        print(f"fold {fold}/{n_folds} done")

    vowels = data["vowel"]
    results = {"step5_comparison": {"all": scores(y, data["step5"]), "consonants": scores(y, data["step5"], ~vowels),
                                    "vowels": scores(y, data["step5"], vowels)}}
    for method in METHODS:
        results[method] = {"average_precision": round(float(average_precision_score(y, probabilities[method])), 4),
                           "fold_thresholds": fold_thresholds[method], "all": scores(y, flags[method]),
                           "consonants": scores(y, flags[method], ~vowels), "vowels": scores(y, flags[method], vowels)}
    chosen = max(METHODS, key=lambda m: (np.nan_to_num(results[m]["all"]["f1"]), results[m]["average_precision"]))

    # final model on every Turkish speaker; threshold from the out-of-fold probabilities
    final_threshold = best_f1_threshold(y, probabilities[chosen])
    if chosen.startswith("speechocean"):
        final_model = base.model
        final_threshold = base.thresholds["best_f1"] if chosen == "speechocean" else final_threshold
    elif chosen == "turkish_only":
        final_model = fit(x, y)
    else:
        final_model = fit(*combined_data(source, x, y))
    model_path = models_dir(args.data_dir) / model_file(args.target, turkish=True)
    joblib.dump({"model": final_model, "features": FEATURES, "thresholds": {"best_f1": final_threshold},
                 "target": args.target, "method": chosen}, model_path)

    by_phoneme = defaultdict(list)
    for i, phoneme in enumerate(data["phoneme"]):
        by_phoneme[phoneme].append(i)
    phoneme_rows = []
    for phoneme, ids in sorted(by_phoneme.items(), key=lambda item: -y[item[1]].mean()):
        ids = np.array(ids)
        errors = ids[y[ids]]
        row = {"phoneme": phoneme, "count": len(ids), "error_rate": round(float(y[ids].mean()), 3)}
        for name, decisions in [("step5_comparison", data["step5"])] + [(m, flags[m]) for m in METHODS]:
            row[f"{name}_flag_rate"] = round(float(decisions[ids].mean()), 3)
            row[f"{name}_recall"] = round(float(decisions[errors].mean()), 3) if len(errors) else ""
        phoneme_rows.append(row)

    suffix = "" if args.target == DEFAULT_TARGET else f"_{args.target}"
    write_json(OUTPUTS_DIR / f"turkish_classifier{suffix}_metrics.json", {
        "target": DEFINITIONS[args.target][0], "experts": experts,
        "data": {"recordings": len(votes), "speakers": n_speakers, "phonemes": len(y), "errors": int(y.sum()),
                 "excluded_recordings": len(excluded), "recordings_not_aligned": len(data["skipped"])},
        "cross_validation": {"folds": n_folds, "split_by": "speaker", "inner_folds": INNER_FOLDS,
                             "combined_turkish_row_weight": round(len(source["y"]) / len(y), 3)},
        "out_of_fold": results, "chosen": chosen, "final_threshold": round(final_threshold, 4),
        "model_file": model_path.name,
    })
    write_dict_csv(OUTPUTS_DIR / f"turkish_classifier{suffix}_phonemes.csv", phoneme_rows)

    for name, result in results.items():
        d = result["all"]
        print(f"{name}: P={d['precision']:.3f} R={d['recall']:.3f} F1={d['f1']:.3f} FA={d['false_alarm_rate']:.3f}"
              + (f" AP={result['average_precision']}" if "average_precision" in result else ""))
    print(f"chosen: {chosen}; saved {model_path}")


if __name__ == "__main__":
    main()

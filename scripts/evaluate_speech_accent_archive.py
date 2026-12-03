"""First Turkish-accent test: the system on Speech Accent Archive speakers from Turkey.

Every speaker reads the same paragraph. The reference labels come from the archive's narrow IPA
transcriptions (one phonetician per sample, not an expert vote): a reference phoneme is an error
when the transcriber wrote another phoneme or none (voxrecte/transcription.py). Diacritic-level
differences (devoicing, aspiration, length, nasalisation) are not errors under this reduction.

Compared detectors, on the same phonemes:
  - the step 5 comparison (every unaccepted substitution or deletion is flagged);
  - the error classifiers at their two thresholds (train_error_classifier.py): the default one
    (target: >= 3 of 5 experts scored 0) and, if trained, the majority_not_correct one (>= 3 of 5
    scored 0 or 1). Both are trained only on speechocean762 (Mandarin-L1 speakers); nothing is
    fitted on these recordings.

Groups: native Turkish speakers born in Turkey (the test) and native English speakers born in
the USA (control: how often native speech is flagged).

Input:   data/speech_accent_archive/ (prepare_speech_accent_archive.py), data/models/error_classifier.joblib
Outputs: outputs/speech_accent_archive_metrics.json    detection scores per group, consonants/vowels
         outputs/speech_accent_archive_phonemes.csv    Turkish group, per reference phoneme
         outputs/speech_accent_archive_speakers.csv    per speaker: English learning background, labelled and flagged rates
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from voxrecte.classifier import DEFAULT_TARGET, TARGETS, ErrorClassifier, model_file
from voxrecte.evaluation import FLAGGED_KINDS, DetectionScores
from voxrecte.files import write_dict_csv, write_json
from voxrecte.lexicon import load_lexicon, target_words
from voxrecte.paths import DATA_DIR, OUTPUTS_DIR, models_dir, speech_accent_archive_dir
from voxrecte.phonemes import VOWELS
from voxrecte.transcription import is_labelled_error, transcription_labels

PARAGRAPH = ("Please call Stella. Ask her to bring these things with her from the store: Six spoons of fresh "
             "snow peas, five thick slabs of blue cheese, and maybe a snack for her brother Bob. We also need "
             "a small plastic snake and a big toy frog for the kids. She can scoop these things into three red "
             "bags, and we will go meet her Wednesday at the train station.")
GROUPS = {"turkish": ("turkey", "turkish"), "english_control": ("english_control", "english")}


def group_of(speaker: dict) -> str | None:
    """'turkish' / 'english_control' for usable speakers (audio, transcription, matching native language)."""
    if not speaker["audio"] or not speaker["transcription"]:
        return None
    native = speaker["bio"].get("native language", "").lower()
    for name, (download_group, language) in GROUPS.items():
        if speaker["group"] == download_group and native == language:
            return name
    return None


def load_classifiers(data_dir: Path) -> dict[str, ErrorClassifier]:
    """Every trained classifier (target -> classifier); the default one is required."""
    classifiers = {}
    for target in TARGETS:
        path = models_dir(data_dir) / model_file(target)
        if target == DEFAULT_TARGET or path.exists():
            classifiers[target] = ErrorClassifier.load(path)
    return classifiers


def phoneme_rows(speakers: list[dict], data_dir: Path, classifiers: dict[str, ErrorClassifier],
                 cpu: bool) -> list[dict]:
    """One row per reference phoneme and speaker, with every classifier's error probability."""
    from voxrecte.assessment import Assessor  # imported late: loading torch is slow
    from voxrecte.recognizer import PhonemeRecognizer, load_audio

    assessor = Assessor(PhonemeRecognizer(cpu=cpu))
    words, variants = target_words(PARAGRAPH, load_lexicon())
    word_lengths = [len(w["phones"]) for w in words]
    audio_dir = speech_accent_archive_dir(data_dir) / "audio"

    rows = []
    for speaker in speakers:
        assessment = assessor.assess(load_audio(audio_dir / speaker["audio"]), words, variants)
        probabilities = {target: classifier.error_probabilities(assessment.class_scores, assessment.reference,
                                                                word_lengths, assessment.systems)
                         for target, classifier in classifiers.items()}
        if any(p is None for p in probabilities.values()):
            print(f"{speaker['speaker']}: alignment failed, skipped")
            continue
        labels = transcription_labels(speaker["transcription"], assessment.reference)
        for k, (ref, (label, written), system) in enumerate(zip(assessment.reference, labels, assessment.systems)):
            rows.append({"speaker": speaker["speaker"], "group": speaker["eval_group"],
                         "word": words[ref.word_index]["text"], "phoneme": ref.phoneme,
                         "vowel": ref.phoneme in VOWELS, "label": label, "written": written,
                         "error": is_labelled_error(label), "system": system,
                         **{f"probability_{t}": float(p[k]) for t, p in probabilities.items()}})
        print(f"{speaker['speaker']}: {len(labels)} phonemes")
    return rows


def detectors(rows: list[dict], classifiers: dict[str, ErrorClassifier]) -> dict[str, list[bool]]:
    """Decisions of each detector on the rows."""
    result = {"step5_comparison": [r["system"] in FLAGGED_KINDS for r in rows]}
    for target, classifier in classifiers.items():
        for name, cut in classifier.thresholds.items():
            result[f"classifier_{target}_{name}"] = [r[f"probability_{target}"] >= cut for r in rows]
    return result


def group_report(rows: list[dict], classifiers: dict[str, ErrorClassifier]) -> dict:
    """Labelled error rate and detection scores (all, consonants, vowels) of one group."""
    truth = [r["error"] for r in rows]
    report = {"speakers": len({r["speaker"] for r in rows}), "phonemes": len(rows),
              "labelled_error_rate": round(float(np.mean(truth)), 4)}
    if any(truth):
        report["average_precision"] = {
            target: round(float(average_precision_score(truth, [r[f"probability_{target}"] for r in rows])), 4)
            for target in classifiers}
    report["detectors"] = {}
    subsets = {"all": [True] * len(rows), "consonants": [not r["vowel"] for r in rows],
               "vowels": [r["vowel"] for r in rows]}
    for name, flags in detectors(rows, classifiers).items():
        report["detectors"][name] = {
            "flag_rate": round(float(np.mean(flags)), 4),
            **{subset: DetectionScores.from_decisions([t for t, k in zip(truth, keep) if k],
                                                      [f for f, k in zip(flags, keep) if k]).as_dict()
               for subset, keep in subsets.items()},
        }
    return report


def speaker_table(rows: list[dict], speakers: dict[str, dict], classifiers: dict) -> list[dict]:
    """Per speaker: metadata, labelled error rate and flag rate of each detector."""
    by_speaker = defaultdict(list)
    for row in rows:
        by_speaker[row["speaker"]].append(row)
    table = []
    for speaker, own in by_speaker.items():
        bio = speakers[speaker]["bio"]
        entry = {"speaker": speaker, "group": own[0]["group"], "english_onset": bio.get("age of english onset", ""),
                 "learning_method": bio.get("english learning method", ""),
                 "english_residence_length": bio.get("length of english residence", ""),
                 "phonemes": len(own), "labelled_error_rate": round(float(np.mean([r["error"] for r in own])), 4)}
        for name, flags in detectors(own, classifiers).items():
            entry[f"{name}_flag_rate"] = round(float(np.mean(flags)), 4)
        table.append(entry)
    return table


def phoneme_table(rows: list[dict], classifiers: dict) -> list[dict]:
    """Turkish group per reference phoneme: labelled error rate, most frequent written replacement, flag rates."""
    by_phoneme = defaultdict(list)
    for row in rows:
        by_phoneme[row["phoneme"]].append(row)
    table = []
    for phoneme, own in sorted(by_phoneme.items(), key=lambda item: -np.mean([r["error"] for r in item[1]])):
        replaced = Counter(r["written"] or "-" for r in own if r["error"])
        entry = {"phoneme": phoneme, "count": len(own),
                 "labelled_error_rate": round(float(np.mean([r["error"] for r in own])), 3),
                 "most_written_instead": " ".join(f"{p}:{n}" for p, n in replaced.most_common(3))}
        errors = [r for r in own if r["error"]]
        for name, flags in detectors(own, classifiers).items():
            entry[f"{name}_flag_rate"] = round(float(np.mean(flags)), 3)
            entry[f"{name}_recall"] = (round(float(np.mean([f for f, r in zip(flags, own) if r["error"]])), 3)
                                       if errors else "")
        table.append(entry)
    return table


def main():
    """Run the system on every usable speaker and compare with the transcription labels."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--cpu", action="store_true", help="force CPU even if CUDA is available")
    args = parser.parse_args()

    speakers = json.loads((speech_accent_archive_dir(args.data_dir) / "speakers.json").read_text(encoding="utf-8"))
    usable = []
    for speaker in speakers:
        speaker["eval_group"] = group_of(speaker)
        if speaker["eval_group"]:
            usable.append(speaker)
    excluded = Counter(s["group"] for s in speakers if not s["eval_group"])
    print(f"usable speakers: {len(usable)}; excluded per download group: {dict(excluded)}")

    classifiers = load_classifiers(args.data_dir)
    rows = phoneme_rows(usable, args.data_dir, classifiers, args.cpu)
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["group"]].append(row)

    speaker_rows = speaker_table(rows, {s["speaker"]: s for s in usable}, classifiers)
    turkish_speakers = [r for r in speaker_rows if r["group"] == "turkish"]
    labelled = [r["labelled_error_rate"] for r in turkish_speakers]
    speaker_level = {}
    for name in detectors(rows[:1], classifiers):
        correlation = spearmanr(labelled, [r[f"{name}_flag_rate"] for r in turkish_speakers])
        speaker_level[name] = {"spearman": round(float(correlation.statistic), 3),
                               "p_value": round(float(correlation.pvalue), 4)}
    metrics = {
        "labels": "narrow IPA transcription of the Speech Accent Archive (one transcriber per sample), "
                  "reduced to the common phoneme set; substitution or deletion = error",
        "paragraph": PARAGRAPH,
        "excluded_speakers": dict(excluded),
        "classifiers": {target: {"thresholds": c.thresholds} for target, c in classifiers.items()},
        "groups": {name: group_report(group_rows, classifiers) for name, group_rows in by_group.items()},
        "turkish_speaker_level_correlation_with_labelled_error_rate": speaker_level,
    }
    write_json(OUTPUTS_DIR / "speech_accent_archive_metrics.json", metrics)
    write_dict_csv(OUTPUTS_DIR / "speech_accent_archive_speakers.csv", speaker_rows)
    write_dict_csv(OUTPUTS_DIR / "speech_accent_archive_phonemes.csv", phoneme_table(by_group["turkish"], classifiers))

    for name, report in metrics["groups"].items():
        print(f"{name}: {report['speakers']} speakers, labelled error rate {report['labelled_error_rate']}")
        for detector, scores in report["detectors"].items():
            d = scores["all"]
            print(f"  {detector}: flag rate {scores['flag_rate']:.3f} P={d['precision']:.3f} R={d['recall']:.3f} "
                  f"F1={d['f1']:.3f} FA={d['false_alarm_rate']:.3f}")


if __name__ == "__main__":
    main()

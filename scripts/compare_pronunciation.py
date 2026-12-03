"""Compare a recording with its target sentence and show possible pronunciation errors.

    python scripts/compare_pronunciation.py kayit.wav "DO YOU HAVE ANY QUESTIONS FOR HER"
    python scripts/compare_pronunciation.py kayit.wav "DO YOU HAVE ANY QUESTIONS FOR HER" --classifier

1. The target sentence is converted to phonemes with resources/lexicon.tsv (most frequent
   speechocean762 transcription of each word; other variants are accepted under rule R8).
2. The recording is passed through the pretrained wav2vec 2.0 phoneme model.
3. Both sequences are converted to the common phoneme set and aligned. Each difference is a
   substitution, deletion or insertion; differences covered by an acceptable-variant rule are
   listed separately.
4. By default every unaccepted difference is reported as a possible error ("olası hata"), not a
   final error decision (the step 5 comparison).
5. With --classifier, the error classifier (train_error_classifier.py) gives every target phoneme
   an error probability and only phonemes at or above the threshold are possible errors; the
   other differences are listed as "not confirmed". The classifier is trained on speechocean762
   (Mandarin-L1 speakers). On the Turkish speakers of the Speech Accent Archive it flags far
   fewer phonemes than the phonetician marked (outputs/speech_accent_archive_metrics.json), so
   it is not the default until it is adapted with the Turkish expert labels. Once
   train_turkish_classifier.py has saved the adapted classifier, --classifier uses it
   (--model speechocean selects the original one).
"""

import argparse
import sys
from pathlib import Path

from voxrecte.classifier import DEFAULT_TARGET, DEFAULT_THRESHOLD, TARGETS, ErrorClassifier, model_file
from voxrecte.comparison import compare, format_result
from voxrecte.files import write_json
from voxrecte.lexicon import UnknownWordsError, load_lexicon, target_words
from voxrecte.paths import models_dir


def parse_args():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio", type=Path, help="audio file (WAV/FLAC/MP3; resampled to 16 kHz if needed)")
    parser.add_argument("text", help="target sentence the speaker read")
    parser.add_argument("--json", type=Path, help="also write the result as JSON to this file")
    parser.add_argument("--classifier", action="store_true", help="decide with the error classifier")
    parser.add_argument("--model", choices=("auto", "turkish", "speechocean"), default="auto",
                        help="classifier: adapted to Turkish speakers if available (auto), or the given one")
    parser.add_argument("--target", choices=TARGETS, default=DEFAULT_TARGET,
                        help="classifier trained for this label definition (train_error_classifier.py --target)")
    parser.add_argument("--threshold", default=DEFAULT_THRESHOLD,
                        help="classifier threshold: best_f1 (default), baseline_recall (more errors found, "
                             "more false alarms) or a probability between 0 and 1")
    parser.add_argument("--cpu", action="store_true", help="force CPU even if CUDA is available")
    return parser.parse_args()


def load_classifier(args) -> tuple[ErrorClassifier | None, float | None]:
    """The trained classifier and the chosen threshold, or (None, None) for the rule-based comparison."""
    if not args.classifier:
        return None, None
    try:
        turkish = models_dir() / model_file(args.target, turkish=True)
        use_turkish = args.model == "turkish" or (args.model == "auto" and turkish.exists())
        classifier = ErrorClassifier.load(turkish if use_turkish else models_dir() / model_file(args.target))
    except FileNotFoundError:
        print("Uyarı: eğitilmiş hata sınıflandırıcısı bulunamadı, kural tabanlı karşılaştırma kullanılıyor.\n")
        return None, None
    if args.threshold in classifier.thresholds:
        return classifier, classifier.thresholds[args.threshold]
    try:
        return classifier, float(args.threshold)
    except ValueError:
        sys.exit(f"Hata: bu sınıflandırıcının eşikleri: {', '.join(classifier.thresholds)} (ya da 0–1 arası bir sayı).")


def main():
    """Convert the target sentence, run the model, compare and print the result."""
    args = parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # IPA symbols on Windows consoles

    try:
        words, variants = target_words(args.text, load_lexicon())
    except UnknownWordsError as e:
        sys.exit(f"Hata: hedef cümledeki bazı kelimeler sözlükte yok ({' '.join(e.words)}).")
    classifier, threshold = load_classifier(args)

    from voxrecte.assessment import Assessor  # imported late: loading torch is slow
    from voxrecte.recognizer import PhonemeRecognizer, load_audio
    assessment = Assessor(PhonemeRecognizer(cpu=args.cpu), classifier).assess(load_audio(args.audio), words, variants)
    if classifier is not None and assessment.error_probabilities is None:
        print("Uyarı: hedef cümle kayda hizalanamadı, kural tabanlı karşılaştırma kullanılıyor.\n")
        threshold = None
    result = compare(assessment.ipa, words, variants, assessment.error_probabilities, threshold)
    print(format_result(args.text, result))
    if args.json:
        write_json(args.json, {"audio": str(args.audio), "text": args.text, **result})


if __name__ == "__main__":
    main()

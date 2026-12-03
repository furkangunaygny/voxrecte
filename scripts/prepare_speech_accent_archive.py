"""Download the Speech Accent Archive samples used for the first Turkish-accent test.

Speech Accent Archive (Weinberger, George Mason University; https://accent.gmu.edu, CC BY-NC-SA 4.0):
every speaker reads the same English paragraph ("Please call Stella. ..."), and most samples have
a narrow IPA transcription by a phonetician.

Downloaded speakers
  - all speakers born in Turkey (https://accent.gmu.edu/places/turkey/), any native language
    listed there is kept in the metadata and filtered later;
  - a control group of native English speakers born in the USA (the first --controls ones of
    https://accent.gmu.edu/language/english/), to measure false alarms on native speech.

Outputs (data/ is not tracked by git):
  data/speech_accent_archive/audio/<speaker>.mp3
  data/speech_accent_archive/speakers.json   metadata, transcription and source URL per speaker
"""

import argparse
import html
import json
import re
import time
import urllib.request
from pathlib import Path

from voxrecte.paths import DATA_DIR, speech_accent_archive_dir

SITE = "https://accent.gmu.edu"
TURKEY_PAGE = f"{SITE}/places/turkey/"
ENGLISH_PAGE = f"{SITE}/language/english/"
USER_AGENT = "voxrecte-research/1.0 (pronunciation study)"
DELAY_S = 1.0  # between requests, to keep the load on the site low

_LISTING = re.compile(r'href="(?:https://accent\.gmu\.edu)?/samples/([a-z]+\d+)/"[^>]*>\s*<b>\1</b>\s*([^<]*)')
_AUDIO = re.compile(r'<audio[^>]*src="([^"]+)"')
_TRANSCRIPTION = re.compile(r'<p style="font-family: Doulos SIL[^>]*>(.*?)</p>', re.S)
_TABLE_ROW = re.compile(r"<td>(.*?)</td>\s*<td>(.*?)</td>", re.S)


def fetch(url: str) -> bytes:
    """GET a URL (with a short pause first)."""
    time.sleep(DELAY_S)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def listing(url: str) -> list[tuple[str, str]]:
    """(speaker id, 'sex, place') pairs of a place or language page, in page order."""
    page = fetch(url).decode("utf-8")
    seen, speakers = set(), []
    for speaker, description in _LISTING.findall(page):
        if speaker not in seen:
            seen.add(speaker)
            speakers.append((speaker, " ".join(description.split())))
    return speakers


def parse_sample(page: str) -> dict:
    """Audio URL, IPA transcription (None if the sample has none) and biographical data of a sample page."""
    audio = _AUDIO.search(page)
    transcription = None
    block = _TRANSCRIPTION.search(page)
    if block:
        text = html.unescape(re.sub(r"<[^>]+>", " ", block.group(1)))
        bracketed = re.search(r"\[(.*)\]", text, re.S)
        if bracketed:
            transcription = " ".join(bracketed.group(1).split())
    bio = {html.unescape(k).strip(): html.unescape(re.sub(r"<[^>]+>", "", v)).strip()
           for k, v in _TABLE_ROW.findall(page)}
    return {"audio_url": audio.group(1) if audio else None, "transcription": transcription, "bio": bio}


def main():
    """Download the Turkey and English-control samples and write speakers.json."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--controls", type=int, default=20, help="number of native English (USA) control speakers")
    args = parser.parse_args()

    out_dir = speech_accent_archive_dir(args.data_dir)
    (out_dir / "audio").mkdir(parents=True, exist_ok=True)
    groups = [("turkey", s) for s in listing(TURKEY_PAGE)]
    usa = [s for s in listing(ENGLISH_PAGE) if s[1].endswith(", usa")]
    groups += [("english_control", s) for s in usa[:args.controls]]

    speakers = []
    for group, (speaker, description) in groups:
        page_url = f"{SITE}/samples/{speaker}/"
        sample = parse_sample(fetch(page_url).decode("utf-8"))
        audio_path = out_dir / "audio" / f"{speaker}.mp3"
        if sample["audio_url"] and not audio_path.exists():
            audio_path.write_bytes(fetch(sample["audio_url"]))
        speakers.append({"speaker": speaker, "group": group, "listing": description, "page_url": page_url,
                         "audio": audio_path.name if audio_path.exists() else None, **sample})
        print(f"{speaker}: audio={'yes' if audio_path.exists() else 'no'}, "
              f"transcription={'yes' if sample['transcription'] else 'no'}")

    (out_dir / "speakers.json").write_text(json.dumps(speakers, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_dir / 'speakers.json'} ({len(speakers)} speakers)")


if __name__ == "__main__":
    main()

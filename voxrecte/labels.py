"""Expert label workbooks of the Turkish speaker study (step 9).

Every expert gets an Excel workbook with one row per target phoneme of every recording, a link
to the audio file, and a score column restricted to 0 / 1 / 2 (voxrecte/study.py). Experts work
independently; the recording order is shuffled per expert. The hidden "key" column ties each
row to its recording and phoneme, so the workbooks can be read back however they are sorted.
"""

import random
from collections.abc import Sequence
from pathlib import Path

from voxrecte.study import ARPABET_TO_IPA, SCORES, label_key

SHEET = "Puanlama"
GUIDE_SHEET = "Açıklama"
HEADERS = ["Sıra", "Kayıt", "Cümle", "Kelime", "Ses", "IPA", "Puan", "Araya giren ses", "Not", "key"]
SCORE_COLUMN, INSERTION_COLUMN, NOTE_COLUMN, KEY_COLUMN = 7, 8, 9, 10
GUIDE = [
    "Her satır, bir kayıttaki hedef cümlenin bir sesidir. Kayıt sütunundaki bağlantı ses dosyasını açar.",
    "Puan sütununa her ses için bir puan yazın:",
    "  2 = doğru söylenmiş",
    "  1 = doğru ses, ama belirgin aksanla",
    "  0 = yanlış ses söylenmiş ya da ses atlanmış",
    "Konuşmacı iki ses arasına fazladan bir ses eklediyse, eklenen sesi, ondan önceki sesin satırındaki",
    "'Araya giren ses' sütununa yazın (ör. kelime sonuna eklenen ünlü için: ə).",
    "Kayıt bozuksa ya da başka bir cümle okunmuşsa, kaydın ilk satırındaki 'Not' sütununa yazın;",
    "o kaydın puanlarını boş bırakabilirsiniz.",
    "Diğer uzmanlarla puanlarınızı paylaşmayın; her uzman kayıtları bağımsız olarak puanlar.",
    "Ayrıntılı açıklama: docs/etiketleme_kilavuzu.md",
]


def recording_order(files: Sequence[str], expert_index: int, seed: int = 0) -> list[str]:
    """Recordings in an expert-specific random order."""
    order = list(files)
    random.Random(seed * 1000 + expert_index).shuffle(order)
    return order


def write_workbook(path: Path, recordings: Sequence[dict], audio_link) -> None:
    """recordings: [{'file', 'text', 'phonemes': study.target_phonemes(...)}] in the expert's order.
    audio_link(file) -> link target relative to the workbook."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = SHEET
    sheet.append(HEADERS)
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    shades = [PatternFill("solid", fgColor="FFFFFF"), PatternFill("solid", fgColor="EEF3F8")]
    row = 2
    for number, recording in enumerate(recordings, 1):
        for k, phone in enumerate(recording["phonemes"]):
            first = k == 0
            values = [number if first else None, recording["file"] if first else None,
                      recording["text"] if first else None, phone["word"], phone["phoneme"],
                      ARPABET_TO_IPA.get(phone["phoneme"], ""), None, None, None,
                      label_key(recording["file"], phone["phoneme_index"])]
            sheet.append(values)
            if first:
                link = sheet.cell(row=row, column=2)
                link.hyperlink = audio_link(recording["file"])
                link.font = Font(color="1A5FB4", underline="single")
            for cell in sheet[row]:
                cell.fill = shades[number % 2]
            row += 1

    scores = DataValidation(type="list", formula1='"' + ",".join(str(s) for s in SCORES) + '"', allow_blank=True,
                            showErrorMessage=True, errorTitle="Geçersiz puan", error="Puan 0, 1 veya 2 olmalı.")
    sheet.add_data_validation(scores)
    scores.add(f"G2:G{max(row - 1, 2)}")
    for column, width in zip("ABCDEFGHIJ", (6, 16, 46, 14, 6, 8, 7, 16, 30, 20)):
        sheet.column_dimensions[column].width = width
    sheet.column_dimensions["J"].hidden = True
    sheet.freeze_panes = "A2"
    for cell in sheet["C"]:
        cell.alignment = Alignment(wrap_text=True, vertical="top")

    guide = workbook.create_sheet(GUIDE_SHEET)
    for line in GUIDE:
        guide.append([line])
    guide.column_dimensions["A"].width = 110
    workbook.save(path)


def read_workbook(path: Path) -> dict[str, dict]:
    """key -> {'score': 0/1/2 or None, 'insertion': str, 'note': str} for every row of a filled workbook.

    Raises ValueError for a score other than 0, 1, 2 or empty."""
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = list(workbook[SHEET].iter_rows(min_row=2, values_only=True))
    finally:
        workbook.close()  # read-only workbooks keep the file open until closed
    labels = {}
    for number, row in enumerate(rows, 2):
        if len(row) < KEY_COLUMN or not row[KEY_COLUMN - 1]:
            continue
        score = row[SCORE_COLUMN - 1]
        if isinstance(score, str):
            score = score.strip()
            score = int(score) if score.isdigit() else (None if not score else score)
        elif isinstance(score, float) and score.is_integer():
            score = int(score)
        if score is not None and score not in SCORES:
            raise ValueError(f"{path.name}, row {number}: score {score!r} is not 0, 1 or 2")
        labels[row[KEY_COLUMN - 1]] = {"score": score, "insertion": str(row[INSERTION_COLUMN - 1] or "").strip(),
                                       "note": str(row[NOTE_COLUMN - 1] or "").strip()}
    return labels

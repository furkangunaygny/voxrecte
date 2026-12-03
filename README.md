# VoxRecte — Fonem Tanıma Temel Testi

Önceden eğitilmiş bir wav2vec 2.0 fonem tanıma modelini örnek İngilizce kayıtlar üzerinde çalıştırır ve her kayıt için IPA fonem dizisini, çıkarım süresini ve çalışma ortamı bilgisini kaydeder.

- **Model:** [`facebook/wav2vec2-lv-60-espeak-cv-ft`](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft) (CTC, eSpeak IPA fonemleri)
- **Veri:** [`hf-internal-testing/librispeech_asr_dummy`](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy) (LibriSpeech clean/validation, 16 kHz)

## Gereksinimler

- Python 3.13 (test edilen sürüm)
- İnternet bağlantısı (model, veri seti ve revizyon bilgisi Hugging Face'ten alınır)
- İsteğe bağlı: CUDA 13.0 destekleyen sürücüye sahip NVIDIA GPU; yoksa CPU'da çalışır

## Kurulum

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

`requirements.txt`, torch ve torchaudio'nun CUDA 13.0 sürümlerini PyTorch paket deposundan kurar ve projenin `voxrecte` paketini düzenlenebilir modda (`pip install -e .`) yükler; script'ler ve testler bu paketi kullanır. GPU yoksa önce CPU sürümlerini kurun, ardından kalan paketleri yükleyin:

```bash
pip install torch==2.14.1 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

eSpeak veya phonemizer kurulumu gerekmez; script yalnızca model çıktısını çözer.

**Windows notu:** torch paketinin dosya yolları uzundur. Depo derin bir klasöre klonlanırsa kurulum `OSError: No such file or directory` hatasıyla durabilir. Depoyu kısa bir yola (ör. `C:\voxrecte`) klonlayın veya Windows'ta [uzun yol desteğini](https://pip.pypa.io/warnings/enable-long-paths) açın.

## Çalıştırma

```bash
python scripts/run_phoneme_baseline.py          # ilk 5 kayıt, varsa GPU
python scripts/run_phoneme_baseline.py -n 10    # ilk 10 kayıt
python scripts/run_phoneme_baseline.py --cpu    # GPU olsa da CPU kullan
```

İlk çalıştırmada model (~1,2 GB) ve veri seti Hugging Face'ten indirilir.

## Çıktılar

Sonuçlar `outputs/` klasörüne yazılır:

| Dosya | İçerik |
| --- | --- |
| `phoneme_baseline.json` | Kayıt bazında tahminler, ses ve çıkarım süreleri |
| `environment.json` | Python, kütüphane, CUDA, GPU sürümleri; model ve veri seti revizyonları |

Depodaki çıktılar 14 Ekim 2026'da NVIDIA GeForce RTX 4060 Laptop GPU üzerinde üretildi. Örnek:

| ID | Süre (s) | Çıkarım (s) | Referans metin | Tahmin (IPA) |
| --- | --- | --- | --- | --- |
| 1272-128104-0001 | 4,82 | 0,053 | NOR IS MISTER QUILTER'S MANNER LESS INTERESTING THAN HIS MATTER | n ɔːɹ ɹ ɪ z m ɪ s t ɚ k w ɪ l t ɚ z m æ n ɚ l ɛ s ɪ n t ɚ ɹ ɛ s t ɪ ŋ ð æ n h ɪ z m æ ɾ ɚ |

## speechocean762 veri hazırlığı

[speechocean762](https://www.openslr.org/101/) (OpenSLR SLR101, CC BY 4.0), anadili Mandarin olan 250 konuşmacının 5000 İngilizce cümlesini ve beş uzmanın telaffuz puanlarını içerir.

```bash
python scripts/prepare_speechocean762.py
```

Script arşivi (~520 MB) OpenSLR'dan `data/` klasörüne indirir, SHA-256 özetini doğrular ve açar. Ardından ses dosyalarını, konuşmacı bilgilerini, cümleleri ve uzman puanlarını kayıt kimliğiyle eşleştirir; eksik dosya, tekrar ve tutarlılık kontrollerini yapar. Orijinal eğitim/test ayrımı korunur. `data/` klasörü depoya eklenmez.

| Dosya | İçerik |
| --- | --- |
| `speechocean762_manifest.csv` | Kayıt başına bir satır: bölüm, konuşmacı, cümle, ses bilgisi, cümle düzeyi puanlar |
| `speechocean762_checks.json` | Bölüm özetleri ve eksik dosya, tekrar, tutarlılık kontrollerinin sonuçları |

## Okutulacak cümlelerin seçimi

```bash
python scripts/select_sentences.py
```

speechocean762'deki cümleler tekrarsız hale getirilir; her cümlenin fonemleri veri setinin kendi ARPAbet transkripsiyonlarından (vurgu rakamları atılarak, 39 fonem) alınır. Açgözlü bir algoritma önce tüm fonemleri kapsayan, ardından her fonemin birden fazla cümlede geçmesini ve nadir fonemleri öne çıkaran 20 temel ve 5 yedek cümle seçer. Temel cümlelerden pilot kayıtlar için 5 cümlelik bir alt küme de işaretlenir. Cümleler katılımcılara okutulacağı için dilbilgisi bozuk veya hassas içerikli cümleler [`resources/excluded_sentences.csv`](resources/excluded_sentences.csv) listesiyle gerekçeleriyle birlikte havuzdan çıkarılır.

| Dosya | İçerik |
| --- | --- |
| `sentence_selection.csv` | Seçilen cümleler (temel/yedek, pilot sırası), fonemleri ve kaynak kayıt kimlikleri |
| `phoneme_coverage.csv` | Fonem başına veri setindeki ve seçimdeki sayılar |

## Referans ve model fonemlerinin ortak biçimi

```bash
python scripts/transcribe_speechocean762.py   # tüm kayıtlar için model çıktısı (~3 dk, GPU) → data/predictions/
python scripts/check_phoneme_map.py           # eşleştirme tablosu ve train kayıtlarında kontrol
python -m unittest discover tests             # birim testleri
```

Veri setinin ARPAbet referansları ve modelin eSpeak IPA çıktısı, CMU sözlüğünün 39 fonemine (vurgusuz) ve modelin ürettiği üç ek sese (DX çırpma, Q gırtlak durması, IX indirgenmiş ünlü) çevrilir. Dönüşüm tablosu [`voxrecte/phonemes.py`](voxrecte/phonemes.py), vurgu ve kabul edilebilir telaffuz farkları (ör. r'li/r'siz aksan, çırpma) [`voxrecte/rules.py`](voxrecte/rules.py) içinde açık kurallar olarak tanımlıdır. Kontrol yalnızca train kayıtlarında yapılır.

| Dosya | İçerik |
| --- | --- |
| `phoneme_mapping.csv` | Model sembolü → ortak fonem tablosu |
| `phoneme_mapping_check.json` | Sembol eşleşme oranları, kurallarla/kurallarsız hata oranı, kural kullanımı, kalan farklar, kelime örnekleri |

## Telaffuz karşılaştırma

```bash
python scripts/compare_pronunciation.py kayit.wav "DO YOU HAVE ANY QUESTIONS FOR HER"
python scripts/compare_pronunciation.py kayit.wav "..." --json sonuc.json   # sonucu JSON olarak da yaz
python scripts/compare_pronunciation.py kayit.wav "..." --classifier       # kararı hata sınıflandırıcısı verir
```

Hedef cümle [`resources/lexicon.tsv`](resources/lexicon.tsv) sözlüğüyle fonemlere çevrilir. Sözlük speechocean762 referans transkripsiyonlarından `scripts/build_lexicon.py` ile üretilmiştir ve 2604 kelime içerir; seçilen cümlelerin tüm kelimeleri sözlükte vardır. Speech Accent Archive paragrafında olup speechocean762'de olmayan 10 kelime CMU sözlüğünden [`resources/lexicon_supplement.tsv`](resources/lexicon_supplement.tsv) dosyasına eklenmiştir. Kayıt modelden geçirilir, iki fonem dizisi ortak biçime çevrilip hizalanır. Her kelime için hedef ve duyulan fonemler, değiştirme/silme/ekleme farkları ve kabul edilebilir farklar (kural numarasıyla) gösterilir. Kurala uymayan farklar kesin hata değil, **olası hata** olarak raporlanır.

`--classifier` ile her hedef fonem için hata sınıflandırıcısının hata olasılığı da gösterilir. Yalnızca eşiği geçen fonemler olası hata sayılır, diğer farklar "fark var, hata sayılmadı" olarak listelenir. Seçenekler:

- `--threshold`: `best_f1` (varsayılan), `baseline_recall` ya da 0–1 arası bir sayı.
- `--target`: hangi etiket tanımıyla eğitilmiş sınıflandırıcının kullanılacağı.

Sınıflandırıcı şimdilik varsayılan değildir. Türk konuşmacılarda transkripsiyondaki hataların çok azını işaretliyor (aşağıda *İlk Türk aksanı testi*).

## Değerlendirme (speechocean762 test kayıtları)

```bash
python scripts/evaluate_speechocean762.py     # transcribe_speechocean762.py çıktısını kullanır
```

Karşılaştırma 2500 test kaydında çalıştırılır ve beş uzmanın fonem etiketleriyle (`scores-detail.json`) karşılaştırılır. Uzman puanlarının ortalaması yerine her fonemdeki oylar kullanılır: işaretleme oranı "yanlış" diyen uzman sayısına göre verilir; precision/recall/F1 için "yanlış fonem" uzman çoğunluğuyla (≥3/5) tanımlanır ve alternatif tanımlar da raporlanır. Tek bir uzmanın diğer dört uzmana karşı başarısı insan referansı olarak verilir.

| Dosya | İçerik |
| --- | --- |
| `evaluation_metrics.json` | Tüm ölçümler: oy gruplarına göre işaretleme oranı, precision/recall/F1, insan referansı, korelasyonlar, yaş grubu ve fonem kırılımları, hata örüntüleri |
| `evaluation_utterances.csv` | Her test kaydı için uzman puanları, sistem sayımları ve model çıktısı |

## Fonem hata sınıflandırıcısı (GOP + uzman etiketleri)

```bash
python scripts/extract_class_scores.py        # her kayıt için kare düzeyinde fonem olasılıkları (~3 dk, GPU) → data/posteriors/
python scripts/train_error_classifier.py      # özellikler, çapraz doğrulama, eğitim ve test
```

Karşılaştırma aracı yalnızca modelin en olası sembolüne bakar ve bu nedenle çok yanlış alarm üretir. Bu adımda modelin kare düzeyindeki olasılıkları kullanılır. Hedef fonemler kayda CTC zorla hizalamasıyla yerleştirilir; kabul kurallarındaki varyantlar da hedef sayılır. Her fonem için şu özellikler çıkarılır (GOP, *goodness of pronunciation*) ([`voxrecte/gop.py`](voxrecte/gop.py)):

- beklenen sesin olasılığı,
- en güçlü rakip sesin olasılığı,
- süreler.

Bunlara fonem, vurgu, kelimedeki konum ve karşılaştırma aracının kararı eklenir. Sınıflandırıcı uzman çoğunluğunun (≥3/5) "yanlış" etiketini tahmin eder:

- Model ve eşik, eğitim kümesinde konuşmacıya göre ayrılmış 5 katlı çapraz doğrulamayla seçilir.
- Test kümesi yalnızca son ölçümde kullanılır.
- wav2vec 2.0 modelinin kendisi değiştirilmez.

| Dosya | İçerik |
| --- | --- |
| `error_classifier_metrics.json` | Çapraz doğrulama sonuçları, eşikler, test ölçümleri (karşılaştırma aracıyla yan yana), özellik önemleri |
| `error_classifier_majority_not_correct_metrics.json` | Aynı ölçümler, hedef "≥3/5 uzman 0 ya da 1 verdi" (`--target majority_not_correct`) |

Varsayılan hedef ana tanımdır (≥3/5 uzman 0 verdi). `--target majority_not_correct` ile belirgin aksanlı sesleri de (1) hata sayan bir sınıflandırıcı eğitilir. Bu model `data/models/error_classifier_majority_not_correct.joblib` dosyasına yazılır.

## İlk Türk aksanı testi (Speech Accent Archive)

```bash
python scripts/prepare_speech_accent_archive.py    # Türkiye doğumlu ve 20 ABD'li anadili İngilizce konuşmacı → data/speech_accent_archive/
python scripts/evaluate_speech_accent_archive.py   # sistem ↔ fonetik transkripsiyon
```

[Speech Accent Archive](https://accent.gmu.edu) (Weinberger, George Mason Üniversitesi, CC BY-NC-SA 4.0) kayıtlarında her konuşmacı aynı İngilizce paragrafı okur. Örneklerin çoğunda bir fonetikçinin dar IPA transkripsiyonu vardır.

- Türkiye doğumlu 42 konuşmacının 23'ü hem Türkçe anadilli hem de transkripsiyonlu; test bu 23 konuşmacıyla yapılır.
- Anadili İngilizce olan 20 ABD'li konuşmacı kontrol grubudur.

Etiketler transkripsiyondan çıkarılır ([`voxrecte/transcription.py`](voxrecte/transcription.py)):

- Transkripsiyondaki işaretler (ötümsüzleşme, soluklama, uzunluk, genizsileşme) atılır.
- Kalan sesler hedef telaffuzla aynı kurallarla hizalanır.
- Transkripsiyonda başka bir ses ya da hiç ses yazılmışsa hedef fonem hata sayılır.

Bu etiketler tek bir transkripsiyoncunun kararıdır, uzman oylaması değildir. Belirgin aksanı da hata sayar; bu yüzden speechocean762'deki ana tanımdan geniştir.

Türk grubunda 5060 fonemin %18,5'i hata olarak etiketli. Sonuçlar:

| Dedektör | İşaretleme | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Karşılaştırma aracı (adım 5) | %15,9 | 0,53 | 0,45 | 0,49 |
| Sınıflandırıcı, ana hedef, F1 eşiği | %0,4 | 0,86 | 0,02 | 0,04 |
| Sınıflandırıcı, 0 ya da 1 hedefi, recall eşiği | %2,9 | 0,67 | 0,11 | 0,18 |

Bulgular:

- Türk konuşmacıların bilinen hataları transkripsiyonda açıkça görülüyor: DH → D, TH → T, Z → S, V → F, W → V.
- Karşılaştırma aracı bu hataların bir kısmını yakalıyor. Örneğin TH hatalarının %87'sini buluyor.
- speechocean762'de eğitilen sınıflandırıcı neredeyse hiç işaretleme yapmıyor:
  - speechocean762'de bu tür değiştirmeler uzman çoğunluğunca nadiren "yanlış" (0) sayılmış. Örneğin modelin DH'yi açıkça başka bir ses olarak duyduğu durumların yalnızca %10'unda ≥3 uzman 0 vermiş.
  - Fonem kimliği sınıflandırıcının en önemli özelliklerinden biri.
  - Sonuç olarak sınıflandırıcının hata önsel bilgisi Türk konuşmacılara aktarılamıyor.
- Sınıflandırıcının sıralama gücü kısmen korunuyor:
  - ortalama precision 0,40 ve 0,48 (rastgele düzey 0,19),
  - konuşmacı düzeyinde transkripsiyondaki hata oranıyla Spearman korelasyonu 0,53–0,68.
- Eşiğin ve fonem önsel bilgisinin Türk uzman etiketleriyle (adım 9) yeniden ayarlanması gerekiyor.
- Kontrol grubunda (anadili İngilizce) karşılaştırma aracı fonemlerin %5,4'ünü işaretliyor. Bu, aracın yanlış alarm düzeyini gösteriyor.

| Dosya | İçerik |
| --- | --- |
| `speech_accent_archive_metrics.json` | Grup başına etiketli hata oranı, dedektörlerin precision/recall/F1 değerleri (tümü, ünsüzler, ünlüler), konuşmacı düzeyi korelasyonlar |
| `speech_accent_archive_phonemes.csv` | Türk grubunda fonem başına hata oranı, en sık yazılan ses, dedektörlerin işaretleme ve recall oranları |
| `speech_accent_archive_speakers.csv` | Konuşmacı başına arşivdeki bilgiler (yaş, İngilizceye başlama yaşı, öğrenme biçimi, yurt dışı süresi) ve oranlar |

## Türk konuşmacı çalışması (adım 8–10)

Kayıt kuralları [`docs/kayit_protokolu.md`](docs/kayit_protokolu.md), uzmanların puanlama kuralları [`docs/etiketleme_kilavuzu.md`](docs/etiketleme_kilavuzu.md) dosyasındadır. Bütün çalışma verisi `data/turkish/` altında tutulur ve git'e eklenmez.

```bash
python scripts/plan_recordings.py                    # okuma planı, okuma listeleri, konuşmacı bilgi tablosu
python scripts/import_recordings.py KLASÖR --speaker T01   # telefon kayıtları → 16 kHz WAV, cümleler kendiliğinden bulunur
python scripts/check_recordings.py [--model]         # dosya, süre, düzey, kırpılma, sessizlik, hizalanma kontrolü
python scripts/summarize_recordings.py                # etiket gelmeden önce sistemin kayıtlardaki çıktısı (doğruluk ölçümü değil)
python scripts/make_labeling_sheets.py --experts 3   # her uzman için Excel puanlama dosyası
python scripts/evaluate_turkish_recordings.py        # uzman uyumu ve sistemin precision/recall/F1 değerleri
python scripts/train_turkish_classifier.py           # sınıflandırıcının Türk etiketleriyle uyarlanması
```

`import_recordings.py` telefonların ses dosyalarını (m4a, 3gp, mp3, ogg, wav) okur ([`voxrecte/importing.py`](voxrecte/importing.py)):

- Uzun kayıtları cümleler arasındaki duraklardan keser.
- Her parçanın hangi cümle olduğunu modelin çıktısını konuşmacının planlı cümleleriyle karşılaştırarak bulur. Bu yüzden okuma sırası ve dosya adları önemli değildir.
- Aynı cümle birden fazla okunduysa son okumayı alır.
- Her kararı `data/turkish/import_log.csv` dosyasına yazar. Belirsiz eşleşmeler `check` olarak işaretlenir. Plandaki hiçbir cümleye uymayan parçalar yazılmaz (`no match, skipped`).

`train_turkish_classifier.py`, Türk uzman etiketleriyle dört yolu karşılaştırır:

- speechocean762 sınıflandırıcısının kendisi,
- aynı sınıflandırıcı, eşiği Türk verisinde seçilmiş,
- yalnızca Türk verisiyle eğitilen yeni sınıflandırıcı,
- speechocean762 ve Türk verisiyle birlikte eğitilen sınıflandırıcı (iki veri eşit ağırlıkta).

Karşılaştırma konuşmacıya göre ayrılmış çapraz doğrulamayla yapılır; her fonemin kararı, o konuşmacıyı hiç duymamış bir modelden gelir. En iyi F1'i veren yol bütün Türk verisiyle yeniden eğitilir ve `data/models/error_classifier_turkish.joblib` olarak kaydedilir. Bu dosya varsa `compare_pronunciation.py --classifier` onu kullanır. Uyarlanmış sınıflandırıcının Türk verisindeki başarısı bu çapraz doğrulama sonuçlarıdır (`outputs/turkish_classifier_metrics.json`). `evaluate_turkish_recordings.py` yalnızca speechocean762 sınıflandırıcılarını ölçer, çünkü uyarlanmış modeli aynı veride ölçmek sonucu iyimser gösterir.

Pilot turu için:

```bash
python scripts/summarize_recordings.py --speakers P01 P02 P03 --suffix _pilot
python scripts/make_labeling_sheets.py --speakers P01 P02 P03 --suffix _pilot
python scripts/evaluate_turkish_recordings.py --suffix _pilot
```

Okuma planı ve dosya adları:

- Pilotta P01–P03 konuşmacıları pilot cümleleri, ana çalışmada T01–T30 konuşmacıları 20 temel cümleyi okur.
- Her konuşmacının okuma sırası ayrı ayrı karıştırılır.
- Dosya adları `T01_C07.wav` biçimindedir: konuşmacı T01, `sentence_selection.csv` sırasıyla 7. cümle.

Puanlama dosyaları:

- Her satır bir hedef fonemdir.
- Ses dosyasının bağlantısı satırda durur.
- Puan sütunu yalnızca 0/1/2 kabul eder.
- Fazladan söylenen sesler ayrı bir sütuna yazılır.
- Kayıtların sırası her uzman için farklıdır.

Değerlendirme şu adımlardan oluşur:

1. Yalnızca bütün uzmanların eksiksiz puanladığı ve not düşmediği kayıtlar kullanılır.
2. Uzmanlar arası uyum Fleiss kappa ile ölçülür.
3. Hata, uzmanların yarısından fazlasının 0 vermesiyle tanımlanır. Alternatif tanımlar da raporlanır.
4. Karşılaştırma aracı ve sınıflandırıcılar aynı fonemlerde ölçülür.
5. Her uzmanın diğer uzmanlara karşı başarısı insan referansı olarak verilir.

| Dosya | İçerik |
| --- | --- |
| `outputs/turkish_recordings_pilot_summary.json` | Pilot kayıtlarında (3 konuşmacı, 15 kayıt, 525 fonem) dedektörlerin işaretleme oranları. Uzman etiketi olmadığı için doğruluk değeri değildir |
| `outputs/turkish_recordings_pilot_phonemes.csv` | Pilot kayıtlarında fonem başına işaretleme oranı ve en sık duyulan farklı ses |
| `outputs/turkish_recordings_pilot_all_sentences_*` | Aynı iki dosya, pilot konuşmacıların 20 temel cümlenin hepsini okuduğu 60 kayıt için (1890 fonem) |
| `outputs/turkish_evaluation_metrics.json` | Uzman uyumu, hata oranları, tanım ve dedektör başına precision/recall/F1 (tümü, ünsüzler, ünlüler), insan referansı |
| `outputs/turkish_evaluation_phonemes.csv` | Fonem başına hata oranı, işaretleme oranı ve recall |
| `data/turkish/evaluation_detail.csv` | Kayıt ve fonem başına oylar ve kararlar (kişisel veriyle aynı yerde, git'e eklenmez) |
| `outputs/turkish_classifier_metrics.json` | Uyarlama yollarının çapraz doğrulama sonuçları (precision/recall/F1, ortalama precision; tümü, ünsüzler, ünlüler), seçilen yol ve eşik |
| `outputs/turkish_classifier_phonemes.csv` | Fonem başına hata oranı ve her yolun işaretleme oranı ile recall değeri |

## Ek çalışma: cümle düzeyi puan tahmini (plan dışı)

Proje planının adımlarından biri değildir; plan çıktılarından ayrı tutulmak için `extras/sentence_scores/` klasöründedir. speechocean762 hazırlandıktan sonra:

```bash
python extras/sentence_scores/extract_features.py        # her kayıt için wav2vec 2.0 katman özellikleri (~3 dk, GPU)
python extras/sentence_scores/train_sentence_scores.py   # Ridge ile uzman puanlarının tahmini
```

Model değiştirilmez; her katmanın zaman ortalaması alınır ve üzerine Ridge regresyonu eğitilir. Katman ve düzenleme katsayısı, eğitim kümesinden ayrılan 15 konuşmacılık doğrulama kümesinde seçilir; test kümesi yalnızca son ölçümde kullanılır. Özellikler `data/features/` klasörüne, sonuçlar `extras/sentence_scores/outputs/` klasörüne yazılır.

| Dosya | İçerik |
| --- | --- |
| `sentence_scores_baseline.json` | Seçilen ayarlar, PCC/MSE sonuçları, katmana göre doğrulama sonuçları |
| `sentence_scores_split.json` | Doğrulama konuşmacıları |
| `sentence_scores_test_predictions.csv` | Test kayıtları için tahminler |

## Proje yapısı

Yeniden kullanılan kod `voxrecte/` paketinde, komut satırı araçları `scripts/` klasöründedir. Script'ler yalnızca girdileri okur, paketi çağırır ve çıktıları yazar.

```
voxrecte/                         Python paketi
  paths.py                        dosya yolları
  text.py                         cümle normalleştirme
  speechocean.py                  speechocean762 okuma
  phonemes.py                     fonem envanteri, model IPA → ortak fonem dönüşümü
  rules.py                        referans fonemler, kabul edilebilir fark kuralları
  alignment.py                    referans ve model fonem dizilerinin hizalanması
  lexicon.py                      telaffuz sözlüğü
  comparison.py                   kayıt ↔ hedef cümle karşılaştırması
  evaluation.py                   uzman fonem etiketleriyle değerlendirme
  gop.py                          kare düzeyi fonem olasılıkları, zorla hizalama, GOP özellikleri
  classifier.py                   hata sınıflandırıcısının özellikleri ve eğitilmiş modelin yüklenmesi
  assessment.py                   bir kayıt: model çıktısı, karşılaştırma kararı, hata olasılıkları
  transcription.py                fonetik transkripsiyondan hata etiketleri (Speech Accent Archive)
  study.py                        Türk konuşmacı çalışması: okuma planı, dosya adları, oylar, uyum
  labels.py                       uzman puanlama dosyaları (Excel)
  importing.py                    telefon kayıtlarının çözülmesi, kesilmesi ve cümlelerin bulunması
  recognizer.py                   ses okuma ve wav2vec 2.0 fonem modeli
  selection.py                    fonem kapsamaya göre cümle seçimi
  files.py                        CSV / JSON yazma
scripts/                          komut satırı araçları
  run_phoneme_baseline.py         Adım 1: fonem tanıma temel testi
  prepare_speechocean762.py       Adım 2: indirme, eşleştirme ve kontrol
  select_sentences.py             Adım 3: okutulacak cümlelerin seçimi
  transcribe_speechocean762.py    Adım 4–6: tüm kayıtlar için model çıktısı
  check_phoneme_map.py            Adım 4: eşleştirmenin gerçek kayıtlarda kontrolü
  build_lexicon.py                Adım 5: speechocean762'den telaffuz sözlüğü
  compare_pronunciation.py        Adım 5: ses + hedef metin → olası fonem farkları
  evaluate_speechocean762.py      Adım 6: test kayıtlarında değerlendirme
  extract_class_scores.py         hata sınıflandırıcısı: kare düzeyi fonem olasılıkları
  train_error_classifier.py       hata sınıflandırıcısı: eğitim ve test
  prepare_speech_accent_archive.py   Türk aksanı testi: Speech Accent Archive örneklerinin indirilmesi
  evaluate_speech_accent_archive.py  Türk aksanı testi: sistem ↔ fonetik transkripsiyon
  plan_recordings.py              Adım 8: okuma planı ve okuma listeleri
  check_recordings.py             Adım 8: kayıtların kontrolü
  make_labeling_sheets.py         Adım 9: uzman puanlama dosyaları
  import_recordings.py            Adım 8: telefon kayıtlarının içe aktarılması
  evaluate_turkish_recordings.py  Adım 10: uzman etiketleriyle değerlendirme
  train_turkish_classifier.py     sınıflandırıcının Türk etiketleriyle uyarlanması
docs/                             kayıt protokolü, etiketleme kılavuzu
extras/sentence_scores/           plan dışı ek çalışma: cümle düzeyi puan tahmini (script'ler ve çıktıları)
tests/                            birim testleri
resources/                        telaffuz sözlüğü ve eki, elle çıkarılan cümleler
outputs/                          üretilen veri çıktıları (CSV / JSON)
reports/                          danışmana teslim edilen raporlar (PDF)
data/                             veri seti, model çıktıları, özellikler, eğitilmiş modeller (git'e eklenmez)
```

## Lisans

Bu depodaki kod [MIT lisansı](LICENSE) ile sunulur. Kullanılan model ([Apache 2.0](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft)) LibriSpeech kayıtları ([CC BY 4.0](https://www.openslr.org/12)), speechocean762 ([CC BY 4.0](https://www.openslr.org/101/)) ve Speech Accent Archive ([CC BY-NC-SA 4.0](https://accent.gmu.edu)) kendi lisanslarına tabidir. Speech Accent Archive kayıtları ve transkripsiyonları depoya eklenmez; yalnızca onlardan hesaplanan toplu sonuçlar `outputs/` klasöründedir.

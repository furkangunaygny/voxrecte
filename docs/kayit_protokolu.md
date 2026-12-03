# Kayıt protokolü (Türk konuşmacı çalışması)

Bu belge kayıtların teknik olarak nasıl alınacağını, adlandırılacağını ve saklanacağını anlatır.
Katılımcı onamı ve etik kurallar etik kurul onayındaki belgelere göre uygulanır.

## 1. Hazırlık

1. Okuma planını üretin. Pilot için 3, ana çalışma için 30 konuşmacı varsayılandır:

   ```
   python scripts/plan_recordings.py --pilot-speakers 3 --speakers 30
   ```

   Komut `data/turkish/` altına şunları yazar:
   - `session_plan.csv`: kim, hangi cümleyi, hangi sırada, hangi dosya adıyla okuyacak
   - `reading_lists/<konuşmacı>.txt`: konuşmacıya verilecek okuma listesi
   - `speakers.csv`: doldurulacak konuşmacı bilgi tablosu

   Var olan dosyalar üzerine yazılmaz.
2. Konuşmacılara yalnızca kod verilir: pilot için `P01, P02, …`, ana çalışma için `T01, T02, …`.
   - Ad, soyad ve iletişim bilgileri `data/turkish/` altına **konmaz**.
   - Kod–kimlik eşleşmesi yalnızca sorumlu araştırmacıda, ayrı ve şifreli bir dosyada tutulur.
3. Pilot kayıtlar ana kayıtlardan önce alınır. Pilotta şunlar sınanır:
   - süre,
   - okuma talimatının anlaşılırlığı,
   - ses düzeyi,
   - etiketleme çalışma sayfası (bkz. `etiketleme_kilavuzu.md`).

## 2. Ortam ve ekipman

| Konu | Kural |
|---|---|
| Ortam | Sessiz, yankısı az bir oda. Kapı ve pencere kapalı, klima ve fan kapalı. Bütün konuşmacılar için mümkünse aynı oda. |
| Mikrofon | Bütün konuşmacılar için aynı mikrofon. Ağızdan 15–20 cm uzakta, ağzın biraz yanında (soluk sesi girmesin). |
| Kayıt biçimi | WAV, tek kanal (mono), 16 bit. 16 kHz ya da daha yüksek örnekleme hızı (44,1/48 kHz de olur; sistem 16 kHz'e çevirir). Mümkünse kayıpsız biçim (WAV) kullanılır. Telefonda kayıpsız seçenek yoksa uygulamanın en yüksek kalitesi seçilir. |
| Ses düzeyi | Konuşma tepe noktaları yaklaşık −12 ile −6 dBFS arasında olmalı; kırpılma (0 dBFS) olmamalı. |
| Kayıt başı ve sonu | Her cümlenin önünde ve arkasında en az 0,5 sn sessizlik bırakılır. |

`speakers.csv` dosyasındaki `microphone` ve `room` sütunlarına kullanılan ekipman ve oda yazılır.

### Telefonla kayıt

Telefon da kullanılabilir. Telefonların kaydettiği m4a, 3gp, mp3 ve ogg dosyaları içe aktarılırken 16 kHz WAV'a çevrilir (bkz. 4. bölüm). Uyulması gerekenler:

- Bütün konuşmacılar için aynı telefon ve aynı ses kayıt uygulaması kullanılır.
- Uygulamada en yüksek kalite seçilir. Seçenek varsa WAV ya da kayıpsız biçim tercih edilir.
- Uçak modu açılır, bildirimler kapatılır.
- Telefon masaya, konuşmacının ağzından 20–30 cm uzağa konur. Elde tutulmaz.
- Mikrofon, genellikle telefonun alt kenarındaki delik, konuşmacıya bakar.
- Bir konuşmacının bütün cümleleri tek bir kayıtta da okunabilir. Bu durumda:
  - cümleler arasında en az 1,5–2 sn ara verilir,
  - yanlış okunan cümle hemen baştan okunur (içe aktarma son okumayı alır).

## 3. Oturum

1. Konuşmacıya okuma listesi verilir. Cümleleri önce bir kez sessizce okuması istenir.
2. Talimat: *"Cümleleri doğal hızınızda, her zamanki gibi okuyun. Takılırsanız durun ve cümleyi baştan okuyun."*
   - Konuşmacıya doğru telaffuz söylenmez, örnek okuma yapılmaz.
3. Kayıtlar plandaki adlarla saklanır: `T01_C07.wav` = konuşmacı T01, cümle C07.
   - C01–C20 ana cümlelerdir. Kodlar, 3. adımdaki `outputs/sentence_selection.csv` sırasıyla aynıdır.
   - Telefonla ya da tek bir uzun kayıtla çalışılıyorsa adlandırmayı içe aktarma komutu yapar (4. bölüm).
     Bilgisayarda doğrudan WAV kaydediliyorsa dosyalar bu adlarla `data/turkish/recordings/<konuşmacı>/` klasörüne konur.
4. Cümle yanlış okunur, yarıda kalır ya da gürültü olursa cümle yeniden kaydedilir.
   - Yalnızca son ve temiz okuma saklanır.
   - Bir yedek cümle (C21–C25) kullanıldıysa bu, `speakers.csv` dosyasının `notes` sütununa yazılır.
5. Oturumdan sonra `speakers.csv` doldurulur:
   - yaş,
   - cinsiyet,
   - İngilizce düzeyi (CEFR),
   - İngilizceye başlama yaşı,
   - eğitim süresi,
   - yurt dışında geçen süre,
   - kayıt tarihi,
   - kaydı alan kişi.

## 4. Telefondan içe aktarma

Bir konuşmacının kayıtları, tek bir uzun dosya ya da cümle başına ayrı dosyalar olarak bir klasöre konur. Ardından:

```
python scripts/import_recordings.py "D:/telefon/T01" --speaker T01 --dry-run   # önce yalnızca kontrol
python scripts/import_recordings.py "D:/telefon/T01" --speaker T01             # yaz
```

Komut her kaydı şu adımlardan geçirir:

1. Kayıt çözülür, 16 kHz mono WAV'a çevrilir.
2. 15 sn'den uzun dosyalar cümleler arasındaki duraklardan kesilir.
3. Her parçanın hangi cümle olduğu modelin çıktısından bulunur. Okuma sırası ve dosya adları önemli değildir.
4. Parça, plandaki adla kaydedilir, örneğin `T01_C07.wav`.
5. Aynı cümle birden fazla okunduysa son okuma alınır.

Her karar `data/turkish/import_log.csv` dosyasına yazılır:

| Durum | Anlamı |
|---|---|
| `ok` | Parça açıkça bir cümleyle eşleşti ve kaydedildi |
| `check` | Eşleşme belirsiz, kaydedildi ama dinlenmeli |
| `no match, skipped` | Parça plandaki hiçbir cümleye uymuyor, kaydedilmedi |
| `earlier take, skipped` | Aynı cümlenin daha sonraki bir okuması var, bu okuma alınmadı |
| `exists, kept` | Dosya zaten vardı, değiştirilmedi (değiştirmek için `--overwrite`) |
| `not found` | Plandaki bu cümle kayıtta bulunamadı |

Cümle içindeki uzun duraklar yüzünden bir cümle ikiye bölünürse parçalar birleştirilir. Kesme yine de yanlışsa `--min-pause-s` değeri büyütülerek, örneğin 1,5, komut yeniden çalıştırılır.

## 5. Kayıt kontrolü

Her oturumdan sonra, konuşmacı henüz oradayken kontrol çalıştırılır. Böylece sorunlu kayıt hemen yinelenebilir:

```
python scripts/check_recordings.py           # dosya, süre, düzey, kırpılma, sessizlik
python scripts/check_recordings.py --model   # ek olarak cümlenin kayda hizalanıp hizalanmadığı
```

Sonuçlar `data/turkish/recording_check.csv` dosyasına yazılır. Sorun türleri:

| Sorun | Anlamı |
|---|---|
| `missing` | Planlanan dosya yok |
| `unreadable` | Ses dosyası okunamıyor |
| `sample_rate` | Örnekleme hızı 16 kHz'in altında |
| `duration` | Kayıt 1 sn'den kısa ya da 15 sn'den uzun |
| `clipping` | Örneklerin %0,1'inden fazlası tam ölçekte; kayıt düzeyi çok yüksek |
| `too_quiet` | Konuşma düzeyi −35 dBFS'nin altında |
| `no_silence` | Konuşmanın önünde ya da arkasında 0,2 sn'den az sessizlik var; kayıt fazla sıkı kesilmiş |
| `not_aligned` | Yalnızca `--model` ile. Hedef cümle kayda hizalanamadı: büyük olasılıkla başka bir cümle okunmuş ya da kayıt boş |
| `unplanned` | Kayıt klasöründe planda olmayan bir dosya var. Büyük olasılıkla dosya adı yanlış yazılmış |

## 6. Saklama ve yedekleme

- Bütün çalışma verileri `data/turkish/` altında tutulur. Bu klasör git'e girmez, GitHub'a gönderilmez.
  Veriler şunlardır:
  - kayıtlar,
  - konuşmacı bilgileri,
  - uzman etiketleri,
  - ayrıntılı değerlendirme dosyaları.
- `data/turkish/` şifreli bir diskte durur, örneğin BitLocker ile şifrelenmiş bir sürücüde.
- Her oturumdan sonra şifreli bir ikinci ortama yedek alınır (şifreli harici disk ya da kurumun onayladığı depolama).
  Yedek, asıl kopyadan ayrı bir yerde saklanır.
- Kod–kimlik eşleşme dosyası kayıtlarla aynı yerde tutulmaz.
- Kayıtlar ve kişisel veriler, etik onaydaki süre dolunca ve onaydaki yöntemle silinir.
- Depoya yalnızca kişisel veri içermeyen toplu sonuçlar girer: `outputs/turkish_evaluation_*`.

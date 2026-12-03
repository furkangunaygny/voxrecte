# Etiketleme kılavuzu (uzmanlar için)

Bu çalışmada Türk konuşmacılar İngilizce cümleler okudu. Sizden, her kayıttaki **her hedef sesi**
dinleyip puanlamanızı istiyoruz. Puanlarınız, otomatik telaffuz değerlendirme sisteminin doğruluğunu
ölçmek için doğru cevap (referans) olarak kullanılacak.

## Çalışma sayfası

Size `E1.xlsx` gibi bir Excel dosyası verilir. Dosyadaki her satır bir kaydın bir hedef sesidir.

| Sütun | İçerik |
|---|---|
| Sıra | Kaydın sayfadaki sırası. Kayıtların sırası her uzman için farklıdır. |
| Kayıt | Ses dosyasının adı. Tıklayınca kayıt açılır. Dosyanın `recordings` klasörüyle aynı yapıda durması gerekir. |
| Cümle | Konuşmacının okuması gereken cümle. |
| Kelime | Sesin geçtiği kelime. |
| Ses / IPA | Hedef ses: ARPAbet sembolü ve yaklaşık IPA karşılığı. |
| **Puan** | Sizin puanınız: 0, 1 ya da 2. |
| **Araya giren ses** | Fazladan söylenen ses (aşağıya bakın). |
| **Not** | Kayıtla ilgili sorunlar ve açıklamalar. |

Gizli `key` sütununu değiştirmeyin ve silmeyin. Satırları sıralayabilir ya da filtreleyebilirsiniz.

## Hedef sesler

Hedef sesler, kelimelerin standart sözlük telaffuzundan alınmıştır. Referans aksan karışıktır, yani
Amerikan ya da İngiliz telaffuzu olabilir. Bu yüzden:

- İngiliz ve Amerikan söyleyiş farkları **hata sayılmaz**. Örnekler:
  - *r* sesinin ünlüden sonra söylenmemesi,
  - *water* kelimesindeki "t"nin çırpma sesi gibi (ɾ) söylenmesi,
  - *not* kelimesinde ɑ / ɒ farkı.
- Vurgusuz hecelerdeki ünlünün ə'ya ya da ɪ'ya indirgenmesi doğal telaffuzdur, **hata değildir**.
- Kelimenin bilinen başka bir doğru telaffuzu kullanıldıysa, örneğin *either* için iː ya da aɪ, ses doğru sayılır.

## Puanlar

| Puan | Anlamı | Örnek |
|---|---|---|
| **2** | Doğru söylenmiş. Ana dili İngilizce olan bir dinleyici bu sesi doğal bulur. | |
| **1** | Doğru ses, ama belirgin aksanla. Ses tanınıyor, başka bir sesle karışmıyor. | Kelime sonundaki *z*'nin biraz ötümsüzleşmesi; Türkçe *r* gibi tek dokunuşlu ya da titrek *r*; ünlü uzunluğunun biraz farklı olması |
| **0** | Yanlış ses ya da ses yok. Başka bir ses söylenmiş, ya da ses tamamen atlanmış. | *think* → "tink" (θ → t); *this* → "dis" (ð → d); *we* → "vi" (w → v); *bags* → "beks" (z → s, g → k); *ship* → "sip" (ʃ → s); ses atlanmış |

1 ile 0 arasında kararsız kalırsanız şunu sorun: *"Bu ses başka bir İngilizce sesle karışıyor mu,
kelimeyi başka bir kelimeye mi dönüştürüyor?"* Cevap evetse puan 0'dır. Ses yalnızca yabancı
duyuluyorsa puan 1'dir.

## Fazladan söylenen sesler

Konuşmacı hedefte olmayan bir ses eklediyse, eklenen sesi **ondan önceki hedef sesin satırındaki**
"Araya giren ses" sütununa yazın. Örnekler:

- *speak* → "ispik": İ, kelimenin ilk sesinden önce eklenmiş. İlk sesin satırına `ɪ (önce)` yazın.
- *bags* → "begsı": kelime sonuna ünlü eklenmiş. Son sesin (Z) satırına `ə` yazın.

Eklenen ses, hedef seslerin puanını değiştirmez.

## Kayıt sorunları

Kaydın ilk satırındaki "Not" sütununa sorunu yazın. Sorunlu kayıtlar şunlardır:

- kayıt bozuk ya da duyulmuyor,
- başka bir cümle okunmuş,
- cümle yarıda kesilmiş.

O kaydın puanlarını boş bırakabilirsiniz. Not yazılmış kayıtlar değerlendirmeye alınmaz.

Kelimenin bir kısmı tekrar edilmiş ya da konuşmacı takılmışsa (ör. "th– this") **son ve tam
söyleyişi** puanlayın.

## Çalışma kuralları

- Kayıtları **bağımsız** puanlayın. Diğer uzmanlarla puan paylaşmayın, birlikte dinlemeyin.
- Kulaklıkla, sessiz bir ortamda dinleyin. Bir kaydı istediğiniz kadar tekrar dinleyebilirsiniz.
- Otomatik sistemin çıktısına bakmayın. Size verilmez, puanlamadan önce de görülmemelidir.
- Uzun oturumlarda ara verin. Yorgunluk tutarlılığı düşürür.
- Önce pilot kayıtlar puanlanır. Pilottan sonra uzmanlar arası uyum hesaplanır, uyuşmazlıklar
  konuşularak bu kılavuz netleştirilir. Ana kayıtlar kılavuzun son hâliyle puanlanır.

## Teslim

Doldurduğunuz dosyayı adını değiştirmeden geri gönderin (`E1.xlsx`). Dosya, araştırmacı tarafından
`data/turkish/labels/` klasörüne konur ve şu komutla değerlendirilir:

```
python scripts/evaluate_turkish_recordings.py            # ana kayıtlar
python scripts/evaluate_turkish_recordings.py --suffix _pilot   # pilot turu (E1_pilot.xlsx …)
```

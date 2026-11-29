# Aşama 8 — Kişi 1: deney matrisi, bölmeler ve model koşuları

**Durum:** Ana deney ve seed duyarlılığı deneyi gerçek verilerle başarıyla tamamlandı. 960/960 model koşusu başarılı. Kişi 2 ve Kişi 3 için çıktı dosyaları hazır.

## 8.1 — Önceden sabitlenen deney protokolü

- Seçim/ileri ay: Haziran 2015–Ağustos 2016 (15 ay). Bölmeler `target_date` üzerinden başlangıç dahil, bitiş hariç. Gün d sonunda d+1 hedefi; gün d'den sonraki ölçümler özellik değildir. Hedefte en az 18 geçerli saat gerekir; hedef doldurulmaz.
- Temel eğitim, doğrulama başlangıcından önceki 12 ay; doğrulama, seçim ayından önceki 3 ay. Eğitim ve doğrulama bitişi ileri ayın başlangıcını aşamaz. 24 aylık ilk eğitimde istenen başlangıç 2013-03-01; ortak 28 günlük pencere kuralından dolayı en erken hedef tarihi 2013-03-29'dur. Tarih aralığı yapay olarak uzatılmaz; bu 28 hedef takvim gününün farkı `splits.csv` içinde gösterilir.
- Adaylar ve sabit ayarlar `configs/stage8.json` içinde Aşama 6 pilotundan kopyalanmıştır. Ana seçim metriği istasyon MAE'lerinin eşit ağırlıklı ortalaması, yardımcı metrik istasyon RMSE'lerinin eşit ağırlıklı ortalamasıdır (µg/m³). MAE eşitliği mutlak 1e-9 toleransla; sadelik sırası Persistence, Ridge, Random Forest, XGBoost. Model performansını gördükten sonra hiperparametre veya seed seçimi yapılmaz. Tahminler Aşama 6 ile uyumlu olarak kırpılmaz.
- Her öğrenen modelde medyan, kategori kodlayıcı ve Ridge ölçekleyicisi yalnız o koşunun eğitim kümesinde fit edilir. PM2.5 ve meteoroloji geçmişi istasyon bazında ileri doldurulur; başlangıç ortak sınırı ve geçerli hedef koşulu tüm pencerelerde korunur. 7/14/28 günlük pencerede PM2.5 gecikmeleri 0..w-1, özet ve kapsama penceresi w gündür. Persistence aynı d günü/son gözlenen PM2.5 kuralını kullanır; geçmiş penceresi ayarı bu basit adayın tanımını değiştirmez. Satır sayıları ve anahtar farkları ölçülür, eşit olduğu peşinen varsayılmaz.
- Eylül 2016–Şubat 2017 kilitli nihai test hedefleri modele ve skora girmez. Ham veri/Stage 4 hedef karşılaştırması bütün arşiv için bütünlük kontrolüdür, model seçimi değildir. İleri ay içinde günlük tahminler o günün sonuna kadar gerçek gözlemleri kullanabilir; model yeniden fit edilmez.

| setup_id | Eğitim ayı | Doğrulama ayı | Geçmiş gün | Sınanan etken |
|---|---:|---:|---:|---|
| base | 12 | 3 | 7 | Referans |
| train18 | 18 | 3 | 7 | Eğitim süresi |
| train24 | 24 | 3 | 7 | Eğitim süresi |
| val1 | 12 | 1 | 7 | Doğrulama süresi |
| val2 | 12 | 2 | 7 | Doğrulama süresi |
| hist14 | 12 | 3 | 14 | Özellik geçmişi |
| hist28 | 12 | 3 | 28 | Özellik geçmişi |

Aşama 8.1 matrisi, 105 doğrulama kurulumu × 4 aday = 420 model koşusu içerir. Kişi 2'nin istediği ileri ay referansı için her ay dört aday ortak son 12 ay ve 7 gün özellik tanımıyla yeniden fit edilir (`forward_common`). Bu 60 koşu ayrıca planlanmıştır. Toplam ana koşu sayısı 480. İleri ay modelleri hangi adayın seçildiğine bağlı değildir; dört adayın tümü değerlendirilir. Kişi 2 A/B/C kurallarını sadece doğrulama skorlarına uygulamalı, ileri ay sonuçlarını yalnız geriye dönük karşılaştırmada kullanmalıdır.

### Seed, tekrar ve başarısızlık politikası

Ana deney tüm ay/kurulum/model koşularında seed 42, tek ana tekrar. Seed 43 ile aynı matrisin ayrı dizine çalıştırılması, önceden tanımlanmış duyarlılık deneyidir; birincil kazananlar seed 43 sonucuna göre yeniden seçilmez. Seed 42 tekrar üretim kontrolü gerekirse yine ayrı dizinde yapılır; anahtarlar, tahminler ve skorlar kaydedilen toleranslarla karşılaştırılır. Aşama 6 denetimindeki RF platform farkı nedeniyle platformlar arasında birebir tekrar üretim garanti edilmez. Başarısız koşular atlanarak geçerli sonuç üretilmez: log kaydedilir, işlem sonunda başarısız çıkış yapılır; Kişi 2 eksik koşulu tam sonuç olarak kullanmamalıdır. Boş bölme veya eksik istasyon koşuyu başarısız yapar. Durdurulmuş/eksik bir dizinin üzerine yazılmaz; `--output` ile yeni dizin kullanılır. Otomatik kaldığı yerden devam etme özelliği yoktur.

## Çalıştırma (repo kökünden)

Linux:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
# Veri veya günlük hedef CSV yoksa:
python src/stage4.py --download
python tests/test_stage8.py -v
python src/stage8.py --plan-only
python src/stage8.py --debug
python src/stage8.py
# Kişi 3 ile önceden belirlenen ayrı seed duyarlılığı çalıştırılacaksa:
python src/stage8.py --sensitivity
```

Windows PowerShell: `.\.venv\Scripts\python.exe` komutunu yukarıdaki `python` yerine kullan. `.venv` yoksa önce `python -m venv .venv` çalıştır. Var olan ham veri ve günlük hedef dosyasının hash/anahtar kontrolleri çalıştırıcı tarafından yapılır. `--plan-only` veri gerektirmez, 480 koşuluk planı `reports/stage8/primary_plan/` altına yazar. `--debug` yalnız Haziran 2015'in 32 koşusunu gerçek ayarlarla `reports/stage8/primary_debug/` altına yazar. Tam ana koşu `reports/stage8/primary/`, seed 43 ise `reports/stage8/sensitivity_seed43/`. Bunlar ayrı dizinlerdir; tekrar için `--output reports/stage8/primary_repeat` gibi **yeni** bir dizin seçin. Tam koşu süresi makineye bağlı; debug koşusu ile ölçülebilir. Git'e yalnız incelenen teslim dosyaları eklenmeli, ham veri/venv eklenmemelidir.

## Kişi 2 ve Kişi 3'e aktarım

`status.json` değeri `complete` ve `checks.json` içinde `completed_model_runs: 480` olmadan ana deney tamamlanmış sayılmaz. `experiment_matrix.csv`, `run_settings.json`, `predictions.csv`, `scores.csv`, `splits.csv`, `coverage.csv`, `feature_dictionary.csv`, `environment.json`, `run_log.csv`, `checks.json` ve `status.json` tam koşu sırasında üretilir. Ayrıntılı şema: [veri sözlüğü](data_dictionary_kisi1.md).

Kişi 2'ye: `predictions.csv`, `scores.csv`, `coverage.csv`, `run_settings.json`, sözlük ve kontrol durumu. Doğrulama tablosu `phase == validation`; ortak ileri ay referansı `phase == forward` ve `setup_id == forward_common`. Kişi 3'e: yukarıdakilere ek olarak `experiment_matrix.csv`, `splits.csv`, `environment.json`, `run_log.csv`, `checks.json`, duyarlılık ayrı dizini (çalıştırılmışsa). Her iki kişi de tam sonuçtan önce planı inceleyebilir. Bu aşama 8.2/8.3 ve Word Aşama 8 kontrol hücrelerini doldurmaz; bunlar Kişi 3'ün işi.

## Nihai deney ve doğrulama sonuçları

| Kontrol | Seed 42 | Seed 43 |
|---|---:|---:|
| Başarılı model koşusu | 480/480 | 480/480 |
| Tahmin satırı | 410.480 | 410.480 |
| Başarısız koşu | 0 | 0 |
| Çalışma süresi | 7 dk 20 sn | 7 dk 56 sn |

- Toplam 960 başarılı model koşusu.
- Toplam 820.960 tahmin satırı.
- 15/15 otomatik test başarılı.
- Ortak model anahtarları doğrulandı.
- Kilitli nihai test dönemi dışlandı.
- Veri sızıntısı kontrolleri başarılı.
- Kaydedilen tahminlerden skorlar yeniden hesaplandı.
- Aşama 4 hedefleri ile veri uyumu doğrulandı.
- 7/14/28 günlük özellik matrisleri 14.715 satır içeriyor.

İlk 24 aylık eğitim penceresindeki ortak ısınma sınırı
splits.csv dosyasında kayıtlıdır.

Ana deney: primary/
Seed duyarlılığı: sensitivity_seed43/

Kişi 2'nin F/R ve A/B/C analizleri ile Kişi 3'ün
bağımsız denetimi ve ablation değerlendirmesi
bu teslimin kapsamı dışındadır.

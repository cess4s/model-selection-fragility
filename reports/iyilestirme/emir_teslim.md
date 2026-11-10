# Emir teslim notu — Aşama 4-5 veri doğruluğu ve eksiklik analizi

Tarih: 2026-11-10 · Hazırlayan: Emir · Görev: "emir görev.pdf" (Aşama 4-5 iyileştirme planı)

## 1. Denenen ortam ve kurulum

Ayrı Python 3.13 sanal ortamı (`.venv`, proje kökünde) oluşturuldu ve kurulum **gerçekten çalıştırıldı**:

- Python 3.13.0 (Windows, `AppData\Local\Programs\Python\Python313`); platform Windows-10 (19045)
- pandas 3.1.0 · numpy 2.5.4 · matplotlib 3.10.6 · python-docx 1.2.0
- **SciPy 1.18.1 eklendi** (Spearman hesabında kullanılıyor; numpy 2.5.4 ile uyumlu, kurulumda doğrulandı) → `requirements.txt` güncellendi
- UCI arşivi indirildi; SHA-256 = `b04da438…e33c4` (29.10.2026'daki kayıtla **birebir aynı** → kaynak veri değişmemiş)

Furkan için README'ye yazılacak doğrulanmış komutlar (repo kökünde):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/stage4.py --download
.\.venv\Scripts\python.exe src/stage5.py
.\.venv\Scripts\python.exe tests/test_daily_target_rules.py
.\.venv\Scripts\python.exe tests/test_data_checks.py
.\.venv\Scripts\python.exe tests/test_meteorology_rules.py
```

## 2. Çalıştırılan akış ve kontrol sonuçları

1. `src/stage4.py --download` → **başarılı**: 420.768 satır, 12 istasyon, 17.532 günlük satır, 368 gün <18 saat, 17.152 geçerli hedef; split: eğitim 13.956 / doğrulama 1.080 / test 2.116.
2. `src/stage4.py` (indirmesiz) → **başarılı**: mevcut arşiv manifest SHA-256'sı ile doğrulandı.
3. `src/stage5.py` → **başarılı**: tüm tablolar, 5 figür, `summary.json` ve ilerleme Word belgesi güncellendi.
4. Hedef doğrulaması (Aşama 4 CSV ↔ Aşama 5 yeniden hesaplama): **17.152 = 17.152 satır**; `(station, date, target_date)` anahtar kümeleri, split değerleri, `pm25_mean`, `pm25_hours` ve hedefler **birebir eşleşiyor**; sayısal maks |fark| = **0.0** (tolerans rtol=atol=1e-9, NaN=NaN kabul edilir).
5. Sentetik testler: **18/18 kontrol geçti** (17 saat geçersiz / 18 saat geçerli; eksik ertesi gün başka günle eşleşmiyor; istasyonlar karışmıyor; bozuk hash, eksik manifest, tekrarlı saat, eksik saat hataları açıklayıcı; yağış senaryoları; kesinti istasyon sınırında sıfırlanıyor).

Geliştirme sırasında yakalanan 2 hata (veri hatası değil, kod hatası; ikisi de düzeltildi): yeni doğrulayıcının NaN gün ortalamalarını (`<18` saatlik günler) karşılaştıramaması ve `stage5.py`'de `zipfile` importunun eksik kalması.

## 3. Değişen dosyalar

Kod:

- **`src/rawdata.py` (yeni)**: iki aşamanın ortak tek kural kaynağı — arşiv indirme + SHA-256 doğrulama, 12 istasyon CSV kuralı, beklenen satır sayısı, tekrarlı istasyon-saat ve eksik zaman damgası kontrolleri, 18 saat kuralı + ertesi gün hedef eşleştirme + split.
- **`src/stage4.py`**: ortak modülü kullanıyor; `summary.json`'a `checks` bloğu, `environment.json`'a SciPy sürümü eklendi.
- **`src/stage5.py`**: `load_raw_data` ortak modüle geçti (Aşama 5 artık eksik zaman damgası kontrolünü de yapıyor); manifest yoksa hash kontrolü **sessizce atlanmıyor**, açık hata + çözüm mesajı veriliyor; `met_hours` (yalnız TEMP sayısıydı) kaldırıldı, yerine değişken başına geçerli saat sayıları ve kapsama oranları geldi; tamamen eksik yağış günü toplamı 0 değil NaN; kesinti koşuları istasyon sınırında sıfırlanıyor; hedef doğrulaması yalnız satır sayısına bakmıyor.
- **`requirements.txt`**: `scipy==1.18.1` eklendi.
- **`tests/` (yeni)**: 3 sentetik test takımı, 18 kontrol — gerçek ham arşive dokunmaz, tekrar çalıştırılabilir.

Veri/rapor (git tarafından izlenen):

- `data/raw/manifest.json`: yalnız `downloaded_at_utc` (2026-11-10T14:10:41Z) güncellendi; SHA-256 aynı.
- `reports/stage4/summary.json`: +`checks` bloğu; diğer tüm alanlar eskiyle birebir aynı.
- `reports/stage4/environment.json`: python 3.13.0 / Windows-10 (önceki makinede 3.13.5 / Windows-11 idi), +`scipy`.
- `reports/stage5/summary.json`: +`data_checks`, +`target_verification`; diğer tüm alanlar aynı.
- `reports/stage5/missingness_summary.csv`: +`mean_daily_coverage_24h` kolonu. Tek kozmetik fark: `station` ve `wd` dtype etiketi `object` → `str` (pandas string dtype; değerler aynı).
- `reports/stage5/station_missingness_and_regimes.csv`: +7 kapsama kolonu (aşağıda); eski kolonlar aynı.
- `head.csv`, `schema.csv`, `feature_distributions.csv`, `correlations_and_lags.csv`, `monthly_regime_summary.csv`, `anomalies_and_leakage_audit.csv`: içerik aynı (yalnız satır sonu farkı).
- 5 PNG figür: piksel piksel aynı (yeniden üretimden kaynaklı bayt farkı var, içerik aynı).
- `reports/Proje_Ilerleme_Belgesi_Ilk_Dort_Asama.docx`: Aşama 5 çalışması güncelledi; içerik ve MD5 (`723d813c…`) eskiyle **birebir aynı** (yedeği `.tmp-stage4/emir_baseline_20261110/` içinde).
- `docs/` değiştirilmedi. `README.md` ortak düzenlemesi Furkan'a bırakıldı (komutlar yukarıda).

## 4. Değişen sonuç sayıları

Değişen **veri** sayısı yok: 420.768 / 12 / 17.532 / 368 / 17.152 / 13.956 / 1.080 / 2.116 ve tüm dağılım, kapsama ve korelasyon istatistikleri eskiyle birebir aynı (kaynak arşiv SHA-256'sı değişmediği için beklenen sonuç budur). Değişiklikler yalnızca yukarıdaki kozmetik/ortam ve eklenen kolonlardır.

## 5. Yahya için: günlük tablo, kapsama alanları ve hedef doğrulama

`data/processed/daily_targets.csv` kolonları: `station`, `date` (tahmin günü d), `pm25_mean` (d günü ortalaması; en az 18 geçerli saat yoksa NaN), `pm25_hours`, `target_date` (d+1), `target_pm25_next_day` (aynı istasyonun takvimde tam ertesi gününün ortalaması; eksikse doldurulmaz), `split` (hedef tarihine göre train/validation/test).

Aşama 5 çıktılarındaki yeni günlük kapsama alanları (geçerli saat / beklenen 24 saat):

- Günlük tabloda: `<var>_coverage_24h` — PM2.5, PM10, SO2, NO2, CO, O3, TEMP, PRES, DEWP, RAIN, WSPM, wd.
- `station_missingness_and_regimes.csv`'de istasyon bazlı ortalamalar: `pm25_daily_coverage_mean`, `temp_daily_coverage_mean`, `pres_daily_coverage_mean`, `dewp_daily_coverage_mean`, `rain_daily_coverage_mean`, `wspm_daily_coverage_mean`, `wd_daily_coverage_mean` (istasyonun tüm günlerindeki günlük kapsamanın ortalaması; ör. PM2.5: Aotizhongxin 0.9736, Wanliu 0.9891).
- `missingness_summary.csv`'de: `mean_daily_coverage_24h` (değişken başına; ör. PM2.5 0.9792, TEMP 0.9991, wd 0.9957).

Hedef doğrulama sonucu: Aşama 4 CSV'si ile Aşama 5 yeniden hesaplaması anahtar, hedef ve split bazında birebir eşleşiyor; maks |fark| = 0.0 (tolerans 1e-9).

## 6. Furkan için: artık doğrudan hesaplanan istatistikler ve kolon anlamları

- `met_hours` kaldırıldı (yalnız TEMP'i sayıyordu ama tüm meteorolojiyi kapsıyor gibi görünüyordu). Yerine her değişken için ayrı geçerli saat sayıları: `temp_hours`, `pres_hours`, `dewp_hours`, `rain_hours`, `wspm_hours`, `wd_hours` (ayrıca `pm25_hours`, `pm10_hours`, `so2_hours`, `no2_hours`, `co_hours`, `o3_hours`).
- Kapsama oranları doğrudan hesaplanıyor: `<var>_coverage_24h` = geçerli saat / 24. 18 saat kuralı yalnız PM2.5 hedefinde; diğer değişkenlerde eşik uygulanmadı, yalnız kapsama raporlanıyor.
- `rain_sum`: gün içinde hiç geçerli yağış saati yoksa **NaN** (0 değil). Kısmen gözlenen günlerde toplam yalnız gözlenen saatleri içeriyor; tam gün yağışı gibi okunmaması için yanında `rain_coverage_24h` var.
- Kesinti (ardışık eksik saat) uzunlukları istasyon sınırında sıfırlanıyor; iki istasyonun eksik blokları tek koşu sayılmıyor.

## 7. Yedek ve karşılaştırma

Deneme öncesi eski `reports/stage4`, `reports/stage5` ve ilerleme belgesinin yedeği: `.tmp-stage4/emir_baseline_20261110/` (git dışı, geçici). Karşılaştırmalar bu klasöre göre yapıldı.

## 8. Kapsam notu

Kapsam dışı tutuldu (görev tanımına göre): model eğitimi, tam model özellik matrisi, imputasyon modeli ve Aşama 6. Nedensel doldurma bu görevde uygulanmadı; uygulanmış gibi raporlanmadı.

# Model selection fragility

Beijing hava kalitesi verisinde ertesi gün PM2.5 tahmini üzerinden model seçiminin analiz kararlarına duyarlılığını inceleyen ders projesi.

## Kurulum ve raporlama (Aşama 4–5)

Komutları **proje kökünde** (`README.md` ile aynı dizinde) çalıştırın. Python 3.13 önerilir; bağımlılıklar `requirements.txt` içinde sabitlenmiştir. Aşama 4–5 için GPU gerekli değildir.

### Windows / PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/stage4.py --download
.\.venv\Scripts\python.exe src/stage5.py
.\.venv\Scripts\python.exe src/stage5.py --update-docx
.\.venv\Scripts\python.exe src/stage5.py --docx-only
```

### Linux / macOS

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/stage4.py --download
.venv/bin/python src/stage5.py
.venv/bin/python src/stage5.py --update-docx
.venv/bin/python src/stage5.py --docx-only
```

macOS'ta Aşama 6 XGBoost için `libomp` gerekebilir; bu Aşama 4–5 raporlamasının ön koşulu değildir. `python3.13` bulunamazsa kurulu uyumlu Python sürümünün yürütülebilir dosyasını kullanın; sabit bağımlılıklar kurulamıyorsa sürüm uyumunu doğrulayın.

### Üç işlemin ayrımı

1. **Ham veri indirme ve günlük hedef tablosu:** `src/stage4.py --download`. UCI'nin resmi arşivi `data/raw/beijing.zip` olarak indirilir ve SHA-256 doğrulaması yapılır; `data/processed/daily_targets.csv`, `reports/stage4/` çıktıları üretilir. Sonraki çalıştırmalar için `--download` atlanabilir.
2. **Yalnız analiz + tablolar + grafikler:** `src/stage5.py`. Aşama 4 hedefleriyle tutarlılık kontrolünden sonra `reports/stage5/` altında 6 CSV, `summary.json` ve 5 PNG güncellenir. **Word belgesi değiştirilmez.**
3. **Analiz + isteğe bağlı Word güncelleme:** `src/stage5.py --update-docx`. Aynı Aşama 5 çıktıları yeniden üretilir; ardından yalnız `reports/Proje_Ilerleme_Belgesi.docx` içindeki **Aşama 5** bölümleri doğrulanıp atomik olarak güncellenir. Word biçimi/alanları eksikse açık hata verilir; analiz çıktıları yine üretilmiş olur. Önce önemli Word dosyalarınızın yedeğini alın.

Ham veri indirmeden **yalnız Word** güncellemek için `src/stage5.py --docx-only` komutunu kullanın; ön koşul, güvenilir ve güncel `reports/stage5` CSV/JSON dosyalarının mevcut olmasıdır. `--docx-only` ve `--update-docx` aynı anda kullanılamaz.

Rapor metinleri `reports/stage5/summary.json`, `missingness_summary.csv`, `feature_distributions.csv` ve `monthly_regime_summary.csv` üzerinden beslenir. `reports/iyilestirme/furkan_teslim.md`, ayrıntılı grafik–tablo eşlemesini ve test sınırlarını içerir. Kaynak şablon `docs/` altında değişmeden korunur.

### Testler

```sh
.venv/bin/python tests/test_daily_target_rules.py
.venv/bin/python tests/test_data_checks.py
.venv/bin/python tests/test_meteorology_rules.py
.venv/bin/python tests/test_window_and_eda_rules.py
.venv/bin/python tests/test_stage5_reporting.py
```

Windows'ta `.venv/bin/python` yerine `.\.venv\Scripts\python.exe` kullanın. Sentetik birim testleri ham veriyi indirmeden çalışır. Tam Aşama 4/5 yeniden üretim testi için resmi UCI arşivi, günlük hedef CSV ve bağımlılıklar gereklidir. ZIP paketinde ham veri yoksa önce `src/stage4.py --download` çalıştırılmalıdır.

## Aşama 6 çalıştırma (üç aylık baseline pilotu)

Aşama 4 ile ham arşiv ve günlük hedef tablosu hazırlandıktan sonra, güncel `requirements.txt` paketlerinin kurulu olduğu Python 3.13 ortamında repo kökünden çalıştırın. macOS’ta XGBoost için OpenMP çalışma zamanı (`libomp`) gerekir.

```sh
python src/stage6.py --config configs/stage6.json
```

Komut Haziran, Eylül ve Aralık 2015 için Persistence, Ridge, Random Forest ve XGBoost modellerini çalıştırır. Sonuçlar ve tekrar üretim kontrolleri `reports/stage6/` altında kaydedilir. Özellik sözlüğü, bölmeler ve istasyon bazında eşit ağırlıkla hesaplanan skorlar [pilot raporunda](reports/stage6/baseline_report.md) yer alır.

## Aşama 8 deney, seçim kırılganlığı analizi ve bağımsız denetim

- **Kişi 1 (deney matrisi ve model koşuları):** [Kişi 1 protokolü](reports/stage8/README_kisi1.md) ve [çıktı sözlüğü](reports/stage8/data_dictionary_kisi1.md).
- **Kişi 2 (seçim kırılganlığı $F(t)$, ileri ay kaybı $R(t)$ ve A/B/C karşılaştırması):** [Ön-kayıtlı seçim protokolü](reports/stage8/kisi2/secim_kurallari_protokolu.md) ve [15 aylık analiz raporu](reports/stage8/kisi2/README.md) (`python src/analyze_stage8_kisi2.py`).
- **Kişi 3 (ablation ve bağımsız denetim):** [Kişi 3 teslimi](reports/stage8/kisi3/README.md) altı pencere karşılaştırmasını, seed duyarlılığını ve bağımsız kontrol listesini içerir.

## Ekip için veriye erişim

Ham arşiv ve üretilen CSV, boyutları ve yeniden üretilebilir olmaları nedeniyle Git'e eklenmez. Repoyu klonladıktan sonra yukarıdaki **Aşama 4 çalıştırma** komutlarını repo kökünde çalıştırın. `--download` komutu hem veriyi indirir hem de günlük hedef dosyasını üretir.

- [Resmî veri sayfası](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data)
- [Ham veri arşivini doğrudan indir](https://archive.ics.uci.edu/static/public/501/beijing%2Bmulti%2Bsite%2Bair%2Bquality%2Bdata.zip)
- Üretilen dosyanın bilgisayarınızdaki yolu: `data/processed/daily_targets.csv`.
- [Beklenen çıktı özeti (Aşama 4)](reports/stage4/summary.json): 17.152 satır; eğitim 13.956, doğrulama 1.080, test 2.116.
- [Beklenen EDA özeti (Aşama 5)](reports/stage5/summary.json): dağılım, eksiklik, pencere kapsama (16.831 aday istasyon-günü; nihai modelleme örneklemi değil), istasyon korelasyonu ve anomali teşhisleri.
- [Kaynak ve bütünlük kaydı](data/raw/manifest.json): arşivin SHA-256 değeri ve indirme bilgisi.

Üretilen CSV için ayrıca bir çevrimiçi indirme bağlantısı yoktur; dosya bu komutlarla yerel olarak oluşturulur. Python'da okumak için repo kökünden, proje ortamında:

```python
import pandas as pd

daily = pd.read_csv(
    'data/processed/daily_targets.csv',
    parse_dates=['date', 'target_date'],
)
print(daily.shape)
print(daily.head())
```

Yeniden çalıştırma `reports/stage4/` ve `reports/stage5/` çıktılarını günceller. İlk indirme, `data/raw/manifest.json` içindeki indirme zamanını günceller; kaynak aynıysa arşiv SHA-256 değeri aynı olmalıdır.

## Dosyalar

- `data/raw/beijing.zip`: değiştirilmeyen resmi arşiv, Git dışında.
- `data/raw/manifest.json`: kaynak, indirme zamanı, lisans ve SHA-256.
- `src/stage4.py`: indirme, doğrulama, CSV okuma, günlük hedef ve örnek zaman bölmesi.
- `src/stage5.py`: ham veri teşhisi, EDA tabloları, 5 PNG figür üretimi ve ilerleme belgesi Aşama 5 güncellemesi.
- `data/processed/daily_targets.csv`: geçerli ertesi gün hedefleri, yeniden üretilebilir.
- `reports/stage4/head.csv`: ilk on ham gözlem.
- `reports/stage4/schema.csv`: kolon türleri ve eksik değer sayıları.
- `reports/stage4/summary.json`: dosya listesi ve özetleri, boyut, zaman kontrolleri ve bölme sayıları.
- `reports/stage4/environment.json`: gerçek çalışma ortamı.
- `reports/stage5/summary.json`: Aşama 5 EDA sayısal bulguları, pencere kapsama ve anomali özeti.
- `reports/stage5/missingness_summary.csv`: saatlik/günlük eksik değer oranları, kesinti uzunlukları ve değişken rolleri.
- `reports/stage5/station_missingness_and_regimes.csv`: 12 istasyonun eksiklik, kesinti ve hedef dağılım özeti.
- `reports/stage5/feature_distributions.csv`: saatlik, günlük ve bölme bazlı dağılım istatistikleri.
- `reports/stage5/correlations_and_lags.csv`: gecikmeli PM2.5, meteoroloji ve kapsam dışı yardımcı kirletici korelasyonları.
- `reports/stage5/monthly_regime_summary.csv`: 48 aylık mevsimsel rejim ve protokol evresi özeti.
- `reports/stage5/anomalies_and_leakage_audit.csv`: fiziksel tutarlılık, aykırı değer ve veri sızıntısı denetim tablosu.
- `reports/stage5/fig1_target_distribution_and_splits.png`: hedef PM2.5 dağılımı, log1p dönüşümü ve bölme rejim farkı.
- `reports/stage5/fig2_missingness_and_window_coverage.png`: eksik veri oranları, istasyon kesintileri ve 7/14/28 gün örneklem kaybı.
- `reports/stage5/fig3_seasonality_and_station_regimes.png`: aylık PM2.5 rejim kaymaları ve istasyon seviye/bağımlılık yapısı.
- `reports/stage5/fig4_meteorology_lags_and_auxiliary_pollutants.png`: CSV'de doğrulanmış seçilmiş gecikmelerin korelasyonları (yalnız ölçülen gecikmeler) ve meteoroloji/yardımcı kirletici ilişkileri; aynı gün X(d) verisinin kullanımı tek başına sızıntı değildir.
- `reports/stage5/fig5_anomalies_and_physical_consistency.png`: saatlik PM2.5 > PM10 terslikleri ve rüzgâr hızı rejimleri.

Notebook kullanılmadığından boş notebooks klasörü eklenmedi.

## Hedef, kapsam ve zaman sınırları

İstasyonun günlük PM2.5 ortalaması en az 18 geçerli saat varsa hesaplanır. Eksik hedef doldurulmaz. `date` tahmin günü, `target_date` ertesi gündür. Eşleştirme istasyon ve takvim tarihiyle yapılır. Kaynağın yerel zaman alanları kullanılır; saat dilimi dönüşümü yapılmaz.

Örnek bölme hedef tarihine göre yapılır: 1 Haziran 2016 öncesi eğitim; Haziran–Ağustos 2016 doğrulama; Eylül 2016–Şubat 2017 test. Eğitim etiketi doğrulama sınırını aşmaz. Bu, veri bölünebilirliğinin kanıtıdır; belgedeki 15 aylık, 7 kurulumlu deney daha sonra uygulanacak.

Aşama 5 EDA'da diğer 5 kirletici (`PM10`, `SO2`, `NO2`, `CO`, `O3`) pilot kapsam dışı yardımcı teşhis olarak incelenmiştir; pilot modellerde yalnızca geçmiş `PM2.5`, 6 meteoroloji değişkeni (`TEMP`, `PRES`, `DEWP`, `RAIN`, `WSPM`, `wd`), takvim ve istasyon kimliği girdi olarak kullanılacaktır. Gün d dahil 28 günlük pencere [d−27, d] ilk kez 28.03.2013 tarihinde tamamlanır. Bu nedenle ilk 27 özellik günü (01–27.03.2013) ısınma olarak dışlanır ve ilk hedef günü 29.03.2013 olur. Geçerli hedef ve geçmişten PM2.5 değeri ileri taşınabilmesi denetimiyle 16.831 **aday** istasyon-günü bulunur. Tam X/y matrisi veya tüm meteoroloji eksiklik işlemleri Aşama 5 kapsamında kurulmadığından bu sayı nihai modelleme örneklemi değildir. Aşama 4–5 kapsamında test hedef dağılımı betimsel olarak incelendi; **Aşama 5 test modeli eğitimi, hiperparametre seçimi veya test performansı değerlendirmesi yapmaz**. Ayrı Aşama 6 pilotu için kendi bölümüne bakın.

## Kaynak

Chen, S. (2017). Beijing Multi-Site Air Quality [Dataset]. UCI Machine Learning Repository. DOI: https://doi.org/10.24432/C5RK5G

Kaynak: https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data

Lisans: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/

Dönüşümler: günlük ortalama, 18 saat eşiği, ertesi gün hedef eşleştirmesi ve hedef tarihine göre bölme. Ham arşiv korunur.

### Ham veri olmadan kayıtlı sonuçlardan figür önizlemesi

`python scripts/rebuild_stage5_figures_from_csv.py` komutu yalnızca **Grafik 3 ve 4** dosyalarını kaydedilmiş CSV/JSON sonuçlarıyla tekrar çizer. Bu komut ham veri üzerinde tam Aşama 5 yeniden üretiminin yerine geçmez; 1, 2 ve 5 numaralı grafikleri değiştirmez.

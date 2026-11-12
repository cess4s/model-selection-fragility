# Model selection fragility

Beijing hava kalitesi verisinde ertesi gün PM2.5 tahmini üzerinden model seçiminin analiz kararlarına duyarlılığını inceleyen ders projesi.

## Aşama 4 çalıştırma

Windows PowerShell ve Python 3.13:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/stage4.py --download
```

İlk çalıştırma resmi UCI arşivini indirir. Sonraki çalıştırmalar mevcut arşivin SHA-256 değerini doğrular; ağ erişimi gerekmez:

```powershell
.\.venv\Scripts\python.exe src/stage4.py
```

Ortamı aktifleştirmek ve GPU kullanmak gerekmez. Aşama 4 ve Aşama 5 rastgele işlem içermez; sonraki modelleme deneylerinde seed ayrıca kaydedilecek. Paket sürümleri requirements.txt içinde sabittir.

## Aşama 5 çalıştırma (Ham Veri Teşhisi ve EDA)

Aşama 4 tamamlandıktan sonra (veya doğrudan `--download` ile) ham veri teşhisi, yardımcı kirletici analizi, örneklem/sızıntı denetimi, EDA tabloları ve figürlerini üretmek için:

```powershell
.\.venv\Scripts\python.exe src/stage5.py
```

Bu komut `reports/stage5/` altındaki tüm CSV tablolarını, `summary.json` özetini ve 5 PNG figürü deterministik olarak üretir; ayrıca `reports/Proje_Ilerleme_Belgesi_Ilk_Dort_Asama.docx` belgesindeki **Aşama 5** tablolarını günceller.

## Aşama 6 çalıştırma (üç aylık baseline pilotu)

Aşama 4 ile ham arşiv ve günlük hedef tablosu hazırlandıktan sonra, güncel `requirements.txt` paketlerinin kurulu olduğu Python 3.13 ortamında repo kökünden çalıştırın. macOS’ta XGBoost için OpenMP çalışma zamanı (`libomp`) gerekir.

```sh
python src/stage6.py --config configs/stage6.json
```

Komut Haziran, Eylül ve Aralık 2015 için Persistence, Ridge, Random Forest ve XGBoost modellerini çalıştırır. Sonuçlar ve tekrar üretim kontrolleri `reports/stage6/` altında kaydedilir. Özellik sözlüğü, bölmeler ve istasyon bazında eşit ağırlıkla hesaplanan skorlar [pilot raporunda](reports/stage6/baseline_report.md) yer alır.

## Ekip için veriye erişim

Ham arşiv ve üretilen CSV, boyutları ve yeniden üretilebilir olmaları nedeniyle Git'e eklenmez. Repoyu klonladıktan sonra yukarıdaki **Aşama 4 çalıştırma** komutlarını repo kökünde çalıştırın. `--download` komutu hem veriyi indirir hem de günlük hedef dosyasını üretir.

- [Resmî veri sayfası](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data)
- [Ham veri arşivini doğrudan indir](https://archive.ics.uci.edu/static/public/501/beijing%2Bmulti%2Bsite%2Bair%2Bquality%2Bdata.zip)
- Üretilen dosyanın bilgisayarınızdaki yolu: `data/processed/daily_targets.csv`.
- [Beklenen çıktı özeti (Aşama 4)](reports/stage4/summary.json): 17.152 satır; eğitim 13.956, doğrulama 1.080, test 2.116.
- [Beklenen EDA özeti (Aşama 5)](reports/stage5/summary.json): dağılım, eksiklik, pencere kapsama (ortak 16.831 satır), istasyon korelasyonu ve anomali teşhisleri.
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
- `reports/stage5/fig4_meteorology_lags_and_auxiliary_pollutants.png`: otokorelasyon sönümlenmesi, meteoroloji ve yardımcı kirletici ilişkileri.
- `reports/stage5/fig5_anomalies_and_physical_consistency.png`: saatlik PM2.5 > PM10 terslikleri ve rüzgâr hızı rejimleri.

Notebook kullanılmadığından boş notebooks klasörü eklenmedi.

## Hedef, kapsam ve zaman sınırları

İstasyonun günlük PM2.5 ortalaması en az 18 geçerli saat varsa hesaplanır. Eksik hedef doldurulmaz. `date` tahmin günü, `target_date` ertesi gündür. Eşleştirme istasyon ve takvim tarihiyle yapılır. Kaynağın yerel zaman alanları kullanılır; saat dilimi dönüşümü yapılmaz.

Örnek bölme hedef tarihine göre yapılır: 1 Haziran 2016 öncesi eğitim; Haziran–Ağustos 2016 doğrulama; Eylül 2016–Şubat 2017 test. Eğitim etiketi doğrulama sınırını aşmaz. Bu, veri bölünebilirliğinin kanıtıdır; belgedeki 15 aylık, 7 kurulumlu deney daha sonra uygulanacak.

Aşama 5 EDA'da diğer 5 kirletici (`PM10`, `SO2`, `NO2`, `CO`, `O3`) pilot kapsam dışı yardımcı teşhis olarak incelenmiştir; pilot modellerde yalnızca geçmiş `PM2.5`, 6 meteoroloji değişkeni (`TEMP`, `PRES`, `DEWP`, `RAIN`, `WSPM`, `wd`), takvim ve istasyon kimliği girdi olarak kullanılacaktır. 7, 14 ve 28 günlük geçmiş pencerelerinin aynı satırlarda karşılaştırılabilmesi için ilk 28 gün (01–28.03.2013) ortak ısınma dönemi olarak ayrılır ve nedensel geçmiş doldurma ile 16.831 ortak değerlendirme satırı korunur. Test üzerinde model veya performans karşılaştırması çalıştırılmadı.

## Kaynak

Chen, S. (2017). Beijing Multi-Site Air Quality [Dataset]. UCI Machine Learning Repository. DOI: https://doi.org/10.24432/C5RK5G

Kaynak: https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data

Lisans: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/

Dönüşümler: günlük ortalama, 18 saat eşiği, ertesi gün hedef eşleştirmesi ve hedef tarihine göre bölme. Ham arşiv korunur.

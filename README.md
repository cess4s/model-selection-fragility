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

Ortamı aktifleştirmek ve GPU kullanmak gerekmez. Aşama 4 rastgele işlem içermez; sonraki modelleme deneylerinde seed ayrıca kaydedilecek. Paket sürümleri requirements.txt içinde sabittir.

## Ekip için veriye erişim

Ham arşiv ve üretilen CSV, boyutları ve yeniden üretilebilir olmaları nedeniyle Git'e eklenmez. Repoyu klonladıktan sonra yukarıdaki **Aşama 4 çalıştırma** komutlarını repo kökünde çalıştırın. `--download` komutu hem veriyi indirir hem de günlük hedef dosyasını üretir.

- [Resmî veri sayfası](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data)
- [Ham veri arşivini doğrudan indir](https://archive.ics.uci.edu/static/public/501/beijing%2Bmulti%2Bsite%2Bair%2Bquality%2Bdata.zip)
- Üretilen dosyanın bilgisayarınızdaki yolu: `data/processed/daily_targets.csv`.
- [Beklenen çıktı özeti](reports/stage4/summary.json): 17.152 satır; eğitim 13.956, doğrulama 1.080, test 2.116.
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

Yeniden çalıştırma `reports/stage4/` çıktılarını ve yerel ortam kaydını da günceller. İlk indirme, `data/raw/manifest.json` içindeki indirme zamanını günceller; kaynak aynıysa arşiv SHA-256 değeri aynı olmalıdır.

## Dosyalar

- `data/raw/beijing.zip`: değiştirilmeyen resmi arşiv, Git dışında.
- `data/raw/manifest.json`: kaynak, indirme zamanı, lisans ve SHA-256.
- `src/stage4.py`: indirme, doğrulama, CSV okuma, günlük hedef ve örnek zaman bölmesi.
- `data/processed/daily_targets.csv`: geçerli ertesi gün hedefleri, yeniden üretilebilir.
- `reports/stage4/head.csv`: ilk on ham gözlem.
- `reports/stage4/schema.csv`: kolon türleri ve eksik değer sayıları.
- `reports/stage4/summary.json`: dosya listesi ve özetleri, boyut, zaman kontrolleri ve bölme sayıları.
- `reports/stage4/environment.json`: gerçek çalışma ortamı.

Notebook kullanılmadığından boş notebooks klasörü eklenmedi.

## Hedef ve zaman sınırları

İstasyonun günlük PM2.5 ortalaması en az 18 geçerli saat varsa hesaplanır. Eksik hedef doldurulmaz. `date` tahmin günü, `target_date` ertesi gündür. Eşleştirme istasyon ve takvim tarihiyle yapılır. Kaynağın yerel zaman alanları kullanılır; saat dilimi dönüşümü yapılmaz.

Örnek bölme hedef tarihine göre yapılır: 1 Haziran 2016 öncesi eğitim; Haziran–Ağustos 2016 doğrulama; Eylül 2016–Şubat 2017 test. Eğitim etiketi doğrulama sınırını aşmaz. Bu, veri bölünebilirliğinin kanıtıdır; belgedeki 15 aylık, 7 kurulumlu deney daha sonra uygulanacak.

Günlük çıktı henüz model girdisi değildir. Meteoroloji özellikleri, 7/14/28 günlük geçmiş, ortak değerlendirme satırları ve yalnız eğitimden öğrenilen doldurma işlemleri ileride kurulacak. Buradaki kullanılabilir hedef sayısı nihai modelleme örnek sayısı değildir. Test üzerinde model veya performans karşılaştırması çalıştırılmadı.

## Kaynak

Chen, S. (2017). Beijing Multi-Site Air Quality [Dataset]. UCI Machine Learning Repository. DOI: https://doi.org/10.24432/C5RK5G

Kaynak: https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data

Lisans: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/

Dönüşümler: günlük ortalama, 18 saat eşiği, ertesi gün hedef eşleştirmesi ve hedef tarihine göre bölme. Ham arşiv korunur.

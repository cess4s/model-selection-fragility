# Furkan — Aşama 4–5 grafik ve otomatik raporlama teslimi

**Kapsam:** `src/stage5.py` içindeki figürler ve Word güncellemesi; `README.md`; Aşama 5 rapor çıktıları; raporlama testleri. Aşama 6 model eğitimi ve `docs/` kaynak şablonu değiştirilmedi.

## Envanter ve veri kaynakları

| Çıktı | Kaynak / anlam |
| --- | --- |
| `fig1_target_distribution_and_splits.png` | Geçerli günlük hedeflerin dağılımı, log1p dönüşümü, `train` / `validation` / `test` hedef bölmeleri (hesap: `daily`, özet: `summary.json`, `feature_distributions.csv`) |
| `fig2_missingness_and_window_coverage.png` | `missingness_summary.csv`, `station_missingness_and_regimes.csv`, `summary.json` → saatlik eksik, istasyon kesintisi, 7/14/28 günlük pencere kapsamı |
| `fig3_seasonality_and_station_regimes.png` | `monthly_regime_summary.csv`, `station_missingness_and_regimes.csv`, geliştirme dönemi istasyon korelasyonu (özet JSON) |
| `fig4_meteorology_lags_and_auxiliary_pollutants.png` | `correlations_and_lags.csv`: **yalnız tabloda gerçekten bulunan** PM2.5 gecikmeleri ve meteoroloji / yardımcı kirletici ilişkileri |
| `fig5_anomalies_and_physical_consistency.png` | Ham saatlik `PM2.5` ve `PM10` gözlemleri, günlük WSPM/PM2.5; sayısal kontrol `anomalies_and_leakage_audit.csv` ve JSON |
| 6 CSV + `summary.json` | `compute_missingness_table`, `compute_station_table`, `compute_distributions_table`, `compute_correlations_table`, `compute_monthly_regime_table`, `compute_anomalies_and_leakage_table`, `compute_window_coverage` |
| `reports/Proje_Ilerleme_Belgesi_Ilk_Dort_Asama.docx` | Aşama 5.1–5.4 hücreleri JSON/CSV üzerinden; önceden hazırlanmış kaynak şablon `docs/` altında korunur |

## Uygulanan değişiklikler

- `--update-docx` opsiyonel; `--docx-only` önceden üretilmiş CSV/JSON ile bağımsız Word güncellemesidir; normal analiz Word belgesine dokunmaz. Word şablonundaki bütün Aşama 5 tabloları önce tekil başlık/etiket kontrolünden geçirilir; eksik/çift alanlarda açık hata oluşur. Yazma, geçici DOCX üzerinden atomik `os.replace` ile yapılır.
- 5.1 veri profili, 5.2 EDA tablosu, 5.3 karar kutusu ve 5.4 kontrol değerlerinde temel sayılar JSON/CSV kaynaklıdır. Tarih ve modelleme örneklemi sınırları Yahya'nın denetimine göre netleştirilmiştir; 16.831 **tam özellik matrisi sayısı değildir**.
- Grafik 1'de hedef örnek sayısı ve özet etiketler canlı hesaplardan biçimlendirilir; Grafik 2'de 368 elenen gün canlı hesaplanır, 16.831 sayısı koşullu aday kapsamı olarak ayrıştırılır; Grafik 3'te i.i.d. varsayımını ihlal eden `std/sqrt(n)` hata çubukları kaldırılır ve geliştirme dönemi korelasyonu belirtilir.
- Grafik 4'te `X(d)` ile `PM2.5(d)` eşzamanlı korelasyonunun, d+1 girdisi kullanılmadıkça sızıntı olmadığı anlatılır; CSV'deki **seçilmiş 1, 2, 3, 4, 8, 15, 22 ve 29 günlük farklar** gösterilir. Noktalar arası kesikli çizgi ara günlerin ölçüldüğü anlamına gelmez. Grafik 5'te fiziksel terslik sayısı ve oranı ham hesap üzerinden yazılır.
- Dönem ayrımı: Aşama 5 EDA, nihai test hedef dağılımını betimsel olarak görmüştür; test model performansının ölçüldüğü anlamına gelmez. Model seçimi kararları geliştirme dönemi verileriyle gerekçelendirilmelidir.
- README Windows PowerShell ve Linux/macOS kurulumunu, veri indirme / analiz / Word güncelleme ayrımını ve testleri açıklar.

## Çalıştırma

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/stage4.py --download
.venv/bin/python src/stage5.py
.venv/bin/python src/stage5.py --update-docx
.venv/bin/python tests/test_stage5_reporting.py
```

Windows PowerShell karşılıkları `README.md` içindedir.

## Testler ve kanıtlar

- `python -m py_compile src/stage5.py`: **geçti**.
- `tests/test_stage5_reporting.py`: **7/7 geçti**; normal Word, ekstra tablo, silinen zorunlu profil etiketi, çift profil tablosu, silinen kontrol alanı, eksik hedef dosya ve Türkçe sayı biçimi. Önceki aşamaların Word tablo XML'i testte birebir korundu.
- `tests/test_daily_target_rules.py`: **4/4 geçti**.
- `tests/test_data_checks.py`: **7/7 geçti**.
- `tests/test_meteorology_rules.py`: **7/7 geçti**.
- `tests/test_window_and_eda_rules.py`: **4/4 geçti**.
- `tests/test_stage5_figures_smoke.py`: **1/1 geçti** (sentetik veriyle 5 PNG üretimi; gerçek veri testi olarak sayılmaz).
- `fig3` ve `fig4` **mevcut kayıtlı CSV/JSON sonuçlarıyla** yeniden çizildi; etiketler ve lejantlar görsel olarak gözden geçirildi. Grafik 1, 2 ve 5'in ZIP'te bulunan hesaplanmış PNG'leri korundu; grafik 1 ve 5'in kaynak fonksiyonları güncellendi.
- Word otomatik güncellemesi kayıtlı JSON/CSV kullanılarak çalıştırıldı ve tablo içeriği doğrulandı. Word sayfa görüntüsüyle inceleme ayrıca yapıldı.

## Bilinen sınırlılıklar ve teslim öncesi son doğrulama

**Önemli:** Sağlanan ZIP'te `data/raw/beijing.zip` ve `data/processed/daily_targets.csv` bulunmadığı için burada resmi UCI ham verisinden tam `src/stage5.py` çalışması **yeniden yapılmadı**. Bu arşivdeki `summary.json`/CSV sonuçları, Emir'in doğrulanmış SHA-256'lı yeniden üretiminden ve Yahya'nın sayısal denetiminden gelen kayıtlı çıktılardır. Grafik 3–4 bunlardan yeniden üretildi. Geri kalan grafik 1, 2 ve 5 mevcut PNG'lerden korundu; kod düzenlemeleri ham veriden son kez yeniden üretilmelidir. Bunun gerçekten yapıldığı iddia edilmemelidir.

**Yerel teslim kontrolü:** `python src/stage4.py --download` → `python src/stage5.py` → `python src/stage5.py --update-docx` → yukarıdaki 5 test dosyası. Üretilen 5 PNG'yi tam boy açın; Word→PDF dönüştürerek tablo kesilmesi/taşması ve Türkçe karakterleri gözden geçirin. Güncel raporlar karşılaştırıldıktan sonra kendi branch'inizde commit ve PR açın; `main`'e doğrudan push yapmayın.

**Örneklem sınırı:** İlk 27 özellik günü (2013-03-01–27) dışlanır; ilk özellik günü 28 Mart, ilk hedef günü 29 Mart 2013'tür. 16.831 satır yalnız 28 günlük ısınma sonrası geçerli hedef ve ileri taşınabilir geçmiş PM2.5 kontrolünü karşılayan aday kapsamdır, tüm 7/14/28 pencerelerinin eksiksiz aynı satırları değildir. Test hedef dağılımı betimsel EDA içinde görülmüştür; Aşama 5 herhangi bir model veya nihai test performansı üretmez.

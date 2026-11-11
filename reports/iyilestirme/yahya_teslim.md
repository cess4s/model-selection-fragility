# Yahya teslim notu — EDA hesapları ve bilimsel tutarlılık

Tarih: 2026-11-11 · Hazırlayan: Yahya · Görev: `yahya görev.pdf` (Aşama 4-5 iyileştirme planı)

---

## 1. Mevcut iddiaların hesaplarıyla eşleştirilmesi (Görev 1)

### 1.1 Sayıların dökümü ve üretildikleri fonksiyonlar

`README.md`, `reports/stage5/summary.json`, `reports/stage4/summary.json` ve `reports/Proje_Ilerleme_Belgesi_Ilk_Dort_Asama.docx` içinde geçen temel sayıların kod karşılıkları:

| Raporlanan Sayı | Anlamı / Koşulu | Üreten Dosya ve Fonksiyon | Çıktı Alanı / Tablo |
|---|---|---|---|
| **420.768** | 12 istasyon × 35.064 saatlik ham gözlem satırı (`01.03.2013 00:00` – `28.02.2017 23:00`) | `src/rawdata.py` → `validate_and_build_hourly` (`src/stage4.py` ve `src/stage5.py` → `load_hourly_data`) | `reports/stage4/summary.json` (`raw_shape`), `reports/stage5/summary.json` (`raw_shape`) |
| **17.532** | 12 istasyon × 1.461 takvim günü toplam istasyon-günü sayısı | `src/rawdata.py` → `build_daily_targets` ve `src/stage5.py` → `build_daily_frame` (`groupby(['station', 'date'])`) | `reports/stage4/summary.json` (`daily_rows`), `reports/stage5/summary.json` (`station_days_total`) |
| **368** | Gün içinde `< 18` geçerli `PM2.5` saati olduğu için günlük ortalaması `NaN` yapılan istasyon-günü sayısı | `src/rawdata.py` → `build_daily_targets` (`daily['pm25_hours'] < 18`) | `reports/stage4/summary.json` (`daily_rows_below_18_hours`), `reports/stage5/summary.json` (`days_below_18_hours`) |
| **17.152** | Geçerli ertesi gün hedefi (`target_pm25_next_day.notna()`) bulunan toplam istasyon-günü sayısı (17.532 − 368 geçersiz hedef günü − 12 seri sonu günü `2017-02-28`) | `src/rawdata.py` → `build_daily_targets` (`src/stage4.py` → `main` ve `src/stage5.py` → `main`) | `data/processed/daily_targets.csv` (17.152 satır), `reports/stage4/summary.json` (`usable_next_day_targets`), `reports/stage5/summary.json` (`usable_next_day_targets`) |
| **13.956 / 1.080 / 2.116** | Örnek statik zaman bölmesinde `target_date` üzerinden eğitim (`< 2016-06-01`), doğrulama (`2016-06-01..2016-08-31`) ve test (`>= 2016-09-01`) geçerli hedef satır sayıları (Geliştirme toplamı = 13.956 + 1.080 = **15.036**) | `src/rawdata.py` → `build_daily_targets` ve `src/stage5.py` → `main` (`split_target_summary`) | `reports/stage4/summary.json` (`split_by_target_date`), `reports/stage5/summary.json` (`split_target_summary`), `reports/stage5/feature_distributions.csv` |
| **16.962 / 15.786 / 14.581 / 12.504** | Tüm tarihlerde (`all_dates`) `target_pm25_next_day.notna()` ve istasyon içi son `w ∈ {1, 7, 14, 28}` günde eksiksiz (`rolling(w, min_periods=w).count() == w`) gözlenen `pm25_mean` penceresine sahip gün sayıları | `src/stage5.py` → `compute_window_coverage` | `reports/stage5/summary.json` → `window_coverage_audit.window_{1,7,14,28}d.complete_observed_pm25_window_all_dates` |
| **16.643 / 15.548 / 14.428 / 12.504** | Isınma sonrası (`date >= 2013-03-28`, `target_date >= 2013-03-29`) `target_pm25_next_day.notna()` ve son `w ∈ {1, 7, 14, 28}` günde eksiksiz gözlenen `pm25_mean` penceresine sahip gün sayıları (7g ile 28g farkı: `15.548 - 12.504 = 3.044` satır) | `src/stage5.py` → `compute_window_coverage` | `reports/stage5/summary.json` → `window_coverage_audit.window_{1,7,14,28}d.complete_observed_pm25_window_after_warmup` |
| **16.643 / 16.826 / 16.829 / 16.831** | Isınma sonrası (`date >= 2013-03-28`) `target_pm25_next_day.notna()` ve son `w ∈ {1, 7, 14, 28}` günlük pencerede **en az 1** geçerli `pm25_mean` gözlemi (`rolling(w, min_periods=1).count() >= 1`) bulunan gün sayıları | `src/stage5.py` → `compute_window_coverage` | `reports/stage5/summary.json` → `window_coverage_audit.window_{1,7,14,28}d.at_least_1_observed_pm25_in_window_after_warmup` |
| **16.831** | Isınma sonrası (`date >= 2013-03-28`) `target_pm25_next_day.notna()` ve istasyon içinde geçmişten ileri taşınmış (`groupby('station')['pm25_mean'].ffill().notna()`) en az bir `PM2.5` değeri bulunan gün sayısı (**Geliştirme döneminde: 14.715**; alternatif `date >= 2013-03-29` sınırında: **16.819**) | `src/stage5.py` → `compute_window_coverage` | `reports/stage5/summary.json` → `window_coverage_audit.pm25_ffill_available_after_warmup` (ve geriye dönük `unified_common_sample_after_28d_warmup`) |

### 1.2 Emir'den alınan günlük tablo ve kapsama alanları ile yeniden üretim / inceleme ayrımı

- **Emir'in tesliminden alınan günlük tablo yapısı (`reports/iyilestirme/emir_teslim.md`):**
  - `data/processed/daily_targets.csv` kolonları: `station`, `date` (tahmin günü $d$), `pm25_mean` ($d$ günü ortalaması; `<18` saatse `NaN`), `pm25_hours`, `target_date` ($d+1$), `target_pm25_next_day` (aynı istasyonun takvimde tam ertesi gününün ortalaması; eksikse doldurulmaz), `split` (`target_date` üzerinden `train`/`validation`/`test`).
  - `src/stage5.py` → `build_daily_frame` içindeki yeni kapsama alanları: Yanıltıcı `met_hours` kaldırılmış; her değişken için ayrı geçerli saat (`pm25_hours`, `pm10_hours`, `so2_hours`, `no2_hours`, `co_hours`, `o3_hours`, `temp_hours`, `pres_hours`, `dewp_hours`, `rain_hours`, `wspm_hours`, `wd_hours`) ve günlük kapsama oranı `<var>_coverage_24h = <var>_hours / 24.0` eklenmiştir. `rain_hours == 0` olduğunda `rain_sum` sıfır değil `NaN` yapılmıştır.
- **İnceleme vs. Yeniden Üretim Ayrımı:**
  - Çalışma klasöründe `data/raw/beijing.zip` (SHA-256: `b04da438...e33c4`, `data/raw/manifest.json` ile doğrulandı) ve `data/processed/daily_targets.csv` mevcuttur.
  - Emir'in kurduğu `.venv` (`pandas 3.1.0`, `numpy 2.5.4`, `scipy 1.18.1`, `matplotlib 3.10.6`) ile `src/stage5.py` **gerçekten çalıştırılarak** tüm tablolar ve `reports/stage5/summary.json` yeniden üretilmiştir. Ham veri yokken mevcut sayıları yeniden hesaplanmış gibi sunma durumu yoktur; hem kod denetimi hem de doğrulanmış ham arşiv üzerinden tam yeniden üretim yapılmıştır.

### 1.3 İddia – Kod Karşılığı Denetimi (Görev 1.3)

1. **"Nedensel doldurma yapıldı" iddiası:**
   - **Kod karşılığı:** `src/stage4.py` ve `src/stage5.py` içinde özellik matrisine veya meteoroloji/kirletici serilerine uygulanmış bir nedensel doldurma (causal imputation), pencere içi eksiklik bayrağı veya eğitim penceresinde öğrenilen medyan yedeklemesi **yoktur**. Kodda yalnızca `compute_window_coverage` içinde örneklem sayısını görmek için tek satırlık `daily.groupby('station')['pm25_mean'].ffill()` kontrolü vardır.
   - **Düzeltme:** Nedensel doldurma Aşama 5'te tamamlanmış bir işlem gibi sunulmamalı; **Aşama 6'da uygulanacak tasarım kararı** olarak yazılmalıdır.
2. **"Ortak değerlendirme örneklemi hazır (16.831)" iddiası:**
   - **Kod karşılığı:** `16.831` sayısı yalnız `target_pm25_next_day.notna() & (date >= '2013-03-28') & ffill(pm25_mean).notna()` koşulunu sağlayan satır sayısıdır. Tam özellik matrisi ($X/y$) kurulmamıştır ve bütün geçmiş pencere günlerinin veya tüm meteoroloji girdilerinin hazır olduğunu kanıtlamaz.
   - **Düzeltme:** `16.831` sayısı "tam özellik matrisiyle doğrulanmış modelleme örneklemi" olarak adlandırılmamalı; **"ısınma sonrası geçmişten PM2.5 değeri ileri taşınabilen (ffill) geçerli hedefli aday gün sayısı"** olarak tanımlanmalı ve kesin modelleme örneklemi doğrulaması Aşama 6'ya açık iş olarak bırakılmalıdır.
3. **"Kilitli test / hiç görülmemiş test" iddiası:**
   - **Kod karşılığı:** Test dönemi (`2016-09-01..2017-02-28`, $n=2.116$) üzerinde hiçbir model eğitimi, tahmin veya performans/metrik hesabı **yapılmamıştır**. Ancak test döneminin hedef (`target_pm25_next_day`) dağılım istatistikleri (ortalama `92.31`, std `85.96`, medyan `67.0`, p95 `259.56`) `reports/stage5/summary.json`, `feature_distributions.csv`, `monthly_regime_summary.csv`, `fig1` ve `fig3` içinde **betimsel olarak incelenmiştir**.
   - **Düzeltme:** **"Hiç görülmemiş test"** ifadesi kesinlikle kullanılmamalı; test hedef dağılımının Aşama 4-5 EDA'da incelendiği kayıt altına alınmalı ve **"model seçimi/hiperparametre kararlarında kullanılmayan, model performansı henüz ölçülmemiş nihai test dönemi"** ifadesi kullanılmalıdır.

---

## 2. Isınma (Warmup) Döneminin Sınırının Kesinleştirilmesi (Görev 2)

### 2.1 İki yorumun karşılaştırması ve yazılı ekip kararı

- **Yorum A (Kodun mevcut davranışı — Benimsenen Tanım: `inclusive_day_d_28d_window`):**
  - Tahmin günü $d$ sonunda, gün $d$ dahil geriye doğru 28 günlük pencere ($[d-27, d]$) kullanılır.
  - Veri `2013-03-01` (gün 1) tarihinde başladığından, ilk **27 özellik günü** (`2013-03-01..2013-03-27`) 28 günlük geçmiş penceresini tamamlayamadığı için ısınma dönemi olarak dışlanır.
  - **İlk değerlendirilen özellik günü:** `d = 2013-03-28` (penceresi `2013-03-01..2013-03-28`, tam 28 takvim günü).
  - **İlk değerlendirilen hedef günü:** `target_date = d + 1 = 2013-03-29`.
  - Bu tanımda tüm dönemde `pm25_ffill_available_after_warmup = 16.831` (geliştirme döneminde `14.715`).
- **Yorum B (Metindeki "01–28 Mart ayrılır" ifadesinin lafzi yorumu: `strict_28_feature_days_excluded`):**
  - İlk **28 özellik günü** (`2013-03-01..2013-03-28`) tamamen dışlanırsa:
  - **İlk değerlendirilen özellik günü:** `d = 2013-03-29`.
  - **İlk değerlendirilen hedef günü:** `target_date = 2013-03-30`.
  - Bu tanımda `2013-03-28` günü 12 istasyonun tamamında geçerli hedefe sahip olduğu için aday satır sayısı $16.831 - 12 = \mathbf{16.819}$ olur (`window_coverage_audit.pm25_ffill_available_if_first_28_feature_days_excluded_from_2013_03_29`).

- **Yazılı Ekip Kararı:**
  - Mevcut rapor sayıları (`15.548`, `14.428`, `12.504`, `16.831`) ile tam tutarlılığı korumak ve gün $d$ sonunda $[d-27, d]$ aralığındaki tam 28 günlük pencerenin ilk kez `2013-03-28` tarihinde dolması nedeniyle **Yorum A (`inclusive_day_d_28d_window`)** benimsenmiştir.
  - `src/stage5.py` başında sabit olarak tanımlanmıştır:
    - `WARMUP_DAYS = 28`
    - `WARMUP_EXCLUDED_FEATURE_START = '2013-03-01'`
    - `WARMUP_EXCLUDED_FEATURE_END = '2013-03-27'` (27 özellik günü dışlanır)
    - `FIRST_EVAL_FEATURE_DATE = '2013-03-28'`
    - `FIRST_EVAL_TARGET_DATE = '2013-03-29'`
  - Metinlerdeki *"ilk 28 gün (01–28.03.2013) ortak ısınma olarak ayrılır"* ifadesi Furkan tarafından *"gün d dahil 28 günlük pencere (01–28.03.2013) ilk kez d = 28.03.2013 özelliğinde tamamlandığından ilk 27 özellik günü (01–27.03.2013) ısınma olarak dışlanır; değerlendirme d >= 28.03.2013 (hedef >= 29.03.2013) satırlarında başlar"* şeklinde güncellenecektir.

### 2.2 1 Mart'tan başlayan 30 günlük küçük örnekte elle doğrulama (Görev 2.3)

- **Örnek kümesi:** `2013-03-01` (gün 1) – `2013-03-30` (gün 30), tek istasyon, 30 eksiksiz gün.
- **Elle hesap:**
  - Gün 30 (`2013-03-30`) için ertesi gün (`2013-03-31`) örnek kümesi dışında olduğundan `target_pm25_next_day = NaN`. Geçerli hedefler `d = 2013-03-01 .. 2013-03-29` (29 gün) içindir.
  - Gün $d$ dahil 28 günlük pencere $[d-27, d]$ koşulunda:
    - `d = 2013-03-27` (gün 27): pencere `01..27 Mart` (27 gün < 28) → ısınma içinde kalır, dışlanır.
    - `d = 2013-03-28` (gün 28): pencere `01..28 Mart` (28 gün) → **ilk geçerli özellik günü `2013-03-28`, ilk geçerli hedef günü `2013-03-29`**.
    - `d = 2013-03-29` (gün 29): pencere `02..29 Mart` (28 gün), hedef günü `2013-03-30` → **ikinci geçerli gün**.
    - Toplam geçerli satır = **2** (`2013-03-28` ve `2013-03-29`).
  - Alternatif Yorum B (`d >= 2013-03-29`) altında yalnız `d = 2013-03-29` (hedef `2013-03-30`) kalır → toplam geçerli satır = **1**.
- **Test doğrulaması:** `tests/test_window_and_eda_rules.py` → `test_warmup_boundary_30d_march_example` fonksiyonu ile çalıştırılmış ve `PASS` vermiştir.

---

## 3. Ortak Örneklem Hesabının Sınırının Düzeltilmesi (Görev 3)

1. **Mevcut hesabın sınırı (Görev 3.1):**
   - `daily.groupby('station')['pm25_mean'].ffill().notna()` hesabı yalnızca ilgili istasyonda $d$ gününde veya $d$ gününden önceki herhangi bir tarihte en az bir geçerli ($\ge 18$ saatlik) `pm25_mean` gözlemi bulunup bulunmadığını ölçer.
   - Gerçek Beijing verisinde 12 istasyonun tamamında `2013-03-01` günü geçerli `pm25_mean` değerine sahip olduğu için `ffill` serisi tüm istasyonlarda baştan sona dolu kalmaktadır. Dolayısıyla bu hesap, son 7/14/28 günün tamamının gözlenmiş olduğunu veya 6 meteoroloji değişkeninin pencere özetlerinin hazır olduğunu **kanıtlamaz**.
2. **Ayrı ve açık adlarla raporlama (Görev 3.2):**
   - `src/stage5.py` → `compute_window_coverage` içinde üç farklı kavram açık adlarla ayrılmıştır:
     - `complete_observed_pm25_window_after_warmup`: Penceredeki $w$ günün **tamamında** gözlenen ($\ge 18$ saatlik) `pm25_mean` bulunan geçerli hedefli gün sayısı (7g: **15.548**, 14g: **14.428**, 28g: **12.504**; geliştirme döneminde 7g: **13.693**, 14g: **12.735**, 28g: **11.038**).
     - `at_least_1_observed_pm25_in_window_after_warmup`: Penceredeki $w$ gün içinde **en az bir** geçerli `pm25_mean` gözlemi bulunan gün sayısı (7g: **16.826**, 14g: **16.829**, 28g: **16.831**; geliştirme döneminde 7g: **14.710**, 14g: **14.713**, 28g: **14.715**).
     - `pm25_ffill_available_after_warmup`: İstasyon başlangıcından $d$ gününe kadar geçmişten ileri taşınabilen en az bir `PM2.5` değeri bulunan geçerli hedefli gün sayısı (**16.831**; geliştirme döneminde **14.715**).
   - `16.831` sayısının "tam özellik matrisiyle doğrulanmış modelleme örneklemi" olmadığı `sample_boundary_note` ve `anomalies_and_leakage_audit.csv` (`D3_WINDOW_SAMPLE_MISMATCH_RISK`) içinde açıkça kayıt altına alınmıştır.
3. **Kesintisiz günlük takvim ve istasyon sırası doğrulaması (Görev 3.3):**
   - `src/stage5.py` içine `validate_daily_calendar_for_windows(daily)` fonksiyonu eklendi. Pencere hesabından önce tablo `(station, date)` sırasına sokulmakta, tekrarlı `(station, date)` anahtarı veya istasyon bazında eksik takvim günü (`pd.date_range(..., freq='D').difference(dates)`) varsa açık `ValueError` verilmektedir.
   - Tam özellik matrisi ($X/y$) bu aşamada kurulmamıştır; modelleme örnekleminin kesin doğrulaması **Aşama 6'ya açık iş** olarak yazılmıştır.

---

## 4. Dönem Ayrımının ve Korelasyon Kapsamının Görünür Yapılması (Görev 4)

1. **EDA çıktılarının dönem kapsamı etiketleri (Görev 4.1):**
   - `reports/stage5/summary.json` içine `eda_period_and_test_audit_policy` bloğu eklendi:
     - `missingness_summary.csv`: `full_period_2013_03_to_2017_02`
     - `station_missingness_and_regimes.csv`: `full_period_2013_03_to_2017_02`
     - `feature_distributions.csv`: `full_period_and_split_subsets_including_development_and_test` (`target_pm25_next_day [development: train+validation]` satırı eklendi, $n=15.036$; test satırının rolü `hedef_bolme_dagilimi_test_betimsel_performans_olculmedi` olarak etiketlendi).
     - `correlations_and_lags.csv`: `both_full_period_and_development_period_reported_separately`
     - `monthly_regime_summary.csv`: `period_scope` kolonu eklendi (`development_period` vs `test_period`); test aylarının `protocol_phase` etiketi `locked_test_6m` yerine `test_6m_target_inspected_no_model_eval` yapıldı.
     - `anomalies_and_leakage_audit.csv`: `period_scope` kolonu eklendi.
2. **Modelleme kararlarını gerekçelendiren geliştirme dönemi özetleri (Görev 4.2):**
   - Geliştirme dönemi (`split != 'test'`, `target_date <= 2016-08-31`, $n=15.036$) hedef dağılımı ayrı üretildi (`summary.json` → `development_period_target_distribution` ve `feature_distributions.csv`):
     - `n = 15.036`, `mean = 77.8161`, `std = 65.8773`, `median = 60.0`, `iqr = 74.9688`, `p05 = 11.0455`, `p95 = 217.5833`, `p99 = 306.0167`, `max = 567.4167`, `skewness = 1.8229`, `log1p_skewness = -0.2802`.
   - Geliştirme dönemi istasyonlar arası çiftli PM2.5 korelasyonu ayrı üretildi (`summary.json` → `inter_station_pm25_correlation.development_period`):
     - Pearson ort. `0.9511` (`min = 0.8839`, `max = 0.9893`), Spearman ort. `0.9562` (`min = 0.9156`, `max = 0.9896`).
   - Test performansı ölçülmediği bilgisi `test_model_performance_evaluated: false` ve `test_target_distribution_previously_inspected: true` alanlarıyla ayrı ifade edildi.
3. **Korelasyon tablosuna dönem, geçerli çift sayısı ve yorum sınırı eklenmesi (Görev 4.3):**
   - `reports/stage5/correlations_and_lags.csv` tablosuna şu kolonlar eklendi:
     - `period_scope`: `full_period_2013_03_to_2017_02_and_dev_2013_03_to_2016_08`
     - `aggregation_scope`: `pooled_across_12_stations_descriptive_not_causal`
     - `n_pairs_same_day_d`, `n_pairs_next_day` (tüm dönem geçerli çift sayıları)
     - `dev_n_pairs_same_day_d`, `dev_n_pairs_next_day` (geliştirme dönemi geçerli çift sayıları; ör. `lag 0` için `14.885`, meteoroloji için `15.036`)
     - `dev_pearson_same_day_d`, `dev_spearman_same_day_d`, `dev_pearson_target_d_plus_1`, `dev_spearman_target_d_plus_1`.
   - Birleşik 12 istasyon (pooled) korelasyonunun ortak mevsimsel ve bölgesel dalgalanmayı da içerdiği, **nedensellik veya saf istasyon içi ilişkinin kesin kanıtı gibi yorumlanmaması gerektiği** `compute_correlations_table` ve `D6_PHYSICAL_CONSISTENCY_AND_AUX_POLLUTANTS` içine yazıldı.

---

## 5. Bilimsel İfadelerin Düzeltilmesi ve Sınırlarının Yazılması (Görev 5 & Görev 6.2)

1. **Gün $d$ meteorolojisi vs. Veri Sızıntısı (`fig4` düzeltmesi — Görev 5.1):**
   - Gün $d$ sonunda bilinen $d$ günü meteorolojisiyle ($X(d)$: `TEMP(d)`, `WSPM(d)`, `PRES(d)`, `DEWP(d)`, `RAIN(d)`) ertesi günün hedefini ($PM_{2.5}(d+1)$) tahmin etmek **tek başına veri sızıntısı değildir**; meşru bir tahmin girdisidir.
   - Veri sızıntısı (leakage), yalnızca tahmin anında henüz gözlenmemiş olan **$d+1$ gününün gerçekleşen meteorolojisi veya yardımcı kirleticileri** $d+1$ hedefini tahmin etmekte kullanılırsa oluşur.
   - `reports/stage5/fig4_meteorology_lags_and_auxiliary_pollutants.png` B panelinde çizilen mavi çubuk aslında `X(d)` ile `PM2.5(d)` arasındaki **eşzamanlı (aynı gün)** korelasyondur ve eğer modele yanlışlıkla $X(d+1)$ girilirse oluşacak sızıntı büyüklüğünü temsil eder. Ancak mevcut `"Aynı Gün PM2.5(d) [Sızıntı Riski]"` etiketi, sanki $d$ günü meteorolojisini kullanmak sızıntıymış gibi yanlış anlaşılmaya yol açmaktadır. Furkan için düzeltilmiş etiket aşağıda Bölüm 6'da verilmiştir.
2. **İstasyon grafiğindeki `std / sqrt(n)` hata çubukları (`fig3` düzeltmesi — Görev 5.2):**
   - `reports/stage5/fig3_seasonality_and_station_regimes.png` B panelindeki `xerr = target_std / np.sqrt(usable_next_day_targets)` hata çubukları, gözlemlerin bağımsız ve özdeş dağılımlı (i.i.d.) olduğunu varsayan klasik standart hatadır.
   - Oysa günlük PM2.5 serisi güçlü pozitif otokorelasyona ($r = 0.5586$) sahiptir; `std / sqrt(n)` zaman bağımlılığını hesaba katmadığı için ortalamanın belirsizliğini yapay olarak çok dar gösterir.
   - Yeni bir model değerlendirme deneyi başlatılmadan, bu betimsel grafikte `xerr` hata çubuklarının **kaldırılması** veya `station_missingness_and_regimes.csv` içinde zaten hazır olan **açıkça tanımlı dağılım özetleriyle (ör. `p25–p75` IQR aralığı veya `target_std`)** değiştirilmesi Furkan'a önerilmiştir.
3. **Bloklu eksiklik mekanizması ve yüksek kirlilik değerleri — Bulgu vs. Yorum ayrımı (Görev 5.3):**
   - **Bloklu eksiklik (`D2`):** En uzun kesintinin 343 saat olması ve 6 kirleticinin 4.969 saatte eşzamanlı eksik kalması bir **bulgudur**. Ancak bu bulgu tek başına eksiklik mekanizmasının istatistiksel sınıfını (MCAR / MAR / MNAR) kesin olarak kanıtlamaz; yalnızca bağımsız tekil saat kaybı varsayımıyla uyumsuz çok saatli sensör/istasyon kesintileri olduğunu gösterir.
   - **Yüksek kirlilik değerleri (`D1`):** Saatlik PM2.5'in 953 saatte $\ge 500\ \mu\text{g/m}^3$, 1 saatte $999\ \mu\text{g/m}^3$ olması ve `%5.18` oranında `PM2.5 > PM10` görülmesi bir **bulgudur**. Yüksek değerlerin **tamamının gerçek atmosferik olay olduğu yalnız EDA'dan kesinleşmez** (cihaz üst tavanı `999`/`10000` ve ölçüm gürültüsü karışmış olabilir). Hedefleri kırpmama (winsorize etmeme) ve `MAE` kullanma kararı, gerçek ağır kış sis/kirlilik ataklarını keyfi bir eşikle silmemek için alınan bir **modelleme tasarım kararıdır (yorumdur)**.
4. **"Bütün kurulumlar aynı satırlarda" ifadesinin düzeltilmesi (Görev 6.2):**
   - 7 kurulumlu protokolde 3 farklı geçmiş penceresi ($W \in \{7, 14, 28\}$ gün), 3 eğitim süresi ($12, 18, 24$ ay) ve 3 doğrulama süresi ($1, 2, 3$ ay) vardır.
   - **Doğru ifade:** Aday modeller (Persistence, Ridge, RF, XGBoost) **her bir kurulumun kendi içinde birebir aynı satırlarda** karşılaştırılır ve aynı doğrulama süresini paylaşan $W \in \{7, 14, 28\}$ geçmiş penceresi kurulumları ortak ısınma kuralı sayesinde aynı doğrulama satırlarını kullanır. Ancak **doğrulama süresi (1, 2 veya 3 ay) değiştiğinde değerlendirilen doğrulama tarih kümeleri doğal olarak farklılaşır** (ör. 1 aylık doğrulama $\approx 360$ istasyon-günü iken 3 aylık doğrulama $\approx 1.080$ istasyon-günüdür).

---

## 6. Furkan'a İletilecek Somut Düzeltme Listesi (Görev 6.3)

Furkan'ın `README.md`, `reports/Proje_Ilerleme_Belgesi_Ilk_Dort_Asama.docx` (`update_progress_docx`) ve grafik üretim kodunda (`generate_figures`) uygulaması gereken düzeltmeler tablosu:

| # | Konu / Bulgu | Eski İfade | Düzeltilmiş Yeni İfade | Dayanak Hesap / Kanıt | Etkilenen Dosya / Çıktı | Kontrol Sonucu |
|---|---|---|---|---|---|---|
| **1** | **Isınma (warmup) dönemi tarih sınırı** | *"İlk 28 gün (01–28.03.2013) ortak ısınma dönemi olarak ayrılır ve 16.831 ortak değerlendirme satırı korunur."* | *"Gün d dahil 28 günlük geçmiş penceresi [d-27, d] ilk kez d = 28.03.2013 tarihinde tamamlandığından ilk 27 özellik günü (01–27.03.2013) ısınma olarak dışlanır; değerlendirme d >= 28.03.2013 (ilk hedef günü 29.03.2013) satırlarında başlar. (İlk 28 özellik günü 01–28.03.2013 dışlanırsa başlangıç d >= 29.03.2013, hedef >= 30.03.2013 olur ve satır sayısı 16.819'a düşer)."* | `compute_window_coverage` (`FIRST_EVAL_FEATURE_DATE = '2013-03-28'`, `FIRST_EVAL_TARGET_DATE = '2013-03-29'`); 30 günlük Mart örneğinde elle doğrulama (`test_warmup_boundary_30d_march_example`). | `README.md` (satır 91), `reports/Proje_Ilerleme_Belgesi_Ilk_Dort_Asama.docx` (Tablo 36, 37, 38), `reports/stage5/summary.json` (`window_coverage_audit.warmup_policy`) | **Doğrulandı** (`2/2` ve `16.831` vs `16.819` ayrımı test edildi). |
| **2** | **16.831 sayısının anlamı ve ortak örneklem sınırı** | *"Ortak 28 günlük ısınma + nedensel geçmiş doldurma sonrasında tüm 7/14/28 günlük kurulumlar için ortak değerlendirme örneklemi: 16.831 istasyon-günü hazır."* | *"d >= 28.03.2013 sonrasında geçerli hedefe sahip ve geçmişten ileri taşınmış (ffill) PM2.5 değeri bulunan aday gün sayısı tüm dönemde 16.831'dir (geliştirme döneminde 14.715). Tam gözlenen PM2.5 penceresi sayıları (7g: 15.548, 14g: 14.428, 28g: 12.504) ve pencerede en az 1 gözlem içeren gün sayıları (7g: 16.826, 14g: 16.829, 28g: 16.831) ayrı raporlanmıştır. 16.831 sayısı tüm geçmiş günlerin veya tüm meteoroloji girdilerinin hazır olduğunu kanıtlamaz; tam özellik matrisi (X/y) ve nedensel doldurma Aşama 6'da kurulup doğrulanacaktır."* | `compute_window_coverage` (`complete_observed_pm25_window_after_warmup`, `at_least_1_observed_pm25_in_window_after_warmup`, `pm25_ffill_available_after_warmup`). Sentetik test: `test_two_stations_initial_missing_and_long_gap_window_counts`. | `README.md` (satır 41, 91), `Proje_Ilerleme_Belgesi_Ilk_Dort_Asama.docx` (Tablo 36, 37, 38, 39), `reports/stage5/fig2_missingness_and_window_coverage.png` (C paneli başlık/etiketi), `anomalies_and_leakage_audit.csv` (`D3`) | **Doğrulandı** (`summary.json` ve `D3` güncellendi; `fig2` C panelindeki `"Ortak 28g Isınma + Nedensel Doldurma"` çubuk etiketi `"d>=28 Mart + PM2.5 ffill Adayı"` olarak Furkan tarafından güncellenmeli). |
| **3** | **"Nedensel doldurma yapıldı" ifadesi** | *"Nedensel geçmiş doldurma ile 16.831 ortak değerlendirme satırı korunur / tamamlandı."* | *"Aşama 4-5'te yalnızca <18 saatlik günlük hedefler (368 gün) elenmiştir; girdi özelliklerinde nedensel doldurma, geçerli gün oranı ve eksiklik bayrağı Aşama 5'te henüz uygulanmamış olup Aşama 6'da yalnız ilgili eğitim penceresinde öğrenilerek uygulanacaktır."* | `src/stage4.py` ve `src/stage5.py` kod denetimi (`scope` alanı ve `D2_STRUCTURAL_MISSINGNESS_AND_GAPS`). | `README.md`, `Proje_Ilerleme_Belgesi_Ilk_Dort_Asama.docx` (Tablo 36, 37, 38, 39), `anomalies_and_leakage_audit.csv` (`D2`), `summary.json` (`scope`) | **Doğrulandı** (`summary.json` ve `D2` güncellendi). |
| **4** | **Dönem ayrımı ve "kilitli / hiç görülmemiş test" ifadesi** | *"Kilitli nihai test (6 ay) / hiç görülmemiş test."* | *"Test dönemi (Eylül 2016–Şubat 2017, n=2.116) hedef dağılımı Aşama 4 ve 5 EDA'da mevsimsel rejim farkını betimlemek amacıyla incelenmiştir ('hiç görülmemiş test' ifadesi kullanılmaz). Modelleme kararlarını gerekçelendiren özetler geliştirme dönemi (Mart 2013–Ağustos 2016, n=15.036, ort=77.82, std=65.88, medyan=60.00, p95=217.58 µg/m³) üzerinden ayrıca üretilmiştir. Test dönemi üzerinde hiçbir model eğitimi, seçimi veya performans ölçümü yapılmamıştır."* | `summary.json` (`development_period_target_distribution`, `eda_period_and_test_audit_policy`), `feature_distributions.csv`, `monthly_regime_summary.csv` (`period_scope`), `correlations_and_lags.csv` (`dev_*` kolonları). | `README.md`, `Proje_Ilerleme_Belgesi_Ilk_Dort_Asama.docx`, `monthly_regime_summary.csv`, `feature_distributions.csv`, `correlations_and_lags.csv`, `fig3` A paneli lejantı | **Doğrulandı** (Tüm CSV ve JSON çıktılarında dönem ayrımı ve geliştirme dönemi özetleri üretildi). |
| **5** | **Korelasyon kapsamı, çift sayıları ve yorum sınırı** | Korelasyon tablosunda yalnız tüm dönem `n_pairs_next_day` vardı; aynı gün çift sayısı, geliştirme dönemi korelasyonları ve birleşik istasyon (pooled) uyarısı yoktu. | Korelasyon tablosuna `period_scope`, `aggregation_scope`, `n_pairs_same_day_d`, `n_pairs_next_day` ve geliştirme dönemi (`dev_n_pairs_*`, `dev_pearson_*`, `dev_spearman_*`) kolonları eklendi. Metinlerde: *"12 istasyonun birleştirilmiş serisi üzerinden hesaplanan korelasyonlar betimseldir; ortak mevsimsel/bölgesel dalgalanmayı içerir, nedensellik veya saf istasyon içi ilişkinin kesin kanıtı olarak yorumlanamaz."* | `compute_correlations_table` (`correlations_and_lags.csv`, 21 özellik × 15 kolon). | `reports/stage5/correlations_and_lags.csv`, `anomalies_and_leakage_audit.csv` (`D6`), `Proje_Ilerleme_Belgesi_Ilk_Dort_Asama.docx` | **Doğrulandı** (`correlations_and_lags.csv` ve `D6` güncellendi). |
| **6** | **Gün $d$ meteorolojisi vs. sızıntı (`fig4` B paneli)** | Grafikte lejant: `"Aynı Gün PM2.5(d) [Sızıntı Riski]"` | Grafikte lejant: `"Eşzamanlı X(d)–PM2.5(d) [d+1 Değeri Girilirse Sızıntı]"` ve metin açıklaması: *"Gün d sonunda bilinen d günü meteorolojisiyle d+1'i tahmin etmek sızıntı değildir; sızıntı yalnız d+1 gününün gözlenen meteorolojisi veya kirleticileri d günü tahmininde kullanılırsa oluşur."* | `compute_anomalies_and_leakage_table` (`D7_TEMPORAL_LEAKAGE_BOUNDARIES`). | `reports/stage5/fig4_meteorology_lags_and_auxiliary_pollutants.png` (`src/stage5.py` satır 691 civarı `generate_figures`), `anomalies_and_leakage_audit.csv` (`D7`) | **Hesap ve tablo (`D7`) güncellendi**; Furkan grafik üretim koduna uygulayacak. |
| **7** | **`fig3` B paneli `std / sqrt(n)` hata çubukları** | `axes[1].barh(..., xerr=st_order['target_std'] / np.sqrt(st_order['usable_next_day_targets']))` (i.i.d. varsayımlı standart hata çubuğu). | Betimsel istasyon grafiğinde zaman bağımlılığını (otokorelasyonu) yok sayan `std / sqrt(n)` hata çubukları **kaldırılmalı** veya `station_missingness_and_regimes.csv` içindeki açık dağılım özetleriyle (ör. `p25–p75` çeyrekler açıklığı çubuğu veya `±1 std` / medyan+IQR gösterimi) değiştirilmelidir. | Günlük PM2.5 lag-1 otokorelasyonu $r = 0.5586$ (`correlations_and_lags.csv`); `anomalies_and_leakage_audit.csv` (`D5_SPATIAL_DEPENDENCE_ACROSS_STATIONS`). | `reports/stage5/fig3_seasonality_and_station_regimes.png` (`src/stage5.py` `generate_figures`), `Proje_Ilerleme_Belgesi_Ilk_Dort_Asama.docx` | **Açıklama `D5` içinde netleştirildi**; Furkan `fig3` grafik koduna uygulayacak. |
| **8** | **Bloklu eksiklik ve uç değer yorum sınırı (Bulgu vs. Yorum)** | *"Eksikler MCAR değil, bloklu sensör kesintileridir."* ve *"Kışın gerçek ağır sis/kirlilik atakları olduğu için hedef değerler kırpılmayacak."* | *"Bulgu: En uzun PM2.5 kesintisi 343 saattir ve 4.969 saatte 6 kirletici eşzamanlı eksiktir; saatlik PM2.5 953 saatte >=500 µg/m³ ve 1 saatte 999 µg/m³'tür (%5,18 PM2.5 > PM10). Sınır ve Yorum: Bloklu eksiklik tek başına MCAR/MAR/MNAR mekanizmasını kesin kanıtlamaz; yüksek değerlerin tamamının gerçek olay olduğu da yalnız EDA'dan kesinleşmez (sensör tavanı/gürültü karışabilir). Gerçek kış ataklarını keyfi eşikle silmemek için hedefleri kırpmama ve MAE kullanma bir modelleme tasarım kararıdır."* | `compute_anomalies_and_leakage_table` (`D1_TARGET_RIGHT_SKEW_AND_EXTREMES` ve `D2_STRUCTURAL_MISSINGNESS_AND_GAPS`). | `reports/stage5/anomalies_and_leakage_audit.csv` (`D1`, `D2`), `Proje_Ilerleme_Belgesi_Ilk_Dort_Asama.docx` (Tablo 36, 37, 38) | **Doğrulandı** (`D1` ve `D2` güncellendi). |
| **9** | **"Bütün kurulumlar aynı satırlarda" ifadesi** | *"Tüm adaylar ve 7 kurulum, 28 günlük ortak ısınma sonrası birebir aynı değerlendirme satırlarında puanlanacak."* | *"Aday modeller her kurulumun kendi içinde birebir aynı satırlarda karşılaştırılır; aynı doğrulama ayını paylaşan 7/14/28 günlük geçmiş penceresi kurulumları ortak ısınma kuralıyla aynı satırlarda puanlanır. Ancak doğrulama süresi (1, 2 veya 3 ay) değiştiğinde doğrulama tarih kümeleri doğal olarak farklılaşır."* | `compute_anomalies_and_leakage_table` (`D3_WINDOW_SAMPLE_MISMATCH_RISK`). | `reports/stage5/anomalies_and_leakage_audit.csv` (`D3`), `Proje_Ilerleme_Belgesi_Ilk_Dort_Asama.docx` (Bölüm 1.4, Tablo 37, 38) | **Doğrulandı** (`D3` güncellendi). |

---

## 7. Çalıştırılan Komutlar ve Doğrulama Sonuçları

Emir'in günlük tablo değişiklikleriyle (`src/rawdata.py` ve `src/stage5.py`) birleştirilmiş analizler ve sentetik doğrulama testleri proje kök dizininde aşağıdaki komutlarla çalıştırılmış ve tamamı başarılı olmuştur:

```powershell
.\.venv\Scripts\python.exe src/stage5.py
.\.venv\Scripts\python.exe tests/test_daily_target_rules.py
.\.venv\Scripts\python.exe tests/test_data_checks.py
.\.venv\Scripts\python.exe tests/test_meteorology_rules.py
.\.venv\Scripts\python.exe tests/test_window_and_eda_rules.py
```

- **Hedef ve Veri Bütünlüğü (`stage5.py`):** `17.152 = 17.152` geçerli hedef; Aşama 4 ile Aşama 5 arasında maks mutlak fark `0.0` (`rtol=atol=1e-9`); kesintisiz günlük takvim (`calendar_continuity_verified = true`).
- **Sentetik Test Sonuçları:**
  - `tests/test_daily_target_rules.py`: **4/4 kontrol geçti**
  - `tests/test_data_checks.py`: **7/7 kontrol geçti**
  - `tests/test_meteorology_rules.py`: **7/7 kontrol geçti**
  - `tests/test_window_and_eda_rules.py` (yeni): **4/4 kontrol geçti** (30 günlük Mart ısınma sınırı; başlangıcı eksik seri + uzun kesinti + 2 istasyon 7/14/28g pencere kapsama sayıları; kesintisiz günlük takvim ve tekrarlı tarih hatası; korelasyon ve aylık rejim tablolarında dönem ayrımı ve çift sayıları).

## 8. Kapsam Dışı Tutulanlar

Görev tanımına uygun olarak şu işlemler kapsam dışı tutulmuş ve tamamlanmış gibi sunulmamıştır:
- 15 aylık kayan seçim deneyi, $F(t)$ ve $R(t)$ hesapları,
- A/B/C model seçim kuralları,
- Model eğitimi (Persistence, Ridge, RF, XGBoost), tam özellik matrisi ($X/y$) kurulumu, nedensel doldurmanın eğitim pencerelerinde fit edilmesi ve yeni hiperparametre kararları.

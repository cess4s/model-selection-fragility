# Aşama 8 · Kişi 2 — Önceden Sabitlenen Seçim, Bağ Çözme, Eksik Koşu ve Belirsizlik Protokolü

Bu belge, `reports/stage8/primary/` içindeki sayısal doğrulama ve ileri ay skorları incelenmeden önce (`configs/stage8_kisi2_protocol.json` ile birlikte) sabitlenmiştir. Analiz betiği (`src/analyze_stage8_kisi2.py`) tüm kuralları doğrudan bu protokolden okur ve denetler.

---

## 1. Kapsam, Adaylar ve Kurulum Komşuluğu

- **Seçim / ileri değerlendirme ayları ($T = 15$):** `2015-06` – `2016-08` arasındaki 15 ardışık takvim ayı.
- **Kilitli nihai test sınırı:** `target_date >= 2016-09-01` satırları bu analizde hiçbir seçime, yeniden eğitime veya puanlamaya dahil edilmez.
- **Birincil tohum (seed):** `42` (`reports/stage8/primary/`). Ayrı yürütülen `seed = 43` dizini (`reports/stage8/sensitivity_seed43/`) birincil kazananları değiştirmek için kullanılmaz; yalnız protokol tutarlılığı / duyarlılık kontrolü olarak saklanır.
- **Dört aday model ve önceden sabitlenmiş sadelik sırası (`simplicity_order`):**
  1. `Persistence` (en sade referans)
  2. `Ridge`
  3. `Random Forest`
  4. `XGBoost`
- **Yedi doğrulama kurulumu (`phase == "validation"`):**
  - **Temel kurulum (`base`):** 12 ay eğitim, 3 ay doğrulama, 7 gün özellik geçmişi.
  - **Altı komşu kurulum ($\mathcal{N}_6$):** `train18` (18/3/7), `train24` (24/3/7), `val1` (12/1/7), `val2` (12/2/7), `hist14` (12/3/14), `hist28` (12/3/28).
- **Ortak ileri ay referans kurulumu (`phase == "forward"`, `setup_id == "forward_common"`):**
  - Her seçim ayı $t$ için seçimin tamamlanmasından sonra dört adayın tamamı ileri ay başlangıcından önceki **ortak son 12 ay** (`[forward_start - 12 ay, forward_start)`) ve **ortak 7 günlük özellik tanımı** (`history_days = 7`) ile tek sefer yeniden eğitilir.
  - Ay içinde yeniden eğitim yapılmaz; dört aday da aynı ileri ayda (`[forward_start, forward_start + 1 ay)`) ve birebir aynı `(station, target_date)` hedef anahtarlarında puanlanır.
- **Birincil seçim ve değerlendirme metriği:** Her istasyon için ayrı hesaplanan MAE değerlerinin 12 istasyon üzerindeki eşit ağırlıklı ortalaması (`station_macro_mae`, birim: $\mu\text{g/m}^3$, `scope == "all_stations"`).

---

## 2. Kazanan Eşitliği Toleransı ve Kurulum İçi Tam Sıralama

- **Mutlak eşitlik toleransı:** $\tau_{\text{mae}} = 10^{-9}\ \mu\text{g/m}^3$ (`configs/stage6.json` ve `configs/stage8.json` ile birebir uyumlu).
- **Kurulum içi tam sıralama kuralı ($r_{t,s}(m) \in \{1, 2, 3, 4\}$):**
  Her ay $t$ ve doğrulama kurulumu $s$ içinde kalan aday kümesi $M_{\text{kalan}}$ dört modelin tamamıyla başlatılır. Her sıra adımı $r = 1, 2, 3, 4$ için:
  1. Kalan adaylar arasındaki en düşük doğrulama MAE değeri bulunur: $m^* = \min_{m \in M_{\text{kalan}}} \text{MAE}^{\text{val}}_{t,s}(m)$.
  2. $\text{MAE}^{\text{val}}_{t,s}(m) - m^* \le 10^{-9}$ koşulunu sağlayan tüm adaylar sayısal olarak eşit kabul edilir; aralarından sadelik sırası (`Persistence → Ridge → Random Forest → XGBoost`) en önde olan aday $r$. sıraya atanır ve $M_{\text{kalan}}$ kümesinden çıkarılır.
- **Kurulum kazananı ve ilk iki model farkı:**
  - Kurulum kazananı: $w_{t,s} = \arg_m [r_{t,s}(m) = 1]$.
  - İkinci sıradaki aday: $u_{t,s} = \arg_m [r_{t,s}(m) = 2]$.
  - İlk iki model farkı: $\Delta_{1,2}(t, s) = \text{MAE}^{\text{val}}_{t,s}(u_{t,s}) - \text{MAE}^{\text{val}}_{t,s}(w_{t,s}) \ge 0$.

---

## 3. A, B ve C Seçim Kuralları ve Bağ Çözme Adımları

A, B ve C seçimleri **yalnızca ilgili ay başlamadan önce tamamlanan doğrulama (`phase == "validation"`) skorlarına** uygulanır; ileri ay (`phase == "forward"`) sonuçları seçim fonksiyonuna girdi olarak verilmez.

1. **Kural A (Temel kurulum kazananı):**
   - Temel kurulumda (`setup_id == "base"`) doğrulama MAE'si en düşük model seçilir: $A_t = w_{t,\text{base}}$.
   - En düşük MAE'ye $10^{-9}\ \mu\text{g/m}^3$ tolerans içinde birden fazla aday varsa önceden sabitlenmiş sadelik sırası (`Persistence → Ridge → Random Forest → XGBoost`) uygulanır.

2. **Kural B (Yedi kurulumda en sık kazanan model):**
   - Her aday $m$ için yedi doğrulama kurulumundaki kazanma sayısı $W_t(m) = \sum_{s=1}^{7} \mathbb{I}[r_{t,s}(m) = 1]$ ve sıra toplamı $S_t(m) = \sum_{s=1}^{7} r_{t,s}(m)$ (ortalama sıra $\bar{r}_t(m) = S_t(m)/7$) hesaplanır.
   - Bağ çözme adımları sırasıyla:
     1. **En yüksek kazanma sayısı** $W_t(m)$.
     2. Kazanma sayısı eşitliğinde **en iyi (en düşük) ortalama sıra** $\bar{r}_t(m)$ — payda 7 tüm adaylar için ortak olduğundan kayan nokta yuvarlama farkı oluşmaması için eşdeğer tam **tamsayı sıra toplamı $S_t(m)$** en küçük olan seçilir.
     3. Hem kazanma sayısı $W_t(m)$ hem de sıra toplamı $S_t(m)$ eşitse önceden sabitlenmiş **sadelik sırası** (`Persistence → Ridge → Random Forest → XGBoost`) en önde olan model seçilir.

3. **Kural C (Yedi kurulumda ortalama sırası en iyi model):**
   - Bağ çözme adımları sırasıyla:
     1. Yedi doğrulama kurulumunda **en iyi (en düşük) ortalama sıra** $\bar{r}_t(m) = S_t(m)/7$ (tam tamsayı sıra toplamı $S_t(m)$ en küçük olan).
     2. Sıra toplamı $S_t(m)$ eşitliğinde önceden sabitlenmiş **sadelik sırası** (`Persistence → Ridge → Random Forest → XGBoost`) en önde olan model seçilir.

---

## 4. Eksik veya Başarısız Koşuların Ele Alınma Politikası (`fail_closed`)

Herhangi bir seçim veya karşılaştırma tablosu üretilmeden önce aşağıdaki zorunlu bütünlük kontrolleri çalıştırılır:

1. `status.json` içinde `status == "complete"` ve `planned_runs == completed_runs == 480` olmalıdır.
2. `run_log.csv` içindeki 480 model koşusunun tamamında `status == "ok"` olmalı, hiçbir koşuda hata (`failed`) bulunmamalıdır.
3. `scores.csv` içinde `420` doğrulama (`15 ay × 7 kurulum × 4 model`) ve `60` ortak ileri ay (`15 ay × 1 kurulum × 4 model`) istasyon-makro (`scope == "all_stations"`) skoru eksiksiz, sonlu (`isfinite`) ve `n_stations == 12` olmalıdır.
4. `predictions.csv` üzerinden istasyon-makro MAE/RMSE değerleri bağımsız olarak yeniden hesaplanır; kayıtlı `scores.csv` ile mutlak fark $10^{-9}\ \mu\text{g/m}^3$ toleransını aşmamalıdır.
5. Her ay ve kurulum içinde dört adayın `(station, target_date)` anahtarları ve gerçek hedef (`y_true`) değerleri birebir aynı olmalı; `forward_common` için `fit_end_exclusive == eval_start == forward_start` (ay içinde yeniden eğitim yok, `refit_months == 12`, `history_days == 7`) doğrulanmalıdır.

**Eksik koşu kararı:** Yukarıdaki koşullardan herhangi biri sağlanmazsa eksik komşu kurulumları atlayarak (örn. paydası 6'dan küçük $F(t)$ ile) veya eksik adayla kısmi seçim hesabı **yapılmaz**; analiz betiği açık hata mesajıyla durur ve eksik/hatalı koşu sapma olarak raporlanıp Kişi 1'den tamamlanmış koşu paketi talep edilir.

---

## 5. Kırılganlık $F(t)$, İleri Ay Seçim Kaybı $R(t)$ ve Zaman Bloklu Belirsizlik İşlemi

1. **Seçim kırılganlığı:**
   $$F(t) = \frac{1}{6} \sum_{s \in \mathcal{N}_6} \mathbb{I}[w_{t,s} \ne A_t]$$
   Burada $\mathcal{N}_6 = \{\text{train18}, \text{train24}, \text{val1}, \text{val2}, \text{hist14}, \text{hist28}\}$ temel kurulumun altı komşusudur.

2. **İleri ay kaybı ve eşleşmiş farklar (ortak `forward_common` anahtarlarında):**
   - Geriye dönük en iyi referans (yalnız değerlendirme referansıdır, öngörü kuralı değildir):
     $$\text{MAE}^*_{\text{fwd},t} = \min_{m \in \mathcal{M}} \text{MAE}^{\text{fwd}}_t(m)$$
   - Temel seçimin ileri ay kaybı:
     $$R(t) = \text{MAE}^{\text{fwd}}_t(A_t) - \text{MAE}^*_{\text{fwd},t} \ge 0$$
   - Eşleşmiş aylık farklar:
     $$\Delta\text{MAE}_{B-A}(t) = \text{MAE}^{\text{fwd}}_t(B_t) - \text{MAE}^{\text{fwd}}_t(A_t), \quad \Delta\text{MAE}_{C-A}(t) = \text{MAE}^{\text{fwd}}_t(C_t) - \text{MAE}^{\text{fwd}}_t(A_t), \quad \Delta\text{MAE}_{C-B}(t) = \text{MAE}^{\text{fwd}}_t(C_t) - \text{MAE}^{\text{fwd}}_t(B_t)$$
     Negatif $\Delta\text{MAE}_{B-A}$ değeri B lehinedir.

3. **Birincil ilişki ve önceden sabitlenen zaman-bloklu belirsizlik işlemi:**
   - **Birincil istatistik:** 15 seçim ayında $F(t)$ ile $R(t)$ arasındaki **Spearman sıra korelasyonu** $\rho_S(F, R)$ (eşitliklerde ortalama sıra / average rank).
   - **Önceden sabitlenen birincil belirsizlik işlemi — 3 Aylık Hareketli Blok Bootstrap (Moving Block Bootstrap, MBB):**
     - Kronolojik 15 seçim ayı dizisinde temel doğrulama penceresi ve mevsim ölçeğiyle uyumlu **bitişik $L = 3$ aylık bloklar** (`[t, t+1, t+2]`, toplam $15 - 3 + 1 = 13$ blok) tanımlanır.
     - Sabit tohum (`seed = 42`) ile $B_{\text{boot}} = 10.000$ tekrar boyunca 13 bloktan yerine koyarak 5 blok çekilip uç uca eklenerek 15 aylık sözde-seriler üretilir; her tekrarda $\rho_S(F^*, R^*)$, $\overline{R^*}$ ve eşleşmiş ortalama farklar ($\overline{\Delta\text{MAE}}^*_{B-A}$, $\overline{\Delta\text{MAE}}^*_{C-A}$, $\overline{\Delta\text{MAE}}^*_{C-B}$) hesaplanarak `%95` yüzdelik dilim aralığı (`[p2.5, p97.5]`) raporlanır. Sabit değerli ($F^*$ veya $R^*$ değişmeyen) tekrar oluşursa sayısı ayrı kaydedilir ve yüzdelikler tanımlı tekrarlar üzerinden hesaplanır.
   - **Tamamlayıcı deterministik blok duyarlılığı:** 15 ayı tam bölen 5 örtüşmeyen 3 aylık mevsim bloğunun (`2015_JJA`, `2015_SON`, `2015_16_DJF`, `2016_MAM`, `2016_JJA`) tek tek çıkarılmasıyla (Leave-One-Season-Out, 12 ay) ve $L \in \{2, 3, 5\}$ blok uzunluklarıyla duyarlılık kontrol edilir.

4. **Keşifsel ek karşılaştırmalar ve yorum sınırı:**
   - Temel kurulum doğrulama MAE'si $\text{MAE}^{\text{val}}_{t,\text{base}}(A_t)$ ile $R(t)$ arasındaki ve temel kurulum ilk iki aday farkı $\Delta_{1,2}(t, \text{base})$ ile $R(t)$ / $F(t)$ arasındaki Spearman ilişkileri **keşifsel (exploratory)** olarak etiketlenir; birincil hipotez testi yerine geçmez.
   - B'nin A'ya üstünlüğü yoksa veya $F(t)$–$R(t)$ ilişkisi zayıf/ters yönlü ise sonuç olduğu gibi raporlanır; 15 örtüşen seçim ayındaki korelasyon nedensellik veya kesin öngörü kanıtı olarak sunulmaz.

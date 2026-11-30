# Aşama 8 · Kişi 2 — Seçim Kırılganlığı $F(t)$, İleri Ay Kaybı $R(t)$ ve A/B/C Karşılaştırması

**Durum:** Tamamlandı (`seed = 42`, 15 seçim ayı: Haziran 2015 – Ağustos 2016; `480/480` başarılı model koşusu doğrulandı).

Bu analiz notu, Kişi 1 tarafından sabitlenip çalıştırılan ortak doğrulama ve ortak ileri ay (`forward_common`) çıktıları üzerinde [önceden kayıtlı seçim ve belirsizlik protokolünü](secim_kurallari_protokolu.md) (`configs/stage8_kisi2_protocol.json`) uygular.

---

## 1. Önceden Sabitlenen Seçim, Bağ Çözme, Eksik Koşu ve Belirsizlik Kuralları

Sonuç tabloları üretilmeden önce sabitlenen kuralların özeti:

- **Puanlama metriği ve eşitlik toleransı:** Her kurulumda 12 istasyonun eşit ağırlıklı ortalama doğrulama MAE'si (`station_macro_mae`, $\mu\text{g/m}^3$) kullanılır. Mutlak eşitlik toleransı $\tau_{\text{mae}} = 10^{-9}\ \mu\text{g/m}^3$, önceden sabitlenmiş sadelik sırası **`Persistence → Ridge → Random Forest → XGBoost`**'tur.
- **Kurulum içi tam sıralama ($1..4$):** Kalan adaylar arasındaki en düşük doğrulama MAE'ye $10^{-9}$ tolerans içinde olan adaylar arasından sadelik sırası en önde olan model sıradaki dereceye atanır.
- **Kural A (Temel kurulum):** `base` (`12` ay eğitim, `3` ay doğrulama, `7` gün geçmiş) kurulumunda 1. sıradaki aday.
- **Kural B (7 kurulumda en sık kazanan):** Yedi doğrulama kurulumunda (`base`, `train18`, `train24`, `val1`, `val2`, `hist14`, `hist28`) kazanma sayısı $W_t(m)$ en yüksek olan aday; eşitlikte 7 kurulumdaki ortalama sırası $\bar{r}_t(m) = S_t(m)/7$ (kayan nokta yuvarlama hatasını önlemek üzere tam tamsayı sıra toplamı $S_t(m)$) en düşük olan aday; hâlâ eşitlik varsa sadelik sırası.
- **Kural C (7 kurulumda ortalama sırası en iyi):** Yedi doğrulama kurulumunda ortalama sırası $\bar{r}_t(m) = S_t(m)/7$ (tamsayı sıra toplamı $S_t(m)$) en düşük olan aday; eşitlikte sadelik sırası.
- **Eksik / başarısız koşu kuralı (`fail_closed`):** `480/480` koşunun tamamı `ok`, sonlu ve 12 istasyonlu olmadan kısmi komşu veya kısmi aday kümesiyle $F(t)$, A/B/C ya da $R(t)$ hesaplanmaz.
- **Ortak ileri ay referansı (`forward_common`):** Her seçimden sonra dört aday ileri ay başlamadan önceki ortak son `12` ayda ve `7` günlük özellik tanımıyla bir kez yeniden eğitilir; ay içinde yeniden eğitim yapılmaz ve dört aday aynı ileri aydaki ortak `(station, target_date)` anahtarlarında puanlanır.
- **Önceden sabitlenen zaman-bloklu belirsizlik işlemi:** 15 sıralı seçim ayında bitişik **$L = 3$ aylık hareketli blok bootstrap** (`Moving Block Bootstrap`, 13 örtüşen 3 aylık bloktan yerine koyarak 5 blok çekimi, $B = 10.000$ tekrar, `seed = 42`, `%95` yüzdelik dilim aralığı `[p2.5, p97.5]`) ve tamamlayıcı deterministik **mevsim bloğu çıkarma** (`5` örtüşmeyen 3 aylık mevsim bloğu: `2015_JJA`, `2015_SON`, `2015_16_DJF`, `2016_MAM`, `2016_JJA`). Temel doğrulama MAE ve ilk iki aday farkıyla yapılan ek korelasyonlar **keşifsel** olarak işaretlenmiştir.

---

## 2. Temel Bulguların Özeti (Dürüst ve Nedensellik İddiasız Raporlama)

1. **Seçim kırılganlığı $F(t)$ sıfırdan farklıdır ve aylara göre değişir:** 15 seçim ayının **12/15**'inde en az bir komşu kurulum temel kazananı ($A_t$) değiştirmiştir (`F = 0` yalnız **3/15** ayda görüldü). Ortalama $F(t) = 0.378$ (medyan `0.333`, aralık `0.000 – 0.833`).
2. **İleri ay seçim kaybı $R(t)$:** Temel seçimin geriye dönük en düşük ileri ay MAE referansına göre kaybı 15 ayda ortalama **2.528 $\mu\text{g/m}^3$** (medyan `1.458`, aralık `0.000 – 8.577`, 3 aylık MBB `%95` aralığı `[1.506, 4.251]`). `4/15` ayda $A_t$ aynı zamanda ileri ayın en düşük MAE'li adayı olmuştur (`R(t) = 0`).
3. **$F(t)$–$R(t)$ ilişkisi ($H_1$ desteklenmedi):** 15 ayda Spearman sıra korelasyonu **$\rho_S = -0.263$** olup beklenen pozitif yönün tersindedir ve 3 aylık hareketli blok bootstrap `%95` aralığı sıfırı geniş biçimde kapsar (**`[-0.571, 0.200]`**). Yüksek komşu uyuşmazlığı ($F$) bu örneklemde daha yüksek ileri ay kaybı ($R$) ile birlikte hareket etmemiştir; örneğin en yüksek kayıp (`2015-12`, `R = 8.577`) `F = 0.000` (`A = Persistence`) düzeyinde gerçekleşmiştir.
4. **A/B/C karşılaştırması — B ve C üstünlüğü gözlenmedi:**
   - **B ile A:** `13/15` ayda aynı modeli seçti; farklılaştığı **2 ayda** (`2016-07: +3.638, 2016-08: +2.496` $\mu\text{g/m}^3$) B üstünlük sağlayamadı (`0` ay B lehine, `13` ay eşit, `2` ay A lehine). 15 aylık eşleşmiş ortalama **$\overline{\Delta\text{MAE}}_{B-A} = +0.409\ \mu\text{g/m}^3$** (MBB `%95` aralığı `[+0.000, +0.818]`).
   - **C ile A:** `12/15` ayda aynı modeli seçti; farklılaştığı **3 ayda** (`2016-06: -0.297, 2016-07: +3.638, 2016-08: -0.320` $\mu\text{g/m}^3$; `2` ay C lehine, `1` ay A lehine) iki küçük kazanım `2016-07` ayındaki kaybı karşılamadı. 15 aylık eşleşmiş ortalama **$\overline{\Delta\text{MAE}}_{C-A} = +0.201\ \mu\text{g/m}^3$** (MBB `%95` aralığı `[-0.040, +0.604]`).
   - **C ile B:** `13/15` ayda aynı modeli seçti; farklılaştığı **2 ayda** (`2016-06: -0.297, 2016-08: -2.816` $\mu\text{g/m}^3$) C daha düşük MAE verdi; 15 aylık eşleşmiş ortalama **$\overline{\Delta\text{MAE}}_{C-B} = -0.208\ \mu\text{g/m}^3$** (MBB `%95` aralığı `[-0.415, +0.000]`).
5. **Sonuç yorumu:** Bu 15 aylık geliştirme penceresinde komşu kurulum oylaması (B) veya ortalama sıra seçimi (C), temel kuruluma (A) kıyasla ileri ay hatasını azaltmamıştır ($H_0$ reddedilemez). Raporlanan korelasyonlar 15 örtüşen pencereye ve Pekin'deki 12 istasyona ait betimsel özetlerdir; nedensellik ya da kesin öngörü kanıtı değildir.

---

## 3. 15 Aylık Seçim Tablosu (7 Kurulum Kazananları, Kazanma Sayıları, Ortalama Sıralar ve A/B/C)

Aday kısaltmaları: `Pers` = Persistence, `Ridge` = Ridge, `RF` = Random Forest, `XGB` = XGBoost. Yedi kurulumun tamamına ait 4 model doğrulama MAE'leri, dereceleri ve her kurulumun ilk iki aday farkı [`setup_validation_details.csv`](setup_validation_details.csv) (`105` satır) ve [`monthly_selection_table.csv`](monthly_selection_table.csv) dosyalarında tam hassasiyetle kayıtlıdır.

| Seçim ayı | `base` | `train18` | `train24` | `val1` | `val2` | `hist14` | `hist28` | Temel MAE (A) | Temel ilk-2 fark | Kazanma sayısı (Pers/Ridge/RF/XGB) | Ort. sıra (Pers/Ridge/RF/XGB) | A | B | C | Bağ çözme (B / C) |
|---|---|---|---|---|---|---|---|---:|---:|---|---|---|---|---|---|
| 2015-06 | XGB | Ridge | XGB | RF | RF | XGB | XGB | 31.013 | 0.947 | 0/1/2/4 | 3.57/2.86/2.14/1.43 | XGB | XGB | XGB | `unique_max_wins / unique_min_mean_rank` |
| 2015-07 | RF | Ridge | Ridge | Ridge | Pers | RF | RF | 28.593 | 0.850 | 1/3/3/0 | 3.00/2.57/1.86/2.57 | RF | RF | RF | `mean_rank / unique_min_mean_rank` |
| 2015-08 | Pers | Pers | RF | Pers | Pers | Pers | Pers | 27.147 | 1.539 | 6/0/1/0 | 1.29/4.00/2.29/2.43 | Pers | Pers | Pers | `unique_max_wins / unique_min_mean_rank` |
| 2015-09 | Pers | Pers | Pers | Pers | Pers | Pers | Pers | 26.104 | 2.656 | 7/0/0/0 | 1.00/3.86/2.14/3.00 | Pers | Pers | Pers | `unique_max_wins / unique_min_mean_rank` |
| 2015-10 | Pers | Pers | Pers | RF | Pers | Pers | Pers | 25.024 | 3.571 | 6/0/1/0 | 1.14/4.00/2.14/2.71 | Pers | Pers | Pers | `unique_max_wins / unique_min_mean_rank` |
| 2015-11 | Pers | Pers | Pers | RF | RF | Pers | Pers | 30.730 | 0.452 | 5/0/2/0 | 1.43/4.00/1.86/2.71 | Pers | Pers | Pers | `unique_max_wins / unique_min_mean_rank` |
| 2015-12 | Pers | Pers | Pers | Pers | Pers | Pers | Pers | 38.412 | 0.425 | 7/0/0/0 | 1.00/3.71/2.57/2.71 | Pers | Pers | Pers | `unique_max_wins / unique_min_mean_rank` |
| 2016-01 | RF | RF | XGB | RF | Pers | Pers | Pers | 61.730 | 0.577 | 3/0/3/1 | 2.00/4.00/1.86/2.14 | RF | RF | RF | `mean_rank / unique_min_mean_rank` |
| 2016-02 | Pers | Pers | XGB | Pers | RF | Pers | Pers | 62.240 | 4.230 | 5/0/1/1 | 1.57/3.86/2.29/2.29 | Pers | Pers | Pers | `unique_max_wins / unique_min_mean_rank` |
| 2016-03 | Pers | Pers | Pers | Pers | Pers | Pers | Pers | 58.077 | 3.813 | 7/0/0/0 | 1.00/3.71/2.14/3.14 | Pers | Pers | Pers | `unique_max_wins / unique_min_mean_rank` |
| 2016-04 | Pers | Pers | Pers | RF | Pers | Pers | Pers | 43.334 | 4.744 | 6/0/1/0 | 1.29/3.86/1.86/3.00 | Pers | Pers | Pers | `unique_max_wins / unique_min_mean_rank` |
| 2016-05 | Pers | RF | Pers | Ridge | RF | Pers | Pers | 41.303 | 2.505 | 4/1/2/0 | 1.86/3.00/2.14/3.00 | Pers | Pers | Pers | `unique_max_wins / unique_min_mean_rank` |
| 2016-06 | RF | RF | XGB | RF | Ridge | Ridge | XGB | 37.672 | 0.161 | 0/2/3/2 | 3.71/2.57/2.00/1.71 | RF | RF | XGB | `unique_max_wins / unique_min_mean_rank` |
| 2016-07 | Ridge | XGB | XGB | Ridge | RF | Ridge | XGB | 27.624 | 0.199 | 0/3/1/3 | 3.86/1.86/2.71/1.57 | Ridge | XGB | XGB | `mean_rank / unique_min_mean_rank` |
| 2016-08 | RF | XGB | RF | Ridge | Ridge | Ridge | XGB | 25.554 | 0.141 | 0/3/2/2 | 4.00/2.00/2.29/1.71 | RF | Ridge | XGB | `unique_max_wins / unique_min_mean_rank` |

- **Seçilme sıklıkları (15 ay):** A: XGBoost `1`, Ridge `1`, Persistence `9`, RF `4` · B: XGBoost `2`, Ridge `1`, Persistence `9`, RF `3` · C: XGBoost `4`, Ridge `0`, Persistence `9`, RF `2`.
- **Bağ çözme (tie-break) tetiklenen aylar:** B kuralında `3` ay (2015-07 (mean_rank), 2016-01 (mean_rank), 2016-07 (mean_rank)); C kuralında `0` ay (yok). 105 kurulumun hiçbirinde $10^{-9}$ içinde doğrulama MAE eşitliği oluşmamıştır.

---

## 4. Aylık $F(t)$ ve $R(t)$ Tablosu

Tam sayısal tablo: [`fr_table.csv`](fr_table.csv). Geriye dönük en düşük ileri ay MAE sütunu **yalnız değerlendirme referansıdır**; önceden bilinemez ve bir seçim kuralı olarak sunulamaz.

| Seçim ayı | A (Temel seçim) | Değişen komşu (/6) | Değişen kurulumlar | $F(t)$ | İleri ay MAE(A) | Geriye dönük en iyi aday (referans) | Geriye dönük en düşük MAE | $R(t)$ ($\mu\text{g/m}^3$) | İstasyon-günü |
|---|---|---:|---|---:|---:|---|---:|---:|---:|
| 2015-06 | XGBoost | 3/6 | train18, val1, val2 | 0.500 | 32.529 | Ridge | 31.798 | 0.731 | 353 |
| 2015-07 | Random Forest | 4/6 | train18, train24, val1, val2 | 0.667 | 26.674 | Persistence | 24.814 | 1.860 | 369 |
| 2015-08 | Persistence | 1/6 | train24 | 0.167 | 21.828 | Persistence | 21.828 | 0.000 | 367 |
| 2015-09 | Persistence | 0/6 | — | 0.000 | 28.571 | Random Forest | 27.113 | 1.458 | 355 |
| 2015-10 | Persistence | 1/6 | val1 | 0.167 | 41.873 | Random Forest | 35.119 | 6.754 | 359 |
| 2015-11 | Persistence | 2/6 | val1, val2 | 0.333 | 44.734 | Persistence | 44.734 | 0.000 | 354 |
| 2015-12 | Persistence | 0/6 | — | 0.000 | 99.054 | Random Forest | 90.477 | 8.577 | 369 |
| 2016-01 | Random Forest | 4/6 | train24, val2, hist14, hist28 | 0.667 | 49.433 | Persistence | 42.325 | 7.108 | 372 |
| 2016-02 | Persistence | 2/6 | train24, val2 | 0.333 | 31.387 | Persistence | 31.387 | 0.000 | 347 |
| 2016-03 | Persistence | 0/6 | — | 0.000 | 55.606 | Random Forest | 53.493 | 2.114 | 369 |
| 2016-04 | Persistence | 1/6 | val1 | 0.167 | 36.068 | Ridge | 32.307 | 3.761 | 347 |
| 2016-05 | Persistence | 3/6 | train18, val1, val2 | 0.500 | 29.853 | Random Forest | 25.676 | 4.177 | 367 |
| 2016-06 | Random Forest | 4/6 | train24, val2, hist14, hist28 | 0.667 | 22.907 | Ridge | 21.842 | 1.065 | 351 |
| 2016-07 | Ridge | 4/6 | train18, train24, val2, hist28 | 0.667 | 26.606 | Ridge | 26.606 | 0.000 | 358 |
| 2016-08 | Random Forest | 5/6 | train18, val1, val2, hist14, hist28 | 0.833 | 20.957 | XGBoost | 20.637 | 0.320 | 371 |

- **Geriye dönük ileri ay en düşük MAE dağılımı (yalnız referans):** Ridge `4` ay, XGBoost `1` ay, Random Forest `5` ay, Persistence `5` ay.

---

## 5. A/B/C Ortak İleri Ay MAE Tablosu

Tam tablo: [`abc_forward_mae_table.csv`](abc_forward_mae_table.csv). Dört adayın tamamı her seçimden sonra ortak son 12 ay ve 7 günlük özellik tanımıyla (`forward_common`) tek sefer yeniden eğitilmiş ve aynı ileri ayda ortak `(station, target_date)` anahtarlarında puanlanmıştır.

| Seçim ayı | Satır (İst.) | Pers MAE | Ridge MAE | RF MAE | XGB MAE | A | B | C | MAE(A) | MAE(B) | MAE(C) | En düşük MAE (ref.) |
|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| 2015-06 | 353 (12) | 31.902 | 31.798 | 32.875 | 32.529 | XGB | XGB | XGB | 32.529 | 32.529 | 32.529 | 31.798 |
| 2015-07 | 369 (12) | 24.814 | 36.101 | 26.674 | 27.170 | RF | RF | RF | 26.674 | 26.674 | 26.674 | 24.814 |
| 2015-08 | 367 (12) | 21.828 | 26.837 | 24.914 | 26.470 | Pers | Pers | Pers | 21.828 | 21.828 | 21.828 | 21.828 |
| 2015-09 | 355 (12) | 28.571 | 35.921 | 27.113 | 31.781 | Pers | Pers | Pers | 28.571 | 28.571 | 28.571 | 27.113 |
| 2015-10 | 359 (12) | 41.873 | 64.766 | 35.119 | 37.719 | Pers | Pers | Pers | 41.873 | 41.873 | 41.873 | 35.119 |
| 2015-11 | 354 (12) | 44.734 | 51.413 | 54.461 | 52.125 | Pers | Pers | Pers | 44.734 | 44.734 | 44.734 | 44.734 |
| 2015-12 | 369 (12) | 99.054 | 99.533 | 90.477 | 90.986 | Pers | Pers | Pers | 99.054 | 99.054 | 99.054 | 90.477 |
| 2016-01 | 372 (12) | 42.325 | 50.980 | 49.433 | 48.073 | RF | RF | RF | 49.433 | 49.433 | 49.433 | 42.325 |
| 2016-02 | 347 (12) | 31.387 | 46.685 | 47.132 | 49.266 | Pers | Pers | Pers | 31.387 | 31.387 | 31.387 | 31.387 |
| 2016-03 | 369 (12) | 55.606 | 56.972 | 53.493 | 54.458 | Pers | Pers | Pers | 55.606 | 55.606 | 55.606 | 53.493 |
| 2016-04 | 347 (12) | 36.068 | 32.307 | 36.407 | 34.329 | Pers | Pers | Pers | 36.068 | 36.068 | 36.068 | 32.307 |
| 2016-05 | 367 (12) | 29.853 | 30.888 | 25.676 | 26.738 | Pers | Pers | Pers | 29.853 | 29.853 | 29.853 | 25.676 |
| 2016-06 | 351 (12) | 26.533 | 21.842 | 22.907 | 22.610 | RF | RF | XGB | 22.907 | 22.907 | 22.610 | 21.842 |
| 2016-07 | 358 (12) | 31.297 | 26.606 | 30.501 | 30.244 | Ridge | XGB | XGB | 26.606 | 30.244 | 30.244 | 26.606 |
| 2016-08 | 371 (12) | 21.677 | 23.453 | 20.957 | 20.637 | RF | Ridge | XGB | 20.957 | 23.453 | 20.637 | 20.637 |

- **15 aylık ortalama ileri ay MAE ($\mu\text{g/m}^3$):** Sabit adaylar — Persistence `37.835`, Ridge `42.407`, Random Forest `38.543`, XGBoost `39.009` · Seçim kuralları — **A: `37.872`**, **B: `38.281`**, **C: `38.073`** (geriye dönük alt sınır referansı: `35.344`).

---

## 6. Eşleşmiş İleri Ay Fark Tablosu ($\Delta\text{MAE}$)

Tam tablo: [`paired_differences_table.csv`](paired_differences_table.csv) ve özet [`paired_differences_summary.csv`](paired_differences_summary.csv). Negatif $\Delta\text{MAE}_{X-Y}$ değeri $X$ kuralının o ayda $Y$ kuralından daha düşük MAE ürettiğini gösterir.

| Seçim ayı | Ortak anahtar | A | B | C | $\Delta\text{MAE}(B-A)$ | $\Delta\text{MAE}(C-A)$ | $\Delta\text{MAE}(C-B)$ | $\Delta\text{MAE}(A-\text{Pers})$ | $\Delta\text{MAE}(B-\text{Pers})$ | $\Delta\text{MAE}(C-\text{Pers})$ |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| 2015-06 | 353 | XGB | XGB | XGB | +0.000 | +0.000 | +0.000 | +0.627 | +0.627 | +0.627 |
| 2015-07 | 369 | RF | RF | RF | +0.000 | +0.000 | +0.000 | +1.860 | +1.860 | +1.860 |
| 2015-08 | 367 | Pers | Pers | Pers | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| 2015-09 | 355 | Pers | Pers | Pers | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| 2015-10 | 359 | Pers | Pers | Pers | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| 2015-11 | 354 | Pers | Pers | Pers | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| 2015-12 | 369 | Pers | Pers | Pers | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| 2016-01 | 372 | RF | RF | RF | +0.000 | +0.000 | +0.000 | +7.108 | +7.108 | +7.108 |
| 2016-02 | 347 | Pers | Pers | Pers | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| 2016-03 | 369 | Pers | Pers | Pers | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| 2016-04 | 347 | Pers | Pers | Pers | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| 2016-05 | 367 | Pers | Pers | Pers | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| 2016-06 | 351 | RF | RF | XGB | +0.000 | -0.297 | -0.297 | -3.626 | -3.626 | -3.923 |
| 2016-07 | 358 | Ridge | XGB | XGB | +3.638 | +3.638 | +0.000 | -4.691 | -1.054 | -1.054 |
| 2016-08 | 371 | RF | Ridge | XGB | +2.496 | -0.320 | -2.816 | -0.719 | +1.776 | -1.040 |

### 15 Aylık Eşleşmiş Fark Özeti ve 3 Aylık Hareketli Blok Bootstrap (`L = 3`, `B = 10.000`)

| Karşılaştırma | Ortalama ($\mu\text{g/m}^3$) | Medyan | IQR | Min | Maks | Negatif / Eşit / Pozitif ay | MBB `%95` aralığı |
|---|---:|---:|---:|---:|---:|---|---:|
| `B - A` | +0.409 | +0.000 | 0.000 | +0.000 | +3.638 | 0 / 13 / 2 | [+0.000, +0.818] |
| `C - A` | +0.201 | +0.000 | 0.000 | -0.320 | +3.638 | 2 / 12 / 1 | [-0.040, +0.604] |
| `C - B` | -0.208 | +0.000 | 0.000 | -2.816 | +0.000 | 2 / 13 / 0 | [-0.415, +0.000] |
| `A - Persistence` | +0.037 | +0.000 | 0.000 | -4.691 | +7.108 | 3 / 9 / 3 | [-1.399, +1.546] |
| `B - Persistence` | +0.446 | +0.000 | 0.313 | -3.626 | +7.108 | 2 / 9 / 4 | [-0.694, +1.546] |
| `C - Persistence` | +0.239 | +0.000 | 0.000 | -3.923 | +7.108 | 3 / 9 / 3 | [-0.925, +1.546] |
| `MAE(A) - min_4_candidates [retrospective]` | 2.528 | 1.458 | 3.809 | 0.000 | 8.577 | 0 / 4 / 11 | [1.506, 4.251] |

---

## 7. $F(t)$–$R(t)$ Spearman İlişkisi, Zaman-Bloklu Belirsizlik ve Keşifsel Karşılaştırmalar

Tam tablolar: [`correlations_and_uncertainty.csv`](correlations_and_uncertainty.csv) ve [`block_uncertainty_diagnostics.csv`](block_uncertainty_diagnostics.csv).

### 7.1 Birincil ve Keşifsel Spearman Korelasyonları (`n = 15` ay)

| Karşılaştırma | Statü | Spearman $\rho_S$ | MBB medyan $\rho_S$ | MBB `%95` aralığı (`L = 3`) | Tanımlı / Sabit tekrar | Not |
|---|---|---:|---:|---|---|---|
| `F(t)` vs `R(t)` | **Birincil (Önceden sabitli)** | -0.263 | -0.197 | [-0.571, 0.200] | 10000 / 0 | Birincil hipotez H1 testi: komşu kurulum kazanma kırılganlığı F(t) ile A ileri ay kaybı R(t) arasındaki Spearman sıra ilişkisi. |
| `base_val_winner_mae` vs `R(t)` | *Keşifsel (Exploratory)* | 0.250 | 0.131 | [-0.408, 0.696] | 10000 / 0 | Keşifsel ek karşılaştırma: temel kurulum doğrulama kazanan MAE düzeyi ile ileri ay kaybı R(t) arasındaki Spearman ilişkisi. |
| `base_val_top2_gap_mae` vs `R(t)` | *Keşifsel (Exploratory)* | 0.182 | 0.077 | [-0.609, 0.645] | 10000 / 0 | Keşifsel ek karşılaştırma: temel kurulumda ilk iki aday doğrulama MAE farkı ile ileri ay kaybı R(t) arasındaki Spearman ilişkisi. |
| `base_val_top2_gap_mae` vs `F(t)` | *Keşifsel (Exploratory)* | -0.620 | -0.502 | [-0.897, 0.163] | 10000 / 0 | Keşifsel ek karşılaştırma: temel kurulumda ilk iki aday doğrulama MAE farkı ile kırılganlık F(t) arasındaki Spearman ilişkisi. |

### 7.2 Zaman Blokları Duyarlılığı (`L = 2, 3, 5` MBB ve 3 Aylık Mevsim Bloğu Çıkarma)

| Tanı türü | Etiket | Dışlanan aylar | Ay sayısı | Spearman $\rho_S(F, R)$ | MBB `%95` $\rho_S$ aralığı | Ort. $R(t)$ | Ort. $\Delta\text{MAE}(B-A)$ |
|---|---|---|---:|---:|---|---:|---:|
| `mbb_block_length_sensitivity` | `MBB_L2m` | — | 15 | -0.263 | [-0.598, 0.268] | 2.528 | +0.409 |
| `mbb_block_length_sensitivity` | `MBB_L3m` | — | 15 | -0.263 | [-0.571, 0.200] | 2.528 | +0.409 |
| `mbb_block_length_sensitivity` | `MBB_L5m` | — | 15 | -0.263 | [-0.495, 0.137] | 2.528 | +0.409 |
| `leave_one_season_block_out` | `drop_2015_JJA` | 2015-06, 2015-07, 2015-08 | 12 | -0.358 | — | 2.944 | +0.511 |
| `leave_one_season_block_out` | `drop_2015_SON` | 2015-09, 2015-10, 2015-11 | 12 | -0.259 | — | 2.476 | +0.511 |
| `leave_one_season_block_out` | `drop_2015_16_DJF` | 2015-12, 2016-01, 2016-02 | 12 | -0.337 | — | 1.853 | +0.511 |
| `leave_one_season_block_out` | `drop_2016_MAM` | 2016-03, 2016-04, 2016-05 | 12 | -0.171 | — | 2.323 | +0.511 |
| `leave_one_season_block_out` | `drop_2016_JJA` | 2016-06, 2016-07, 2016-08 | 12 | -0.072 | — | 3.045 | +0.000 |

- **Keşifsel bulguların yorum sınırı:** Temel kurulumda ilk iki aday arasındaki doğrulama MAE farkı büyüdükçe komşu kurulumlarda kazanan değişim oranı $F(t)$ beklendiği gibi daha düşük olma eğilimindedir (keşifsel $\rho_S < 0$); ancak ne $F(t)$ ne de doğrulama ilk-iki farkı ileri ay seçim kaybı $R(t)$ için güvenilir bir pozitif/negatif öngörü sinyali üretmiştir. Kış ayları (`2015_16_DJF`) çıkarıldığında dahi $\rho_S(F, R)$ pozitif ve güçlü hale gelmemektedir.

---

## 8. Doğrulama Kontrolleri (Ortak Anahtar, İleri Aya Bakmama ve Kişi 1 / Kişi 3 Mutabakatı)

Tüm otomatik denetimler [`verification_checks.json`](verification_checks.json) dosyasında kayıtlıdır:

1. **Eksik koşu kapısı (`fail_closed`):** `status == complete`, `480/480` koşu başarılı (`failed_runs = 0`), `target_date < 2016-09-01` doğrulandı.
2. **A/B/C ortak ileri ay anahtar doğrulaması:** 15 ayın tamamında dört adayın (dolayısıyla A, B ve C'nin) birebir aynı `(station, target_date)` anahtarlarını ve `y_true` değerlerini kullandığı, ay içinde yeniden eğitim yapılmadığı (`refit_months = 12`, `history_days = 7`, `fit_end_exclusive == forward_start`) ve 12 istasyonun tamamının yer aldığı doğrulandı.
3. **Skor yeniden hesabı ve eşleşmiş anahtar özdeşliği:** `predictions.csv` üzerinden yeniden hesaplanan istasyon-makro MAE ile `scores.csv` arasındaki en büyük mutlak fark `0.000e+00` $\mu\text{g/m}^3$; anahtar bazında eşleşmiş mutlak hata farklarıyla makro $\Delta\text{MAE}$ arasındaki en büyük fark `5.329e-15` $\mu\text{g/m}^3$.
4. **İleri ay sonucuna bakmadan seçim (karşı-olgusal körlük testi):** Tüm ileri ay tahmin ve skorları yapay olarak ters çevrilip kaydırıldığında A, B, C, kazanma sayıları, ortalama sıralar ve $F(t)$ değerlerinin `15/15` ayda **birebir değişmeden kaldığı** otomatik olarak doğrulandı (`counterfactual_forward_perturbation_leaves_A_B_C_F_unchanged = True`).
5. **Ayrı `seed = 43` duyarlılık kontrolü ([`seed43_sensitivity_comparison.csv`](seed43_sensitivity_comparison.csv)):** Birincil kazananları değiştirmeden yapılan ikincil kontrolde A `3/15`, B `3/15`, C `1/15` ve $F(t)$ `4/15` ayda değişmiştir.

## 9. Yeniden Üretim

```powershell
.\.venv\Scripts\python.exe src/analyze_stage8_kisi2.py
.\.venv\Scripts\python.exe -m unittest tests/test_stage8_kisi2.py -v
.\.venv\Scripts\python.exe src/audit_stage8.py --person2 reports/stage8/kisi2/reconciliation_selection_seed42.csv --output .venv/stage8-kisi3-check
```

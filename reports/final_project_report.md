# Final Proje Raporu — Hava Kalitesi Tahmininde Model Seçimi Kırılganlığı ve İleri Dönem Performansı

**Ders:** Introduction to Data Science  
**Proje Ekibi:** Yunus Dalkıran, Muhammet Mustafa Özbey, Furkan Akdağ, Yahya Aydilek, Emir Çalışkan  
**Hedef Yayın Platformu:** IEEE International Conference on Big Data (**IEEE BigData 2027**, Workshop / Short Paper Track — 6 sayfa IEEEtran; sıralı yedek: UBMK 2027)  
**Kod Deposu:** `https://github.com/cess4s/model-selection-fragility` (`Private`)  
**Tarih:** `01.01.2027`

---

## 1. Yönetici Özeti

Zaman serisi tahmininde model seçimi çoğu zaman tek bir eğitim penceresi, doğrulama ufku, özellik geçmişi ve hata metriği üzerinden yapılır. Bu çalışma, **UCI Beijing Multi-Site Air Quality** veri setinde (`12` istasyon, `420.768` saatlik kayıt, `17.152` geçerli ertesi gün PM2.5 hedefi) dört aday model (`Persistence`, `Ridge`, `Random Forest`, `XGBoost`) arasında tek değişkenli analiz tercihlerinin seçilen modeli ne ölçüde değiştirdiğini (**seçim kırılganlığı $F(t)$**) ve bu kırılganlığın izleyen aydaki gerçek seçim kaybını (**$R(t)$**) öngörüp öngörmediğini `21` ardışık ayda (`15` aylık geliştirme + `6` aylık kilitli nihai test) denetlemiştir.

**Temel Ampirik Bulgular:**
1. **Seçim kırılganlığı yüksek ancak $H_1$ hipotezi reddedildi:** 6 komşu kurulumdan en az biri temel kazananı geliştirmede `12/15` ayda (ort. $F = 0,378$), kilitli testte `6/6` ayda (ort. $F = 0,528$) değiştirdi. Buna karşın $F(t)$ ile $R(t)$ arasındaki Spearman korelasyonu geliştirmede **$\rho_S = -0,263$** (`L=3` MBB `%95`: `[-0,571, +0,200]`), birleşik `21` ayda **$-0,209$** olup `10/10` Random Forest seedinde negatiftir.
2. **Oylama (Kural B) ve ortalama sıra (Kural C), tek kurulum seçimini (Kural A) güvenilir biçimde aşmadı:** Geliştirmede $\overline{\Delta\text{MAE}}_{B-A} = +0,409\ \mu\text{g/m}^3$ (`0` ay B lehine, `2` ay A lehine) ve $\overline{\Delta\text{MAE}}_{C-A} = +0,201\ \mu\text{g/m}^3$. Kilitli testte `seed=42` üzerinde görülen küçük `B−A = −0,204` farkı tek-seed sapmasıdır; diğer `9/10` RF seedinde (`43..51`) Kural A üstündür (`+0,107 .. +0,608`).
3. **Seçim başarısızlığının gerçek sürücüleri izole edildi (B1–B5):**
   - **Dönem ve rejim kayması (B1, B3):** Geliştirmede MAE lideri olan `Persistence` (`37,835`), kilitli sonbahar–kış testinde çöktü (`55,393`), ağaç modelleri `12/12` istasyonda öne geçti (`XGB 48,388`, `RF 48,470`). $R(t)$'nin en güçlü açıklayıcısı `|val1 → fwd Persistence MAE shift|` sıçramasıdır (`dev` $\rho_S = +0,705$, $r = +0,802$; `21m` $\rho_S = +0,535$, $r = +0,751$).
   - **MAE–RMSE kuyruk tersine dönüşü (B2):** Seçim metriği MAE'den RMSE'ye geçtiğinde geliştirmede `59/105` (`%56,2`), kilitli testte `15/42` (`%35,7`) doğrulama kurulumu kazananı ve `10/21` ayda Kural A değişti (`F_RMSE = 0,678`). Persistence'ın en kötü `%5` günü karesel hatanın `%60,7`'sini oluşturmaktadır.
   - **Ridge `hist28` patolojisi ve refit ablasyonu (B4):** `hist28`'de çoklu doğrusallık (`cond ≈ 5,9×10^17 – 5,2×10^20`) ve negatif tahminler (`%2,43`, min `-116,22 µg/m³`) ortaya çıkmış; `clip0 + alpha=100` ile `hist28` MAE'si `47,34 → 43,51 µg/m³` iyileşmiştir. `6` aylık refit tüm öğrenen modelleri ciddi biçimde bozarken (`Ridge +13,16`, `RF +3,70`), kilitli testte ağaç modelleri için `12` ay optimaldir.
   - **Kurulum tercihi vs. seed gürültüsü (B5):** 10-seed (`42..51`) ANOVA ayrıştırması, ay-içi doğrulama MAE varyansının **`%99,20`'sinin kurulum seçiminden**, yalnız **`%0,80`'inin RF seed gürültüsünden** (`RMS std = 0,357 µg/m³`) geldiğini kanıtlamıştır. `1.000`-ağaçlı torbalama kırılganlığı ortadan kaldırmamıştır (`F = 0,397`).

---

## 2. Veri Seti, Ön İşleme ve Deney Protokolü

- **Kaynak:** Chen (2017), UCI Machine Learning Repository, DOI `10.24432/C5RK5G`, CC BY 4.0 (`data/raw/manifest.json` SHA-256 doğrulamalı).
- **Günlük hedef kuralı:** Yerel takvimde $d$ günü sonunda $d+1$ gününün istasyon bazlı ortalama PM2.5 değeri tahmin edilir; geçerli hedef için en az `18` geçerli saat gerekir (`368` gün `< 18` saat nedeniyle dışlandı; hedefler doldurulmaz ve kırpılmaz).
- **Örneklem ve ısınma:** Ortak 28 günlük ısınma (`d >= 2013-03-28`, `target_date >= 2013-03-29`) sonrası `7/14/28` günlük özellik matrislerinin tamamı geliştirmede birebir `14.715` (`tüm dönem 16.831`) istasyon-günü içerir (`0/0` anahtar farkı).
- **Sızıntı koruması:** Özellikler yalnızca geçmiş PM2.5, 6 meteoroloji değişkeni (`TEMP`, `PRES`, `DEWP`, `RAIN`, `WSPM`, dairesel `wd_sin`/`wd_cos`), takvim (`month`, `day_of_week`) ve istasyon kimliğinden oluşur; diğer 5 kirletici (`PM10`, `SO2`, `NO2`, `CO`, `O3`) kapsam dışıdır. Medyan doldurma, one-hot kodlama ve Ridge ölçeklemesi yalnızca her koşunun eğitim diliminde fit edilir.
- **Kayan 7-kurulum matrisi:** `base` (`12/3/7`), `train18` (`18/3/7`), `train24` (`24/3/7`), `val1` (`12/1/7`), `val2` (`12/2/7`), `hist14` (`12/3/14`), `hist28` (`12/3/28`) ve ortak ileri ay referansı `forward_common` (`12` ay refit / `7` gün geçmiş, ay içi yeniden eğitim yok).
- **Ölçek ve denetim:** Geliştirme (`2015-06`–`2016-08`) `960/960` koşu (`820.960` tahmin), kilitli test (`2016-09`–`2017-02`) `384/384` koşu (`326.976` tahmin). Bağımsız Kişi 3 denetimi ([src/audit_stage8.py](../src/audit_stage8.py)) tüm 8 dondurulmuş kaynak dosyasının SHA-256 özetini ve Kişi 2 F/R/A/B/C mutabakatını `0` sapmayla doğrulamıştır.

---

## 3. Ana Sonuç Tabloları

### 3.1 Dönemlere Göre İleri Ay Performansı (Seed 42, İstasyon-Makro, µg/m³)

| Strateji / Model | Dev (15 ay) MAE | Dev (15 ay) RMSE | Kilitli Test (6 ay) MAE | Kilitli Test (6 ay) RMSE | Birleşik (21 ay) MAE | Birleşik (21 ay) RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Sabit Persistence | **37,835** | 54,176 | 55,393 | 75,725 | 42,851 | 60,333 |
| Sabit Ridge (`raw, a=1`) | 42,407 | 53,052 | 51,055 | 67,286 | 44,878 | 57,119 |
| Sabit Random Forest | 38,543 | 50,174 | 48,470 | **64,485** | 41,379 | 54,263 |
| Sabit XGBoost | 39,009 | **49,801** | **48,388** | 65,116 | 41,689 | **54,177** |
| **Kural A (MAE seçimi)** | **37,872** | 53,079 | 48,736 | 65,987 | **40,976** | 56,767 |
| **Kural B (MAE seçimi)** | 38,281 | 53,398 | **48,531\*** | **64,547** | 41,210 | 56,583 |
| **Kural C (MAE seçimi)** | 38,073 | 53,133 | 48,664 | 64,699 | 41,099 | **56,438** |
| Kural A (RMSE seçimi, B2) | 39,284 | 51,786 | 48,347 | 65,129 | 41,874 | 55,598 |
| Geriye Dönük Oracle (ref.) | 35,344 | 47,563 | 47,915 | 63,698 | 38,935 | 52,173 |

*\*Not: Kilitli testte `B < A` (`-0,204`) yalnız `seed=42` üzerinde gözlenen tek-seed istisnasıdır; B5 analizindeki diğer `9/10` RF seedinde (`43..51`) Kural A üstündür (`B - A ∈ [+0,107, +0,608]`).*

### 3.2 Kırılganlık, Hipotez Testi ($H_1$) ve Kök Neden Özeti (B1–B5)

| Analiz | Temel Metrik / Karşılaştırma | Gözlenen Sonuç | Kaynak Dosya |
|---|---|---|---|
| **Aşama 8 ($H_1$)** | `dev` $F(t)$ ort. / $R(t)$ ort. / $\rho_S(F,R)$ | `0,378` / `2,528 µg/m³` / **`-0,263`** (MBB `%95`: `[-0,571, +0,200]`) | [stage8/kisi2/summary.json](stage8/kisi2/summary.json) |
| **B1 (Kilitli Test)** | `locked` $F(t)$ / $R(t)$ / `A − Pers` | `0,528` / `0,821 µg/m³` / **`-6,658 µg/m³`** (ML `12/12` istasyonda önde) | [locked_test/analysis/summary.json](locked_test/analysis/summary.json) |
| **B2 (MAE vs RMSE)** | Doğrulama kazanan değişimi / `F_RMSE` | `59/105` (`%56,2`) dev, `15/42` (`%35,7`) locked; `10/21` Rule A flip; `F_RMSE = 0,678` | [b2_rmse_analysis/summary.json](b2_rmse_analysis/summary.json) |
| **B3 (Rejim & Olay)** | `|val1 → fwd Pers shift|` vs $R(t)$ / `q90` POD | `dev` $\rho_S = +0,705$ ($r=+0,802$); ML `q90` POD `0,342–0,392` vs Pers `0,565` | [b3_failure_diagnosis/summary.json](b3_failure_diagnosis/summary.json) |
| **B4 (Ridge & Refit)** | `hist28` negatif tahmin / `clip0+a100` / `6m` refit | `%2,43` negatif (min `-116,22`), `cond ~ 6×10^17–5×10^20`; `clip0+a100` `-3,83 µg/m³`; `6m` refit `+3,70..+13,16` kötüleşme | [b4_ridge_and_refit/summary.json](b4_ridge_and_refit/summary.json) |
| **B5 (10-Seed ANOVA)** | Kurulum payı vs RF seed payı / 1.000-ağaç | **`%99,20`** kurulum vs **`%0,80`** seed (`RMS std = 0,357`); `16/21` ay `%0` A-flip; `10/10` seed $\rho_S < 0$ | [b5_multiseed_rf/summary.json](b5_multiseed_rf/summary.json) |

---

## 4. Hata Analizi ve Sınırlılıklar

### 4.1 Başlıca Hata Tipleri
- **Yüksek kirlilik olaylarında eksik öngörü (Yanlış Negatif):** 21 aylık nedensel `q90` eşiğinde (`860` olay) ML modelleri frekans yanlılığı `0,52–0,58` ile aşırı kış sis ataklarını bastırarak ortalama `-105` ila `-112 µg/m³` olay MAE'si üretmektedir; `Persistence` daha yüksek POD (`0,565`) verirken sakin günlere ertesi gün sıçramasında yanlış alarm (`FAR = 0,434`) üretir.
- **Zor alt grup (kış rejim geçişleri):** `2015-12` (`F = 0,000, R = 8,577`) ve `2015-10` (`F = 0,167, R = 6,754`) gibi ani sonbahar→kış sıçramalarında tüm 7 kurulum oybirliğiyle `Persistence` seçip ileri ayda büyük kayıp yaşamıştır (*unanimous miss*).
- **Ön işleme ve doğrusal model hatası:** `wd_cos_*` kopya eksiklik sütunları + `28` gecikme ve ortalama sütununun tam doğrusal bağımlılığı Ridge'de `cond > 10^17` ve negatif tahminlere yol açmıştır; `clip0 + alpha=100` bu hatayı büyük ölçüde giderir.
- **Sensör kesintileri ve veri eksikliği:** `Aotizhongxin` (`343` saat) ve `Huairou` (`208` saat) gibi uzun kesintilerde ileri doldurma (*forward-fill*) eskimiş girdi üretebilir; `<18` saatlik `368` gün hedeften şeffaf biçimde çıkarılmıştır.

### 4.2 Dürüst Sınırlılıklar
1. Çalışma tek şehir (Pekin, `12` yüksek korelasyonlu istasyon, $r = 0,951$), `21` örtüşen aylık pencere ve `4` klasik model ailesiyle sınırlıdır; bulgular başka şehirler veya modern derin öğrenme mimarileri için doğrudan genellenmez.
2. Kilitli test döneminin (`2016-09`–`2017-02`) betimsel hedef dağılımı Aşama 4–5 EDA'da incelenmiş, ancak model eğitimi, hiperparametre veya seçim kararlarında kesinlikle kullanılmamıştır.
3. Örtüşen 15 ve 21 aylık pencereler üzerindeki korelasyonlar betimseldir ve nedensellik iddiası taşımaz.
4. Literatür konsolidasyonundaki 4 kaynak (`L2`, `L9`, `L17`, `L18`) `08.12.2026` itibarıyla ön baskı (*preprint*) statüsündedir ve kaynakçada bu biçimde işaretlenmiştir.

---

## 5. Yayın Figürleri ve Teslim Dosyaları

- **Yayın Figürleri (`300 DPI`):** [reports/b6_figures/README.md](b6_figures/README.md) (`fig01`–`fig06`) + Aşama 5 EDA figürleri (`reports/stage5/fig1`–`fig5`).
- **IEEEtran Konferans Bildirisi (Derlenmiş PDF + Kaynak):** [paper/main.pdf](../paper/main.pdf) (6 sayfa, US Letter, `pdfLaTeX + BibTeX`), [paper/main.tex](../paper/main.tex) ve [paper/references.bib](../paper/references.bib) (`IEEE BigData 2027 Workshop / Short Paper Track`).
- **IEEE BigData Hazırlık Yol Haritası:** [reports/ieee_bigdata_roadmap.md](ieee_bigdata_roadmap.md).
- **İlerleme Belgesi (Aşama 0–11 + Ek B/D):** [reports/Proje_Ilerleme_Belgesi.docx](Proje_Ilerleme_Belgesi.docx).
- **Final Sunumu ve Konuşma Notları:** [presentation/final_sunum.pdf](../presentation/final_sunum.pdf) ve [presentation/speaker_notes.md](../presentation/speaker_notes.md).

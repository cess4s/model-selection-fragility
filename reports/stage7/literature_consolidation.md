# Konsolide Literatür Matrisi ve Ön Baskı Denetimi (`L1`–`L18`)

**Güncelleme ve doğrulama tarihi:** `08.12.2026`  
**Kapsam:** Aşama 2 başlangıç kartları (`L1`–`L10`), Aşama 6 pilot matrisi (`reports/stage6/literature_matrix.md`) ve Aşama 7 yakın çalışma eklerinin (`L11`–`L18`) tek tabloda birleştirilmesi, yinelenen kayıtların tekilleştirilmesi ve ön baskı durumlarının denetlenmesi.

## 1. Tarama Kaydı ve Sayısal Özet

| Tarama dalgası | Tarih | Kaynaklar | Eklenen kayıtlar | Not |
|---|---|---|---|---|
| Dalga 1 (Aşama 2 temel yöntem taraması) | 29.10.2026 | PMLR, JMLR, ACM, Springer, BMC, SAGE, arXiv, medRxiv | `L1`–`L10` (10 kayıt) | Model seçimi kararlılığı, analitik değişkenlik, iç içe/zamansal doğrulama temelleri. |
| Dalga 2 (Aşama 6–7 hedefli PM2.5 & seçim uyuşmazlığı) | Kasım 2026 | Elsevier, Nature/Sci. Rep., Springer NPL, MDPI, PMC, arXiv | `L11`–`L18` (8 kayıt) | Pekin PM2.5 karşılaştırıcıları + zaman serisi seçim kaybı/uyuşmazlığı çalışmaları. |
| Denetim ve tekilleştirme (C2) | 08.12.2026 | Birincil DOI / arXiv / medRxiv kayıt doğrulaması | Toplam **18** tekil kayıt (`14` hakemli/resmî + `4` ön baskı) | `Cerqueira, Torgo & Soares` (`arXiv:2104.00584`, 2022 ön baskı) ile `Neural Processing Letters 55` (2023, `DOI: 10.1007/s11063-023-11239-8`) aynı çalışma olduğundan `L13` altında birleştirildi. |

## 2. Birleştirilmiş Literatür Matrisi (`L1`–`L18`)

| Kod | Yazar(lar) & Yıl | Yayın / Kimlik | Hakem durumu | Veri / Görev | Projemizle ve Aşama 8 + B1–B5 Bulgularıyla İlişkisi |
|---|---|---|---|---|---|
| `L1` | Bayle, Janson & Mackey (2026) | ICML, PMLR 306, 7144–7178 | Hakemli | Kuram & benzetim; CV göreli kararlılığı | Bireysel kararlılığın karşılaştırma için yetersiz olduğunu gösterir; kuramsal göreli kararlılık bizim ampirik $F(t)$ ölçümüzden farklıdır. |
| `L2` | Kohli ve ark. (2026) | medRxiv, DOI `10.64898/2026.03.13.26347938` | **Ön baskı** | ADNI & NACC; ~20.000 ML işlem hattı (AutoML-Multiverse) | Çoklu-pipeline toplulaştırmasının tek işlem hattını geçtiğini raporlar; buna karşılık bizim zamansal PM2.5 komşuluğumuzda oylama/sıra (B/C) temel kural A’yı aşmamıştır (Aşama 8, B1, B5). |
| `L3` | Krishnamoorthy, Sjoding & Wiens (2025) | KDD V.2, DOI `10.1145/3711896.3736898` | Hakemli | Boylamsal/sağkalım verisi; zamansal kayma altında CV | En yakın yöntem karşılaştırıcısı; zamanla kayan ilişkilerde seçim riskini vurgular. Bizim B3 bulgumuz, statik komşuluk $F(t)$ yerine rejim kayması büyüklüğünün $R(t)$’yi sürüklediğini gösterir. |
| `L4` | Cawley & Talbot (2010) | JMLR 11, 2079–2107 | Hakemli | ML benchmarkları; seçim aşırı uyumu | Seçim sürecinin dış değerlendirmeden kesin ayrılması gerektiğini gerekçelendirir (Aşama 8 `forward_common` ve B1 kilitli 6 ay). |
| `L5` | Cerqueira, Torgo & Mozetič (2020) | Machine Learning 109, 1997–2028, DOI `10.1007/s10994-020-05910-7` | Hakemli | 62 gerçek + 3 sentetik zaman serisi | Zaman sırasını koruyan çoklu ileri dönem değerlendirme tasarımımızın temel dayanağıdır. |
| `L6` | Hewamalage, Ackermann & Bergmeir (2023) | DMKD 37, 788–832, DOI `10.1007/s10618-022-00894-5` | Hakemli | Yöntem derlemesi; tahmin değerlendirme protokolleri | Persistence referansı, nedensel ön işleme, sızıntı denetimi ve metrik/ölçekleme şeffaflığı için rehberdir. |
| `L7` | Varma & Simon (2006) | BMC Bioinformatics 7, 91, DOI `10.1186/1471-2105-7-91` | Hakemli | Benzetim; iç içe CV yanlılığı | Seçim kurallarının (A/B/C) ileri ay performansından kör tutulması ilkesinin dayanağıdır. |
| `L8` | Steegen ve ark. (2016) | Perspect. Psychol. Sci. 11(5), 702–712 | Hakemli | Çoklu makul veri işleme (multiverse analysis) | Makul ön işleme/pencere tercihlerinin sonucu değiştirebileceğini kavramsallaştırır; 7 kurulumlu komşuluğumuza ilham verir. |
| `L9` | Hewamalage, Montero-Manso, Bergmeir & Hyndman (2021) | `arXiv:2108.03588` | **Ön baskı** | M5 perakende satış yarışması; *Rank Stability* | Hiyerarşik toplulaştırma ve ölçeklemenin sıralama kararlılığını bozduğunu gösterir; B2’deki MAE vs. RMSE tersine dönüşümüzle (`59/105` dev, `15/42` locked) paraleldir. |
| `L10` | Krstajic ve ark. (2014) | J. Cheminformatics 6, 10, DOI `10.1186/1758-2946-6-10` | Hakemli | QSAR veri setleri; tekrarlı iç içe CV | Tek seed/bölme çalıştırmasının değişkenliği gizlediğini vurgular; B5’te 10 RF seedi (`42..51`) ile kurulum vs. seed varyans ayrıştırmasını motive eder (`%99,20` vs. `%0,80`). |
| `L11` | Lv, Cobourn & Bai (2016) | Atmos. Environ. 147, 209–223, DOI `10.1016/j.atmosenv.2016.10.003` | Hakemli | Pekin dahil 3 Çin şehri; günlük PM2.5 ve O3 | Pekin’de ertesi gün günlük PM2.5 tahminini ve yüksek kirlilik olaylarının güçlüğünü ortaya koyar (B3 yüksek olay analizi bağlamı). |
| `L12` | Xiao ve ark. (2020) | Sci. Rep. 10, 20988, DOI `10.1038/s41598-020-77757-w` | Hakemli | Pekin–Tianjin–Hebei, 110 istasyon, 2015–2017 | Ertesi gün günlük PM2.5 tahmininin yerleşik görev olduğunu doğrular; pencere kırılganlığını incelemez. |
| `L13` | Cerqueira, Torgo & Soares (2023) | Neural Process. Lett. 55, 10073–10091, DOI `10.1007/s11063-023-11239-8` (`arXiv:2104.00584`) | Hakemli | Binlerce zaman serisi; seçim doğruluğu & kayıp | Seçim doğruluğu düşük olsa da kaybın sınırlı kaldığını ve örneklem boyutunun etkili olduğunu gösterir; B4 refit pencere ablasyonumuzla (`6m/12m/18m/24m`) doğrudan ilişkilidir. |
| `L14` | Spiliotis, Petropoulos & Assimakopoulos (2023) | Forecasting 5(2), 487–498, DOI `10.3390/forecast5020027` | Hakemli | Tek değişkenli zaman serileri; seçim ölçütleri | Seçim ölçütleri arası yüksek uyuşmazlığı belgeler; B2’de MAE ile RMSE arasında Rule A’nın `10/21` ayda (`9/15` dev, `1/6` locked) değişmesiyle örtüşür. |
| `L15` | Xia ve ark. (2024) | PMC11154360 | Hakemli | Pekin & Tianjin (2018–2021) + uzaktan algılama; 1/8/16/24 saat | Çok modlu saatlik ufuk karşılaştırıcısı; günlük ortalama hedefimizle doğrudan sayısal kıyas yapılmaz. |
| `L16` | Psomadakis ve ark. (2026) | Electronics 15(19), 4496, DOI `10.3390/electronics15194496` | Hakemli | Açık IoT PM2.5/PM10 verileri; 40 kayan pencere | Seçim ve son test kazananının 20 durumun yalnız 10’unda eşleştiğini raporlar; Aşama 8 ve B1’deki düşük tek-pencere isabetiyle uyumludur. |
| `L17` | Wang & Du (2026) | `arXiv:2607.07279` | **Ön baskı** | Aynı UCI 12 Pekin istasyonu (420.768 saatlik satır); 1/6/24 saat | En yakın veri karşılaştırıcısı (saatlik RMSE, tekrarlı seed, MBB); ertesi gün ortalama hedefi ve tek-değişkenli 7-kurulum seçim kaybını incelemez. |
| `L18` | Akinci & Martinez-Morales (2026) | `arXiv:2605.01608` | **Ön baskı** | Çoklu veri rejimli zaman serileri | Rejim kaymasının zaman serisi model seçimini başarısız kıldığını inceler; B3’teki `val1→fwd` sıçrama bulgumuzla (`ρS = +0,705`) doğrudan örtüşür. |

## 3. Ön Baskı Kullanım Kuralı (Yazım Aşaması İçin)

`08.12.2026` itibarıyla **`L2` (Kohli ve ark. 2026, medRxiv)**, **`L9` (Hewamalage ve ark. 2021, arXiv)**, **`L17` (Wang & Du 2026, arXiv)** ve **`L18` (Akinci & Martinez-Morales 2026, arXiv)** hakemli dergi kaydı yerine ön baskı olarak erişilebilir durumdadır. Bildiri/rapor yazımında bu dört çalışma açıkça *"ön baskı / preprint"* ibaresiyle anılmalı ve nihai teslim öncesi dergiye kabul durumları son kez denetlenmelidir.

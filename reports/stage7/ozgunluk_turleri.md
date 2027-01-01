# Aşama 7.1 — Özgünlük Türleri ve Ampirik Katkı Konumlandırması

**Güncelleme:** `08.12.2026` — Aşama 8 (15 aylık geliştirme matrisi) ve **B1–B6** deney/teşhis analizleri tamamlandıktan sonra önceden kayıtlı özgünlük tasarımı **gerçekleşen ampirik sonuçlarla** senkronize edilmiştir.

Bu çalışma, Aşama 0’da önceden tanımlanan alternatif yön (*"kırılganlık ile gelecek hata arasında ilişki bulunamazsa, analiz tercihlerinin model sıralamasına etkisini açıklayan duyarlılık çalışması"*) ile uyumlu bir **metodolojik değerlendirme ve başarısızlık teşhisi katkısı** sunar.

| Tür | Karar | Gerekçe ve gerçekleşen kanıt (Aşama 4–8 + B1–B6) | Kapsam sınırı |
|---|---|---|---|
| Veri | Hayır | UCI Beijing Multi-Site Air Quality açık ve yaygın kullanılan bir veri setidir (`420.768` saatlik satır, `12` istasyon). En az 18 geçerli saat kuralıyla üretilen `17.152` ertesi gün hedefi şeffaf veri işleme kuralıdır; yeni veri toplama iddiası yoktur. | Günlük hedef kuralı ve `data/raw/manifest.json` SHA-256 doğrulaması yöntem bölümünde açıkça verilir. |
| Problem ve amaç | Kısmen (ampirik duyarlılık katkısı) | Ertesi gün PM2.5 tahmini ve zaman serisinde model seçimi ayrı ayrı çalışılmıştır. Bu proje, tek değişkenli eğitim/doğrulama/geçmiş penceresi değişikliklerinin seçilen modeli ve ileri ay kaybını nasıl etkilediğini aynı görevde 21 ay boyunca sınamıştır. | `H1` ($F(t) \to R(t)$ pozitif ilişkisi) reddedilmiştir (`dev` $\rho_S = -0,263$, 10/10 RF seedinde negatif; birleşik 21 ay $\rho_S = -0,209$). Katkı, pozitif öngörü değil **olumsuz bulgu ve kök neden teşhisidir**. |
| Metot | Hayır | Yeni tahmin modeli, kayıp fonksiyonu veya mimari önerilmez; Persistence, Ridge, Random Forest ve XGBoost bilinen adaylardır. $F(t)$ tek değişkenli komşulukta kazanan değişim oranı olarak tanımlanan betimsel bir değerlendirme ölçüsüdür. | A/B/C kuralları sonuçlardan önce kilitlendi; yeni kuramsal yöntem iddiası yapılmaz. |
| Karşılaştırma | Evet (tamamlandı) | Dört aday; `15` geliştirme (`2015-06`–`2016-08`) + `6` kilitli test ayında (`2016-09`–`2017-02`, toplam `21` ay × `7` doğrulama kurulumu + ortak ileri ay), hem MAE hem RMSE metriklerinde (B2) ve `6/12/18/24` ay refit pencerelerinde (B4) aynı istasyon-gün anahtarlarıyla adil biçimde karşılaştırıldı. | Sonuçlar dört aday model ve seçili 7 komşu kurulum ailesiyle sınırlıdır. |
| Değerlendirme | Evet (genişletildi) | Aşama 8’deki $F(t)$, $R(t)$, A/B/C ve $L=3$ MBB analizine ek olarak: kilitli 6 aylık nihai test (B1), MAE–RMSE kuyruk tersine dönüşü (B2: geliştirmede `59/105`, kilitli testte `15/42` kurulum kazananı değişti), rejim kayması/istasyon/yüksek olay teşhisi (B3), Ridge `hist28` çoklu doğrusallık/kırpma analizi (B4) ve 10-seed RF ANOVA varyans ayrıştırması (B5: RF seed gürültüsü ay-içi varyansın yalnız `%0,80`’i) yürütüldü. | 21 örtüşen aylık pencere ve Pekin’deki 12 istasyonla sınırlıdır; korelasyonlar nedensellik iddiası taşımaz. |
| Bağlam | Hayır | Aynı Pekin veri seti literatürde daha önce kullanılmıştır; yeni şehir veya kurum aktarımı yoktur. | Tek şehir / 12 istasyon sınırı açıkça korunur. |
| Reprodüksiyon | Evet (tamamlandı) | Veri SHA-256, sabit yapılandırmalar (`configs/`), deterministik figür manifesti (`reports/b6_figures/`) ve `14` test modülünde `61` birim testi hazırdır. Platformlar arası küçük RF sapması belgelenmiş ve B5’te 10 seed (`42..51`) + `1.000`-ağaçlı torbalama ile etkisinin ihmal edilebilir olduğu (`seed RMS std = 0,357 µg/m³`) gösterilmiştir. | Ham arşiv boyutu nedeniyle Git dışındadır; tek komutla `src/stage4.py --download` üzerinden yeniden kurulur. |

## Ampirik Katkı Odağı

Çalışmanın doğrulanmış katkısı, **kontrollü bir değerlendirme ve duyarlılık teşhisidir**:
1. Tek bir doğrulama penceresindeki analiz tercihleri (eğitim süresi, doğrulama penceresi, özellik geçmişi) kazanan modeli sıkça değiştirir (`dev` $F_{\text{MAE}} = 0,378$, `locked` $F_{\text{MAE}} = 0,528$; RMSE’de `dev` $F_{\text{RMSE}} = 0,678$).
2. Buna karşın komşuluk kırılganlığı $F(t)$, izleyen ay seçim kaybı $R(t)$’yi pozitif öngörmez (`10/10` RF seedinde $\rho_S < 0$); ayrıca oylama (Kural B) ve ortalama sıra (Kural C), temel kural A’ya göre tutarlı üstünlük sağlamaz (`seed=42` kilitli testte B−A = `−0,204` ile tek istisna olup diğer `9/10` seedde A üstündür).
3. Seçim başarısızlığının gerçek sürücüleri: **validation→forward rejim kayması** (`|val1 → fwd Pers MAE shift|` ile $\rho_S = +0,705$, $r = +0,802$, B3), **MAE–RMSE aşırı-kuyruk tersine dönüşü** (Persistence’ın en kötü `%5` günü karesel hatanın `%60,7`’sini üretir, B2), **Ridge’in `hist28` çoklu doğrusallık/negatif tahmin patolojisi** (`cond ~ 10^17–10^19`, min `−116,2 µg/m³`; `clip0 + alpha=100` ile giderilir, B4) ve **kurulum tasarımıdır** (ay-içi varyansın `%99,20`’si kurulum seçiminden, yalnız `%0,80`’i RF seed gürültüsünden gelir, B5).

## Konsolide Yakın Çalışmalar ve Doğrulama Durumu

Aşama 2 (`L1–L10`) ile Aşama 6–7 eklerinin (`L11–L18`) tam karşılaştırma tablosu, DOI/ön baskı denetimi ve ampirik bulgularımızla eşleşmesi [literature_consolidation.md](literature_consolidation.md) içinde toplanmıştır. Öne çıkan yakın çalışmalar:

- [UCI Beijing Multi-Site Air Quality — Chen (2017)](https://doi.org/10.24432/C5RK5G): kullanılan açık veri kaynağı (`CC BY 4.0`).
- [Lv, Cobourn ve Bai (2016), *Atmospheric Environment* 147, 209–223](https://doi.org/10.1016/j.atmosenv.2016.10.003) (`L11`) ve [Xiao ve ark. (2020), *Scientific Reports* 10, 20988](https://doi.org/10.1038/s41598-020-77757-w) (`L12`): Pekin’de ertesi gün günlük PM2.5 tahmininin yerleşik bir görev olduğunu gösterir.
- [Cerqueira, Torgo ve Soares (2023), *Neural Processing Letters* 55, 10073–10091](https://doi.org/10.1007/s11063-023-11239-8) (`L13`, önceki ön baskı `arXiv:2104.00584` ile tekilleştirildi): zaman serisinde model seçimi doğruluğu ve seçim kaybını inceler.
- [Spiliotis, Petropoulos ve Assimakopoulos (2023), *Forecasting* 5(2), 487–498](https://doi.org/10.3390/forecast5020027) (`L14`): seçim ölçütleri arası uyuşmazlığı inceler; B2 MAE–RMSE tersine dönüşümüzle doğrudan uyumludur.
- [Psomadakis ve ark. (2026), *Electronics* 15(19), 4496](https://doi.org/10.3390/electronics15194496) (`L16`): PM2.5/PM10’da 40 kayan seçim penceresinde seçim–test kazananının 20 durumun yalnız 10’unda eşleştiğini raporlar.
- **Doğrulanmış ön baskılar (hakemli yayın olarak sunulmaz):**
  - [Kohli ve ark. (2026), medRxiv `10.64898/2026.03.13.26347938`](https://doi.org/10.64898/2026.03.13.26347938) (`L2`, ön baskı): ~20.000 işlem hattında çoklu-pipeline toplulaştırması önerir; bizim zamansal PM2.5 kurulumumuzda B/C oylamasının A’yı aşmaması önemli bir karşı-kanıt oluşturur.
  - [Hewamalage, Montero-Manso, Bergmeir ve Hyndman (2021), `arXiv:2108.03588`](https://arxiv.org/abs/2108.03588) (`L9`, ön baskı): M5’te sıralama kararlılığı ve metrik/ölçekleme duyarlılığı.
  - [Wang ve Du (2026), `arXiv:2607.07279`](https://arxiv.org/abs/2607.07279) (`L17`, ön baskı): aynı 12 Pekin istasyonunda saatlik 1/6/24-saat tahmin karşılaştırması.
  - [Akinci ve Martinez-Morales (2026), `arXiv:2605.01608`](https://arxiv.org/abs/2605.01608) (`L18`, ön baskı): veri rejimleri arasında model seçimi başarısızlığı; B3 rejim-kayması teşhisimizle örtüşür.

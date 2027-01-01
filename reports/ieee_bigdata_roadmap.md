# IEEE BigData 2027 Hazırlık ve Eksik Giderme Yol Haritası

**Hedef Konferans:** IEEE International Conference on Big Data (**IEEE BigData 2027** — `CORE B`, IEEE Xplore / Scopus)  
**Hedef Track (Mevcut Kapsamla):** Co-located **Workshop / Short Paper / Work-in-Progress (WiP) Track** (6 sayfa, IEEEtran 2 sütun)  
**İleri Hedef (Aşağıdaki P0–P1 Maddeleri Tamamlanınca):** **IEEE BigData Application / Regular Research Track** (10 sayfa, IEEEtran 2 sütun)  
**Sıralı Yedek Alternatif:** UBMK 2027 (6 sayfa, IEEE Xplore / Scopus — aynı IEEEtran şablonu)  
**Güncelleme Tarihi:** `01.01.2027`

> [!NOTE]
> Bu belge, ders teslimi için mevcut deney kapsamını bozmadan **IEEE BigData 2027** (veya ilgili çalıştay) gönderimi öncesinde yapılması gereken teknik, deneysel ve biçimsel tamamlamaları öncelik sırasıyla listeler. Ders teslimi için bu maddelerin hiçbiri zorunlu değildir; mevcut çalışma (Aşama 4–8 + B1–B6) ders ve Workshop/Short Paper taslağı için eksiksizdir.

---

## 1. Mevcut Durum Özeti: Ne Zaten Hazır?

Aşağıdaki güçlü yönler hakem incelemesinde doğrudan avantaj sağlar ve korunmalıdır:

- **Sızıntısız zamansal protokol ve bağımsız denetim:** `960` geliştirme (`2015-06`–`2016-08`) + `384` kilitli nihai test (`2016-09`–`2017-02`) koşusu, ortak `(station, target_date)` anahtarları, karşı-olgusal körlük testi ve SHA-256 doğrulamalı kaynak dondurma (`src/audit_stage8.py`).
- **Dürüst olumsuz bulgu (*negative result*) + mekanik kök neden teşhisi:** $H_1$ ($F(t) \to R(t)$) hipotezinin `10/10` RF seedinde reddedilmesi ve bunun nedenlerinin 4 ayrı analizle açıklanması:
  - **B2:** MAE–RMSE kuyruk tersine dönüşü (`59/105` dev, `15/42` locked; Persistence top-5% karesel hata payı `%60.7`).
  - **B3:** `val1 → fwd` rejim kayması sürücüsü (`dev` $\rho_S = +0.705, r = +0.802$; `21m` $\rho_S = +0.535, r = +0.751$), 12 istasyon kırılımı ve yüksek olay (`q90`, `AQI >= 75/150`) analizi.
  - **B4:** Ridge `hist28` çoklu doğrusallık (`cond ≈ 6×10^17–5×10^20`), negatif tahminler (`min = -116.22 µg/m³`), `clip0 + alpha=100` iyileştirmesi ve `6/12/18/24` ay refit ablasyonu.
  - **B5:** 10-seed (`42..51`) ANOVA (`%99.20` kurulum seçimi vs `%0.80` RF seed gürültüsü) ve 1.000-ağaçlı torbalama.
- **Yayın kalitesinde 6 çok-panelli figür (`reports/b6_figures/`)** ve `L1–L18` konsolide literatür/BibTeX kaynağı (`paper/references.bib`).

---

## 2. IEEE BigData Öncesi Eksikler ve Öncelikli Eylem Planı

### P0 — Gönderim Öncesi Zorunlu (Workshop / Short Paper İçin Bile Gerekli)

| # | Eksik / İş Kalemi | Neden Gerekli? | Tahmini Efor |
|---|---|---|---|
| **P0.1** | **~~LaTeX ile gerçek IEEE PDF derleme ve 6 sayfa kalibrasyonu~~ *(Tamamlandı)*** | `paper/main.tex` + `paper/references.bib` TinyTeX `pdfLaTeX + BibTeX` ile yerel olarak derlenerek **`paper/main.pdf`** üretildi: tam **6 sayfa (US Letter, 2 sütun IEEEtran)**, `0` hata, `0` tablo/metin taşması, `19/19` kaynak ve `6/6` figür görsel olarak doğrulandı. | Tamamlandı |
| **P0.2** | **Yazar kurum (*affiliation*) ve e-posta eksiklerini tamamlama** | `paper/main.tex` içindeki kurum/bölüm placeholder'ı ve Furkan Akdağ'ın e-posta adresi gerçek bilgilerle doldurulmalı. *(Not: Seçilecek workshop double-blind ise gönderim kopyasında yazar/repo kimliği geçici olarak anonimleştirilmelidir.)* | 15 dk |
| **P0.3** | **4 ön baskının (`L2`, `L9`, `L17`, `L18`) yayın durumunu son kez kontrol etme** | `Kohli et al. (2026)`, `Hewamalage et al. (2021)`, `Wang & Du (2026)` ve `Akinci & Martinez-Morales (2026)` gönderim tarihinde hakemli dergi/konferansta yayınlanmışsa DOI/künye güncellenmeli; hâlâ ön baskıysa *"preprint"* etiketi korunmalıdır. | 30 dk |
| **P0.4** | **Benzerlik taraması (iThenticate / Turnitin) ve IEEE PDF eXpress kontrolü** | IEEE BigData kabul sonrası kamera-hazır aşamasında **IEEE PDF eXpress** (font gömme, marj, sayfa boyutu: US Letter) ve benzerlik raporu zorunludur. | 1 saat |
| **P0.5** | **Kod reposunun erişim ve İngilizce temizliği** | Repo şu an `Private`. Gönderim/kabul aşamasında hakemlerin tekrar üretim yapabilmesi için temiz bir **public** sürüm veya anonimleştirilmiş Zenodo/GitHub arşivi hazırlanmalı; kök `README.md` dosyasına İngilizce hızlı çalıştırma özeti eklenmelidir. | 2–3 saat |

---

### P1 — IEEE BigData **Regular / Application Track (`CORE B`, 10 Sayfa)** İçin Kritik Bilimsel Eklemeler

Hakemlerin mevcut çalışmaya yönelteceği en olası 4 bilimsel eleştiri ve doğrudan çözümleri:

| # | Olası Hakem Eleştirisi | Yapılacak Ek Deney / Analiz | Beklenen Etki |
|---|---|---|---|
| **P1.1** | *"Tek şehir / tek veri seti (UCI Beijing, 12 istasyon); bulgular genellenebilir mi?"* | **İkinci bir açık çok-istasyonlu hava kalitesi veya çevresel zaman serisi veri seti ekleme** (ör. OpenAQ / EPA ABD büyükşehir PM2.5 ağı, Avrupa EEA hava kalitesi ağı veya Tayvan/Hindistan çok-istasyonlu PM2.5). Aynı 7 kurulumlu $F(t)/R(t)$ ve MAE–RMSE protokolü 2. şehirde koşturulur. | **En yüksek etki** — tek-şehir eleştirisini tamamen kapatır. |
| **P1.2** | *"Sadece 4 klasik model var; modern güçlü tabular/zaman serisi modelleri (LightGBM, CatBoost, derin öğrenme) eksik."* | **Aday havuzunu genişletme:** En az `LightGBM` (veya `CatBoost`) + bir kompakt zamansal sinir ağı / temel model (ör. `MLP` / `DLinear` / `N-BEATS` veya `Chronos` sıfır-atış karşılaştırıcısı) ekleyerek kırılganlığın yalnız 4 klasik modele özgü olmadığını göstermek. | Çok yüksek — ML hakemlerinin standart beklentisini karşılar. |
| **P1.3** | *"Ridge'in `hist28` çöküşü kopya `wd_cos_*` sütunları ve düşük `alpha=1` ayarından kaynaklı; düzeltilmiş Ridge ile tam A/B/C yeniden koşulmalı."* | **Temizlenmiş özellik matrisi + `Ridge(alpha=100, clip>=0)` duyarlılık eki:** Dondurulmuş Aşama 8 dosyalarına dokunmadan yeni bir deney betiğiyle `wd_cos_*` kopya eksiklik sütunlarını çıkarıp `Ridge_clip0_a100` ile 21 aylık tam $F(t)/R(t)$/A-B-C sonucunun nitel olarak değişmediğini göstermek. | Yüksek — "Ridge adil ayarlanmamış" itirazını önler. |
| **P1.4** | *"Korelasyonlar ve A/B/C farkları için biçimsel istatistiksel anlamlılık testi (Diebold–Mariano / Model Confidence Set) yok."* | **Zaman serisi tahmin karşılaştırma testleri:** Eşleşmiş aylık/günlük kayıplar üzerinde **Diebold–Mariano (DM)** testi (HAC/Newey–West varyanslı) ve Hansen'in **Model Confidence Set (MCS)** prosedürünü ekleyerek "yakın adaylarda seçim kararsızlığı" bulgusunu istatistiksel olarak pekiştirmek. | Orta–yüksek — ekonometri/tahmin hakemlerini ikna eder. |

---

### P2 — Güçlendirici İyileştirmeler (Zaman Kalırsa)

1. **Çözüm önerisi / rejim-farkındalıklı seçim kuralı (Rule D):** B3'te $R(t)$'nin asıl sürücüsünün rejim kayması (`|val1 → fwd|`) ve yakın aday farkı olduğu gösterildi. Basit bir **nedensel adaptif kural** (ör. doğrulama ilk-2 farkı küçükken top-2 ağırlıklı topluluk / *model averaging* veya `val1` volatilitesi yükseldiğinde ağaç/kalıcılık karışımı) eklenip 21 ayda Rule A'yı geçip geçmediği sınanabilir — bu, çalışmayı saf *teşhis* bildirisi olmaktan çıkarıp *teşhis + hafif çözüm* bildirisine yükseltir.
2. **Büyük ölçek / Big Data vurgusu:** IEEE BigData odak alanıyla tam hizalanmak için hesaplama maliyeti / ölçeklenebilirlik profili (`1.344` model koşusu + 10-seed paralel çalışan CPU zamanlaması, bellek profili ve sensör ağı ölçekleme tartışması) tek bir kısa alt bölüm hâlinde eklenebilir.
3. **Kişi 1 / B1–B5 tam ortam testi:** Temiz bir `.venv` içinde `requirements.txt` kurularak tüm `61/61` birim testinin (`unittest discover -s tests -v`) ham veriyle yeniden geçtiği loglanmalıdır.

---

## 3. IEEE BigData 2027 Takvim ve Gönderim Notları

- **Resmi Portal:** `https://bigdataieee.org/` *(2026 edisyonu Aralık 2026'da Phoenix, AZ'de yapıldı; 2027 resmi CFP ve kesin tarihleri yıl ortasında ilan edilir — geçmiş takvimlere göre ana track Ağustos sonu, Workshop/Short Paper gönderimleri Eylül–Ekim civarıdır).*
- **Gönderim Sistemi:** IEEE BigData resmi portalı üzerinden **CyberChair** (seçilen workshop'a göre CFP'den son kontrol yapılmalıdır).
- **Kural Hatırlatması:** Aynı bildiriyle aynı anda iki konferansa başvuru (*double submission*) yasaktır. Önce **IEEE BigData 2027** (Workshop/Short veya P1 eklendikten sonra Application Track) hedeflenir; kabul olmazsa hakem geri bildirimleriyle güncellenip sıralı olarak **UBMK 2027 / 2028** veya ilgili bir dergiye gönderilebilir.

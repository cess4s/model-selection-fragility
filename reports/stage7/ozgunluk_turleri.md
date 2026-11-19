# Aşama 7.1 — Özgünlük türleri değerlendirmesi

Bu değerlendirme, Aşama 4–6 çıktıları ve aşağıdaki yakın çalışmalar üzerinden yapılan bir **katkı tasarımıdır**. “Özgün” işareti, literatürde ilk olunduğu veya araştırma hipotezinin doğrulandığı anlamına gelmez. Planlanan 15 aylık, 7 kurulumlu deney henüz çalıştırılmadı.

| Tür | Karar | Gerekçe ve mevcut kanıt | Tam katkı için gereken |
|---|---|---|---|
| Veri | Hayır | UCI Beijing Multi-Site Air Quality açık ve daha önce kullanılmış bir veri setidir. En az 18 saatlik ölçümle kurulan ertesi gün günlük hedef, bu projenin açık veri işleme kuralıdır; yeni veri toplama iddiası değildir. | Günlük hedef kuralını ve veri erişimini yöntem bölümünde açıkça ver. |
| Problem ve amaç | Kısmen; önerilen katkı | Ertesi gün PM2.5 tahmini ve zaman serisinde model seçimi ayrı ayrı çalışılmıştır. Bu projenin dar sorusu, makul eğitim/doğrulama/özellik penceresi değişikliklerinin seçilen modeli ve sonraki ay kaybını nasıl etkilediğidir. | Yakın çalışmalarla tam metin düzeyinde fark tablosu kur; F(t) ve R(t) sonuçlarını 15 seçim ayında hesapla. |
| Metot | Hayır | Yeni tahmin modeli, kayıp fonksiyonu veya mimari önerilmiyor. Persistence, Ridge, Random Forest ve XGBoost bilinen adaylardır. F(t) burada önceden tanımlı komşu kurulumlarda kazanan değişim oranı olarak kullanılan bir değerlendirme ölçüsüdür; kuramsal olarak yeni yöntem diye sunulmamalıdır. | Yöntem tarifini ve A/B/C seçim kurallarını deneyden önce sabitle. |
| Karşılaştırma | Kısmen; pilot var | Üç aylık pilot dört adayı aynı istasyon-gün anahtarları ve istasyonlara eşit ağırlık veren MAE ile karşılaştırdı. Planlanan 7 kurulumun tamamında adil karşılaştırma henüz yok. | 15 ay × 7 kurulum matrisini, kurulum içi ortak örneklemle tamamla. |
| Değerlendirme | Kısmen; pilot var | Pilot; ileri ay kaybını, 18/21/24 saat hedef kapsamını, yüksek olayları ve haftalık blok çıkarma duyarlılığını betimsel olarak inceledi. Bunlar yalnız üç aya ait; F(t) ile ileri kayıp ilişkisini veya A/B/C farkını kanıtlamaz. | F(t), R(t), A/B/C ve zaman bağımlılığını koruyan belirsizlik analizini çalıştır. |
| Bağlam | Hayır | Aynı Pekin veri seti daha önce PM2.5 tahmini için kullanılmıştır. Yeni şehir, kurum veya uygulama ortamına aktarım yoktur. | Pekin ve 12 istasyonla sınırlılığı açık tut. |
| Reprodüksiyon | Evet, pilot kapsamıyla sınırlı | Veri hash'i, sabit ayarlar, bölmeler, tahminler ve skorlar kaydedildi; yerel Windows tekrarları eşleşti. Farklı platformda Random Forest tahminleri birebir eşleşmedi ve sıfırdan yalıtılmış klon koşusu yapılmadı. | Tam deneyin çalıştırma talimatlarını ve ortam kaydını ekle; platform farkını araştır veya toleransı gerekçelendir. |

## Katkı odağı

En güçlü aday, **karşılaştırma ve değerlendirme tasarımıdır**: aynı günlük tahmin görevinde dört aday modelin seçimini, önceden sabitlenmiş küçük analiz kararları boyunca ve ileri aylarda izlemek. Reprodüksiyon bunun destekleyici yönüdür. Veri veya yeni model özgünlüğü iddia edilmemelidir.

## Yakın çalışmalar ve sınır

- [UCI veri kaydı](https://doi.org/10.24432/C5RK5G): kullanılan açık veri kaynağı.
- [Xiao ve arkadaşları (2020)](https://doi.org/10.1038/s41598-020-77757-w): günlük PM2.5 tahmininin mevcut bir görev olduğunu gösterir.
- [Wang ve Du (2026), ön baskı](https://arxiv.org/abs/2607.07279): aynı Pekin saatlik verisinde farklı tahmin ufukları ve model karşılaştırmaları kullanır; bu projedeki ertesi takvim günü ortalamasıyla doğrudan sayısal kıyas yapılamaz.
- [Cerqueira, Torgo ve Soares (2022), ön baskı](https://arxiv.org/abs/2104.00584): zaman serisinde model seçiminin doğruluğunu ve yanlış seçimin kaybını inceler. Dolayısıyla model seçim kaybı genel fikri yeni sayılamaz.
- [Spiliotis, Petropoulos ve Assimakopoulos (2023)](https://www.mdpi.com/2571-9394/5/2/27): tahmin modeli seçim ölçütleri arasındaki uyuşmazlığı inceler.
- [Akinci ve Martinez-Morales (2026), ön baskı](https://arxiv.org/abs/2605.01608): veri rejimleri arasında model sıralaması kararsızlığını inceler. Buradaki iddia, genel kararsızlığın keşfi değil, önceden tanımlı karar komşuluğunun bu günlük PM2.5 görevinde ölçülmesi olmalıdır.

Bu liste hedefli bir yakın çalışma kontrolüdür; kapsamlı ve sonlandırılmış literatür taraması değildir. Aşama 7.2'de katkı cümlesi kesinleştirilmeden önce ilgili tam metinlerin yöntem ve deney bölümleri karşılaştırılmalıdır.

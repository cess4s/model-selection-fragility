# Aşama 8 Kişi 3 — Ablation ve bağımsız deney denetimi

**Durum: Tamamlandı.** Altı ablation karşılaştırması, Kişi 1 skorları, veri sınırları ve bağımsız sızıntı kontrolleri tamamlandı. F/R/A/B/C, kayıtlı tahminlerden 15 ay için yeniden hesaplandı. Kişi 2’nin sonuç tablosuyla 30.11.2026 tarihinde yapılan mutabakatta 15 ayın F/R/A/B/C değerleri eşleşti; fark bulunmadı.

## 8.3 Ablation

Temel kurulum, seçim ayından önceki son **3 ayı doğrulama**, bu bloğun öncesindeki **12 ayı eğitim** ve **7 günü özellik geçmişi** olarak kullanır. Ana sonuçlar seed 42 ve Haziran 2015–Ağustos 2016 arasındaki 15 seçim ayına aittir. Kazanan, istasyonlara eşit ağırlıklı doğrulama MAE’siyle seçilir. Eşitlik kuralı 1e-9 mutlak tolerans ve sırasıyla Persistence, Ridge, Random Forest, XGBoost’tur.

| Ne değişti? | Hangi iddia sınanıyor? | Beklenen etki | Gözlenen sonuç |
|---|---|---|---|
| Eğitim 12 → 18 ay | Daha uzun eğitim geçmişi, aynı doğrulama günlerinde model seçimini değiştirebilir. | Daha fazla mevsim örneği öğrenen modelleri destekleyebilir. | Kazanan **5/15** ayda değişti. Ortak anahtarlarda ΔMAE Ridge −1,986; Random Forest −0,926; XGBoost −1,310. |
| Eğitim 12 → 24 ay | İkinci bir yıllık döngünün eklenmesi seçimi değiştirebilir. | Mevsim tekrarı yardımcı olabilir, eski rejimler kazanımı sınırlayabilir. | Kazanan **6/15** ayda değişti. ΔMAE Ridge −2,083; Random Forest −1,217; XGBoost −1,757. İlk eğitim, ortak ısınma nedeniyle 28 takvim günü ve 321 geçerli istasyon-günü kaybetti. |
| Doğrulama 3 → 1 ay | Daha güncel doğrulama günleri ve kaydırılan eğitim dönemi seçimi etkileyebilir. | Daha az gün, aylık rejime ve sıra değişimine duyarlılığı artırabilir. | Tam protokolde **7/15**, aynı günlerde **2/15** kazanan farkı. Temele göre ay başına **713–741** istasyon-günü değerlendirmeden çıktı. |
| Doğrulama 3 → 2 ay | Doğrulamanın en eski ayını kaldırma seçimi etkileyebilir. | Gün bileşimi ve eğitim kesiti değişir, sıralama değişebilir. | Tam protokolde **9/15**, aynı günlerde **5/15** kazanan farkı. Ay başına **347–372** istasyon-günü değerlendirmeden çıktı. |
| Özellik geçmişi 7 → 14 gün | Daha uzun gecikme ve özetlerin etkisi ortak anahtarlarda ölçülebilir. | Daha uzun geçmiş kalıcı sinyali yakalayabilir veya güncel sinyali seyreltebilir. | Kazanan **3/15** ayda değişti. ΔMAE Ridge +1,553; Random Forest +1,663; XGBoost +0,251. Eğitim ve doğrulamada eklenen/çıkan anahtar **0/0**. |
| Özellik geçmişi 7 → 28 gün | Dört haftalık geçmiş, aynı günlerdeki model sıralamasını etkileyebilir. | Daha fazla gecikme kısa dönem değişimlerini yumuşatabilir. | Kazanan **4/15** ayda değişti. ΔMAE Ridge +4,457; Random Forest +0,971; XGBoost +0,177. Eğitim ve doğrulamada eklenen/çıkan anahtar **0/0**. |

ΔMAE, ortak istasyon-günlerinde komşu kurulum eksi temel kurulumdur. Tablodaki değerler ay başına istasyon-makro MAE farklarının 15 aylık eşit ağırlıklı ortalamasıdır ve birimi µg/m³’tür. Persistence’ın ortak anahtarlardaki farkı altı karşılaştırmada da sıfırdır. Ayrıntılı tabloda temel modelin yalnızca ortak günlerde yeniden skorlanmasıyla oluşan örneklem farkı da kaydedilmiştir. [Aylık ablation](ablation_monthly.csv)

Doğrulama sonu ve eğitim süresi sabit kalırken eğitim ve doğrulama başlangıçları `val1` için iki, `val2` için bir ay ileri gider. Örneğin ilk seçimde temel doğrulama 1 Mart–1 Haziran 2015, `val2` 1 Nisan–1 Haziran ve `val1` 1 Mayıs–1 Haziran aralığını kullanır (bitiş hariç). Aynı günlerde yapılan karşılaştırma kapsam farkını giderir ve farklı eğitim tarihleri karşılaştırmada kalır. Ortak ısınma ve geçerli hedef kuralıyla 7, 14 ve 28 günlük matrislerin her biri **14.715** uygun geliştirme istasyon-gününe sahiptir. Geçmiş uzadığında özelliklerin gecikme, özet ve kapsama değerleri değişir. [Bölmeler](../primary/splits.csv) · [Kapsama](../primary/coverage.csv)

### Seed duyarlılığı

Önceden belirlenen politika bir ana tekrar (seed 42) ve aynı matris üzerinde bir ayrı duyarlılık koşusudur (seed 43). İki seed’de de anahtarlar ve hedefler aynıdır. 105 doğrulama ay-kurulumunun 7’sinde kazanan değişti. A, B ve C sırasıyla 3, 3 ve 1 ayda değişti. F 4, R 9 ayda değişti. Tahminleri değişen tek aday Random Forest’tır (120/120 eşlenmiş koşu). En büyük tek tahmin farkı 58,291 µg/m³ ve en büyük koşu düzeyinde mutlak MAE farkı 1,573 µg/m³’tür. Seed 43, ana seçimlere katılmadı. İki seed, rastgelelik dağılımı veya güven aralığı tahmini için yetersizdir. [Seed duyarlılığı](seed_sensitivity.csv) · [Seed 43 seçimleri](selection_seed43.csv)

## 8.2 Bağımsız deney kontrol listesi

| Durum | Kontrol | Denetim kanıtı |
|---|---|---|
| ✓ | Hedef tarihiyle zaman bölmesi ve kilitli sınır | 240 bölme/seed, bağımsız takvim hesabı ve SHA-256 doğrulanan UCI saatlik verisinden yeniden kuruldu. Bütün tahminlerde hedef d+1 ve 01.09.2016 öncesi. |
| ✓ | Gelecek ölçüm sızıntısı | Üç farklı kesimden sonraki PM2.5 ve meteoroloji ölçümleri değiştirilerek 7/14/28 günlük geçmişlerin X değerleri mevcut istasyon-günlerinde karşılaştırıldı. Dokuz karşılaştırmada geçmiş X değişmedi. |
| ✓ | Eğitim dışında doldurma, kodlama veya ölçekleme fit edilmemesi | Haziran ve Aralık 2015 ile Ağustos 2016 örneklerinde fit çağrısının eğitim X/y verisini aldığı görüldü. Medyanlar, kategoriler, Ridge ortalama ve varyansları eğitimden yeniden hesaplandı. Persistence yedek medyanı üç eğitim diliminde doğrulandı. |
| ✓ | Kurulum içinde ortak istasyon-gün anahtarları | Her ay-kurulumda dört adayın anahtarları ve gerçek hedefleri birebir aynı. Tahmin hedefleri saatlik ölçümlerden yeniden hesaplanan en az 18 geçerli saatli günlük ortalamalarla eşleşti. |
| ✓ | Hiperparametreler ve seed | Tüm 960 plan satırı ve koşu günlüğü incelendi. Model ayarları Aşama 6 ile eşleşiyor. Örnek fit’lerde öğrenen modellerin fiilen kullanılan parametreleri ile RF ve XGBoost seed’i denetlendi. |
| ✓ | Ortam, bağımlılıklar ve tekrar bilgisi | Linux/Python 3.14.4 deney kayıtlarında CPU, tek thread sınırı, sabit paket sürümleri ve kaynak/config hash’leri doğrulandı. Her deney çıktısında seed ve 480 koşu bilgisi var. Bağımsız çalışma zamanı denetimi Windows/Python 3.12.14 ve aynı sabit paket sürümleriyle yürütüldü. |
| ✓ | Kişi 1 skorlarının yeniden hesabı | Seed başına 410.480 tahmin satırından 6.240 istasyon ve istasyon-makro skor satırının MAE/RMSE’si ayrı formüllerle yeniden hesaplandı. İki seed’de en büyük mutlak fark 4,27 × 10⁻¹⁴ µg/m³. |
| ✓ | Kişi 2 F/R/A/B/C mutabakatı | Kişi 2 CSV’siyle 15 ayda beş alan karşılaştırıldı; fark bulunmadı. Kayıtlı 960 koşu yeniden denetlendi. |
| ✓ | Başarısız koşu kaydı | Seed 42 ve 43’te 480/480 model koşusu başarılı. Sapma ve kontrol sınırları [sapma kaydında](sapmalar.md). |
| Uygulanmaz | Class imbalance | Hedef sürekli PM2.5 değeridir. MAE ve RMSE sürekli hatayı, istasyon-makro ağırlıklandırma istasyonların eşit temsilini ölçer. Kış rejimleri ve uç değerler sonuç yorumunda önemini korur. |

[Sayısal denetim](audit.json) · [Çalışma zamanı ve örnek anahtarlar](runtime_audit.json)

### F/R/A/B/C çapraz kontrolü

A, temel doğrulama kazananıdır. B, yedi kurulumdaki en sık kazananı seçer. B’de eşitlik ortalama sıra, ardından sadelik sırasıyla çözülür. C, ortalama sırası en iyi adayı aynı sadelik kuralıyla seçer. Sıralama her adımda kalan en düşük MAE’ye 1e-9 içinde olan adaylar için sadelik sırasını kullanır. F, temel kazananın değiştiği komşu sayısının altıya oranıdır. R, A’nın ortak ileri ay MAE’si eksi dört adayın en düşük ileri ay MAE’sidir. Örnek hesaplar:

| Seçim ayı | F | R (µg/m³) | A | B | C |
|---|---:|---:|---|---|---|
| 2015-06 | 3/6 | 0,731 | XGBoost | XGBoost | XGBoost |
| 2015-12 | 0/6 | 8,577 | Persistence | Persistence | Persistence |
| 2016-08 | 5/6 | 0,320 | Random Forest | Ridge | XGBoost |

Ortak ileri ayda B ve A 13 ayda aynı modeli seçti. Diğer iki ayda B’nin MAE’si 3,638 ve 2,496 µg/m³ daha yüksekti. F ile R arasındaki betimsel Spearman ρ, seed 42’de −0,263’tür. Geliştirme örneklemi Pekin’deki **12 istasyonla** ve örtüşen pencerelere sahip **15 seçim ayıyla** sınırlıdır. Aylar ve istasyonlar bağımsız tekrarlar olarak ele alınamaz. Sonuçtan kesin yön veya şehirler arası genelleme çıkarılamaz. [Seed 42 aylık seçimleri](selection_seed42.csv)

## Yeniden üretim

Komutları depo kökünde çalıştırın. Kayıtlı tahminlerin denetimi Python standart kitaplığını kullanır. Saatlik veriye dayalı bölme/hedef kontrolünün yapılması için `data/raw/beijing.zip` gerekir. Arşiv yoksa özet bu kontrolü `false` olarak bildirir. Çalışma zamanı denetimi için `requirements.txt` içindeki paketleri kurun.

```sh
python -m pip install -r requirements.txt
python src/stage4.py --download
python src/audit_stage8.py --output .venv/stage8-kisi3-check
python src/audit_stage8_runtime.py --output .venv/stage8-kisi3-check/runtime_audit.json
python -m unittest discover -s tests -v
```

Paketler ve ham veri zaten hazırsa ilk iki komutu atlayabilirsiniz. Kişi 2 karşılaştırması için `python src/audit_stage8.py --person2 PATH --output .venv/stage8-kisi3-check` kullanın. `PATH` dosyasının başlığı `selection_month,F,R,A,B,C` olmalı ve aylık F/R değerleri yuvarlanmadan verilmelidir. Farklar alan ve ay bazında `audit.json` dosyasına yazılır ve komut 1 çıkış kodu döndürür.

Model koşularını yeniden üretmek için `python src/stage8.py --output .venv/stage8-primary-repeat` ve `python src/stage8.py --sensitivity --output .venv/stage8-seed43-repeat` komutlarını kullanın. Ardından denetime `--primary .venv/stage8-primary-repeat --sensitivity .venv/stage8-seed43-repeat` yol seçeneklerini verin. Aynı seed ile platformlar arası birebir sayısal eşitlik bu teslimde sınanmadı. [Kişi 1 protokolü](../README_kisi1.md)

Son mutabakat kayıtlı tahminler üzerinden yapıldı; ham arşiv bu kontrolde mevcut olmadığından ham veriye dayalı denetim tekrar edilmedi. `audit.json` içindeki önceki ham veri denetimi korunmuştur.

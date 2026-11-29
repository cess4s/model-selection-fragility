# Aşama 8 sapma ve başarısız koşu kaydı

| Kayıt | Gözlem | İşlem ve durum |
|---|---|---|
| Seed 42 model koşuları | 480/480 başarılı, 0 başarısız. | [Koşu günlüğü](../primary/run_log.csv) yeniden denetlendi. |
| Seed 43 model koşuları | 480/480 başarılı, 0 başarısız. | [Koşu günlüğü](../sensitivity_seed43/run_log.csv) yeniden denetlendi. |
| 2015-06, 24 aylık eğitim | Plan 01.03.2013’te başlıyor, ortak ısınma nedeniyle ilk hedef 29.03.2013. 28 hedef takvim günü, 321 geçerli istasyon-günü dışarıda. | Eğitim 8.223 satırla yürütüldü. Kayıp [bölme kaydında](../primary/splits.csv) izleniyor. |
| 1 ve 2 aylık doğrulama | Doğrulama başlangıcı ile 12 aylık eğitimin başlangıcı ve bitişi ileri gider. | Aylık tabloda özgün günler ve ortak istasyon-günleri için ayrı MAE’ler bulunuyor. |
| Kişi 1 skor mutabakatı | 12.480 skor satırında yeniden hesap toleransını aşan fark sayısı 0. | [Denetim özeti](audit.json) en büyük mutlak farkı kaydediyor. |
| Kişi 2 F/R/A/B/C mutabakatı | Bağımsız 15 ay hesaplandı. Kişi 2’nin sonuç dosyası depoda yok. | Karşılaştırma açık. CSV geldiğinde aylık anahtarlarla sapmalar yeniden denetlenecek. |
| Tekrar üretim sınırı | Kaydedilmiş koşular Linux/Python 3.14.4 üzerinde, bağımsız fit kontrolleri Windows/Python 3.12.14 üzerinde yapıldı. | Aynı seed ile tam model tekrarının platformlar arası eşdeğerliği açık. Birincil seed ve duyarlılık seed’i kendi kayıtlarından denetlendi. |

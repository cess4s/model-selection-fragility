# Aşama 6 özellik zamanı ve ön işleme denetimi

## Denetlenen tahmin anı

Pilot, istasyon başına gün `d` sonunda ertesi günün (`target_date = d+1`) ortalama PM2.5 değerini tahmin eder. Günlük hedef aynı istasyonun tam ertesi gününe bağlanır ve 18 geçerli saatten az ölçülen hedefler boş kalır. Bu kurallar `src/rawdata.py` satır 183–205 ve `src/stage6.py` satır 410–419'da uygulanır. Tahmin gününün sonunda o günün bütün ölçümlerinin erişilebilir olduğu varsayımı yöntem bölümünde açıkça belirtilmelidir.

## Özelliklerin zamanı

`src/features.py` satır 25–75 günlük takvimi istasyon ve tarihe göre doğrular, bütün istasyon-günlerinde özellikleri kurar, hedefi geçersiz günleri ancak daha sonra eler. `src/stage5.py` satır 438–459 tekrarlı veya arada eksik takvim günlerini reddeder. PM2.5 ve meteoroloji serileri yalnız aynı istasyon içinde ileri taşınır. Gecikmeler, gün `d` dahil yedi günlük kayan özetler, eksiklik bayrakları, kapsama oranları ve son ölçümden geçen gün sayısı `d` veya öncesindeki satırlardan gelir (`src/features.py` satır 42–67). Rüzgâr yönü günlük sinüs/kosinüs ortalamasıyla kodlanır (`src/features.py` satır 13–22). Model girdilerinin listesi `build_features` tarafından ayrı üretilir. `target_pm25_next_day`, `date`, `target_date` ve `pm25_observed` bu özellik listesinde bulunmaz (`src/features.py` satır 33–35 ve 69–75, `src/stage6.py` satır 419–420).

Mevcut sentetik kontrol, gelecek günlerin ölçümlerini değiştirip önceki özelliklerin aynı kaldığını sınar (`src/stage6.py` satır 202–211). Bu kontrol kaynak kodda bulunuyor. Bu denetimde tam pilot yeniden çalıştırılmadı.

## Öğrenilen dönüşümler ve zaman bölmeleri

Eğitim, doğrulama, yeniden eğitim ve ileri ay aralıkları `target_date` üzerinden başlangıç dahil, bitiş hariç kurulur (`src/stage6.py` satır 37–68). Doğrulamada öğrenen modeller önceki 12 aylık `train` üzerinde, ileri ayda son 12 aylık `refit` üzerinde yeniden eğitilir (`src/stage6.py` satır 27 ve 131–156). Sayısal medyan, Ridge ölçeklemesi ve kategorik kodlama modelin eğitim bölümüne uygulanan `Pipeline.fit` sırasında öğrenilir. Değerlendirme bölümüne `predict` uygulanır (`src/stage6.py` satır 71–103). Persistence'ın eksik geçmiş değeri için kullandığı medyan da eğitim bölümünden gelir (`src/stage6.py` satır 91–98).

Kaynak kodda doğrulama özelliklerini ve hedeflerini değiştirip Ridge ön işlemesinin öğrenilen medyan, ölçek ve kategorilerini karşılaştıran sentetik kontrol vardır (`src/stage6.py` satır 213–227). Bu, doğrulama verisinin Ridge dönüşümünü değiştirmediğini sınar. Diğer öğrenen modeller aynı ön işleme kurulumunu kullanır; bunların her biri için bağımsız dönüşüm testi kaydedilmemiştir.

## Makale için açık varsayım ve doğrulama sınırı

- Gün `d` ölçümleriyle yapılan tahmin, o günün saatlik ölçümlerinin tamamı gün sonunda erişilebilir kabul edildiğinde geçerlidir. Gerçek sistemlerde veri yayın gecikmesi varsa ayrıca ölçülmelidir.
- İleri ay içinde daha önce gözlenen günlerin PM2.5 ve meteoroloji değerleri sonraki günün özelliklerinde kullanılır. Makalede tahminlerin her günün sonunda güncellendiği belirtilmelidir. Model parametreleri ay içinde yeniden öğrenilmez (`src/stage6.py` satır 131–156).
- Bu inceleme kod ve kayıtlı sentetik kontrolleri doğruladı. Yerel Python ortamında `scikit-learn` ve `xgboost` bulunmadığından tam Aşama 6 koşusu ve dönüşüm testi burada tekrar çalıştırılamadı. Bağımsız tekrar üretim sonucunu bu denetime dayandırmamak gerekir.

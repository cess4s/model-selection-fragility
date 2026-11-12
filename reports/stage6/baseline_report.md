# Aşama 6 | Ertesi gün PM2.5 pilotu

Her istasyon için yerel takvimde gün d sonunda, o ana kadar bilinen ölçümlerle d+1 günlük ortalama PM2.5 tahmin edildi. Hedef gününde en az 18 geçerli saat gerekir. Eksik hedefler boş bırakıldı ve skorlanmadı.

## Özellikler ve ön işleme

Geçmiş penceresi d-6..d (iki uç dahil). İlk uygun özellik tarihi, Aşama 5’teki sınır olan 2013-03-28. Özellikler önce her istasyonun tam günlük takviminde oluşturuldu. Geçerli ertesi gün hedefi bulunmayan günler geçmiş hesaplarına dahil edildi. Pilot girdileri PM2.5, meteoroloji, takvim ve istasyon kimliğinden oluşur. Günlük yağış toplamı gözlenen saatleri kapsar.

Rüzgâr yönü 16 yönlü pusulada saatlik sinüs ve kosinüse çevrildi. Her bileşen için önce günlük, ardından yedi günlük ortalama alındı. Eksik girdiler aynı istasyonun son geçerli ölçümünden ileri taşındı. Kapsama, doldurma öncesi geçerli saat oranıdır. 17 saatlik bir PM2.5 gününün kapsaması 17/24, günlük PM2.5 ortalaması ise eksiktir.

Öğrenen modeller aynı özellikleri kullandı. Her eğitimde medyanlar ve one-hot kategorileri yalnız o eğitim bölümünde öğrenildi. Ridge’in sayısal ölçekleyicisi de o bölümde öğrenildi. Doğrulama ve ileri ayda yalnız bu dönüşümler uygulandı. Persistence gün d ortalamasını, eksikse aynı istasyonun son geçerli günlük ortalamasını kullanır. İstasyonda önceki ölçüm de yoksa ilgili eğitim bölümünde gözlenen günlük PM2.5 değerlerinin medyanını kullanır.

| Özellik | Birim | Kullanılan tarihler |
|---|---|---|
| `station` | category | d |
| `month` | category (1–12) | d |
| `day_of_week` | category (0=Monday) | d |
| `pm25_lag_0` | µg/m³ | d (ffill ≤ d) |
| `pm25_lag_1` | µg/m³ | d-1 (ffill ≤ d-1) |
| `pm25_lag_2` | µg/m³ | d-2 (ffill ≤ d-2) |
| `pm25_lag_3` | µg/m³ | d-3 (ffill ≤ d-3) |
| `pm25_lag_4` | µg/m³ | d-4 (ffill ≤ d-4) |
| `pm25_lag_5` | µg/m³ | d-5 (ffill ≤ d-5) |
| `pm25_lag_6` | µg/m³ | d-6 (ffill ≤ d-6) |
| `pm25_mean_mean_7d` | µg/m³ | d-6..d (ffill ≤ each day) |
| `pm25_mean_std_7d` | µg/m³ | d-6..d (ffill ≤ each day) |
| `pm25_mean_missing_d` | flag (0/1) | d |
| `pm25_mean_coverage_7d` | fraction of hours | d-6..d |
| `pm25_mean_days_since_observed` | day | ≤ d |
| `temp_mean_mean_7d` | °C | d-6..d (ffill ≤ each day) |
| `temp_mean_missing_d` | flag (0/1) | d |
| `temp_mean_coverage_7d` | fraction of hours | d-6..d |
| `temp_mean_days_since_observed` | day | ≤ d |
| `pres_mean_mean_7d` | hPa | d-6..d (ffill ≤ each day) |
| `pres_mean_missing_d` | flag (0/1) | d |
| `pres_mean_coverage_7d` | fraction of hours | d-6..d |
| `pres_mean_days_since_observed` | day | ≤ d |
| `dewp_mean_mean_7d` | °C | d-6..d (ffill ≤ each day) |
| `dewp_mean_missing_d` | flag (0/1) | d |
| `dewp_mean_coverage_7d` | fraction of hours | d-6..d |
| `dewp_mean_days_since_observed` | day | ≤ d |
| `rain_sum_mean_7d` | mm | d-6..d (ffill ≤ each day) |
| `rain_sum_missing_d` | flag (0/1) | d |
| `rain_sum_coverage_7d` | fraction of hours | d-6..d |
| `rain_sum_days_since_observed` | day | ≤ d |
| `wspm_mean_mean_7d` | m/s | d-6..d (ffill ≤ each day) |
| `wspm_mean_missing_d` | flag (0/1) | d |
| `wspm_mean_coverage_7d` | fraction of hours | d-6..d |
| `wspm_mean_days_since_observed` | day | ≤ d |
| `wd_sin_mean_7d` | unitless | d-6..d (ffill ≤ each day) |
| `wd_sin_missing_d` | flag (0/1) | d |
| `wd_sin_coverage_7d` | fraction of hours | d-6..d |
| `wd_sin_days_since_observed` | day | ≤ d |
| `wd_cos_mean_7d` | unitless | d-6..d (ffill ≤ each day) |
| `wd_cos_missing_d` | flag (0/1) | d |
| `wd_cos_coverage_7d` | fraction of hours | d-6..d |
| `wd_cos_days_since_observed` | day | ≤ d |

## Hedef tarihine göre bölmeler

Başlangıç dahil, bitiş hariçtir. Doğrulama için önceki 12 aylık eğitim ve izleyen üç aylık doğrulama kullanıldı. Dört aday ileri ay başlamadan önce ortak son 12 ayda yeniden kuruldu. Ay içinde eğitim tekrarlanmadı. Günlük tahminler o günün sonuna kadar elde edilen gerçek gözlemleri kullanır.

| İleri ay | Bölüm | Başlangıç | Bitiş (hariç) | Satır | İstasyon | Eksik istasyon |
|---|---|---|---|---:|---:|---|
| 2015-06 | Eğitim | 2014-03-01 | 2015-03-01 | 4262 | 12/12 | — |
| 2015-06 | Doğrulama | 2015-03-01 | 2015-06-01 | 1084 | 12/12 | — |
| 2015-06 | Yeniden eğitim | 2014-06-01 | 2015-06-01 | 4273 | 12/12 | — |
| 2015-06 | İleri ay | 2015-06-01 | 2015-07-01 | 353 | 12/12 | — |
| 2015-09 | Eğitim | 2014-06-01 | 2015-06-01 | 4273 | 12/12 | — |
| 2015-09 | Doğrulama | 2015-06-01 | 2015-09-01 | 1089 | 12/12 | — |
| 2015-09 | Yeniden eğitim | 2014-09-01 | 2015-09-01 | 4287 | 12/12 | — |
| 2015-09 | İleri ay | 2015-09-01 | 2015-10-01 | 355 | 12/12 | — |
| 2015-12 | Eğitim | 2014-09-01 | 2015-09-01 | 4287 | 12/12 | — |
| 2015-12 | Doğrulama | 2015-09-01 | 2015-12-01 | 1068 | 12/12 | — |
| 2015-12 | Yeniden eğitim | 2014-12-01 | 2015-12-01 | 4283 | 12/12 | — |
| 2015-12 | İleri ay | 2015-12-01 | 2016-01-01 | 369 | 12/12 | — |

## Doğrulama ve ileri ay skorları

MAE ana metrik, RMSE yardımcı metriktir (µg/m³). Her metrik önce istasyon bazında hesaplandı, sonra istasyon skorlarının eşit ağırlıklı ortalaması alındı. Seçim yalnız doğrulama MAE’sine göre yapıldı. Eşitlik toleransı 1e-09, öncelik sırası Persistence → Ridge → Random Forest → XGBoost.

### Doğrulama

| İleri ay | Model | MAE | RMSE | İstasyon | Satır | Doğrulamada seçildi |
|---|---|---:|---:|---:|---:|---|
| 2015-06 | Persistence | 34.769 | 47.410 | 12 | 1084 | — |
| 2015-06 | Ridge | 32.310 | 40.943 | 12 | 1084 | — |
| 2015-06 | Random Forest | 31.951 | 41.689 | 12 | 1084 | — |
| 2015-06 | XGBoost | 31.013 | 39.923 | 12 | 1084 | Evet |
| 2015-09 | Persistence | 26.104 | 35.364 | 12 | 1089 | Evet |
| 2015-09 | Ridge | 31.017 | 37.750 | 12 | 1089 | — |
| 2015-09 | Random Forest | 28.721 | 36.001 | 12 | 1089 | — |
| 2015-09 | XGBoost | 28.760 | 34.765 | 12 | 1089 | — |
| 2015-12 | Persistence | 38.412 | 60.624 | 12 | 1068 | Evet |
| 2015-12 | Ridge | 51.556 | 64.343 | 12 | 1068 | — |
| 2015-12 | Random Forest | 38.841 | 54.020 | 12 | 1068 | — |
| 2015-12 | XGBoost | 41.930 | 55.971 | 12 | 1068 | — |

### İleri ay

| İleri ay | Model | MAE | RMSE | İstasyon | Satır | Doğrulamada seçildi |
|---|---|---:|---:|---:|---:|---|
| 2015-06 | Persistence | 31.902 | 42.981 | 12 | 353 | — |
| 2015-06 | Ridge | 31.798 | 40.793 | 12 | 353 | — |
| 2015-06 | Random Forest | 32.852 | 40.869 | 12 | 353 | — |
| 2015-06 | XGBoost | 32.529 | 39.746 | 12 | 353 | Evet |
| 2015-09 | Persistence | 28.571 | 39.523 | 12 | 355 | Evet |
| 2015-09 | Ridge | 35.921 | 42.865 | 12 | 355 | — |
| 2015-09 | Random Forest | 27.118 | 33.724 | 12 | 355 | — |
| 2015-09 | XGBoost | 31.781 | 37.456 | 12 | 355 | — |
| 2015-12 | Persistence | 99.054 | 144.720 | 12 | 369 | Evet |
| 2015-12 | Ridge | 99.533 | 135.714 | 12 | 369 | — |
| 2015-12 | Random Forest | 90.458 | 127.059 | 12 | 369 | — |
| 2015-12 | XGBoost | 90.986 | 131.324 | 12 | 369 | — |

## Persistence karşılaştırması ve sınırlılıklar

- **2015-06** Doğrulamada seçilen XGBoost için ileri ay MAE 32.529, Persistence için 31.902 µg/m³ (seçilen − Persistence: +0.627).
- **2015-09** Doğrulamada seçilen Persistence için ileri ay MAE 28.571, Persistence için 28.571 µg/m³ (seçilen − Persistence: +0.000).
- **2015-12** Doğrulamada seçilen Persistence için ileri ay MAE 99.054, Persistence için 99.054 µg/m³ (seçilen − Persistence: +0.000).

Bu sonuçlar Pekin’deki 12 istasyon ve üç ileri ayla sınırlıdır. Yalnız geçerli hedefi olan günler skorlandı. Uzun kesintilerde ileri taşınan girdiler eskimiş olabilir. Üç aylık pilot genel model üstünlüğünü veya model seçimi kırılganlığı hipotezini kanıtlamaz.

## Tekrar üretim

Ayarlar [configs/stage6.json](../../configs/stage6.json) dosyasında sabittir. Bölmeler [splits.csv](splits.csv), tahminler [predictions.csv](predictions.csv), skorlar [metrics.csv](metrics.csv), çalışma kaydı [environment.json](environment.json) ve kontroller [checks.json](checks.json) dosyalarında kayıtlıdır.

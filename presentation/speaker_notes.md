# Final Sunumu Konuşmacı Notları (`presentation/final_sunum.pdf`)

**Toplam Süre Hedefi:** 10–12 dakika (12 slayt · 5 ekip üyesi için önerilen paylaşım aşağıda verilmiştir).

---

### Slayt 1 — Kapak (Önerilen: Yunus · ~30 sn)
- Çalışmamız, ertesi gün PM2.5 tahmini üzerinden zaman serisi model seçiminin analiz tercihlerine ne kadar duyarlı olduğunu ve bu kırılganlığın gelecekteki seçim kaybını haber verip vermediğini inceliyor.
- Toplam `1.344` ana ve kilitli test koşusu (`0` hata), `21` kronolojik ay, `10`-seed ANOVA ve `6` yayın kalitesinde teşhis figürüyle çalışmayı **IEEE BigData 2027 (Workshop / Short Track)** formatında hazırladık.

### Slayt 2 — Motivasyon, Ölçüler ve Hipotez (Yunus · ~1 dk)
- Pratikte modeller tek bir doğrulama penceresiyle seçilir; oysa eğitim süresi (`12/18/24` ay), doğrulama ufku (`1/2/3` ay) veya özellik geçmişi (`7/14/28` gün) değiştiğinde kazanan model değişebilir.
- Seçim kırılganlığı $F(t)$'yi temel kazananı değiştiren komşu kurulum oranı (`/6`), ileri ay kaybı $R(t)$'yi ise temel seçimin o ayın geriye dönük en iyi adayına kıyasla fazladan MAE kaybı olarak tanımladık.
- Ana hipotezimiz $H_1$: *$F(t)$ arttıkça $R(t)$ artar.* Ayrıca çoğunluk oyu (`Kural B`) ve ortalama sıra (`Kural C`) ile temel seçimi (`Kural A`) kıyasladık; seçim kuralları ileri aydan tamamen kördür.

### Slayt 3 — Veri Seti, EDA ve Sızıntı Koruması (Emir · ~1 dk)
- Resmi UCI Beijing veri setinde `12` istasyon ve `420.768` saatlik gözlem var (`0` tekrarlı saat, `0` zaman deliği).
- En az `18` geçerli saat kuralıyla `17.152` geçerli ertesi gün hedefi ürettik; `368` eksik günü doldurmadık ve ağır kış kirlilik ataklarını silmemek için hedefleri kırpmadık.
- `12` istasyon arası korelasyon `r = 0,951` olduğu için her istasyona eşit ağırlık veren istasyon-makro MAE kullandık. Ortak `28` günlük ısınma sayesinde `7/14/28` günlük matrislerin tamamı geliştirmede birebir `14.715` satırda kıyaslandı.

### Slayt 4 — Deney Protokolü ve Bağımsız Denetim (Furkan · ~1 dk)
- `base` referansının etrafında 6 tek-değişkenli komşu kurulum ve her ay seçim sonrası son `12` ay/`7` günle tek sefer yeniden eğitilen `forward_common` referansını çalıştırdık.
- Dört aday modelin (`Persistence`, `Ridge`, `Random Forest`, `XGBoost`) ayarları 3 aylık pilottan sonra donduruldu; hiçbir hiperparametre Aşama 8 veya kilitli test sonuçlarına göre değiştirilmedi.
- Geliştirmede `960/960`, kilitli testte `384/384` koşu sıfır hatayla tamamlandı; bağımsız Kişi 3 denetimi 8 dondurulmuş dosyanın SHA-256 özetini ve tüm skorları `4,3 × 10⁻¹⁴` hassasiyetle doğruladı.

### Slayt 5 — 21 Aylık Seçim Haritası ve Kilitli Test Tersine Dönüşü (Yahya · ~1 dk)
- Üst haritada 21 ay × 7 kurulumun kazananları görülüyor: geliştirmede `12/15` ayda (`F = 0,378`), kilitli testte `6/6` ayda (`F = 0,528`) kazanan değişti.
- Buna karşın $H_1$ açıkça reddedildi: geliştirmede Spearman $\rho_S(F, R) = -0,263$ (`MBB %95: [-0,571, +0,200]`), 21 ayda `-0,209`.
- Sağ alttaki grafik kilitli testin önemini gösteriyor: geliştirmede MAE lideri olan `Persistence` (`37,84`), sonbahar–kış kilitli testinde `55,39`'a çökerken `XGBoost` (`48,39`) ve `Random Forest` (`48,47`) açık ara öne geçti.

### Slayt 6 — Ana Sonuç Tablosu ve A/B/C Kuralları (Yahya · ~1 dk)
- Geliştirme döneminde Kural B, A ile 13 ayda aynı modeli seçti; ayrıştığı 2 ayda da daha yüksek hata üretti (`B − A = +0,409 µg/m³`). Kural C de `+0,201` ile A'yı geçemedi.
- Kilitli testte Kural A, `6/6` ayda Persistence'ı eleyerek `-6,658 µg/m³` kazanç sağladı. Tablodaki `B = 48,531` değeri yalnız `seed=42`'ye özgü tek-seed istisnasıdır; B5'te diğer `9/10` seedde Kural A üstündür.

### Slayt 7 — B2: MAE vs. RMSE Kuyruk Tersine Dönüşü (Muhammet · ~1 dk)
- Seçim metriğini MAE'den RMSE'ye çevirdiğimizde geliştirmede `59/105` (`%56,2`), kilitli testte `15/42` (`%35,7`) doğrulama kurulumunun kazananı ve `10/21` ayda Kural A tersine döndü; kırılganlık `0,378`'den `0,678`'e fırladı.
- Nedeni sağ alttaki kuyruk ayrıştırmasında: Persistence en düşük medyan hataya (`22,3`) sahipken, en kötü `%5` günde karesel hatanın **`%60,7`'sini** üretiyor. Yani metrik seçimi, pencere seçimi kadar belirleyici.

### Slayt 8 — B3: $H_1$ Neden Çöktü? Rejim Kayması, İstasyonlar ve Olaylar (Muhammet · ~1 dk)
- Sol üstteki kadran grafiği $H_1$'in iki kırılma modunu açıklıyor: `8/21` ayda modeller çok yakın olduğu için yüksek $F$ zararsız (`benign flip`), `5/21` ayda ise tüm kurulumlar oybirliğiyle yanılıyor (ör. `2015-12`: `F = 0`, `R = 8,58`).
- $R(t)$'nin gerçek öngörücüsü son 1 aylık doğrulamadan ileri aya Persistence MAE sıçraması (`dev` $\rho_S = +0,705, r = +0,802$).
- Kilitli testte ML modelleri `12/12` istasyonda Persistence'ı geçse de yüksek kirlilik (`q90`) olaylarında ağaç ve doğrusal modeller aşırı uçları sistematik olarak eksik öngörüyor (`POD 0,34–0,39`).

### Slayt 9 — B4: Ridge Patolojisi ve Refit Ablasyonu (Furkan · ~1 dk)
- `hist28` kurulumunda Ridge MAE'sinin `+4,46 µg/m³` bozulmasının kök nedenini izole ettik: kopya `wd_cos_*` sütunları ve 28 gecikme–ortalama doğrusal bağımlılığı koşul sayısını `6×10¹⁷–5×10²⁰` düzeyine çıkarıyor ve `%2,43` negatif tahmin (`min -116,2`) üretiyor.
- Nedensel sıfır kırpma + `alpha=100` ile `hist28` MAE'si `-3,83 µg/m³` iyileşiyor; `log1p` ise `-15,1` negatif yanlılık yüzünden olayları bastırıyor.
- Refit penceresinde `6` ay tam mevsim döngüsünü kaçırdığı için tüm modelleri bozuyor; kilitli testte ağaç modelleri için `12` ay optimal kalıyor.

### Slayt 10 — B5: 10-Seed RF ANOVA ve 1.000-Ağaçlı Torbalama (Emir · ~1 dk)
- Platformlar arası küçük RF sapması ve `seed=43` etkisini ölçmek için `10` seed (`42..51`, `1.680` RF koşusu) ve `1.000` ağaçlı torbalama çalıştırdık.
- ANOVA sonucu çok net: ay-içi doğrulama MAE varyansının **`%99,20`'si kurulum seçiminden**, yalnız **`%0,80`'i RF seed gürültüsünden** (`std = 0,357 µg/m³`) geliyor.
- `16/21` ayda Kural A'da `%0` seed değişimi var; `10/10` seedde $H_1$ reddediliyor ve `1.000` ağaç kırılganlığı ortadan kaldırmıyor (`F = 0,397`).

### Slayt 11 — B1–B5 Sentezi (Yunus · ~45 sn)
- Sol alttaki etki büyüklüğü grafiği tüm hikâyeyi tek bakışta özetliyor: aylık rejim kayması (`13,77`), refit süresi (`15,08`) ve kurulum farkı (`3,98`), rastgele seed gürültüsünün (`0,54`) ve 10 kat ağaç artırmanın (`0,08`) katbekat üzerinde.
- Pratikte komşu pencerelerde oylama yapmak yerine metrik–kuyruk uyumuna, rejim kayması takibine ve en az 12 aylık refit disiplinine odaklanmak gerekiyor.

### Slayt 12 — Sınırlılıklar, Sonuç ve IEEE BigData 2027 Yol Haritası (Yunus · ~45 sn)
- Sınırlılıklarımızı dürüstçe raporluyoruz: tek şehir (Pekin, 12 istasyon), `21` örtüşen ay, `4` klasik model ve betimsel korelasyonlar.
- Ders sonrasında **IEEE BigData 2027** gönderimi için yol haritamızı (`reports/ieee_bigdata_roadmap.md`) çıkardık: mevcut 6 sayfalık IEEEtran taslağımız Workshop/Short Track'e hazır; ana track için ikinci bir şehir, LightGBM/modern zaman serisi modeli ve Diebold–Mariano/MCS testleri planlandı. Teşekkürler!

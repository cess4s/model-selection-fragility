# Aşama 8 — Kişi 1 çıktı sözlüğü

Tüm tarih aralıkları başlangıç dahil, bitiş hariç; `date` = özellik günü d, `target_date` = d+1. Sayılar yuvarlanmadan CSV'ye yazılır; PM2.5 ve hatalar µg/m³. `selection_month` YYYY-MM, `setup_id` protokol tablosundaki kimlik, `model` dört adaydan biri, `seed` sabit tohum. Her çalıştırmanın seed'i ayrıdır. Birincil analiz yalnız seed 42'nin tam dizinini kullanır.

| Dosya | Satır düzeyi / tekillik | Alanlar ve anlam |
|---|---|---|
| `experiment_matrix.csv` | `run_id` (480 plan satırı) | `selection_month`, `setup_id`, `phase`, `model`, `seed`, `claim` (sınanan iddia), `training_months`, `validation_months`, `history_days`, `fit_start`, `fit_end_exclusive`, `eval_start`, `eval_end_exclusive`, `forward_start`, `forward_end_exclusive`, `primary_metric`, `secondary_metric`, `hyperparameters` (JSON), `expected_output`. `forward_common` için validation_months=0, fit yeniden eğitimdir. |
| `predictions.csv` | **`selection_month, setup_id, model, station, target_date`** | `run_id`, `selection_month`, `setup_id`, `model`, `phase` (`validation` veya `forward`), `seed`, `history_days`, `station`, `date`, `target_date`, `y_true`, `y_pred`. `forward_common` her seçim ayı için sadece 4 model içerir; diğer 7 kurulumun doğrulama satırları ile birleştirilmez. Aynı anahtar, tek seed dizininde bir kez bulunur. |
| `scores.csv` | `selection_month, setup_id, model, phase, seed, scope, station` | `mae`, `rmse`, `n_rows`, `n_stations`. `scope=station`: tek istasyon; `scope=all_stations`: istasyon skorlarının eşit ağırlıklı ortalaması ve `station` boş. Yardımcı RMSE, istasyon RMSE'lerinin ortalaması; tüm satırların pooled RMSE'si değildir. |
| `splits.csv` | `selection_month, setup_id, phase, seed, split` | `split=fit/evaluation`; `history_days`, `start_inclusive`, `end_exclusive`, `n_rows`, `n_stations`, `expected_stations`, `missing_stations`, `first_target`, `last_target`, `calendar_days`, `days_before_common_warmup`, `n_valid_targets_before_features`, `n_base_7d_rows`, `n_rows_only_this_history`, `n_rows_only_base_history`. Son üç alan aynı tarih sınırlarında 7 günlük matrisle karşılaştırmayı verir. |
| `coverage.csv` | `selection_month, setup_id, phase, seed, split, station` | `history_days`, tarih sınırları, `n_calendar_days`, `n_valid_targets` (özellik öncesi), `n_rows` (matris), `n_base_7d_rows`, `n_only_this_history`, `n_only_base_history`. Eksik istasyon sıfır olarak yer alır; doğrulama süresi değişince tarih aralığı da değişir. |
| `feature_dictionary.csv` | `history_days, feature` | `feature`, `unit`, `dates` (gün d'ye göre ölçüm kaynağı), `history_days`. |
| `run_log.csv` | `run_id` | Ay, kurulum, model, phase, seed, `status` (ok/failed), `error`, `n_fit`, `n_eval`, `started_at_utc`, `ended_at_utc`, `seconds`. |
| `run_settings.json` | Bir koşu paketi | Tam config, tohum, aylar, mod, plan sayısı, anahtar tanımları, plan zaman damgası. |
| `environment.json` | Bir koşu paketi | Python, platform, bağımlılıklar, kod/config/veri SHA-256, Git HEAD (varsa), komut, thread/CPU bilgisi, başlangıç ve bitiş zamanları. |
| `checks.json` | Bir tamamlanmış koşu paketi | Hedef uyumu, geçmişe bağlı X, eğitimle sınırlı dönüşümler, tekillik, ortak anahtarlar ve gerçek hedefler, tüm koşuların varlığı, tarih sınırları, skor tekrar hesabı, koşu günlüğü doğrulaması. |
| `status.json` | Bir koşu paketi | `running`, `complete` veya `incomplete`; planlanan koşu sayısı, tamamlandıysa tamamlanan sayı, hata varsa açıklama. |

## Analiz için okuma örneği (Kişi 2)

```python
import json
from pathlib import Path
import pandas as pd
p = Path('reports/stage8/primary')
assert json.loads((p / 'status.json').read_text())['status'] == 'complete'
scores = pd.read_csv(p / 'scores.csv', keep_default_na=False)
macro = scores[scores['scope'].eq('all_stations')]
validation = macro[macro['phase'].eq('validation')]
forward = macro[macro['phase'].eq('forward')]
assert len(validation) == 420 and len(forward) == 60
# A/B/C ve F yalnız validation; R ve ileri ay farkları forward ile.
```

Kişi 2 seçim eşitlik/eksik koşu, B/C ve belirsizlik protokollerini sonuçlara bakmadan kendi görevinde sabitlemelidir. Kişi 3 skorları `predictions.csv` üzerinden bağımsız hesaplamalı; yukarıdaki kontroller bağımsız incelemenin yerine geçmez.

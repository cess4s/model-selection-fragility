# Locked 6-Month Final Test Evaluation (2016-09 – 2017-02)

**Status:** Complete (`seed = 42` primary + `seed = 43` sensitivity; `192/192` model runs per seed; `2116` forward target station-days across 12 stations).

Executed under the **frozen Stage 8 protocol** (`configs/stage8.json`, `configs/stage8_kisi2_protocol.json`) with chronological rolling rollout (`target_date < 2017-03-01`; prior months enter subsequent training/validation strictly causally). Note that with `n = 6` months, correlations and summaries are descriptive out-of-sample checks.

## 1. Monthly Selections, Fragility F(t), Forward Loss R(t), and A/B/C MAE (µg/m³)

| Month | Rows | A | B | C | F(t) | Pers | Ridge | RF | XGB | MAE(A) | MAE(B) | MAE(C) | R(t) |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2016-09 | 335 | Ridge | XGB | XGB | 0.667 | 29.683 | 28.823 | 28.541 | 30.101 | 28.823 | 30.101 | 30.101 | 0.282 |
| 2016-10 | 359 | Ridge | RF | RF | 0.667 | 47.643 | 39.422 | 36.918 | 37.092 | 39.422 | 36.918 | 36.918 | 2.503 |
| 2016-11 | 360 | XGB | XGB | XGB | 0.667 | 53.181 | 48.482 | 43.990 | 43.595 | 43.595 | 43.595 | 43.595 | 0.000 |
| 2016-12 | 371 | RF | RF | RF | 0.333 | 75.044 | 67.600 | 66.766 | 67.794 | 66.766 | 66.766 | 66.766 | 0.000 |
| 2017-01 | 370 | RF | RF | RF | 0.333 | 69.804 | 72.937 | 64.661 | 62.601 | 64.661 | 64.661 | 64.661 | 2.060 |
| 2017-02 | 321 | XGB | XGB | RF | 0.500 | 57.004 | 49.066 | 49.943 | 49.146 | 49.146 | 49.146 | 49.943 | 0.080 |

## 2. 6-Month Mean Forward MAE & RMSE Summary

- **Candidates (MAE / RMSE):** Persistence `55.393` / `75.725`, Ridge `51.055` / `67.286`, Random Forest `48.470` / `64.485`, XGBoost `48.388` / `65.116`.
- **Selection Rules (MAE / RMSE):** Rule A `48.736` / `65.987`, Rule B `48.531` / `64.547`, Rule C `48.664` / `64.699` (retrospective oracle MAE: `47.915`).
- **Paired ΔMAE means:** `B - A = -0.204`, `C - A = -0.071`, `A - Persistence = -6.658` µg/m³.
- **Fragility & Regret (`n = 6`):** Mean `F(t) = 0.528`, Mean `R(t) = 0.821` µg/m³, descriptive Spearman `(F, R) = 0.172`.
- **Seed 43 sensitivity (`6` months):** A changed `2/6`, B `1/6`, C `1/6`, F(t) `2/6`.

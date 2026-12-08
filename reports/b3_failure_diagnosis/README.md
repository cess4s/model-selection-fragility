# Step B3 — Failure Diagnosis of H1, Setup Alignment, Station Breakdown & High-Event Skill

## 1. Monthly Fragility vs. Regret Taxonomy (`F >= 0.5`, `R >= 2.0 µg/m³`)

| Period | Month | A | B | C | Oracle | F | R (µg/m³) | Quadrant | `val->fwd` Pers Jump Δ | Base Top-2 Gap |
|---|---|---|---|---|---|---:|---:|---|---:|---:|
| dev_15m | 2015-06 | XGBoost | XGBoost | XGBoost | Ridge | 0.500 | 0.731 | highF_lowR_benign_flip | -2.88 | 0.947 |
| dev_15m | 2015-07 | Random Forest | Random Forest | Random Forest | Persistence | 0.667 | 1.860 | highF_lowR_benign_flip | -6.03 | 0.850 |
| dev_15m | 2015-08 | Persistence | Persistence | Persistence | Persistence | 0.167 | 0.000 | lowF_lowR | -5.32 | 1.539 |
| dev_15m | 2015-09 | Persistence | Persistence | Persistence | Random Forest | 0.000 | 1.458 | lowF_lowR | +2.41 | 2.656 |
| dev_15m | 2015-10 | Persistence | Persistence | Persistence | Random Forest | 0.167 | 6.754 | lowF_highR_unanimous_miss | +17.07 | 3.571 |
| dev_15m | 2015-11 | Persistence | Persistence | Persistence | Persistence | 0.333 | 0.000 | lowF_lowR | +13.92 | 0.452 |
| dev_15m | 2015-12 | Persistence | Persistence | Persistence | Random Forest | 0.000 | 8.577 | lowF_highR_unanimous_miss | +60.64 | 0.425 |
| dev_15m | 2016-01 | Random Forest | Random Forest | Random Forest | Persistence | 0.667 | 7.108 | highF_highR | -20.04 | 0.577 |
| dev_15m | 2016-02 | Persistence | Persistence | Persistence | Persistence | 0.333 | 0.000 | lowF_lowR | -30.80 | 4.230 |
| dev_15m | 2016-03 | Persistence | Persistence | Persistence | Random Forest | 0.000 | 2.114 | lowF_highR_unanimous_miss | -2.52 | 3.813 |
| dev_15m | 2016-04 | Persistence | Persistence | Persistence | Ridge | 0.167 | 3.761 | lowF_highR_unanimous_miss | -7.39 | 4.744 |
| dev_15m | 2016-05 | Persistence | Persistence | Persistence | Random Forest | 0.500 | 4.177 | highF_highR | -11.44 | 2.505 |
| dev_15m | 2016-06 | Random Forest | Random Forest | XGBoost | Ridge | 0.667 | 1.065 | highF_lowR_benign_flip | -14.09 | 0.161 |
| dev_15m | 2016-07 | Ridge | XGBoost | XGBoost | Ridge | 0.667 | 0.000 | highF_lowR_benign_flip | +0.41 | 0.199 |
| dev_15m | 2016-08 | Random Forest | Ridge | XGBoost | XGBoost | 0.833 | 0.320 | highF_lowR_benign_flip | -7.48 | 0.141 |
| locked_6m | 2016-09 | Ridge | XGBoost | XGBoost | Random Forest | 0.667 | 0.282 | highF_lowR_benign_flip | +3.38 | 0.129 |
| locked_6m | 2016-10 | Ridge | Random Forest | Random Forest | Random Forest | 0.667 | 2.503 | highF_highR | +20.12 | 0.039 |
| locked_6m | 2016-11 | XGBoost | XGBoost | XGBoost | XGBoost | 0.667 | 0.000 | highF_lowR_benign_flip | +20.25 | 0.900 |
| locked_6m | 2016-12 | Random Forest | Random Forest | Random Forest | Random Forest | 0.333 | 0.000 | lowF_lowR | +31.22 | 1.986 |
| locked_6m | 2017-01 | Random Forest | Random Forest | Random Forest | XGBoost | 0.333 | 2.060 | lowF_highR_unanimous_miss | +11.05 | 1.746 |
| locked_6m | 2017-02 | XGBoost | XGBoost | Random Forest | Ridge | 0.500 | 0.080 | highF_lowR_benign_flip | -9.20 | 2.189 |

## 2. Top Predictors of Forward Regret $R(t)$ Across `21` Months

| Predictor | Spearman w/ $R$ (`21m`) | Pearson w/ $R$ (`21m`) | Spearman w/ $R$ (`15m` dev) | Spearman w/ $|B-A|$ (`21m`) |
|---|---:|---:|---:|---:|
| `abs_val1_to_fwd_pers_jump_shift` | +0.535 | +0.751 | +0.705 | -0.036 |
| `abs_val_to_fwd_std_shift` | +0.294 | +0.496 | +0.461 | -0.432 |
| `F_mae` | -0.209 | -0.313 | -0.263 | +0.568 |
| `fwd_y_std` | +0.181 | +0.385 | +0.429 | -0.339 |
| `fwd_pers_mae` | +0.170 | +0.385 | +0.458 | -0.259 |
| `abs_val_to_fwd_mean_shift` | -0.145 | +0.176 | +0.018 | -0.206 |
| `fwd_y_mean` | +0.143 | +0.279 | +0.422 | -0.131 |
| `fwd_pct_ge_150` | +0.136 | +0.290 | +0.410 | -0.275 |
| `abs_val_to_fwd_pers_jump_shift` | +0.128 | +0.499 | +0.375 | -0.242 |
| `base_val_top2_gap` | +0.100 | +0.123 | +0.182 | -0.650 |
| `base_val_pers_mae` | +0.088 | +0.097 | +0.285 | -0.447 |
| `val_to_fwd_mean_shift` | +0.058 | +0.174 | +0.213 | +0.081 |
| `val_to_fwd_pers_jump_shift` | -0.026 | +0.318 | +0.110 | +0.125 |
| `val_to_fwd_std_shift` | +0.013 | +0.169 | +0.032 | +0.159 |

## 3. Individual Setup vs. Forward Oracle Alignment

| Period | Setup | Oracle Hit Rate | Mean Fwd MAE | Mean Fwd Regret | Mean Rank Spearman |
|---|---|---:|---:|---:|---:|
| dev_15m | base | 4/15 (26.7%) | 37.872 | 2.528 | +0.253 |
| dev_15m | train18 | 6/15 (40.0%) | 38.394 | 3.051 | +0.280 |
| dev_15m | train24 | 1/15 (6.7%) | 40.030 | 4.687 | +0.173 |
| dev_15m | val1 | 4/15 (26.7%) | 38.980 | 3.636 | -0.120 |
| dev_15m | val2 | 5/15 (33.3%) | 39.072 | 3.728 | +0.320 |
| dev_15m | hist14 | 6/15 (40.0%) | 37.493 | 2.150 | +0.253 |
| dev_15m | hist28 | 5/15 (33.3%) | 37.599 | 2.256 | +0.347 |
| locked_6m | base | 2/6 (33.3%) | 48.736 | 0.821 | +0.533 |
| locked_6m | train18 | 1/6 (16.7%) | 48.801 | 0.887 | +0.500 |
| locked_6m | train24 | 0/6 (0.0%) | 51.281 | 3.367 | +0.233 |
| locked_6m | val1 | 1/6 (16.7%) | 48.768 | 0.854 | +0.167 |
| locked_6m | val2 | 3/6 (50.0%) | 48.174 | 0.259 | +0.567 |
| locked_6m | hist14 | 4/6 (66.7%) | 48.404 | 0.490 | +0.467 |
| locked_6m | hist28 | 2/6 (33.3%) | 48.693 | 0.778 | +0.333 |

## 4. Station-Level Forward MAE (`dev_15m` and `locked_6m`)

| Period | Station | Mean PM2.5 | Pers MAE | Ridge MAE | RF MAE | XGB MAE | MAE Winner | RMSE Winner |
|---|---|---:|---:|---:|---:|---:|---|---|
| dev_15m | Aotizhongxin | 73.5 | 39.94 | 43.79 | 40.58 | 40.96 | Persistence | XGBoost |
| dev_15m | Changping | 58.4 | 31.12 | 36.76 | 31.76 | 32.55 | Persistence | Random Forest |
| dev_15m | Dingling | 57.2 | 33.75 | 38.84 | 34.01 | 35.27 | Persistence | Random Forest |
| dev_15m | Dongsi | 76.9 | 41.82 | 45.42 | 41.80 | 42.58 | Random Forest | Random Forest |
| dev_15m | Guanyuan | 74.2 | 38.35 | 43.17 | 39.93 | 39.86 | Persistence | XGBoost |
| dev_15m | Gucheng | 75.1 | 39.29 | 43.37 | 39.23 | 40.18 | Random Forest | Random Forest |
| dev_15m | Huairou | 60.8 | 33.50 | 38.36 | 35.53 | 35.13 | Persistence | XGBoost |
| dev_15m | Nongzhanguan | 73.9 | 40.95 | 45.26 | 41.36 | 41.98 | Persistence | XGBoost |
| dev_15m | Shunyi | 71.3 | 39.67 | 44.14 | 40.79 | 40.76 | Persistence | XGBoost |
| dev_15m | Tiantan | 72.3 | 38.46 | 42.45 | 38.96 | 39.37 | Persistence | XGBoost |
| dev_15m | Wanliu | 70.1 | 37.74 | 43.49 | 37.64 | 38.18 | Random Forest | XGBoost |
| dev_15m | Wanshouxigong | 74.6 | 39.45 | 43.83 | 40.92 | 41.28 | Persistence | XGBoost |
| locked_6m | Aotizhongxin | 94.4 | 57.47 | 53.10 | 48.62 | 49.19 | Random Forest | Random Forest |
| locked_6m | Changping | 80.5 | 48.43 | 45.51 | 42.98 | 41.40 | XGBoost | XGBoost |
| locked_6m | Dingling | 71.8 | 48.44 | 44.52 | 43.19 | 44.36 | Random Forest | Random Forest |
| locked_6m | Dongsi | 105.5 | 61.42 | 56.37 | 53.46 | 54.81 | Random Forest | Random Forest |
| locked_6m | Guanyuan | 96.7 | 56.50 | 51.39 | 51.03 | 51.26 | Random Forest | Ridge |
| locked_6m | Gucheng | 100.2 | 59.59 | 53.11 | 49.39 | 47.87 | XGBoost | XGBoost |
| locked_6m | Huairou | 75.2 | 48.41 | 45.54 | 43.95 | 42.38 | XGBoost | XGBoost |
| locked_6m | Nongzhanguan | 100.2 | 59.74 | 54.94 | 51.05 | 52.31 | Random Forest | Random Forest |
| locked_6m | Shunyi | 90.5 | 53.91 | 49.15 | 48.09 | 46.80 | XGBoost | Random Forest |
| locked_6m | Tiantan | 96.7 | 56.00 | 52.58 | 49.27 | 49.72 | Random Forest | Random Forest |
| locked_6m | Wanliu | 92.0 | 55.47 | 50.37 | 46.96 | 46.74 | XGBoost | Random Forest |
| locked_6m | Wanshouxigong | 103.8 | 59.34 | 56.08 | 53.64 | 53.79 | Random Forest | Random Forest |

## 5. High-Pollution Event Verification (`all_forward`)

| Period | Threshold | Strategy | Obs Events | POD | FAR | CSI | Freq Bias | Event MAE | Calm MAE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| dev_15m | causal_refit_q90 | Persistence | 467 | 0.580 | 0.418 | 0.409 | 0.998 | 85.26 | 33.44 |
| dev_15m | causal_refit_q90 | Ridge | 467 | 0.304 | 0.355 | 0.261 | 0.471 | 118.19 | 35.35 |
| dev_15m | causal_refit_q90 | Random Forest | 467 | 0.319 | 0.300 | 0.281 | 0.456 | 116.29 | 31.23 |
| dev_15m | causal_refit_q90 | XGBoost | 467 | 0.274 | 0.251 | 0.251 | 0.366 | 122.23 | 31.18 |
| dev_15m | causal_refit_q90 | Rule A | 467 | 0.585 | 0.395 | 0.423 | 0.966 | 84.15 | 33.62 |
| dev_15m | causal_refit_q90 | Rule B | 467 | 0.585 | 0.393 | 0.424 | 0.964 | 84.15 | 34.07 |
| dev_15m | causal_refit_q90 | Rule C | 467 | 0.585 | 0.393 | 0.424 | 0.964 | 84.15 | 33.84 |
| dev_15m | aqi_75 | Persistence | 1776 | 0.591 | 0.409 | 0.419 | 1.000 | 53.09 | 30.50 |
| dev_15m | aqi_75 | Ridge | 1776 | 0.579 | 0.512 | 0.360 | 1.188 | 57.01 | 35.41 |
| dev_15m | aqi_75 | Random Forest | 1776 | 0.533 | 0.479 | 0.358 | 1.021 | 56.71 | 29.71 |
| dev_15m | aqi_75 | XGBoost | 1776 | 0.562 | 0.463 | 0.378 | 1.047 | 57.40 | 30.06 |
| dev_15m | aqi_75 | Rule A | 1776 | 0.572 | 0.426 | 0.402 | 0.996 | 51.79 | 31.24 |
| dev_15m | aqi_75 | Rule B | 1776 | 0.556 | 0.422 | 0.396 | 0.962 | 52.72 | 31.39 |
| dev_15m | aqi_75 | Rule C | 1776 | 0.565 | 0.429 | 0.396 | 0.989 | 51.93 | 31.46 |
| dev_15m | aqi_150 | Persistence | 498 | 0.554 | 0.446 | 0.383 | 1.000 | 84.19 | 33.22 |
| dev_15m | aqi_150 | Ridge | 498 | 0.279 | 0.382 | 0.238 | 0.452 | 114.69 | 35.18 |
| dev_15m | aqi_150 | Random Forest | 498 | 0.307 | 0.370 | 0.260 | 0.488 | 113.43 | 30.98 |
| dev_15m | aqi_150 | XGBoost | 498 | 0.257 | 0.297 | 0.232 | 0.365 | 118.78 | 30.95 |
| dev_15m | aqi_150 | Rule A | 498 | 0.556 | 0.431 | 0.391 | 0.978 | 83.31 | 33.39 |
| dev_15m | aqi_150 | Rule B | 498 | 0.556 | 0.430 | 0.392 | 0.976 | 83.28 | 33.84 |
| dev_15m | aqi_150 | Rule C | 498 | 0.556 | 0.430 | 0.392 | 0.976 | 83.28 | 33.61 |
| locked_6m | causal_refit_q90 | Persistence | 393 | 0.547 | 0.453 | 0.377 | 1.000 | 91.30 | 47.72 |
| locked_6m | causal_refit_q90 | Ridge | 393 | 0.387 | 0.324 | 0.326 | 0.573 | 104.03 | 39.57 |
| locked_6m | causal_refit_q90 | Random Forest | 393 | 0.478 | 0.349 | 0.381 | 0.735 | 90.92 | 39.21 |
| locked_6m | causal_refit_q90 | XGBoost | 393 | 0.445 | 0.373 | 0.352 | 0.710 | 91.37 | 38.99 |
| locked_6m | causal_refit_q90 | Rule A | 393 | 0.461 | 0.363 | 0.365 | 0.723 | 94.09 | 38.87 |
| locked_6m | causal_refit_q90 | Rule B | 393 | 0.501 | 0.350 | 0.395 | 0.771 | 88.71 | 39.79 |
| locked_6m | causal_refit_q90 | Rule C | 393 | 0.486 | 0.353 | 0.384 | 0.751 | 89.46 | 39.77 |
| locked_6m | aqi_75 | Persistence | 957 | 0.649 | 0.351 | 0.480 | 1.000 | 70.47 | 43.72 |
| locked_6m | aqi_75 | Ridge | 957 | 0.697 | 0.387 | 0.484 | 1.137 | 65.20 | 40.27 |
| locked_6m | aqi_75 | Random Forest | 957 | 0.731 | 0.345 | 0.528 | 1.117 | 59.42 | 40.06 |
| locked_6m | aqi_75 | XGBoost | 957 | 0.695 | 0.347 | 0.508 | 1.064 | 60.17 | 39.27 |
| locked_6m | aqi_75 | Rule A | 957 | 0.703 | 0.344 | 0.514 | 1.072 | 61.75 | 38.69 |
| locked_6m | aqi_75 | Rule B | 957 | 0.731 | 0.350 | 0.525 | 1.125 | 58.92 | 40.58 |
| locked_6m | aqi_75 | Rule C | 957 | 0.734 | 0.350 | 0.526 | 1.129 | 59.24 | 40.54 |
| locked_6m | aqi_150 | Persistence | 437 | 0.547 | 0.453 | 0.376 | 1.000 | 88.54 | 47.30 |
| locked_6m | aqi_150 | Ridge | 437 | 0.378 | 0.368 | 0.310 | 0.597 | 99.98 | 38.94 |
| locked_6m | aqi_150 | Random Forest | 437 | 0.499 | 0.351 | 0.393 | 0.769 | 86.61 | 38.98 |
| locked_6m | aqi_150 | XGBoost | 437 | 0.439 | 0.385 | 0.345 | 0.714 | 88.26 | 38.43 |
| locked_6m | aqi_150 | Rule A | 437 | 0.455 | 0.376 | 0.357 | 0.730 | 90.28 | 38.41 |
| locked_6m | aqi_150 | Rule B | 437 | 0.515 | 0.366 | 0.397 | 0.812 | 85.08 | 39.45 |
| locked_6m | aqi_150 | Rule C | 437 | 0.513 | 0.364 | 0.396 | 0.805 | 85.44 | 39.51 |
| combined_21m | causal_refit_q90 | Persistence | 860 | 0.565 | 0.434 | 0.394 | 0.999 | 88.02 | 37.13 |
| combined_21m | causal_refit_q90 | Ridge | 860 | 0.342 | 0.339 | 0.291 | 0.517 | 111.72 | 36.44 |
| combined_21m | causal_refit_q90 | Random Forest | 860 | 0.392 | 0.329 | 0.329 | 0.584 | 104.70 | 33.29 |
| combined_21m | causal_refit_q90 | XGBoost | 860 | 0.352 | 0.327 | 0.301 | 0.523 | 108.13 | 33.20 |
| combined_21m | causal_refit_q90 | Rule A | 860 | 0.528 | 0.382 | 0.398 | 0.855 | 88.69 | 34.98 |
| combined_21m | causal_refit_q90 | Rule B | 860 | 0.547 | 0.376 | 0.411 | 0.876 | 86.23 | 35.55 |
| combined_21m | causal_refit_q90 | Rule C | 860 | 0.540 | 0.377 | 0.407 | 0.866 | 86.58 | 35.37 |
| combined_21m | aqi_75 | Persistence | 2733 | 0.611 | 0.389 | 0.440 | 1.000 | 59.17 | 33.70 |
| combined_21m | aqi_75 | Ridge | 2733 | 0.621 | 0.470 | 0.400 | 1.170 | 59.88 | 36.58 |
| combined_21m | aqi_75 | Random Forest | 2733 | 0.602 | 0.429 | 0.415 | 1.055 | 57.66 | 32.21 |
| combined_21m | aqi_75 | XGBoost | 2733 | 0.608 | 0.422 | 0.421 | 1.053 | 58.37 | 32.29 |
| combined_21m | aqi_75 | Rule A | 2733 | 0.618 | 0.396 | 0.440 | 1.023 | 55.28 | 33.04 |
| combined_21m | aqi_75 | Rule B | 2733 | 0.618 | 0.394 | 0.441 | 1.019 | 54.89 | 33.62 |
| combined_21m | aqi_75 | Rule C | 2733 | 0.624 | 0.399 | 0.441 | 1.038 | 54.49 | 33.65 |
| combined_21m | aqi_150 | Persistence | 935 | 0.551 | 0.449 | 0.380 | 1.000 | 86.22 | 36.81 |
| combined_21m | aqi_150 | Ridge | 935 | 0.325 | 0.374 | 0.272 | 0.520 | 107.81 | 36.14 |
| combined_21m | aqi_150 | Random Forest | 935 | 0.397 | 0.359 | 0.325 | 0.619 | 100.89 | 33.02 |
| combined_21m | aqi_150 | XGBoost | 935 | 0.342 | 0.352 | 0.289 | 0.528 | 104.52 | 32.86 |
| combined_21m | aqi_150 | Rule A | 935 | 0.509 | 0.409 | 0.376 | 0.862 | 86.57 | 34.67 |
| combined_21m | aqi_150 | Rule B | 935 | 0.537 | 0.403 | 0.394 | 0.899 | 84.12 | 35.27 |
| combined_21m | aqi_150 | Rule C | 935 | 0.536 | 0.402 | 0.394 | 0.896 | 84.29 | 35.11 |

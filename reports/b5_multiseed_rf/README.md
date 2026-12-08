# Step B5 — Multi-Seed Random Forest Variance Analysis (`seeds 42..51`, 10 Seeds)

## 1. Variance Decomposition (`Validation 7 Setups` vs. `forward_common`)

| Period | Scope | Total MAE Var | Between-Month Var | Between-Setup Var (Within Month) | Cross-Seed Var (RF Noise) | Seed RMS Std (µg/m³) | Seed Share of Within-Month Var |
|---|---|---:|---:|---:|---:|---:|---:|
| dev_15m | validation_7_setups | 205.440 | 186.425 | 18.891 | 0.1241 | 0.352 | 0.65% |
| dev_15m | forward_common | 305.956 | 305.674 | 0.000 | 0.2817 | 0.531 | 100.00% |
| locked_6m | validation_7_setups | 205.720 | 197.359 | 8.226 | 0.1361 | 0.369 | 1.63% |
| locked_6m | forward_common | 191.062 | 190.745 | 0.000 | 0.3165 | 0.563 | 100.00% |
| combined_21m | validation_7_setups | 205.521 | 189.549 | 15.844 | 0.1275 | 0.357 | 0.80% |
| combined_21m | forward_common | 293.200 | 292.909 | 0.000 | 0.2916 | 0.540 | 100.00% |

## 2. Rule & Hypothesis Stability Across All 10 Seeds (`seed=-1` = 1,000-Tree Bagged RF Ensemble)

| Period | Metric / Quantity | 10-Seed Mean (Single-Seed) | Min..Max Across Seeds | Pairwise Flip Rate | 1,000-Tree Ensemble |
|---|---|---:|---|---:|---:|
| dev_15m | Mean Fragility $F_{\text{MAE}}(t)$ | 0.361 | 0.344 .. 0.378 | - | 0.344 |
| dev_15m | Mean Regret $R_{\text{MAE}}(t)$ | 2.306 | 1.886 .. 2.612 | - | 2.450 |
| dev_15m | Spearman $\rho_S(F, R)$ | -0.244 (med) | -0.440 .. -0.158 | - | -0.253 |
| dev_15m | Rule A Forward MAE | 37.717 (std 0.231) | range 0.599 | 9.2% (3m) | 37.848 |
| dev_15m | Rule B Forward MAE | 37.977 (std 0.246) | range 0.692 | 8.1% (3m) | 38.091 |
| dev_15m | Rule C Forward MAE | 37.945 (std 0.220) | range 0.599 | 5.5% (2m) | 38.058 |
| dev_15m | Fixed RF Forward MAE | 38.579 (std 0.141) | range 0.460 | - | 38.517 (RMSE 50.101) |
| locked_6m | Mean Fragility $F_{\text{MAE}}(t)$ | 0.522 | 0.472 .. 0.556 | - | 0.528 |
| locked_6m | Mean Regret $R_{\text{MAE}}(t)$ | 0.644 | 0.303 .. 1.066 | - | 0.476 |
| locked_6m | Spearman $\rho_S(F, R)$ | +0.086 (med) | -0.135 .. +0.484 | - | +0.000 |
| locked_6m | Rule A Forward MAE | 48.474 (std 0.276) | range 0.751 | 16.7% (2m) | 48.316 |
| locked_6m | Rule B Forward MAE | 48.740 (std 0.331) | range 1.035 | 23.0% (4m) | 48.688 |
| locked_6m | Rule C Forward MAE | 48.735 (std 0.248) | range 0.959 | 6.7% (2m) | 48.688 |
| locked_6m | Fixed RF Forward MAE | 48.497 (std 0.283) | range 1.010 | - | 48.381 (RMSE 64.463) |
| combined_21m | Mean Fragility $F_{\text{MAE}}(t)$ | 0.407 | 0.381 .. 0.429 | - | 0.397 |
| combined_21m | Mean Regret $R_{\text{MAE}}(t)$ | 1.831 | 1.478 .. 2.068 | - | 1.886 |
| combined_21m | Spearman $\rho_S(F, R)$ | -0.214 (med) | -0.380 .. -0.121 | - | -0.289 |
| combined_21m | Rule A Forward MAE | 40.790 (std 0.207) | range 0.626 | 11.3% (5m) | 40.839 |
| combined_21m | Rule B Forward MAE | 41.052 (std 0.224) | range 0.594 | 12.4% (7m) | 41.119 |
| combined_21m | Rule C Forward MAE | 41.028 (std 0.189) | range 0.552 | 5.8% (4m) | 41.095 |
| combined_21m | Fixed RF Forward MAE | 41.413 (std 0.133) | range 0.388 | - | 41.335 (RMSE 54.204) |

## 3. Monthly Winner Agreement Across 10 Seeds (`42..51`)

| Period | Month | Base Gap | F Mean (Min..Max) | A Flips | B Flips | C Flips | Fwd RF Range | A Counts (10 seeds) |
|---|---|---:|---|---:|---:|---:|---:|---|
| dev_15m | 2015-06 | 1.045 | 0.500 (0.500..0.500) | 0% | 0% | 0% | 1.187 | `{"XGBoost": 10}` |
| dev_15m | 2015-07 | 0.650 | 0.583 (0.333..0.667) | 0% | 0% | 0% | 1.837 | `{"Random Forest": 10}` |
| dev_15m | 2015-08 | 1.259 | 0.200 (0.167..0.333) | 0% | 0% | 0% | 1.145 | `{"Persistence": 10}` |
| dev_15m | 2015-09 | 2.583 | 0.000 (0.000..0.000) | 0% | 0% | 0% | 1.224 | `{"Persistence": 10}` |
| dev_15m | 2015-10 | 3.608 | 0.167 (0.167..0.167) | 0% | 0% | 0% | 1.279 | `{"Persistence": 10}` |
| dev_15m | 2015-11 | 0.686 | 0.333 (0.333..0.333) | 0% | 0% | 0% | 3.541 | `{"Persistence": 10}` |
| dev_15m | 2015-12 | 0.812 | 0.000 (0.000..0.000) | 0% | 0% | 0% | 1.087 | `{"Persistence": 10}` |
| dev_15m | 2016-01 | 0.407 | 0.617 (0.500..0.667) | 47% | 47% | 47% | 2.256 | `{"Random Forest": 7, "Persistence": 3}` |
| dev_15m | 2016-02 | 3.885 | 0.333 (0.333..0.333) | 0% | 0% | 0% | 1.691 | `{"Persistence": 10}` |
| dev_15m | 2016-03 | 3.918 | 0.000 (0.000..0.000) | 0% | 0% | 0% | 3.552 | `{"Persistence": 10}` |
| dev_15m | 2016-04 | 4.391 | 0.167 (0.167..0.167) | 0% | 0% | 0% | 1.486 | `{"Persistence": 10}` |
| dev_15m | 2016-05 | 2.528 | 0.500 (0.500..0.500) | 0% | 0% | 0% | 0.524 | `{"Persistence": 10}` |
| dev_15m | 2016-06 | 0.366 | 0.667 (0.667..0.667) | 56% | 56% | 36% | 0.618 | `{"Random Forest": 5, "XGBoost": 5}` |
| dev_15m | 2016-07 | 0.199 | 0.667 (0.667..0.667) | 0% | 0% | 0% | 1.065 | `{"Ridge": 10}` |
| dev_15m | 2016-08 | 0.112 | 0.683 (0.500..1.000) | 36% | 20% | 0% | 0.544 | `{"Random Forest": 2, "XGBoost": 8}` |
| locked_6m | 2016-09 | 0.129 | 0.667 (0.667..0.667) | 0% | 47% | 20% | 1.232 | `{"Ridge": 10}` |
| locked_6m | 2016-10 | 0.146 | 0.533 (0.333..0.667) | 47% | 36% | 0% | 1.516 | `{"Ridge": 3, "Random Forest": 7}` |
| locked_6m | 2016-11 | 0.327 | 0.567 (0.500..0.667) | 53% | 20% | 20% | 1.762 | `{"XGBoost": 6, "Random Forest": 4}` |
| locked_6m | 2016-12 | 1.926 | 0.250 (0.167..0.333) | 0% | 0% | 0% | 2.748 | `{"Random Forest": 10}` |
| locked_6m | 2017-01 | 1.190 | 0.417 (0.333..0.667) | 0% | 0% | 0% | 1.752 | `{"Random Forest": 10}` |
| locked_6m | 2017-02 | 1.394 | 0.700 (0.500..0.833) | 0% | 36% | 0% | 2.564 | `{"XGBoost": 10}` |

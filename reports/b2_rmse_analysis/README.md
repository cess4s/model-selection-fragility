# Step B2 — MAE vs. RMSE Metric Reversal, RMSE-Based Selection & Tail-Error Analysis

Uses the committed `15`-month Stage 8 development outputs (`2015-06`–`2016-08`) and the frozen `6`-month locked test outputs (`2016-09`–`2017-02`).

## 1. Winner & Ranking Disagreement Between MAE and RMSE

- **Development (`15` months):** Top-1 winner differs in **59/105** validation setups (mean rank Spearman `0.474`) and **3/15** forward months (`2015-06`, `2016-01`, `2016-03`; mean rank Spearman `0.680`).
- **Locked Test (`6` months):** Top-1 winner differs in **15/42** validation setups (mean rank Spearman `0.829`) and **3/6** forward months (`2016-12`, `2017-01`, `2017-02`; mean rank Spearman `0.700`).

## 2. Cross-Metric Forward Performance (MAE-Selected vs. RMSE-Selected Rules)

| Period | Strategy | Mean Forward MAE (µg/m³) | Mean Forward RMSE (µg/m³) |
|---|---|---:|---:|
| dev_15m | Rule A (MAE-selected) | 37.872 | 53.079 |
| dev_15m | Rule B (MAE-selected) | 38.281 | 53.398 |
| dev_15m | Rule C (MAE-selected) | 38.073 | 53.133 |
| dev_15m | Rule A (RMSE-selected) | 39.284 | 51.786 |
| dev_15m | Rule B (RMSE-selected) | 39.654 | 52.247 |
| dev_15m | Rule C (RMSE-selected) | 39.290 | 51.897 |
| dev_15m | Fixed Persistence | 37.835 | 54.176 |
| dev_15m | Fixed Ridge | 42.407 | 53.052 |
| dev_15m | Fixed Random Forest | 38.543 | 50.174 |
| dev_15m | Fixed XGBoost | 39.009 | 49.801 |
| dev_15m | Retrospective Oracle | 35.344 | 47.563 |
| locked_6m | Rule A (MAE-selected) | 48.736 | 65.987 |
| locked_6m | Rule B (MAE-selected) | 48.531 | 64.547 |
| locked_6m | Rule C (MAE-selected) | 48.664 | 64.699 |
| locked_6m | Rule A (RMSE-selected) | 48.347 | 65.129 |
| locked_6m | Rule B (RMSE-selected) | 50.138 | 66.308 |
| locked_6m | Rule C (RMSE-selected) | 50.138 | 66.308 |
| locked_6m | Fixed Persistence | 55.393 | 75.725 |
| locked_6m | Fixed Ridge | 51.055 | 67.286 |
| locked_6m | Fixed Random Forest | 48.470 | 64.485 |
| locked_6m | Fixed XGBoost | 48.388 | 65.116 |
| locked_6m | Retrospective Oracle | 47.915 | 63.698 |
| combined_21m | Rule A (MAE-selected) | 40.976 | 56.767 |
| combined_21m | Rule B (MAE-selected) | 41.210 | 56.583 |
| combined_21m | Rule C (MAE-selected) | 41.099 | 56.438 |
| combined_21m | Rule A (RMSE-selected) | 41.874 | 55.598 |
| combined_21m | Rule B (RMSE-selected) | 42.649 | 56.264 |
| combined_21m | Rule C (RMSE-selected) | 42.389 | 56.015 |
| combined_21m | Fixed Persistence | 42.851 | 60.333 |
| combined_21m | Fixed Ridge | 44.878 | 57.119 |
| combined_21m | Fixed Random Forest | 41.379 | 54.263 |
| combined_21m | Fixed XGBoost | 41.689 | 54.177 |
| combined_21m | Retrospective Oracle | 38.935 | 52.173 |

## 3. Key Findings on RMSE-Based Selection (`15m` Dev & `6m` Locked Test)

- **Dev (`15` months) selection shift:** Under MAE, `A_mae` picked Persistence `9/15` months; under RMSE, `A_rmse` picked Persistence only `1/15` months (RF `6`, XGBoost `5`, Ridge `3`).
- **Cross-metric trade-off (`A_rmse - A_mae` in `15m` dev):** Switching from MAE selection to RMSE selection changed 15-month forward RMSE by **`-1.293` µg/m³** (`MBB 95%: [-3.340, +0.447]`) while changing forward MAE by **`+1.412` µg/m³** (`MBB 95%: [+0.112, +3.223]`).
- **Fragility under RMSE (`15m` dev):** Mean $F_{\text{RMSE}}(t) = 0.678$ (vs. $F_{\text{MAE}}(t) = 0.378$); mean $R_{\text{RMSE}}(t) = 4.222$ µg/m³; Spearman $\rho_S(F_{\text{RMSE}}, R_{\text{RMSE}}) = -0.118$ (`MBB 95%: [-0.842, 0.381]`).
- **B vs. A under RMSE (`15m` dev):** Mean $\Delta\text{RMSE}_{B-A} = +0.461$ µg/m³ (`MBB 95%: [-0.096, +1.409]`).

## 4. Tail-Error Decomposition (Why Persistence Wins MAE Yet Loses RMSE in Dev)

| Period | Regime | Model | Pooled MAE | Pooled RMSE | Median |Err| | p95 |Err| | p99 |Err| | Max |Err| | Top 5% Share of Sq. Error |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dev_15m | all_forward | Persistence | 37.92 | 61.87 | 22.33 | 116.10 | 247.83 | 511.42 | 60.7% |
| dev_15m | all_forward | Ridge | 42.50 | 60.07 | 32.09 | 113.94 | 193.85 | 561.88 | 48.5% |
| dev_15m | all_forward | Random Forest | 38.58 | 56.95 | 26.83 | 112.04 | 204.67 | 520.45 | 52.4% |
| dev_15m | all_forward | XGBoost | 39.04 | 56.84 | 29.14 | 108.01 | 190.39 | 537.26 | 53.2% |
| dev_15m | winter_djf | Persistence | 58.08 | 97.38 | 32.56 | 217.90 | 422.71 | 511.42 | 57.2% |
| dev_15m | winter_djf | Ridge | 66.07 | 92.89 | 50.39 | 174.30 | 332.52 | 561.88 | 51.5% |
| dev_15m | winter_djf | Random Forest | 62.63 | 89.87 | 46.41 | 171.44 | 317.09 | 520.45 | 51.6% |
| dev_15m | winter_djf | XGBoost | 63.01 | 90.47 | 47.71 | 166.73 | 356.65 | 537.26 | 54.3% |
| dev_15m | non_winter | Persistence | 32.84 | 49.02 | 21.02 | 97.09 | 170.79 | 324.91 | 49.3% |
| dev_15m | non_winter | Ridge | 36.57 | 48.41 | 28.60 | 97.12 | 150.67 | 296.52 | 38.6% |
| dev_15m | non_winter | Random Forest | 32.52 | 45.01 | 24.54 | 92.42 | 154.40 | 306.86 | 46.0% |
| dev_15m | non_winter | XGBoost | 33.00 | 44.53 | 26.27 | 86.59 | 146.49 | 308.59 | 44.8% |
| locked_6m | all_forward | Persistence | 55.82 | 80.64 | 41.67 | 162.27 | 304.43 | 431.33 | 50.7% |
| locked_6m | all_forward | Ridge | 51.54 | 71.99 | 39.08 | 154.54 | 244.23 | 352.78 | 45.6% |
| locked_6m | all_forward | Random Forest | 48.81 | 69.00 | 33.90 | 140.55 | 263.35 | 322.71 | 46.1% |
| locked_6m | all_forward | XGBoost | 48.72 | 69.60 | 33.41 | 142.59 | 271.85 | 348.06 | 49.4% |
| locked_6m | winter_djf | Persistence | 67.74 | 98.31 | 48.17 | 244.40 | 325.22 | 431.33 | 47.5% |
| locked_6m | winter_djf | Ridge | 63.85 | 87.69 | 46.83 | 190.93 | 296.55 | 352.78 | 41.8% |
| locked_6m | winter_djf | Random Forest | 60.91 | 84.72 | 46.59 | 178.21 | 293.18 | 322.71 | 43.0% |
| locked_6m | winter_djf | XGBoost | 60.31 | 85.13 | 42.51 | 187.49 | 292.96 | 348.06 | 46.0% |
| locked_6m | non_winter | Persistence | 43.81 | 57.57 | 36.33 | 114.19 | 148.57 | 275.67 | 34.6% |
| locked_6m | non_winter | Ridge | 39.15 | 51.55 | 30.87 | 97.90 | 159.33 | 221.57 | 35.9% |
| locked_6m | non_winter | Random Forest | 36.63 | 48.24 | 27.55 | 92.92 | 156.39 | 208.98 | 37.3% |
| locked_6m | non_winter | XGBoost | 37.04 | 49.24 | 28.88 | 96.98 | 158.51 | 236.61 | 41.1% |

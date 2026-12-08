# Step B4 — Ridge Pathology (`hist28` & Negative Predictions) and Forward Refit Length Ablation

- Exact baseline checks: Ridge reproduction `max_abs_diff = 5.684e-14`; `12m` refit reproduction across 84 runs `max_abs_diff = 5.684e-14`.

## 1. Committed Ridge Negative Predictions & Zero-Clipping by Setup

| Period | Setup | Negative % | Min Pred | Mean MAE (Raw) | Mean MAE (Clip>=0) | Mean RMSE (Raw) | Mean RMSE (Clip>=0) |
|---|---|---:|---:|---:|---:|---:|---:|
| dev_15m | base | 1.28% | -111.12 | 43.567 | 43.149 | 56.578 | 56.274 |
| dev_15m | train18 | 1.30% | -90.28 | 41.581 | 41.220 | 54.740 | 54.527 |
| dev_15m | train24 | 0.80% | -79.00 | 41.484 | 41.277 | 54.022 | 53.919 |
| dev_15m | val1 | 1.17% | -111.12 | 42.792 | 42.373 | 53.502 | 53.278 |
| dev_15m | val2 | 1.24% | -111.12 | 43.132 | 42.726 | 55.176 | 54.905 |
| dev_15m | hist14 | 1.79% | -106.74 | 45.120 | 44.636 | 58.565 | 58.137 |
| dev_15m | hist28 | 2.43% | -116.22 | 48.024 | 47.386 | 61.808 | 61.104 |
| dev_15m | forward_common | 1.13% | -111.12 | 42.407 | 41.988 | 53.052 | 52.828 |
| locked_6m | base | 1.21% | -63.48 | 39.153 | 38.966 | 51.562 | 51.447 |
| locked_6m | train18 | 1.24% | -38.99 | 38.471 | 38.314 | 50.659 | 50.549 |
| locked_6m | train24 | 0.20% | -71.68 | 37.568 | 37.532 | 48.996 | 48.960 |
| locked_6m | val1 | 1.43% | -74.59 | 46.786 | 46.302 | 61.495 | 61.249 |
| locked_6m | val2 | 0.83% | -61.08 | 42.875 | 42.658 | 56.031 | 55.917 |
| locked_6m | hist14 | 1.67% | -63.79 | 41.306 | 41.084 | 53.363 | 53.212 |
| locked_6m | hist28 | 2.05% | -40.95 | 45.631 | 45.430 | 57.418 | 57.227 |
| locked_6m | forward_common | 1.70% | -74.59 | 51.055 | 50.546 | 67.286 | 67.023 |
| combined_21m | base | 1.26% | -111.12 | 42.306 | 41.954 | 55.145 | 54.895 |
| combined_21m | train18 | 1.28% | -90.28 | 40.693 | 40.390 | 53.574 | 53.390 |
| combined_21m | train24 | 0.63% | -79.00 | 40.365 | 40.207 | 52.586 | 52.502 |
| combined_21m | val1 | 1.24% | -111.12 | 43.934 | 43.496 | 55.786 | 55.555 |
| combined_21m | val2 | 1.12% | -111.12 | 43.059 | 42.707 | 55.420 | 55.194 |
| combined_21m | hist14 | 1.76% | -106.74 | 44.030 | 43.621 | 57.079 | 56.730 |
| combined_21m | hist28 | 2.32% | -116.22 | 47.340 | 46.827 | 60.554 | 59.996 |
| combined_21m | forward_common | 1.29% | -111.12 | 44.878 | 44.433 | 57.119 | 56.884 |

- Validation zero-clipping selection flips (`any_rule_changed`): `dev_15m` = **0/15**, `locked_6m` = **1/6**.

## 2. Design-Matrix Conditioning Across History Windows (`Ridge_raw_a1`)

| Period | Setup | History Days | Mean Cond Num | Max Cond Num | Mean ||coef||_2 | Mean sum|lag_coef| |
|---|---|---:|---:|---:|---:|---:|
| dev_15m | base_val | 7 | 42565420689305313280.0 | 516387308433816420352.0 | 94.70 | 80.03 |
| dev_15m | forward_common | 7 | 48823564329778282496.0 | 516387308433816420352.0 | 99.11 | 79.16 |
| dev_15m | hist14_val | 14 | 3033419996454559232.0 | 10174757149641000960.0 | 107.40 | 102.09 |
| dev_15m | hist28_val | 28 | 2567302574838277120.0 | 8584237677486022656.0 | 119.20 | 145.07 |
| locked_6m | base_val | 7 | 17031172673053739008.0 | 83581520412167340032.0 | 132.25 | 82.17 |
| locked_6m | forward_common | 7 | 2241485018371747840.0 | 6038794727919747072.0 | 121.08 | 76.42 |
| locked_6m | hist14_val | 14 | 19230040792126558208.0 | 103703162959016574976.0 | 159.78 | 107.06 |
| locked_6m | hist28_val | 28 | 4611409635703483904.0 | 9779989152259207168.0 | 189.58 | 175.59 |

## 3. Causal Ridge Variants (`dev_15m`, `locked_6m`, `combined_21m`)

| Period | Setup | Variant | Mean MAE | Mean RMSE | Mean Bias | Min Raw Pred | AQI>=150 POD |
|---|---|---|---:|---:|---:|---:|---:|
| dev_15m | forward_common | Ridge_raw_a1 | 42.407 | 53.052 | +1.94 | -111.12 | 0.279 |
| dev_15m | forward_common | Ridge_clip0_a1 | 41.988 | 52.828 | +2.36 | -111.12 | 0.279 |
| dev_15m | forward_common | Ridge_clip0_a100 | 40.911 | 51.365 | +2.76 | -88.42 | 0.309 |
| dev_15m | forward_common | Ridge_clip0_a1000 | 40.738 | 50.628 | +2.24 | -14.06 | 0.231 |
| dev_15m | forward_common | Ridge_log1p_a1 | 40.578 | 53.494 | -11.30 | 1.73 | 0.169 |
| dev_15m | forward_common | Ridge_log1p_a100 | 39.702 | 52.825 | -11.00 | 3.05 | 0.195 |
| dev_15m | forward_common | Ridge_log1p_a100_smear | 41.473 | 54.206 | +4.91 | 3.05 | 0.323 |
| dev_15m | base_val | Ridge_raw_a1 | 43.567 | 56.578 | +3.33 | -111.12 | - |
| dev_15m | base_val | Ridge_clip0_a1 | 43.149 | 56.274 | +3.75 | -111.12 | - |
| dev_15m | base_val | Ridge_clip0_a100 | 41.941 | 54.641 | +4.28 | -88.42 | - |
| dev_15m | base_val | Ridge_clip0_a1000 | 41.575 | 53.592 | +3.73 | -19.59 | - |
| dev_15m | base_val | Ridge_log1p_a1 | 41.330 | 57.277 | -10.04 | 1.71 | - |
| dev_15m | base_val | Ridge_log1p_a100 | 40.276 | 56.410 | -9.78 | 3.03 | - |
| dev_15m | base_val | Ridge_log1p_a100_smear | 42.638 | 58.374 | +6.08 | 3.03 | - |
| dev_15m | hist28_val | Ridge_raw_a1 | 48.024 | 61.808 | +5.90 | -116.22 | - |
| dev_15m | hist28_val | Ridge_clip0_a1 | 47.386 | 61.104 | +6.54 | -116.22 | - |
| dev_15m | hist28_val | Ridge_clip0_a100 | 44.687 | 57.775 | +5.93 | -81.10 | - |
| dev_15m | hist28_val | Ridge_clip0_a1000 | 42.995 | 55.497 | +4.34 | -6.90 | - |
| dev_15m | hist28_val | Ridge_log1p_a1 | 45.151 | 62.139 | -2.41 | 2.56 | - |
| dev_15m | hist28_val | Ridge_log1p_a100 | 42.839 | 60.249 | -5.61 | 4.70 | - |
| dev_15m | hist28_val | Ridge_log1p_a100_smear | 45.952 | 64.684 | +10.48 | 4.70 | - |
| locked_6m | forward_common | Ridge_raw_a1 | 51.055 | 67.286 | -8.28 | -74.59 | 0.378 |
| locked_6m | forward_common | Ridge_clip0_a1 | 50.546 | 67.023 | -7.77 | -74.59 | 0.378 |
| locked_6m | forward_common | Ridge_clip0_a100 | 50.078 | 66.062 | -5.50 | -59.17 | 0.362 |
| locked_6m | forward_common | Ridge_clip0_a1000 | 51.931 | 66.746 | -4.16 | 2.82 | 0.231 |
| locked_6m | forward_common | Ridge_log1p_a1 | 51.712 | 75.937 | -23.80 | 7.15 | 0.272 |
| locked_6m | forward_common | Ridge_log1p_a100 | 52.205 | 75.772 | -25.34 | 8.61 | 0.229 |
| locked_6m | forward_common | Ridge_log1p_a100_smear | 51.690 | 75.658 | -7.28 | 8.61 | 0.348 |
| locked_6m | base_val | Ridge_raw_a1 | 39.153 | 51.562 | -5.67 | -63.48 | - |
| locked_6m | base_val | Ridge_clip0_a1 | 38.966 | 51.447 | -5.48 | -63.48 | - |
| locked_6m | base_val | Ridge_clip0_a100 | 38.065 | 50.287 | -3.91 | -34.53 | - |
| locked_6m | base_val | Ridge_clip0_a1000 | 39.248 | 50.553 | -4.05 | 10.07 | - |
| locked_6m | base_val | Ridge_log1p_a1 | 40.187 | 58.415 | -18.75 | 9.37 | - |
| locked_6m | base_val | Ridge_log1p_a100 | 40.142 | 57.659 | -20.65 | 12.00 | - |
| locked_6m | base_val | Ridge_log1p_a100_smear | 39.452 | 56.702 | -3.70 | 12.00 | - |
| locked_6m | hist28_val | Ridge_raw_a1 | 45.631 | 57.418 | +6.02 | -40.95 | - |
| locked_6m | hist28_val | Ridge_clip0_a1 | 45.430 | 57.227 | +6.22 | -40.95 | - |
| locked_6m | hist28_val | Ridge_clip0_a100 | 40.563 | 51.472 | +2.39 | -10.93 | - |
| locked_6m | hist28_val | Ridge_clip0_a1000 | 40.810 | 51.451 | -1.22 | 5.72 | - |
| locked_6m | hist28_val | Ridge_log1p_a1 | 46.420 | 72.650 | -5.99 | 8.30 | - |
| locked_6m | hist28_val | Ridge_log1p_a100 | 41.820 | 61.102 | -16.80 | 13.89 | - |
| locked_6m | hist28_val | Ridge_log1p_a100_smear | 42.691 | 62.443 | +0.15 | 13.89 | - |
| combined_21m | forward_common | Ridge_raw_a1 | 44.878 | 57.119 | -0.98 | -111.12 | 0.325 |
| combined_21m | forward_common | Ridge_clip0_a1 | 44.433 | 56.884 | -0.53 | -111.12 | 0.325 |
| combined_21m | forward_common | Ridge_clip0_a100 | 43.530 | 55.564 | +0.40 | -88.42 | 0.334 |
| combined_21m | forward_common | Ridge_clip0_a1000 | 43.936 | 55.233 | +0.41 | -14.06 | 0.231 |
| combined_21m | forward_common | Ridge_log1p_a1 | 43.759 | 59.907 | -14.87 | 1.73 | 0.217 |
| combined_21m | forward_common | Ridge_log1p_a100 | 43.275 | 59.381 | -15.10 | 3.05 | 0.211 |
| combined_21m | forward_common | Ridge_log1p_a100_smear | 44.392 | 60.335 | +1.43 | 3.05 | 0.335 |
| combined_21m | base_val | Ridge_raw_a1 | 42.306 | 55.145 | +0.76 | -111.12 | - |
| combined_21m | base_val | Ridge_clip0_a1 | 41.954 | 54.895 | +1.11 | -111.12 | - |
| combined_21m | base_val | Ridge_clip0_a100 | 40.834 | 53.397 | +1.94 | -88.42 | - |
| combined_21m | base_val | Ridge_clip0_a1000 | 40.910 | 52.724 | +1.51 | -19.59 | - |
| combined_21m | base_val | Ridge_log1p_a1 | 41.004 | 57.602 | -12.53 | 1.71 | - |
| combined_21m | base_val | Ridge_log1p_a100 | 40.238 | 56.767 | -12.89 | 3.03 | - |
| combined_21m | base_val | Ridge_log1p_a100_smear | 41.728 | 57.897 | +3.28 | 3.03 | - |
| combined_21m | hist28_val | Ridge_raw_a1 | 47.340 | 60.554 | +5.94 | -116.22 | - |
| combined_21m | hist28_val | Ridge_clip0_a1 | 46.827 | 59.996 | +6.45 | -116.22 | - |
| combined_21m | hist28_val | Ridge_clip0_a100 | 43.508 | 55.974 | +4.92 | -81.10 | - |
| combined_21m | hist28_val | Ridge_clip0_a1000 | 42.371 | 54.341 | +2.75 | -6.90 | - |
| combined_21m | hist28_val | Ridge_log1p_a1 | 45.514 | 65.142 | -3.44 | 2.56 | - |
| combined_21m | hist28_val | Ridge_log1p_a100 | 42.548 | 60.492 | -8.80 | 4.70 | - |
| combined_21m | hist28_val | Ridge_log1p_a100_smear | 45.020 | 64.043 | +7.53 | 4.70 | - |

## 4. `forward_common` Refit-Window Length Ablation (`6m`, `12m`, `18m`, `24m`)

| Period | Refit (m) | Strategy | Mean Fwd MAE | ΔMAE vs 12m | Mean Fwd RMSE | ΔRMSE vs 12m |
|---|---:|---|---:|---:|---:|---:|
| dev_15m | 6 | Persistence | 37.835 | +0.000 | 54.176 | +0.000 |
| dev_15m | 6 | Ridge | 57.669 | +15.262 | 70.661 | +17.609 |
| dev_15m | 6 | Random Forest | 41.454 | +2.911 | 54.635 | +4.461 |
| dev_15m | 6 | XGBoost | 43.101 | +4.091 | 55.321 | +5.520 |
| dev_15m | 6 | Rule A | 41.758 | +3.886 | 57.789 | +4.711 |
| dev_15m | 6 | Rule B | 41.996 | +3.715 | 57.615 | +4.218 |
| dev_15m | 6 | Rule C | 40.278 | +2.205 | 55.754 | +2.621 |
| dev_15m | 12 | Persistence | 37.835 | +0.000 | 54.176 | +0.000 |
| dev_15m | 12 | Ridge | 42.407 | +0.000 | 53.052 | -0.000 |
| dev_15m | 12 | Random Forest | 38.543 | +0.000 | 50.174 | +0.000 |
| dev_15m | 12 | XGBoost | 39.009 | -0.000 | 49.801 | +0.000 |
| dev_15m | 12 | Rule A | 37.872 | +0.000 | 53.079 | +0.000 |
| dev_15m | 12 | Rule B | 38.281 | -0.000 | 53.398 | +0.000 |
| dev_15m | 12 | Rule C | 38.073 | -0.000 | 53.133 | +0.000 |
| dev_15m | 18 | Persistence | 37.835 | +0.000 | 54.176 | +0.000 |
| dev_15m | 18 | Ridge | 40.571 | -1.835 | 51.114 | -1.938 |
| dev_15m | 18 | Random Forest | 36.783 | -1.760 | 48.129 | -2.045 |
| dev_15m | 18 | XGBoost | 37.741 | -1.268 | 48.602 | -1.199 |
| dev_15m | 18 | Rule A | 37.427 | -0.445 | 52.559 | -0.520 |
| dev_15m | 18 | Rule B | 37.816 | -0.465 | 52.952 | -0.446 |
| dev_15m | 18 | Rule C | 37.723 | -0.350 | 52.922 | -0.211 |
| dev_15m | 24 | Persistence | 37.835 | +0.000 | 54.176 | +0.000 |
| dev_15m | 24 | Ridge | 40.458 | -1.949 | 50.574 | -2.478 |
| dev_15m | 24 | Random Forest | 37.266 | -1.277 | 48.294 | -1.880 |
| dev_15m | 24 | XGBoost | 37.413 | -1.596 | 47.572 | -2.229 |
| dev_15m | 24 | Rule A | 37.413 | -0.459 | 52.588 | -0.491 |
| dev_15m | 24 | Rule B | 37.556 | -0.725 | 52.697 | -0.701 |
| dev_15m | 24 | Rule C | 37.468 | -0.605 | 52.690 | -0.443 |
| locked_6m | 6 | Persistence | 55.393 | -0.000 | 75.725 | +0.000 |
| locked_6m | 6 | Ridge | 58.956 | +7.901 | 74.849 | +7.563 |
| locked_6m | 6 | Random Forest | 54.158 | +5.688 | 70.357 | +5.872 |
| locked_6m | 6 | XGBoost | 54.488 | +6.100 | 71.212 | +6.096 |
| locked_6m | 6 | Rule A | 55.908 | +7.172 | 72.024 | +6.037 |
| locked_6m | 6 | Rule B | 55.157 | +6.625 | 71.659 | +7.112 |
| locked_6m | 6 | Rule C | 53.994 | +5.330 | 70.252 | +5.553 |
| locked_6m | 12 | Persistence | 55.393 | -0.000 | 75.725 | +0.000 |
| locked_6m | 12 | Ridge | 51.055 | +0.000 | 67.286 | +0.000 |
| locked_6m | 12 | Random Forest | 48.470 | +0.000 | 64.485 | +0.000 |
| locked_6m | 12 | XGBoost | 48.388 | +0.000 | 65.116 | +0.000 |
| locked_6m | 12 | Rule A | 48.736 | +0.000 | 65.987 | +0.000 |
| locked_6m | 12 | Rule B | 48.531 | +0.000 | 64.547 | -0.000 |
| locked_6m | 12 | Rule C | 48.664 | +0.000 | 64.699 | +0.000 |
| locked_6m | 18 | Persistence | 55.393 | -0.000 | 75.725 | +0.000 |
| locked_6m | 18 | Ridge | 50.217 | -0.838 | 66.500 | -0.787 |
| locked_6m | 18 | Random Forest | 49.173 | +0.703 | 65.451 | +0.966 |
| locked_6m | 18 | XGBoost | 48.578 | +0.190 | 65.121 | +0.005 |
| locked_6m | 18 | Rule A | 49.911 | +1.175 | 67.307 | +1.320 |
| locked_6m | 18 | Rule B | 49.554 | +1.023 | 65.645 | +1.099 |
| locked_6m | 18 | Rule C | 49.977 | +1.313 | 66.528 | +1.829 |
| locked_6m | 24 | Persistence | 55.393 | -0.000 | 75.725 | +0.000 |
| locked_6m | 24 | Ridge | 49.189 | -1.866 | 64.548 | -2.738 |
| locked_6m | 24 | Random Forest | 50.161 | +1.691 | 68.015 | +3.530 |
| locked_6m | 24 | XGBoost | 49.497 | +1.109 | 64.680 | -0.436 |
| locked_6m | 24 | Rule A | 50.383 | +1.648 | 66.375 | +0.388 |
| locked_6m | 24 | Rule B | 51.224 | +2.693 | 67.990 | +3.443 |
| locked_6m | 24 | Rule C | 50.905 | +2.241 | 67.913 | +3.213 |
| combined_21m | 6 | Persistence | 42.851 | +0.000 | 60.333 | -0.000 |
| combined_21m | 6 | Ridge | 58.036 | +13.159 | 71.858 | +14.739 |
| combined_21m | 6 | Random Forest | 45.084 | +3.705 | 59.127 | +4.864 |
| combined_21m | 6 | XGBoost | 46.354 | +4.665 | 59.861 | +5.685 |
| combined_21m | 6 | Rule A | 45.801 | +4.825 | 61.856 | +5.090 |
| combined_21m | 6 | Rule B | 45.756 | +4.546 | 61.628 | +5.045 |
| combined_21m | 6 | Rule C | 44.197 | +3.098 | 59.897 | +3.459 |
| combined_21m | 12 | Persistence | 42.851 | +0.000 | 60.333 | -0.000 |
| combined_21m | 12 | Ridge | 44.878 | +0.000 | 57.119 | +0.000 |
| combined_21m | 12 | Random Forest | 41.379 | -0.000 | 54.263 | +0.000 |
| combined_21m | 12 | XGBoost | 41.689 | -0.000 | 54.177 | +0.000 |
| combined_21m | 12 | Rule A | 40.976 | +0.000 | 56.767 | +0.000 |
| combined_21m | 12 | Rule B | 41.210 | +0.000 | 56.583 | +0.000 |
| combined_21m | 12 | Rule C | 41.099 | +0.000 | 56.438 | +0.000 |
| combined_21m | 18 | Persistence | 42.851 | +0.000 | 60.333 | -0.000 |
| combined_21m | 18 | Ridge | 43.327 | -1.550 | 55.510 | -1.609 |
| combined_21m | 18 | Random Forest | 40.323 | -1.056 | 53.078 | -1.185 |
| combined_21m | 18 | XGBoost | 40.838 | -0.851 | 53.322 | -0.855 |
| combined_21m | 18 | Rule A | 40.994 | +0.018 | 56.773 | +0.006 |
| combined_21m | 18 | Rule B | 41.170 | -0.040 | 56.578 | -0.005 |
| combined_21m | 18 | Rule C | 41.224 | +0.125 | 56.809 | +0.372 |
| combined_21m | 24 | Persistence | 42.851 | +0.000 | 60.333 | -0.000 |
| combined_21m | 24 | Ridge | 42.952 | -1.925 | 54.566 | -2.553 |
| combined_21m | 24 | Random Forest | 40.950 | -0.429 | 53.929 | -0.334 |
| combined_21m | 24 | XGBoost | 40.866 | -0.823 | 52.460 | -1.717 |
| combined_21m | 24 | Rule A | 41.119 | +0.143 | 56.527 | -0.240 |
| combined_21m | 24 | Rule B | 41.461 | +0.252 | 57.066 | +0.483 |
| combined_21m | 24 | Rule C | 41.307 | +0.208 | 57.039 | +0.601 |

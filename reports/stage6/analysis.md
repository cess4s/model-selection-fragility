# Stage 6 pilot: retrospective coverage and sensitivity analysis

## Methods

This analysis reuses the fixed June, September, and December 2015 Stage 6 predictions and fits no models. The verified local `data/raw/beijing.zip` hourly archive supplies valid PM2.5 observation counts on each target date. These counts are joined to predictions on `(station, target_date)`. The raw archive validates each forward `y_true` against the target-day PM2.5 mean. For each hour threshold (18, 21, 24), models are evaluated on the same target keys within each month. MAE is computed per station and averaged equally across stations. Coverage denominators use calendar days in the recorded forward split multiplied by the expected station count, which is checked against the raw archive.

For high-event verification, each month has one cutoff equal to the pooled station-day 90th percentile of valid raw PM2.5 means in its recorded refit target-date interval. The refit sample uses the existing 18-hour target rule and linear quantile interpolation. We apply the fixed monthly cutoff inclusively to both observed `y_true` and forecast `y_pred`. Forward values do not contribute to cutoff selection. Event counts and rates pool station-days. POD is hits divided by hits plus misses. FAR is false alarms divided by hits plus false alarms. These contingency-table definitions follow the [ECMWF forecast verification guide](https://confluence.ecmwf.int/pages/viewpage.action?pageId=333775635). Signed bias is the mean `y_pred - y_true` over observed high-event station-days.

For leave-one-calendar-block-out sensitivity, we remove all stations jointly for consecutive seven-day target-date blocks starting on the first of each forward month. The final block ends at the recorded exclusive split boundary and is marked when shorter than seven days. We recompute station-macro MAE and pooled event detection on retained ≥18-hour predictions. Each block uses the same fixed monthly refit q90 cutoff as the full-month event analysis.

The validation-selected model comes from the original Stage 6 validation metrics at the configured 18-hour rule. Its forward differences from Persistence and from the best model observed in that same forward month use paired station/target keys and common targets. The forward best is retrospective. Ridge clipping is a post hoc sensitivity calculation. Original predictions are preserved.

## Results

The computed tables are in [analysis_coverage.csv](analysis_coverage.csv), [analysis_forward_scores.csv](analysis_forward_scores.csv), [analysis_comparisons.csv](analysis_comparisons.csv), and [analysis_ridge_clipping.csv](analysis_ridge_clipping.csv). High-event results are in [analysis_high_events.csv](analysis_high_events.csv), and [analysis_block_sensitivity.csv](analysis_block_sensitivity.csv).

### Forward sample coverage

| Month | Valid-hour rule | Valid target station-days / potential | Coverage | Stations |
|---|---:|---:|---:|---:|
| 2015-06 | ≥18 | 353/360 | 98.1% | 12/12 |
| 2015-06 | ≥21 | 344/360 | 95.6% | 12/12 |
| 2015-06 | ≥24 | 302/360 | 83.9% | 12/12 |
| 2015-09 | ≥18 | 355/360 | 98.6% | 12/12 |
| 2015-09 | ≥21 | 346/360 | 96.1% | 12/12 |
| 2015-09 | ≥24 | 281/360 | 78.1% | 12/12 |
| 2015-12 | ≥18 | 369/372 | 99.2% | 12/12 |
| 2015-12 | ≥21 | 362/372 | 97.3% | 12/12 |
| 2015-12 | ≥24 | 310/372 | 83.3% | 12/12 |

### Forward model scores

| Month | Hours | Model | Station-macro MAE (µg/m³) | Station-days | Stations |
|---|---:|---|---:|---:|---:|
| 2015-06 | ≥18 | Persistence | 31.902 | 353 | 12 |
| 2015-06 | ≥18 | Random Forest | 32.852 | 353 | 12 |
| 2015-06 | ≥18 | Ridge | 31.798 | 353 | 12 |
| 2015-06 | ≥18 | XGBoost | 32.529 | 353 | 12 |
| 2015-06 | ≥21 | Persistence | 31.794 | 344 | 12 |
| 2015-06 | ≥21 | Random Forest | 33.043 | 344 | 12 |
| 2015-06 | ≥21 | Ridge | 31.669 | 344 | 12 |
| 2015-06 | ≥21 | XGBoost | 32.752 | 344 | 12 |
| 2015-06 | ≥24 | Persistence | 31.634 | 302 | 12 |
| 2015-06 | ≥24 | Random Forest | 33.766 | 302 | 12 |
| 2015-06 | ≥24 | Ridge | 32.008 | 302 | 12 |
| 2015-06 | ≥24 | XGBoost | 33.558 | 302 | 12 |
| 2015-09 | ≥18 | Persistence | 28.571 | 355 | 12 |
| 2015-09 | ≥18 | Random Forest | 27.118 | 355 | 12 |
| 2015-09 | ≥18 | Ridge | 35.921 | 355 | 12 |
| 2015-09 | ≥18 | XGBoost | 31.781 | 355 | 12 |
| 2015-09 | ≥21 | Persistence | 28.426 | 346 | 12 |
| 2015-09 | ≥21 | Random Forest | 26.815 | 346 | 12 |
| 2015-09 | ≥21 | Ridge | 35.825 | 346 | 12 |
| 2015-09 | ≥21 | XGBoost | 31.496 | 346 | 12 |
| 2015-09 | ≥24 | Persistence | 28.753 | 281 | 12 |
| 2015-09 | ≥24 | Random Forest | 25.861 | 281 | 12 |
| 2015-09 | ≥24 | Ridge | 34.270 | 281 | 12 |
| 2015-09 | ≥24 | XGBoost | 30.248 | 281 | 12 |
| 2015-12 | ≥18 | Persistence | 99.054 | 369 | 12 |
| 2015-12 | ≥18 | Random Forest | 90.458 | 369 | 12 |
| 2015-12 | ≥18 | Ridge | 99.533 | 369 | 12 |
| 2015-12 | ≥18 | XGBoost | 90.986 | 369 | 12 |
| 2015-12 | ≥21 | Persistence | 95.467 | 362 | 12 |
| 2015-12 | ≥21 | Random Forest | 90.376 | 362 | 12 |
| 2015-12 | ≥21 | Ridge | 98.812 | 362 | 12 |
| 2015-12 | ≥21 | XGBoost | 91.574 | 362 | 12 |
| 2015-12 | ≥24 | Persistence | 88.683 | 310 | 12 |
| 2015-12 | ≥24 | Random Forest | 91.302 | 310 | 12 |
| 2015-12 | ≥24 | Ridge | 96.818 | 310 | 12 |
| 2015-12 | ≥24 | XGBoost | 93.850 | 310 | 12 |

### Selection, retrospective best, and Ridge clipping

| Month | Hours | Validation pick | Pick − Persistence | Pick − forward best (retrospective) |
|---|---:|---|---:|---:|
| 2015-06 | ≥18 | XGBoost | +0.627 | +0.731 (Ridge) |
| 2015-06 | ≥21 | XGBoost | +0.957 | +1.082 (Ridge) |
| 2015-06 | ≥24 | XGBoost | +1.924 | +1.924 (Persistence) |
| 2015-09 | ≥18 | Persistence | +0.000 | +1.453 (Random Forest) |
| 2015-09 | ≥21 | Persistence | +0.000 | +1.611 (Random Forest) |
| 2015-09 | ≥24 | Persistence | +0.000 | +2.892 (Random Forest) |
| 2015-12 | ≥18 | Persistence | +0.000 | +8.596 (Random Forest) |
| 2015-12 | ≥21 | Persistence | +0.000 | +5.091 (Random Forest) |
| 2015-12 | ≥24 | Persistence | +0.000 | +0.000 (Persistence) |

| Month | Negative Ridge predictions | Raw MAE | Zero-clipped MAE (post hoc) |
|---|---:|---:|---:|
| 2015-06 | 0/353 | 31.798 | 31.798 |
| 2015-09 | 1/355 | 35.921 | 35.905 |
| 2015-12 | 55/369 | 99.533 | 93.460 |

### High-PM2.5 event verification

Counts and rates below pool station-days. The existing macro-MAE gives stations equal weight. Observed and forecast events use the same monthly refit cutoff.

| Month | Model | Refit Q90 (µg/m³) | Refit station-days | Observed / forecast events | Hits / misses / false alarms / correct negatives | POD | FAR | Bias on observed events (µg/m³) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2015-06 | Persistence | 158.158 | 4273 | 10 / 10 | 0 / 10 / 10 / 333 | 0.000 | 1.000 | -95.400 |
| 2015-06 | Random Forest | 158.158 | 4273 | 10 / 2 | 0 / 10 / 2 / 341 | 0.000 | 1.000 | -102.981 |
| 2015-06 | Ridge | 158.158 | 4273 | 10 / 0 | 0 / 10 / 0 / 343 | 0.000 | undefined | -115.159 |
| 2015-06 | XGBoost | 158.158 | 4273 | 10 / 3 | 0 / 10 / 3 / 340 | 0.000 | 1.000 | -105.867 |
| 2015-09 | Persistence | 150.700 | 4287 | 7 / 7 | 0 / 7 / 7 / 341 | 0.000 | 1.000 | -27.534 |
| 2015-09 | Random Forest | 150.700 | 4287 | 7 / 0 | 0 / 7 / 0 / 348 | 0.000 | undefined | -67.297 |
| 2015-09 | Ridge | 150.700 | 4287 | 7 / 0 | 0 / 7 / 0 / 348 | 0.000 | undefined | -58.836 |
| 2015-09 | XGBoost | 150.700 | 4287 | 7 / 0 | 0 / 7 / 0 / 348 | 0.000 | undefined | -63.992 |
| 2015-12 | Persistence | 148.796 | 4283 | 157 / 168 | 101 / 56 / 67 / 145 | 0.643 | 0.399 | -63.205 |
| 2015-12 | Random Forest | 148.796 | 4283 | 157 / 92 | 59 / 98 / 33 / 179 | 0.376 | 0.359 | -143.778 |
| 2015-12 | Ridge | 148.796 | 4283 | 157 / 66 | 44 / 113 / 22 / 190 | 0.280 | 0.333 | -151.050 |
| 2015-12 | XGBoost | 148.796 | 4283 | 157 / 45 | 34 / 123 / 11 / 201 | 0.217 | 0.244 | -158.268 |

### Full-month baseline and block sensitivity

The full-month baseline below uses ≥18-hour station-days. Block results remove one interval at a time across all stations and retain the fixed monthly q90 cutoff. The paired MAE difference is model minus Persistence on the same retained station-days.

| Month | Model | Baseline macro-MAE | Baseline minus Persistence | Observed events | Hits | POD |
|---|---|---:|---:|---:|---:|---:|
| 2015-06 | Persistence | 31.902 | +0.000 | 10 | 0 | 0.000 |
| 2015-06 | Random Forest | 32.852 | +0.949 | 10 | 0 | 0.000 |
| 2015-06 | Ridge | 31.798 | -0.104 | 10 | 0 | 0.000 |
| 2015-06 | XGBoost | 32.529 | +0.627 | 10 | 0 | 0.000 |
| 2015-09 | Persistence | 28.571 | +0.000 | 7 | 0 | 0.000 |
| 2015-09 | Random Forest | 27.118 | -1.453 | 7 | 0 | 0.000 |
| 2015-09 | Ridge | 35.921 | +7.350 | 7 | 0 | 0.000 |
| 2015-09 | XGBoost | 31.781 | +3.210 | 7 | 0 | 0.000 |
| 2015-12 | Persistence | 99.054 | +0.000 | 157 | 101 | 0.643 |
| 2015-12 | Random Forest | 90.458 | -8.596 | 157 | 59 | 0.376 |
| 2015-12 | Ridge | 99.533 | +0.479 | 157 | 44 | 0.280 |
| 2015-12 | XGBoost | 90.986 | -8.068 | 157 | 34 | 0.217 |

Across the June block removals, Ridge-minus-Persistence macro-MAE ranged from -2.658 to +2.530 µg/m³. The full-month difference was -0.104, and Ridge had lower retained MAE in 3 of 5 blocks. Across December block removals, Persistence-minus-Random-Forest POD ranged from +0.215 to +0.292. The full-month difference was +0.268, and Persistence POD was higher in 5 of 5 blocks with defined rates.


## Interpretation and limits

Coverage and the set of scored station-days change with the month and the minimum-hours rule. Score differences across thresholds therefore include sample-composition changes. The forward-best comparison is descriptive and selected after each forward month was observed. Zero clipping is an exploratory sensitivity calculation. These three months and 12 stations do not establish causal effects, general superiority, or population-level model-selection fragility. No uncertainty intervals are estimated here. The q90 event threshold is an exploratory sample-relative classification and has no clinical or regulatory meaning. The per-month cutoff and observed event prevalence can vary. Station-days share temporal and station-level dependence, and each month contains limited data, so these contingency metrics are descriptive. Block-removal results are descriptive sensitivity checks. Blocks are dependent through the time series and stations. The five blocks per month do not support confidence intervals or claims of independent replication or generalization.

The analysis checks common station/target keys and `y_true` across models. It verifies all recomputed ≥18-hour forward MAEs and counts against `metrics.csv` using configured tolerance `rtol=1e-09` and `atol=1e-09`. Re-run from the repository root with `python src/analyze_stage6.py` using the existing project environment.

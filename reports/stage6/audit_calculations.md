# Independent audit of Stage 6 analysis calculations

The local raw archive matched the SHA-256 in `data/raw/manifest.json`. I read the 12 station files from its nested ZIP independently of `src/analyze_stage6.py`, formed daily valid PM2.5 hour counts and means, and joined those values to saved forward predictions by station and target date. Every saved forward target matched the raw daily mean within the configured `1e-9` relative and absolute tolerance.

I independently recomputed all 36 forward station-macro MAEs for the 18, 21, and 24-hour thresholds and checked the associated coverage counts. I also recomputed all 12 high-event contingency tables using the 90th percentile of valid target means from each recorded refit interval, plus the retained MAE and event hits in all 60 block-removal rows. All 108 score, event, and block rows matched the generated CSVs within `1e-9` for numeric values. No discrepancies were found in these fields.

| Forward month | Refit sample | Independently computed refit Q90, µg/m³ |
|---|---:|---:|
| 2015-06 | 4,273 | 158.158333 |
| 2015-09 | 4,287 | 150.700000 |
| 2015-12 | 4,283 | 148.796140 |

This audit confirms arithmetic and joins for the listed outputs. It does not independently refit the four models, assess statistical uncertainty, or establish that the three months represent other periods. The block removals share most observations, so their five outcomes per month are dependent sensitivity checks.

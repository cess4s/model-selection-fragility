"""Download and audit the UCI data without modifying source CSVs."""
import argparse
import json
import platform
import sys
from pathlib import Path

import pandas as pd
import scipy

from rawdata import build_daily_targets, ensure_output_dirs, load_hourly_data

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'reports/stage4'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    ensure_output_dirs(ROOT)
    data, inventory, original_columns, checks = load_hourly_data(ROOT, download=args.download)

    daily = build_daily_targets(data)
    valid = daily[daily['target_pm25_next_day'].notna()].copy()
    valid.to_csv(ROOT / 'data/processed/daily_targets.csv', index=False, lineterminator='\n')

    data[original_columns].head(10).to_csv(REPORT / 'head.csv', index=False, lineterminator='\n')
    pd.DataFrame({
        'column': original_columns,
        'dtype': [str(data[c].dtype) for c in original_columns],
        'missing': [int(data[c].isna().sum()) for c in original_columns],
    }).to_csv(REPORT / 'schema.csv', index=False, lineterminator='\n')

    summary = {
        'raw_shape': [len(data), len(original_columns)],
        'station_count': int(data['station'].nunique()),
        'first_hour': str(data['timestamp'].min()),
        'last_hour': str(data['timestamp'].max()),
        'missing_hours_by_station': checks['missing_timestamps'],
        'duplicate_station_hours': checks['duplicate_station_hours'],
        'daily_rows': int(len(daily)),
        'daily_rows_below_18_hours': int((daily['pm25_hours'] < 18).sum()),
        'usable_next_day_targets': int(len(valid)),
        'split_by_target_date': {
            s: {
                'rows': int(len(g)),
                'first_target': str(g['target_date'].min().date()),
                'last_target': str(g['target_date'].max().date()),
            }
            for s, g in valid.groupby('split')
        },
        'files': inventory,
        'checks': {
            'archive_sha256_verified': checks['archive_sha256_verified'],
            'station_csv_count': checks['station_csv_count'],
            'expected_rows': checks['expected_rows'],
            'duplicate_station_hours': checks['duplicate_station_hours'],
            'missing_timestamps_total': int(sum(checks['missing_timestamps'].values())),
        },
        'scope': 'Read/aggregation/split proof only. No imputation, feature engineering, model fit or test scoring.',
    }
    (REPORT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    environment = {
        'python': sys.version,
        'platform': platform.platform(),
        'pandas': pd.__version__,
        'scipy': scipy.__version__,
        'seed_policy': 'No stochastic operation at stage 4. Future experiments must explicitly record seeds.',
        'gpu': 'Not required for stage 4',
    }
    (REPORT / 'environment.json').write_text(json.dumps(environment, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'files'}, indent=2))


if __name__ == '__main__':
    main()

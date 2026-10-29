"""Download and audit the UCI data without modifying source CSVs."""
import argparse
import hashlib
import io
import json
import platform
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://archive.ics.uci.edu/static/public/501/beijing%2Bmulti%2Bsite%2Bair%2Bquality%2Bdata.zip'
ARCHIVE = ROOT / 'data/raw/beijing.zip'
REPORT = ROOT / 'reports/stage4'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / 'data/raw/manifest.json'
    if not ARCHIVE.exists():
        if not args.download:
            parser.error('Data missing; run with --download first.')
        with urllib.request.urlopen(URL, timeout=120) as response:
            payload = response.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            if archive.testzip() is not None:
                raise ValueError('Archive CRC check failed')
        ARCHIVE.write_bytes(payload)
        manifest_path.write_text(json.dumps({
            'url': URL, 'downloaded_at_utc': datetime.now(timezone.utc).isoformat(),
            'sha256': digest(payload), 'bytes': len(payload),
            'citation': 'Chen, S. (2017). Beijing Multi-Site Air Quality. UCI. DOI: 10.24432/C5RK5G.',
            'license': 'CC BY 4.0',
        }, indent=2) + '\n', encoding='utf-8')
    payload = ARCHIVE.read_bytes()
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if digest(payload) != manifest['sha256']:
        raise ValueError('Raw archive differs from download manifest')
    with zipfile.ZipFile(io.BytesIO(payload)) as outer:
        nested = [n for n in outer.namelist() if n.endswith('.zip')]
        inner_payload = outer.read(nested[0]) if len(nested) == 1 else payload
    frames, inventory = [], []
    with zipfile.ZipFile(io.BytesIO(inner_payload)) as archive:
        names = sorted(n for n in archive.namelist() if Path(n).name.startswith('PRSA_Data_') and n.endswith('.csv'))
        if len(names) != 12:
            raise ValueError(f'Expected 12 station CSVs, found {len(names)}')
        for name in names:
            content = archive.read(name)
            frame = pd.read_csv(io.BytesIO(content), na_values=['NA'])
            frames.append(frame)
            inventory.append({'file': name, 'rows': len(frame), 'sha256': digest(content)})
    data = pd.concat(frames, ignore_index=True)
    original_columns = list(data.columns)
    data['timestamp'] = pd.to_datetime(data[['year', 'month', 'day', 'hour']], errors='raise')
    data = data.sort_values(['station', 'timestamp']).reset_index(drop=True)
    if data.duplicated(['station', 'timestamp']).any():
        raise ValueError('Duplicate station-hour keys; resolve before aggregation')
    if len(data) != 420768 or data.station.nunique() != 12:
        raise ValueError('Unexpected source dimensions')
    gaps = {s: len(pd.date_range(g.timestamp.min(), g.timestamp.max(), freq='h').difference(g.timestamp)) for s, g in data.groupby('station')}
    if any(gaps.values()):
        raise ValueError(f'Missing timestamps: {gaps}')
    data['date'] = data.timestamp.dt.normalize()
    daily = data.groupby(['station', 'date'], as_index=False).agg(pm25_mean=('PM2.5', 'mean'), pm25_hours=('PM2.5', 'count'))
    daily.loc[daily.pm25_hours < 18, 'pm25_mean'] = float('nan')
    daily['target_date'] = daily['date'] + pd.Timedelta(days=1)
    target = daily[['station', 'date', 'pm25_mean']].rename(columns={'date': 'target_date', 'pm25_mean': 'target_pm25_next_day'})
    daily = daily.merge(target, on=['station', 'target_date'], how='left', validate='one_to_one')
    # Demonstration only: split by LABEL date so a training label cannot cross the boundary.
    daily['split'] = 'test'
    daily.loc[daily.target_date < pd.Timestamp('2016-09-01'), 'split'] = 'validation'
    daily.loc[daily.target_date < pd.Timestamp('2016-06-01'), 'split'] = 'train'
    valid = daily[daily.target_pm25_next_day.notna()].copy()
    valid.to_csv(ROOT / 'data/processed/daily_targets.csv', index=False, lineterminator='\n')
    data[original_columns].head(10).to_csv(REPORT / 'head.csv', index=False, lineterminator='\n')
    pd.DataFrame({'column': original_columns, 'dtype': [str(data[c].dtype) for c in original_columns], 'missing': [int(data[c].isna().sum()) for c in original_columns]}).to_csv(REPORT / 'schema.csv', index=False, lineterminator='\n')
    summary = {
        'raw_shape': [len(data), len(original_columns)], 'station_count': int(data.station.nunique()),
        'first_hour': str(data.timestamp.min()), 'last_hour': str(data.timestamp.max()),
        'missing_hours_by_station': gaps, 'duplicate_station_hours': 0,
        'daily_rows': len(daily), 'daily_rows_below_18_hours': int((daily.pm25_hours < 18).sum()),
        'usable_next_day_targets': len(valid),
        'split_by_target_date': {s: {'rows': len(g), 'first_target': str(g.target_date.min().date()), 'last_target': str(g.target_date.max().date())} for s, g in valid.groupby('split')},
        'files': inventory,
        'scope': 'Read/aggregation/split proof only. No imputation, feature engineering, model fit or test scoring.',
    }
    (REPORT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    environment = {'python': sys.version, 'platform': platform.platform(), 'pandas': pd.__version__, 'seed_policy': 'No stochastic operation at stage 4. Future experiments must explicitly record seeds.', 'gpu': 'Not required for stage 4'}
    (REPORT / 'environment.json').write_text(json.dumps(environment, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'files'}, indent=2))


if __name__ == '__main__':
    main()

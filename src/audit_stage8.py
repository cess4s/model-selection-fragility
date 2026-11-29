"""Independently audit Stage 8 exports and compare each window with the base."""
import argparse
import csv
import hashlib
import io
import json
import math
import platform
import sys
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
DAY = timedelta(days=1)
WARMUP = date(2013, 3, 29)
LOCK = date(2016, 9, 1)
MONTHS = [(date(2015 + (i + 5) // 12, (i + 5) % 12 + 1, 1)).strftime('%Y-%m')
          for i in range(15)]
MODELS = ('Persistence', 'Ridge', 'Random Forest', 'XGBoost')
SETUPS = {
    'base': (12, 3, 7), 'train18': (18, 3, 7), 'train24': (24, 3, 7),
    'val1': (12, 1, 7), 'val2': (12, 2, 7), 'hist14': (12, 3, 14),
    'hist28': (12, 3, 28), 'forward_common': (12, 0, 7),
}
TOL = 1e-9


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def index_csv(path, *fields):
    indexed = {}
    for row in read_csv(path):
        key = tuple(row[field] for field in fields)
        check(key not in indexed, f'{path}: duplicate {key}')
        indexed[key] = row
    return indexed


def shift_month(start, months):
    year, month = divmod(start.year * 12 + start.month - 1 + months, 12)
    return date(year, month + 1, 1)


def bounds(month, setup):
    start = date.fromisoformat(f'{month}-01')
    train, val, _ = SETUPS[setup]
    fit_end = shift_month(start, -val)
    return shift_month(fit_end, -train), fit_end, start if val else shift_month(start, 1)


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=TOL, abs_tol=TOL)


def raw_targets(archive):
    """Aggregate the raw hourly PM2.5 independently of the model pipeline."""
    expected = read_json(ROOT / 'data/raw/manifest.json')['sha256']
    check(hashlib.sha256(archive.read_bytes()).hexdigest() == expected, 'UCI archive hash differs')
    observations = defaultdict(list)
    with ZipFile(archive) as outer:
        inner_name, = [name for name in outer.namelist() if name.endswith('.zip')]
        with ZipFile(io.BytesIO(outer.read(inner_name))) as inner:
            for name in inner.namelist():
                if not name.endswith('.csv') or 'PRSA_Data_' not in name or '__MACOSX' in name:
                    continue
                with inner.open(name) as binary, io.TextIOWrapper(binary, encoding='utf-8-sig') as stream:
                    for row in csv.DictReader(stream):
                        day = date(*(int(row[k]) for k in ('year', 'month', 'day')))
                        if date(2013, 3, 1) < day < LOCK and row['PM2.5'] not in ('NA', ''):
                            observations[row['station'], day].append(float(row['PM2.5']))
    return {key: mean(values) for key, values in observations.items() if len(values) >= 18}


def environment_audit(directory, config):
    environment = read_json(directory / 'environment.json')
    pins = dict(line.strip().split('==') for line in
                (ROOT / 'requirements.txt').read_text(encoding='utf-8').splitlines() if '==' in line)
    observed = {package: environment['packages'].get(package) for package in pins}
    check(pins == observed, f'{directory}: dependency versions differ from requirements')
    check(environment['thread_limit'] == 1 and environment['device'] == 'CPU', 'Unexpected compute settings')
    check(environment['data_sha256']['data/raw/beijing.zip'] ==
          read_json(ROOT / 'data/raw/manifest.json')['sha256'], 'Recorded UCI archive hash differs')
    hashes = environment['source_sha256'] | {'configs/stage8.json': environment['config_sha256']}
    check(set(hashes) == {'src/stage8.py', 'src/stage6.py', 'src/features.py', 'src/stage5.py',
                           'src/stage4.py', 'src/rawdata.py', 'configs/stage8.json', 'requirements.txt'},
          'Source manifest incomplete')
    for name, digest in hashes.items():
        contents = (ROOT / name).read_bytes().replace(b'\r\n', b'\n')
        candidates = (contents, contents.replace(b'\n', b'\r\n'))
        check(any(hashlib.sha256(payload).hexdigest() == digest for payload in candidates),
              f'Source hash mismatch: {name}')
    check(config['models'] == read_json(ROOT / 'configs/stage6.json')['models'], 'Pilot settings differ')
    return {key: environment[key] for key in ('python', 'platform', 'git_head', 'device', 'thread_limit',
                                               'data_sha256')} | {'pinned_packages': observed}


def prediction_groups(directory, plan, seed):
    result = defaultdict(dict)
    for row in read_csv(directory / 'predictions.csv'):
        run = (row['selection_month'], row['setup_id'], row['model'])
        meta = plan[run]
        target = date.fromisoformat(row['target_date'])
        key = row['station'], target
        _, start, end = bounds(*run[:2])
        check(row['run_id'] == meta['run_id'] and row['phase'] == meta['phase']
              and int(row['seed']) == seed and row['history_days'] == meta['history_days'],
              f'Prediction metadata: {run}, {key}')
        check(start <= target < end <= LOCK and date.fromisoformat(row['date']) + DAY == target,
              f'Prediction target date: {run}, {key}')
        actual, prediction = float(row['y_true']), float(row['y_pred'])
        check(key not in result[run] and math.isfinite(actual) and math.isfinite(prediction),
              f'Duplicate or nonfinite prediction: {run}, {key}')
        result[run][key] = actual, prediction
    check(result.keys() == plan.keys(), 'Prediction runs differ from plan')
    return result


def station_scores(predictions, keys=None):
    errors = defaultdict(list)
    for station, day in predictions if keys is None else keys:
        actual, forecast = predictions[station, day]
        errors[station].append(forecast - actual)
    return {station: (mean(map(abs, values)), math.sqrt(mean(x*x for x in values)), len(values))
            for station, values in sorted(errors.items())}


def macro(stations):
    return mean(s[0] for s in stations.values()), mean(s[1] for s in stations.values())


def audit_seed(directory, seed, config, raw):
    environment = environment_audit(directory, config)
    settings = read_json(directory / 'run_settings.json')
    status = read_json(directory / 'status.json')
    check(settings['config'] == config and settings['seed'] == seed and
          settings['months'] == MONTHS and settings['mode'] == 'full', f'{directory}: saved configuration')
    fields = ('selection_month', 'setup_id')
    plan = index_csv(directory / 'experiment_matrix.csv', *fields, 'model')
    logs = index_csv(directory / 'run_log.csv', *fields, 'model')
    splits = index_csv(directory / 'splits.csv', *fields, 'split')
    coverage = index_csv(directory / 'coverage.csv', *fields, 'split', 'station')
    scores = index_csv(directory / 'scores.csv', *fields, 'model', 'scope', 'station')
    check(plan.keys() == logs.keys() == {(month, setup, model) for month in MONTHS
                                          for setup in SETUPS for model in MODELS}, 'Run inventory')
    check(status['status'] == 'complete' and status['planned_runs'] == status['completed_runs']
          == settings['planned_runs'] == len(plan), 'Run status')
    predictions = prediction_groups(directory, plan, seed)
    check(len(splits) == len(MONTHS) * len(SETUPS) * 2
          and len(coverage) == len(splits) * 12 and len(scores) == len(plan) * 13,
          'Split, coverage or score inventory')
    raw_by_day = defaultdict(dict)
    if raw is not None:
        for (station, day), value in raw.items():
            raw_by_day[day][station] = value

    recalculated = {}
    max_diff = {'mae': 0.0, 'rmse': 0.0}
    for month in MONTHS:
        for setup, (train, val, history) in SETUPS.items():
            group = month, setup
            start, cut, end = bounds(*group)
            phase = 'validation' if val else 'forward'
            forward_start = date.fromisoformat(f'{month}-01')
            base = predictions[(*group, MODELS[0])]
            stations = {k[0] for k in base}
            check(len(stations) == 12, f'Station count: {group}')
            for part, left, right in [('fit', start, cut), ('evaluation', cut, end)]:
                split = splits[(*group, part)]
                counts = Counter(k[0] for k in base) if part == 'evaluation' else None
                matrix = None
                if raw is not None:
                    days = (left + offset * DAY for offset in range((right - left).days))
                    valid = {(station, day): value for day in days
                             for station, value in raw_by_day.get(day, {}).items()}
                    matrix = {key: value for key, value in valid.items() if key[1] >= WARMUP}
                    counts = Counter(k[0] for k in matrix)
                    valid_counts = Counter(k[0] for k in valid)
                    check(len(valid) == int(split['n_valid_targets_before_features']), f'Raw target count: {group}')
                    check(len(matrix) == int(split['n_base_7d_rows'])
                          and all(int(split[k]) == 0 for k in
                                  ('n_rows_only_this_history', 'n_rows_only_base_history')),
                          f'History key difference: {group}, {part}')
                    check(min(k[1] for k in matrix).isoformat() == split['first_target']
                          and max(k[1] for k in matrix).isoformat() == split['last_target'],
                          f'First/last target: {group}, {part}')
                    if part == 'evaluation':
                        check(matrix.keys() == base.keys() and all(close(y, base[k][0])
                                                                  for k, y in matrix.items()),
                              f'Target disagreement with hourly UCI data: {group}')
                check((split['start_inclusive'], split['end_exclusive'], split['phase'],
                       int(split['seed']), int(split['history_days'])) ==
                      (left.isoformat(), right.isoformat(), phase, seed, history),
                      f'Split bounds or metadata: {group}, {part}')
                check(int(split['calendar_days']) == (right - left).days
                      and int(split['days_before_common_warmup']) == max(0, (min(WARMUP, right) - left).days),
                      f'Calendar days or warm-up: {group}, {part}')
                station_rows = {s: coverage[(*group, part, s)] for s in stations}
                for station, row in station_rows.items():
                    check((row['start_inclusive'], row['end_exclusive'], row['phase'],
                           int(row['seed']), int(row['history_days']), int(row['n_calendar_days'])) ==
                          (left.isoformat(), right.isoformat(), phase, seed, history, (right - left).days),
                          f'Coverage metadata: {group}, {part}, {station}')
                    if counts is not None:
                        check(0 < counts[station] == int(row['n_rows']), f'Coverage: {group}, {part}, {station}')
                    if matrix is not None:
                        check(int(row['n_valid_targets']) == valid_counts[station]
                              and int(row['n_base_7d_rows']) == counts[station]
                              and int(row['n_only_this_history']) == int(row['n_only_base_history']) == 0,
                              f'Coverage history: {group}, {part}, {station}')
                check(int(split['n_rows']) == sum(int(row['n_rows']) for row in station_rows.values())
                      and int(split['n_stations']) == int(split['expected_stations']) == len(stations)
                      and not split['missing_stations'], f'Split coverage totals: {group}, {part}')

            for model in MODELS:
                run = *group, model
                meta, log, rows = plan[run], logs[run], predictions[run]
                expected_id = f"{month}__{setup}__{model.replace(' ', '_')}__s{seed}"
                check(meta['run_id'] == log['run_id'] == expected_id and
                      meta['phase'] == log['phase'] == phase and int(meta['seed']) == int(log['seed']) == seed
                      and json.loads(meta['hyperparameters']) == config['models'][model],
                      f'Plan or log metadata: {run}')
                check((meta['fit_start'], meta['fit_end_exclusive'], meta['eval_start'], meta['eval_end_exclusive'],
                       meta['forward_start'], meta['forward_end_exclusive'],
                       int(meta['training_months']), int(meta['validation_months']), int(meta['history_days'])) ==
                      (start.isoformat(), cut.isoformat(), cut.isoformat(), end.isoformat(),
                       forward_start.isoformat(), shift_month(forward_start, 1).isoformat(), train, val, history),
                      f'Plan split bounds: {run}')
                check(log['status'] == 'ok' and not log['error'] and int(log['n_eval']) == len(rows)
                      and int(log['n_fit']) == int(splits[(*group, 'fit')]['n_rows']), f'Run log: {run}')
                check(rows.keys() == base.keys() and all(y == base[k][0] for k, (y, _) in rows.items()),
                      f'Model stations/dates or targets differ: {run}')
                by_station = station_scores(rows)
                mae, rmse = macro(by_station)
                recalculated[run] = mae, rmse
                for station, scope, metrics, n_stations in [
                    *((s, 'station', metrics, 1) for s, metrics in by_station.items()),
                    ('', 'all_stations', (mae, rmse, len(rows)), len(by_station)),
                ]:
                    saved = scores[(*run, scope, station)]
                    check((saved['phase'], int(saved['seed']), int(saved['n_rows']), int(saved['n_stations'])) ==
                          (phase, seed, metrics[2], n_stations), f'Score metadata: {run}, {station}')
                    for metric, value in zip(('mae', 'rmse'), metrics):
                        check(close(saved[metric], value), f'{metric} mismatch: {run}, {station}')
                        max_diff[metric] = max(max_diff[metric], abs(float(saved[metric]) - value))

    return predictions, recalculated, dict(environment=environment, model_runs=len(plan), failed_runs=0,
                                           prediction_rows=sum(map(len, predictions.values())),
                                           score_rows=len(scores), split_rows=len(splits),
                                           coverage_rows=len(coverage), max_abs_score_diff=max_diff)


def model_order(mae):
    remaining = list(MODELS)
    order = []
    while remaining:
        best = min(mae[model] for model in remaining)
        winner = next(model for model in remaining if mae[model] - best <= TOL)
        order.append(winner)
        remaining.remove(winner)
    return order


def selection(month, scores, seed):
    orders = {setup: model_order({m: scores[month, setup, m][0] for m in MODELS})
              for setup in list(SETUPS)[:-1]}
    winners = Counter(order[0] for order in orders.values())
    rank_sum = {m: sum(order.index(m) + 1 for order in orders.values()) for m in MODELS}
    a = orders['base'][0]
    b = min(MODELS, key=lambda m: (-winners[m], rank_sum[m], MODELS.index(m)))
    c = min(MODELS, key=lambda m: (rank_sum[m], MODELS.index(m)))
    forward = {m: scores[month, 'forward_common', m][0] for m in MODELS}
    best = min(forward.values())
    f_count = len(orders) - winners[a]
    base_mae = sorted(scores[month, 'base', m][0] for m in MODELS)
    return dict(selection_month=month, seed=seed, F=f_count / 6, R=forward[a] - best, A=a, B=b, C=c,
                changed_neighbors=f_count, A_mae=forward[a], B_mae=forward[b], C_mae=forward[c],
                oracle_mae=best, B_minus_A=forward[b]-forward[a],
                base_min_mae=base_mae[0], base_top_two_gap=base_mae[1] - base_mae[0])


def ablations(predictions, scores):
    for month in MONTHS:
        for setup in list(SETUPS)[1:-1]:
            _, left, right = bounds(month, setup)
            _, base_left, _ = bounds(month, 'base')
            base_mae = {m: scores[month, 'base', m][0] for m in MODELS}
            variant_mae = {m: scores[month, setup, m][0] for m in MODELS}
            base_winner, variant_winner = model_order(base_mae)[0], model_order(variant_mae)[0]
            comparisons = []
            for model in MODELS:
                base, variant = predictions[month, 'base', model], predictions[month, setup, model]
                keys = base.keys() & variant.keys()
                check(all(base[k][0] == variant[k][0] for k in keys), f'Paired targets differ: {month}, {setup}')
                base_common = macro(station_scores(base, sorted(keys)))[0]
                variant_common = macro(station_scores(variant, sorted(keys)))[0]
                comparisons.append(dict(selection_month=month, setup=setup, model=model,
                           base_eval_start=base_left.isoformat(), variant_eval_start=left.isoformat(),
                           eval_end_exclusive=right.isoformat(), base_eval_rows=len(base),
                           variant_eval_rows=len(variant), common_rows=len(keys),
                           only_base_rows=len(base)-len(keys), only_variant_rows=len(variant)-len(keys),
                           base_mae=base_mae[model], variant_mae=variant_mae[model],
                           base_common_mae=base_common, variant_common_mae=variant_common,
                           delta_common_mae=variant_common-base_common,
                           base_sample_shift_mae=base_common-base_mae[model],
                           base_winner=base_winner, variant_winner=variant_winner))
            base_paired = model_order({r['model']: r['base_common_mae'] for r in comparisons})[0]
            variant_paired = model_order({r['model']: r['variant_common_mae'] for r in comparisons})[0]
            for comparison in comparisons:
                yield comparison | dict(base_common_winner=base_paired, variant_common_winner=variant_paired)


def compare_person2(path, selections):
    keys = ('selection_month',)
    observed = index_csv(path, *keys)
    expected = {(row['selection_month'],): row for row in selections}
    check(observed.keys() == expected.keys(), 'Person 2 month keys differ')
    discrepancies = []
    for key, expected_row in expected.items():
        row = observed[key]
        for field in ('F', 'R', 'A', 'B', 'C'):
            same = close(row[field], expected_row[field]) if field in ('F', 'R') else row[field] == expected_row[field]
            if not same:
                discrepancies.append(dict(selection_month=key[0], field=field, person2=row[field],
                                          independent=expected_row[field]))
    return dict(status='mismatch' if discrepancies else 'matched', compared_months=len(observed),
                discrepancies=discrepancies)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary', type=Path, default=ROOT/'reports/stage8/primary')
    parser.add_argument('--sensitivity', type=Path, default=ROOT/'reports/stage8/sensitivity_seed43')
    parser.add_argument('--archive', type=Path, default=ROOT/'data/raw/beijing.zip')
    parser.add_argument('--person2', type=Path, help='CSV with selection_month,F,R,A,B,C (unrounded)')
    parser.add_argument('--output', type=Path, default=ROOT/'reports/stage8/kisi3')
    args = parser.parse_args()
    config = read_json(ROOT/'configs/stage8.json')
    check(config['selection_months'] == MONTHS and config['selection']['tie_order'] == list(MODELS)
          and config['selection']['tie_atol'] == TOL and config['locked_test_start'] == LOCK.isoformat()
          and config['seed_policy']['primary_repeats'] == 1
          and config['seed_policy']['primary_seed'] == 42 and config['seed_policy']['sensitivity_seed'] == 43,
          'Frozen protocol differs')
    raw = raw_targets(args.archive) if args.archive.is_file() else None
    p42, s42, audit42 = audit_seed(args.primary, 42, config, raw)
    p43, s43, audit43 = audit_seed(args.sensitivity, 43, config, raw)
    select42 = [selection(month, s42, 42) for month in MONTHS]
    select43 = [selection(month, s43, 43) for month in MONTHS]
    seed_rows = []
    for (month, setup, model), rows in p42.items():
        run = month, setup, model
        other = p43[run]
        check(rows.keys() == other.keys() and all(y == other[k][0] for k, (y, _) in rows.items()),
              f'Seed comparison needs identical keys/targets: {run}')
        max_delta = max(abs(pred - other[k][1]) for k, (_, pred) in rows.items())
        seed_rows.append(dict(selection_month=month, setup=setup, model=model, n_rows=len(rows),
                              mae_seed42=s42[run][0], mae_seed43=s43[run][0],
                              delta_mae=s43[run][0]-s42[run][0], max_abs_prediction_delta=max_delta))
    paired = list(ablations(p42, s42))
    person2 = (compare_person2(args.person2, select42) if args.person2 else
               dict(status='pending_missing_reference', compared_months=0, discrepancies=[]))
    summary = dict(seed42=audit42, seed43=audit43, raw_target_and_split_check=raw is not None,
                   eligible_raw_targets=len([k for k in raw if k[1] >= WARMUP]) if raw is not None else None,
                   person2_comparison=person2, audit_python=platform.python_version())
    args.output.mkdir(parents=True, exist_ok=True)
    for name, records in [('ablation_monthly', paired), ('selection_seed42', select42),
                          ('selection_seed43', select43), ('seed_sensitivity', seed_rows)]:
        write_csv(args.output/f'{name}.csv', records)
    (args.output/'audit.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n',
                                          encoding='utf-8')
    print(f"Verified {audit42['model_runs'] + audit43['model_runs']} runs. Person 2: {person2['status']}.")
    return int(person2['status'] == 'mismatch')


if __name__ == '__main__':
    sys.exit(main())

"""Stage 8 / Person 1: frozen rolling model experiment; no locked-test fitting or scoring."""
import argparse
import copy
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info, threadpool_limits

from features import KEYS, TARGET, build_daily_inputs, build_features
from rawdata import MIN_PM25_HOURS, digest, load_hourly_data
from stage5 import verify_targets_match
from stage6 import (fit_predict, require, check_data_and_preprocessing,
                    check_metric_math, split_bounds)

ROOT = Path(__file__).resolve().parents[1]
MODELS = ['Persistence', 'Ridge', 'Random Forest', 'XGBoost']
MONTHS = pd.period_range('2015-06', '2016-08', freq='M').astype(str).tolist()
SETUPS = [('base', 12, 3, 7), ('train18', 18, 3, 7), ('train24', 24, 3, 7),
          ('val1', 12, 1, 7), ('val2', 12, 2, 7), ('hist14', 12, 3, 14),
          ('hist28', 12, 3, 28)]
GROUP = ['selection_month', 'setup_id', 'model', 'phase', 'seed']
PRED_KEYS = ['selection_month', 'setup_id', 'model', 'station', 'target_date']
FILES = ['predictions.csv', 'scores.csv', 'splits.csv', 'coverage.csv', 'run_log.csv', 'checks.json']


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + '\n', encoding='utf-8')


def write_csv(frame, path):
    frame.to_csv(path, index=False, lineterminator='\n')


def append_csv(frame, path):
    frame.to_csv(path, mode='a', header=not path.exists(), index=False, lineterminator='\n')


def validate_config(config):
    require(config['selection_months'] == MONTHS, 'Expected the frozen 15 selection months.')
    actual = [(s['id'], s['training_months'], s['validation_months'], s['history_days'])
              for s in config['setups']]
    require(actual == SETUPS, 'The seven frozen setups must not change.')
    require(config['selection']['tie_order'] == MODELS and list(config['models']) == MODELS,
            'Frozen model set/order changed.')
    require(config['selection']['tie_atol'] == 1e-9 and config['selection']['metric'] == 'validation_station_macro_mae',
            'Frozen score/tie policy changed.')
    require(config['dates']['min_target_pm25_hours'] == MIN_PM25_HOURS and
            config['dates']['first_feature_date'] == '2013-03-28', 'Target/warmup rule changed.')
    require(config['locked_test_start'] == '2016-09-01', 'Locked test boundary changed.')
    require(config['forward_setup'] == {'id': 'forward_common', 'refit_months': 12, 'history_days': 7},
            'Forward refit must be common 12 months / 7 days.')
    require(config['seed'] == config['seed_policy']['primary_seed'] == 42 and
            config['seed_policy']['sensitivity_seed'] == 43, 'Frozen seed policy changed.')


def window_config(config, history, seed):
    result = copy.deepcopy(config)
    result['seed'] = seed
    result['features']['history_days'] = history
    result['features']['history_interval'] = f'd-{history - 1}..d'
    result['features']['pm25_lags_days'] = list(range(history))
    result['features']['missing_indicators'] = ['missing_d', f'coverage_{history}d', 'days_since_observed']
    return result


def make_plan(config, months, seed):
    rows = []
    for month in months:
        for setup in [*config['setups'], dict(config['forward_setup'], claim='common forward reference')]:
            forward = setup['id'] == 'forward_common'
            phase = 'forward' if forward else 'validation'
            dates = dict(config['dates'])
            if not forward:
                dates.update(training_months=setup['training_months'], validation_months=setup['validation_months'])
            bounds = split_bounds(month, dates)
            fit_start, fit_end = bounds['refit' if forward else 'train']
            eval_start, eval_end = bounds[phase]
            for model in MODELS:
                rows.append(dict(
                    run_id=f'{month}__{setup["id"]}__{model.replace(" ", "_")}__s{seed}',
                    selection_month=month, setup_id=setup['id'], phase=phase, model=model, seed=seed,
                    claim=setup['claim'], training_months=12 if forward else setup['training_months'],
                    validation_months=0 if forward else setup['validation_months'], history_days=setup['history_days'],
                    fit_start=fit_start, fit_end_exclusive=fit_end, eval_start=eval_start,
                    eval_end_exclusive=eval_end, forward_start=bounds['forward'][0],
                    forward_end_exclusive=bounds['forward'][1],
                    primary_metric='station_macro_mae_ug_m3', secondary_metric='station_macro_rmse_ug_m3',
                    hyperparameters=json.dumps(config['models'][model], sort_keys=True, ensure_ascii=False),
                    expected_output='predictions.csv; scores.csv; splits.csv; coverage.csv; run_log.csv'))
    plan = pd.DataFrame(rows)
    require(plan['run_id'].is_unique and len(plan) == len(months) * 32, 'Incomplete experiment matrix.')
    require(plan['fit_end_exclusive'].le(plan['eval_start']).all(), 'Overlapping fit/evaluation dates.')
    require(plan['eval_end_exclusive'].le(pd.Timestamp(config['locked_test_start'])).all(), 'Locked test accessed.')
    val = plan['phase'].eq('validation')
    require(plan.loc[val, 'eval_end_exclusive'].eq(plan.loc[val, 'forward_start']).all(), 'Selection after forward start.')
    return plan


def build_matrices(daily, config, seed):
    # Daily targets may be computed over the full raw dataset for Stage 4 consistency checks.
    # Only the development target rows enter the Stage 8 feature and fitting path.
    daily = daily.loc[daily['target_date'].lt(pd.Timestamp(config['locked_test_start']))].copy()
    matrices, dictionaries = {}, []
    for history in (7, 14, 28):
        spec = window_config(config, history, seed)
        matrix, dictionary = build_features(daily, spec)
        matrix = matrix.sort_values(['station', 'target_date']).reset_index(drop=True)
        require(not matrix.duplicated(['station', 'target_date']).any(), 'Duplicate matrix keys.')
        require(matrix['target_date'].eq(matrix['date'] + pd.Timedelta(days=1)).all(), 'Target is not d+1.')
        require(matrix['target_date'].lt(pd.Timestamp(config['locked_test_start'])).all(), 'Locked test in matrix.')
        require(np.isfinite(matrix[TARGET]).all(), 'Invalid target in matrix.')
        matrices[history] = (matrix, dictionary['feature'].tolist())
        dictionaries.append(dictionary.assign(history_days=history))
    return matrices, pd.concat(dictionaries, ignore_index=True)


def check_all_histories(config):
    """Synthetic hourly counterfactual: future measurements must not change past X."""
    dates = pd.date_range('2014-01-01', periods=55)
    hourly = pd.MultiIndex.from_product([['A','B'], dates, range(24)],
                                        names=['station','date','hour']).to_frame(index=False)
    signal = (hourly['date'] - dates[0]).dt.days.astype(float) + 1
    hourly['PM2.5'] = signal + 100 * hourly['station'].eq('B')
    for name in ('PM10','SO2','NO2','CO','O3','TEMP','PRES','DEWP','RAIN','WSPM'):
        hourly[name] = signal
    hourly['wd'] = 'NNE'
    hourly.loc[hourly['date'].eq(dates[30]) & hourly['station'].eq('A'), 'PM2.5'] = np.nan
    cutoff = dates[39]
    changed = hourly.copy()
    future = changed['date'].gt(cutoff)
    changed.loc[future, ['PM2.5','TEMP','PRES','DEWP','RAIN','WSPM']] = 99999.0
    changed.loc[future, 'wd'] = 'S'
    wind = config['features']['wind_direction_order']
    original, _ = build_matrices(build_daily_inputs(hourly, wind), config, 42)
    altered, _ = build_matrices(build_daily_inputs(changed, wind), config, 42)
    for history in (7,14,28):
        matrix, columns = original[history]
        other, other_columns = altered[history]
        require(columns == other_columns, 'Feature definition changed.')
        keep = list(dict.fromkeys([*KEYS, *columns]))
        pd.testing.assert_frame_equal(matrix.loc[matrix['date'].le(cutoff), keep],
                                      other.loc[other['date'].le(cutoff), keep])
        # On a station-isolated complete calendar, lag 0 and lag w-1 have known values.
        row = matrix.loc[matrix['station'].eq('B') & matrix['date'].eq(cutoff)].iloc[0]
        require(row['pm25_lag_0'] == 140 and row[f'pm25_lag_{history-1}'] == 141-history,
                'Window lag does not match exact calendar.')
        train = matrix.loc[matrix['target_date'].le(cutoff)]
        evaluation = matrix.loc[matrix['target_date'].gt(cutoff)]
        modified = evaluation.copy(); modified['pm25_lag_0'] = 1e6; modified[TARGET] = 1e6
        modified['station'] = 'unseen'; modified['month'] = 12
        spec = window_config(config, history, 42)
        _, before = fit_predict('Ridge', train, evaluation, columns, spec)
        _, after = fit_predict('Ridge', train, modified, columns, spec)
        a, b = [x.named_transformers_['numeric'] for x in (before,after)]
        for step, attr in [('median','statistics_'),('scale','mean_'),('scale','scale_')]:
            np.testing.assert_array_equal(getattr(a.named_steps[step],attr), getattr(b.named_steps[step],attr))
        for x,y in zip(before.named_transformers_['categorical'].categories_,
                       after.named_transformers_['categorical'].categories_):
            np.testing.assert_array_equal(x,y)
    return {'future_perturbation_preserves_past_X_7_14_28':True,
            'calendar_lag_7_14_28':True, 'evaluation_perturbation_preserves_training_fit_7_14_28':True}


def compute_scores(predictions):
    error = predictions['y_pred'] - predictions['y_true']
    station = (predictions.assign(abs_error=error.abs(), sq_error=error.pow(2))
               .groupby([*GROUP, 'station'], as_index=False, sort=False)
               .agg(mae=('abs_error', 'mean'), mse=('sq_error', 'mean'), n_rows=('abs_error', 'size')))
    station['rmse'] = np.sqrt(station.pop('mse'))
    macro = station.groupby(GROUP, as_index=False, sort=False).agg(
        mae=('mae', 'mean'), rmse=('rmse', 'mean'), n_rows=('n_rows', 'sum'), n_stations=('station', 'size'))
    return pd.concat([station.assign(scope='station', n_stations=1),
                      macro.assign(scope='all_stations', station='')], ignore_index=True)[
        [*GROUP, 'scope', 'station', 'mae', 'rmse', 'n_rows', 'n_stations']]


def subset(matrix, start, end):
    return matrix.loc[matrix['target_date'].ge(start) & matrix['target_date'].lt(end)].copy()


def split_records(plan_row, fit, evaluation, daily, stations, base):
    splits, coverage = [], []
    for part, rows, start, end in [('fit', fit, plan_row.fit_start, plan_row.fit_end_exclusive),
                                    ('evaluation', evaluation, plan_row.eval_start, plan_row.eval_end_exclusive)]:
        actual = set(rows['station'])
        valid = subset(daily.loc[daily[TARGET].notna()], start, end)
        reference = subset(base, start, end)
        row_keys = set(zip(rows['station'], rows['target_date']))
        ref_keys = set(zip(reference['station'], reference['target_date']))
        common = dict(selection_month=plan_row.selection_month, setup_id=plan_row.setup_id,
                      phase=plan_row.phase, seed=int(plan_row.seed), history_days=int(plan_row.history_days), split=part,
                      start_inclusive=start, end_exclusive=end)
        splits.append(dict(**common, n_rows=len(rows), n_stations=len(actual), expected_stations=len(stations),
                           missing_stations=';'.join(sorted(stations - actual)),
                           first_target=rows['target_date'].min(), last_target=rows['target_date'].max(),
                           calendar_days=int((end-start).days),
                           days_before_common_warmup=max(0, int((min(end,pd.Timestamp('2013-03-29'))-start).days)),
                           n_valid_targets_before_features=len(valid),
                           n_base_7d_rows=len(reference), n_rows_only_this_history=len(row_keys-ref_keys),
                           n_rows_only_base_history=len(ref_keys-row_keys)))
        for station in sorted(stations):
            keys = {date for s, date in row_keys if s == station}
            ref = {date for s, date in ref_keys if s == station}
            coverage.append(dict(**common, station=station, n_calendar_days=int((end-start).days),
                                 n_valid_targets=int(valid['station'].eq(station).sum()), n_rows=len(keys),
                                 n_base_7d_rows=len(ref), n_only_this_history=len(keys-ref),
                                 n_only_base_history=len(ref-keys)))
    return splits, coverage


def verify_predictions(predictions, plan, config):
    require(not predictions.empty, 'No predictions produced.')
    require(not predictions.duplicated(PRED_KEYS).any(), 'Duplicate prediction key.')
    require(np.isfinite(predictions[['y_true', 'y_pred']]).all().all(), 'Non-finite prediction.')
    require(predictions['target_date'].eq(predictions['date'] + pd.Timedelta(days=1)).all(), 'Invalid target date.')
    require(predictions['target_date'].lt(pd.Timestamp(config['locked_test_start'])).all(), 'Locked test prediction.')
    actual = set(map(tuple, predictions[GROUP].drop_duplicates().to_numpy()))
    expected = set(map(tuple, plan[GROUP].to_numpy()))
    require(actual == expected, 'Missing or extra model runs.')
    for (_, _, _, _), rows in predictions.groupby(['selection_month','setup_id','phase','seed'], sort=False):
        reference = None
        for model in MODELS:
            current = rows.loc[rows['model'].eq(model), ['station','date','target_date','y_true']].sort_values(
                ['station','target_date']).reset_index(drop=True)
            require(not current.empty, 'Missing model prediction rows.')
            if reference is None:
                reference = current
            else:
                pd.testing.assert_frame_equal(reference, current, check_exact=True)
    by_run = predictions.groupby('run_id', sort=False)
    require(set(by_run.groups) == set(plan['run_id']), 'Incorrect run IDs.')
    for row in plan.itertuples(index=False):
        rows = by_run.get_group(row.run_id)
        require(all(rows[col].eq(getattr(row, col)).all() for col in GROUP), 'Run metadata mismatch.')
        require(not rows.empty and rows['target_date'].ge(row.eval_start).all() and
                rows['target_date'].lt(row.eval_end_exclusive).all(), f'Evaluation boundary: {row.run_id}')
    return {'unique_prediction_keys': True, 'common_model_keys_and_targets': True,
            'all_planned_runs_present': True, 'target_date_d_plus_1': True, 'locked_test_excluded': True,
            'evaluation_bounds_valid': True, 'prediction_rows': len(predictions), 'completed_model_runs': len(plan)}


def run_experiments(plan, matrices, daily, config, output):
    stations = set(daily['station'])
    split_rows, coverage_rows = [], []
    failures = 0
    for (_, _, _, _), group in plan.groupby(['selection_month','setup_id','phase','seed'], sort=False):
        row = next(group.itertuples(index=False))
        matrix, columns = matrices[row.history_days]
        fit = subset(matrix, row.fit_start, row.fit_end_exclusive)
        evaluation = subset(matrix, row.eval_start, row.eval_end_exclusive)
        records, coverage = split_records(row, fit, evaluation, daily, stations, matrices[7][0])
        split_rows.extend(records); coverage_rows.extend(coverage)
        write_csv(pd.DataFrame(split_rows), output/'splits.csv')
        write_csv(pd.DataFrame(coverage_rows), output/'coverage.csv')
        print(f'{row.selection_month} {row.setup_id} ({len(fit)} fit / {len(evaluation)} eval)', flush=True)
        for job in group.itertuples(index=False):
            start = stamp(); timer = time.perf_counter()
            status, error = 'ok', ''
            try:
                require(not fit.empty and not evaluation.empty, 'Empty fit or evaluation.')
                require(fit['target_date'].max() < evaluation['target_date'].min(), 'Temporal overlap.')
                require(set(fit['station']) == stations and set(evaluation['station']) == stations,
                        'Missing station in fit/evaluation; do not silently change the estimand.')
                spec = window_config(config, job.history_days, int(job.seed))
                with threadpool_limits(limits=1):
                    values, _ = fit_predict(job.model, fit, evaluation, columns, spec)
                # XGBoost emits float32. Promote before scoring and CSV serialization
                # so round-tripping does not change the numerical prediction values.
                values = np.asarray(values, dtype=np.float64)
                require(values.shape == (len(evaluation),) and np.isfinite(values).all(), 'Invalid prediction.')
                pred = evaluation[KEYS + [TARGET]].rename(columns={TARGET:'y_true'}).assign(
                    run_id=job.run_id, selection_month=job.selection_month, setup_id=job.setup_id,
                    model=job.model, phase=job.phase, seed=int(job.seed), history_days=job.history_days,
                    y_pred=values)
                append_csv(pred[['run_id', *GROUP, 'history_days', *KEYS, 'y_true','y_pred']], output/'predictions.csv')
                append_csv(compute_scores(pred), output/'scores.csv')
            except Exception as exc:
                status, error = 'failed', f'{type(exc).__name__}: {exc}'
                failures += 1
                print(f'  FAILED {job.model}: {error}', file=sys.stderr, flush=True)
            append_csv(pd.DataFrame([dict(run_id=job.run_id, selection_month=job.selection_month,
                setup_id=job.setup_id, phase=job.phase, model=job.model, seed=int(job.seed),
                status=status, error=error, n_fit=len(fit), n_eval=len(evaluation),
                started_at_utc=start, ended_at_utc=stamp(), seconds=round(time.perf_counter()-timer, 6))]), output/'run_log.csv')
    require(failures == 0, f'{failures} failed runs; inspect run_log.csv. Outputs are incomplete.')
    predictions = pd.read_csv(output/'predictions.csv', parse_dates=['date','target_date'], float_precision='round_trip')
    checks = verify_predictions(predictions, plan, config)
    stored = pd.read_csv(output/'scores.csv', keep_default_na=False, float_precision='round_trip')
    recomputed = compute_scores(predictions)
    order = [*GROUP, 'scope', 'station']
    pd.testing.assert_frame_equal(stored.sort_values(order).reset_index(drop=True),
                                  recomputed.sort_values(order).reset_index(drop=True),
                                  **config['reproducibility'])
    checks['scores_recomputed_from_saved_predictions'] = True
    logs = pd.read_csv(output/'run_log.csv')
    require(logs['run_id'].is_unique and set(logs['run_id']) == set(plan['run_id']) and logs['status'].eq('ok').all(),
            'Incomplete run log.')
    checks['complete_successful_run_log'] = True
    counts = predictions.groupby('run_id').size().rename('actual_rows')
    compared = logs.set_index('run_id').join(counts)
    require(compared['actual_rows'].eq(compared['n_eval']).all(), 'Saved prediction count differs from run evaluation.')
    checks['saved_counts_match_logged_evaluation'] = True
    return checks


def environment(config_path):
    paths = ['src/stage8.py','src/features.py','src/stage6.py','src/stage5.py','src/rawdata.py','src/stage4.py','requirements.txt']
    try:
        git = subprocess.run(['git','rev-parse','HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip() or None
    except OSError:
        git = None
    return dict(python=sys.version, platform=platform.platform(), git_head=git,
                packages={d.metadata['Name']:d.version for d in metadata.distributions()},
                source_sha256={p:digest((ROOT/p).read_bytes()) for p in paths},
                config_sha256=digest(config_path.read_bytes()), command=sys.argv,
                thread_limit=1, threadpool_libraries=threadpool_info(), device='CPU', started_at_utc=stamp())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/stage8.json')
    parser.add_argument('--plan-only', action='store_true', help='Write frozen matrix without data or fitting.')
    parser.add_argument('--debug', action='store_true', help='Run June 2015 only (32 fits).')
    parser.add_argument('--sensitivity', action='store_true', help='Separate seed 43 experiment; not primary selection.')
    parser.add_argument('--output', type=Path, help='New or empty output directory; never overwrite a run.')
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8')); validate_config(config)
    seed = config['seed_policy']['sensitivity_seed' if args.sensitivity else 'primary_seed']
    months = [config['debug_month']] if args.debug else config['selection_months']
    name = 'sensitivity_seed43' if args.sensitivity else 'primary'
    if args.debug: name += '_debug'
    if args.plan_only: name += '_plan'
    output = args.output or ROOT/'reports/stage8'/name
    output.mkdir(parents=True, exist_ok=True)
    require(not any(output.iterdir()), f'Output directory is not empty: {output}; choose --output.')
    plan = make_plan(config, months, seed)
    write_csv(plan, output/'experiment_matrix.csv')
    write_json(output/'run_settings.json', dict(config=config, seed=seed, months=months, planned_runs=len(plan),
               mode='plan_only' if args.plan_only else 'debug' if args.debug else 'full',
               prediction_key=PRED_KEYS, score_group=GROUP, frozen_at_utc=stamp()))
    if args.plan_only:
        print(f'Plan: {len(plan)} model runs; {output}'); return
    env = environment(args.config)
    write_json(output/'environment.json', env)
    write_json(output/'status.json', {'status':'running','planned_runs':len(plan)})
    try:
        prechecks = check_data_and_preprocessing(config)
        check_metric_math()
        history_checks = check_all_histories(config)
        hourly, _, _, archive_checks = load_hourly_data(ROOT)
        daily = build_daily_inputs(hourly, config['features']['wind_direction_order'])
        targets_path = ROOT/'data/processed/daily_targets.csv'
        targets = pd.read_csv(targets_path, parse_dates=['date','target_date'])
        target_checks = verify_targets_match(targets, daily)
        env['data_sha256'] = {'data/raw/beijing.zip':digest((ROOT/'data/raw/beijing.zip').read_bytes()),
                              'data/processed/daily_targets.csv':digest(targets_path.read_bytes())}
        write_json(output/'environment.json', env)
        matrices, dictionary = build_matrices(daily, config, seed)
        write_csv(dictionary, output/'feature_dictionary.csv')
        checks = run_experiments(plan, matrices, daily, config, output)
        checks.update(stage6_preprocessing_checks=prechecks, history_preprocessing_checks=history_checks, stage4_target_agreement=target_checks, raw_data=archive_checks,
                      feature_matrix_rows={str(h):len(m[0]) for h,m in matrices.items()},
                      synthetic_metric_check=True)
        write_json(output/'checks.json', checks)
        write_json(output/'status.json', {'status':'complete', 'planned_runs':len(plan), 'completed_runs':len(plan)})
        print(f'Complete: {len(plan)} model runs. {output}')
    except BaseException as exc:
        write_json(output/'status.json', {'status':'incomplete','planned_runs':len(plan),
                   'error':f'{type(exc).__name__}: {exc}'})
        raise
    finally:
        env['finished_at_utc']=stamp(); write_json(output/'environment.json', env)


if __name__ == '__main__':
    main()

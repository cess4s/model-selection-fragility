"""Independently probe the Stage 8 feature and fit paths on actual UCI observations."""
import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import stage6
from audit_stage8 import MODELS, ROOT, WARMUP, bounds, check, raw_targets, read_json
from features import TARGET, build_daily_inputs
from rawdata import load_hourly_data
from stage8 import build_matrices, window_config

PROBES = {'2015-06': 'base', '2015-12': 'hist14', '2016-08': 'hist28'}


def audit_features(hourly, config, originals):
    wind = config['features']['wind_direction_order']
    observations = ['PM2.5', 'TEMP', 'PRES', 'DEWP', 'RAIN', 'WSPM']
    evidence = []
    for month, setup in PROBES.items():
        _, end_fit, _ = bounds(month, setup)
        cutoff = pd.Timestamp(end_fit) - pd.Timedelta(days=1)
        future = hourly['date'] > cutoff
        altered = hourly.copy()
        altered.loc[future, observations] = 1_000_000.0
        altered.loc[future, 'wd'] = 'S'
        changed, _ = build_matrices(build_daily_inputs(altered, wind), config, seed=42)
        for history, (before, columns) in originals.items():
            after, _ = changed[history]
            fields = list(dict.fromkeys(['station', 'date', 'target_date', *columns]))
            left = before.loc[before['date'] <= cutoff, fields].reset_index(drop=True)
            # Every already eligible key must keep its X values. Previously missing d+1 targets
            # may become eligible after the future perturbation, so compare using original keys.
            right = left[['station', 'date', 'target_date']].merge(
                after[fields], on=['station', 'date', 'target_date'], how='left', validate='one_to_one'
            )
            pd.testing.assert_frame_equal(left, right[fields], check_exact=True)
            evidence.append(dict(month=month, source_cutoff=str(cutoff.date()), history_days=history,
                                 past_feature_rows=len(left), future_hourly_rows=int(future.sum())))
    return evidence


def audit_fit(matrices, config, raw):
    evidence = []
    for month, setup in PROBES.items():
        history = int(setup.removeprefix('hist')) if setup.startswith('hist') else 7
        matrix, columns = matrices[history]
        start, cut, end = map(pd.Timestamp, bounds(month, setup))
        fit = matrix.loc[matrix['target_date'].ge(start) & matrix['target_date'].lt(cut)]
        evaluation = matrix.loc[matrix['target_date'].ge(cut) & matrix['target_date'].lt(end)]
        spec = window_config(config, history, 42)
        categories = spec['features']['categorical']
        numbers = [column for column in columns if column not in categories]
        training = fit[numbers].to_numpy()
        median = np.nanmedian(training, axis=0)
        filled = np.where(np.isnan(training), median, training)
        first = evaluation.loc[evaluation['station'].eq('Aotizhongxin')].iloc[0]
        actual = raw[first['station'], first['target_date'].date()]
        numerical_fit_checks = []
        for model in MODELS[1:]:
            pipeline = stage6.make_pipeline(model, columns, spec)
            effective = pipeline.named_steps['model'].get_params()
            check(all(effective[key] == value for key, value in config['models'][model].items()),
                  f'Effective hyperparameters differ: {month}, {model}')
            if model in ('Random Forest', 'XGBoost'):
                check(effective['random_state'] == 42, f'Effective random seed differs: {month}, {model}')
            with patch.object(stage6, 'make_pipeline', return_value=pipeline), patch.object(
                pipeline, 'fit', wraps=pipeline.fit
            ) as fitter, threadpool_limits(limits=1):
                prediction, preprocess = stage6.fit_predict(model, fit, evaluation, columns, spec)
            fitter.assert_called_once()
            fitted_x, fitted_y = fitter.call_args.args
            pd.testing.assert_frame_equal(fitted_x, fit[columns])
            pd.testing.assert_series_equal(fitted_y, fit[TARGET])
            check(np.isfinite(prediction).all(), f'Invalid predictions: {month}, {model}')
            numeric = preprocess.named_transformers_['numeric'].named_steps
            np.testing.assert_allclose(numeric['median'].statistics_, median, atol=1e-9, rtol=1e-9)
            if model == 'Ridge':
                np.testing.assert_allclose(numeric['scale'].mean_, filled.mean(axis=0), atol=1e-9, rtol=1e-9)
                np.testing.assert_allclose(numeric['scale'].var_, filled.var(axis=0), atol=1e-9, rtol=1e-9)
            learned = preprocess.named_transformers_['categorical'].categories_
            for column, values in zip(categories, learned):
                np.testing.assert_array_equal(values, np.sort(fit[column].unique()))
            numerical_fit_checks.append(model)
        missing = evaluation.iloc[:1].copy()
        missing.loc[:, 'pm25_lag_0'] = np.nan
        predicted, _ = stage6.fit_predict('Persistence', fit, missing, columns, spec)
        np.testing.assert_allclose(predicted[0], np.nanmedian(fit['pm25_observed']))
        np.testing.assert_allclose(first[TARGET], actual, atol=1e-9, rtol=1e-9)
        evidence.append(dict(month=month, setup=setup, history_days=history, training_rows=len(fit),
                             evaluation_rows=len(evaluation), station=first['station'],
                             target_date=str(first['target_date'].date()), raw_target=actual,
                             fitted_models=numerical_fit_checks, persistence_fallback_verified=True))
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'reports/stage8/kisi3/runtime_audit.json')
    args = parser.parse_args()
    config = read_json(ROOT/'configs/stage8.json')
    raw = raw_targets(ROOT/'data/raw/beijing.zip')
    hourly, *_ = load_hourly_data(ROOT)
    daily = build_daily_inputs(hourly, config['features']['wind_direction_order'])
    matrices, _ = build_matrices(daily, config, 42)
    expected = {key: value for key, value in raw.items() if key[1] >= WARMUP}
    coverage = {}
    for history, (matrix, _) in matrices.items():
        keys = list(zip(matrix['station'], matrix['target_date'].dt.date))
        check(len(keys) == len(expected) and set(keys) == expected.keys(), f'{history}-day matrix coverage')
        np.testing.assert_allclose(matrix[TARGET], [expected[key] for key in keys], atol=1e-9, rtol=1e-9)
        coverage[str(history)] = len(keys)
    features = audit_features(hourly, config, matrices)
    fitting = audit_fit(matrices, config, raw)
    pins = [line.split('==')[0] for line in (ROOT/'requirements.txt').read_text().splitlines() if '==' in line]
    report = dict(python=platform.python_version(), platform=platform.system(),
                  packages={package: version(package) for package in pins},
                  verified_matrix_keys_by_history=coverage,
                  future_perturbation=features, training_only_fit=fitting)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'{len(features)} feature checks and {len(fitting)} training-only probes passed.')


if __name__ == '__main__':
    main()

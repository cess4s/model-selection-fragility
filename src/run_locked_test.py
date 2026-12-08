"""Execute and evaluate the pre-registered frozen protocol on the locked 6-month test period.

Reuses the exact frozen models, hyperparameters, features, 7 setups, forward_common
12-month/7-day refit, tie-break rules, and A/B/C selection rules from configs/stage8.json
and configs/stage8_kisi2_protocol.json over 2016-09 .. 2017-02 without modifying Stage 8 files.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from analyze_stage8_kisi2 import (  # noqa: E402
    build_selection_and_forward_tables,
    recompute_macro_scores_from_predictions,
    safe_spearman,
    verify_selection_blindness_counterfactual,
)
from features import KEYS, TARGET, build_daily_inputs, build_features  # noqa: E402
from rawdata import digest, load_hourly_data  # noqa: E402
from stage5 import verify_targets_match  # noqa: E402
from stage6 import (  # noqa: E402
    check_data_and_preprocessing,
    check_metric_math,
    fit_predict,
    require,
    split_bounds,
)
from stage8 import (  # noqa: E402
    GROUP,
    MODELS,
    PRED_KEYS,
    append_csv,
    check_all_histories,
    compute_scores,
    environment,
    split_records,
    stamp,
    validate_config,
    window_config,
    write_csv,
    write_json,
)

LOCKED_MONTHS = ['2016-09', '2016-10', '2016-11', '2016-12', '2017-01', '2017-02']
HORIZON_END_DEFAULT = '2017-03-01'
DEFAULT_CONFIG = ROOT / 'configs' / 'locked_test.json'


def load_frozen_configs(locked_config_path: Path = DEFAULT_CONFIG) -> tuple[dict, dict, dict]:
    """Load and cross-validate locked_test.json against frozen Stage 8 configs."""
    locked_cfg = json.loads(locked_config_path.read_text(encoding='utf-8'))
    stage8_cfg = json.loads((ROOT / locked_cfg['base_stage8_config']).read_text(encoding='utf-8'))
    protocol_cfg = json.loads((ROOT / locked_cfg['base_protocol_config']).read_text(encoding='utf-8'))

    validate_config(stage8_cfg)
    require(locked_cfg['selection_months'] == LOCKED_MONTHS, 'Locked test months must match 2016-09..2017-02.')
    require(locked_cfg['horizon_end_exclusive'] == HORIZON_END_DEFAULT, 'Horizon end must be 2017-03-01.')
    require(locked_cfg['chronological_test_rollout'] is True, 'Chronological test rollout must be enabled.')
    require(protocol_cfg['simplicity_order'] == stage8_cfg['selection']['tie_order'],
            'Simplicity order mismatch between Stage 8 config and Person 2 protocol.')
    require(float(protocol_cfg['ranking_and_selection']['tie_atol']) == float(stage8_cfg['selection']['tie_atol']),
            'Tie tolerance mismatch between Stage 8 config and Person 2 protocol.')
    return locked_cfg, stage8_cfg, protocol_cfg


def make_locked_plan(stage8_cfg: dict, months: list[str], seed: int, horizon_end_exclusive: str) -> pd.DataFrame:
    """Build the causal 192-run experiment plan (6 months x 8 setups x 4 models)."""
    horizon_ts = pd.Timestamp(horizon_end_exclusive)
    rows = []
    for month in months:
        for setup in [*stage8_cfg['setups'], dict(stage8_cfg['forward_setup'], claim='common forward reference')]:
            forward = setup['id'] == 'forward_common'
            phase = 'forward' if forward else 'validation'
            dates = dict(stage8_cfg['dates'])
            if not forward:
                dates.update(training_months=setup['training_months'], validation_months=setup['validation_months'])
            bounds = split_bounds(month, dates)
            fit_start, fit_end = bounds['refit' if forward else 'train']
            eval_start, eval_end = bounds[phase]
            for model in MODELS:
                rows.append(dict(
                    run_id=f'{month}__{setup["id"]}__{model.replace(" ", "_")}__s{seed}',
                    selection_month=month,
                    setup_id=setup['id'],
                    phase=phase,
                    model=model,
                    seed=seed,
                    claim=setup['claim'],
                    training_months=12 if forward else setup['training_months'],
                    validation_months=0 if forward else setup['validation_months'],
                    history_days=setup['history_days'],
                    fit_start=fit_start,
                    fit_end_exclusive=fit_end,
                    eval_start=eval_start,
                    eval_end_exclusive=eval_end,
                    forward_start=bounds['forward'][0],
                    forward_end_exclusive=bounds['forward'][1],
                    primary_metric='station_macro_mae_ug_m3',
                    secondary_metric='station_macro_rmse_ug_m3',
                    hyperparameters=json.dumps(stage8_cfg['models'][model], sort_keys=True, ensure_ascii=False),
                    expected_output='predictions.csv; scores.csv; splits.csv; coverage.csv; run_log.csv',
                ))
    plan = pd.DataFrame(rows)
    require(plan['run_id'].is_unique and len(plan) == len(months) * 32, 'Incomplete locked-test plan.')
    require(plan['fit_end_exclusive'].le(plan['eval_start']).all(), 'Overlapping fit/evaluation dates.')
    require(plan['eval_end_exclusive'].le(horizon_ts).all(), 'Plan exceeds horizon_end_exclusive.')
    val = plan['phase'].eq('validation')
    require(plan.loc[val, 'eval_end_exclusive'].eq(plan.loc[val, 'forward_start']).all(),
            'Validation must end at forward_start.')
    fwd = plan['phase'].eq('forward')
    require(plan.loc[fwd, 'fit_end_exclusive'].eq(plan.loc[fwd, 'forward_start']).all(),
            'Forward common refit must end at forward_start.')
    return plan


def build_locked_matrices(daily: pd.DataFrame, stage8_cfg: dict, seed: int, horizon_end_exclusive: str) -> tuple[dict, pd.DataFrame]:
    """Build causal 7/14/28-day feature matrices strictly before horizon_end_exclusive."""
    horizon_ts = pd.Timestamp(horizon_end_exclusive)
    scoped = daily.loc[daily['target_date'].lt(horizon_ts)].copy()
    matrices, dictionaries = {}, []
    for history in (7, 14, 28):
        spec = window_config(stage8_cfg, history, seed)
        matrix, dictionary = build_features(scoped, spec)
        matrix = matrix.sort_values(['station', 'target_date']).reset_index(drop=True)
        require(not matrix.duplicated(['station', 'target_date']).any(), 'Duplicate matrix keys.')
        require(matrix['target_date'].eq(matrix['date'] + pd.Timedelta(days=1)).all(), 'Target is not d+1.')
        require(matrix['target_date'].lt(horizon_ts).all(), 'Target exceeds horizon_end_exclusive.')
        require(np.isfinite(matrix[TARGET]).all(), 'Invalid target in matrix.')
        matrices[history] = (matrix, dictionary['feature'].tolist())
        dictionaries.append(dictionary.assign(history_days=history))
    return matrices, pd.concat(dictionaries, ignore_index=True)


def verify_locked_predictions(predictions: pd.DataFrame, plan: pd.DataFrame, horizon_end_exclusive: str) -> dict:
    """Verify prediction integrity, common keys/targets, and strict temporal boundaries."""
    horizon_ts = pd.Timestamp(horizon_end_exclusive)
    require(not predictions.empty, 'No predictions produced.')
    require(not predictions.duplicated(PRED_KEYS).any(), 'Duplicate prediction key.')
    require(np.isfinite(predictions[['y_true', 'y_pred']]).all().all(), 'Non-finite prediction.')
    require(predictions['target_date'].eq(predictions['date'] + pd.Timedelta(days=1)).all(), 'Invalid target date.')
    require(predictions['target_date'].lt(horizon_ts).all(), 'Prediction exceeds horizon_end_exclusive.')
    actual = set(map(tuple, predictions[GROUP].drop_duplicates().to_numpy()))
    expected = set(map(tuple, plan[GROUP].to_numpy()))
    require(actual == expected, 'Missing or extra model runs.')
    for (_, _, _, _), rows in predictions.groupby(['selection_month', 'setup_id', 'phase', 'seed'], sort=False):
        reference = None
        for model in MODELS:
            current = (
                rows.loc[rows['model'].eq(model), ['station', 'date', 'target_date', 'y_true']]
                .sort_values(['station', 'target_date'])
                .reset_index(drop=True)
            )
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
        require(not rows.empty and rows['target_date'].ge(row.eval_start).all()
                and rows['target_date'].lt(row.eval_end_exclusive).all(), f'Evaluation boundary: {row.run_id}')
    return {
        'unique_prediction_keys': True,
        'common_model_keys_and_targets': True,
        'all_planned_runs_present': True,
        'target_date_d_plus_1': True,
        'horizon_end_respected': True,
        'evaluation_bounds_valid': True,
        'prediction_rows': len(predictions),
        'completed_model_runs': len(plan),
    }


def run_locked_experiments(
    plan: pd.DataFrame,
    matrices: dict,
    daily: pd.DataFrame,
    stage8_cfg: dict,
    output: Path,
    horizon_end_exclusive: str,
) -> dict:
    """Execute all planned fits and write Stage-8-compatible artifacts."""
    stations = set(daily['station'])
    split_rows, coverage_rows = [], []
    failures = 0
    for (_, _, _, _), group in plan.groupby(['selection_month', 'setup_id', 'phase', 'seed'], sort=False):
        row = next(group.itertuples(index=False))
        matrix, columns = matrices[row.history_days]
        fit = matrix.loc[matrix['target_date'].ge(row.fit_start) & matrix['target_date'].lt(row.fit_end_exclusive)].copy()
        evaluation = matrix.loc[matrix['target_date'].ge(row.eval_start) & matrix['target_date'].lt(row.eval_end_exclusive)].copy()
        records, coverage = split_records(row, fit, evaluation, daily, stations, matrices[7][0])
        split_rows.extend(records)
        coverage_rows.extend(coverage)
        print(f'{row.selection_month} {row.setup_id} ({len(fit)} fit / {len(evaluation)} eval)', flush=True)
        for job in group.itertuples(index=False):
            start = stamp()
            timer = time.perf_counter()
            status, error = 'ok', ''
            try:
                require(not fit.empty and not evaluation.empty, 'Empty fit or evaluation.')
                require(fit['target_date'].max() < evaluation['target_date'].min(), 'Temporal overlap.')
                require(set(fit['station']) == stations and set(evaluation['station']) == stations,
                        'Missing station in fit/evaluation.')
                spec = window_config(stage8_cfg, job.history_days, int(job.seed))
                with threadpool_limits(limits=1):
                    values, _ = fit_predict(job.model, fit, evaluation, columns, spec)
                values = np.asarray(values, dtype=np.float64)
                require(values.shape == (len(evaluation),) and np.isfinite(values).all(), 'Invalid prediction.')
                pred = evaluation[KEYS + [TARGET]].rename(columns={TARGET: 'y_true'}).assign(
                    run_id=job.run_id,
                    selection_month=job.selection_month,
                    setup_id=job.setup_id,
                    model=job.model,
                    phase=job.phase,
                    seed=int(job.seed),
                    history_days=job.history_days,
                    y_pred=values,
                )
                append_csv(pred[['run_id', *GROUP, 'history_days', *KEYS, 'y_true', 'y_pred']], output / 'predictions.csv')
                append_csv(compute_scores(pred), output / 'scores.csv')
            except Exception as exc:
                status, error = 'failed', f'{type(exc).__name__}: {exc}'
                failures += 1
                print(f'  FAILED {job.model}: {error}', file=sys.stderr, flush=True)
            append_csv(pd.DataFrame([dict(
                run_id=job.run_id,
                selection_month=job.selection_month,
                setup_id=job.setup_id,
                phase=job.phase,
                model=job.model,
                seed=int(job.seed),
                status=status,
                error=error,
                n_fit=len(fit),
                n_eval=len(evaluation),
                started_at_utc=start,
                ended_at_utc=stamp(),
                seconds=round(time.perf_counter() - timer, 6),
            )]), output / 'run_log.csv')

    write_csv(pd.DataFrame(split_rows), output / 'splits.csv')
    write_csv(pd.DataFrame(coverage_rows), output / 'coverage.csv')
    require(failures == 0, f'{failures} failed runs; inspect run_log.csv.')

    predictions = pd.read_csv(output / 'predictions.csv', parse_dates=['date', 'target_date'])
    checks = verify_locked_predictions(predictions, plan, horizon_end_exclusive)
    stored = pd.read_csv(output / 'scores.csv', keep_default_na=False)
    recomputed = compute_scores(predictions)
    order = [*GROUP, 'scope', 'station']
    pd.testing.assert_frame_equal(
        stored.sort_values(order).reset_index(drop=True),
        recomputed.sort_values(order).reset_index(drop=True),
        **stage8_cfg['reproducibility'],
    )
    checks['scores_recomputed_from_saved_predictions'] = True
    logs = pd.read_csv(output / 'run_log.csv')
    require(logs['run_id'].is_unique and set(logs['run_id']) == set(plan['run_id']) and logs['status'].eq('ok').all(),
            'Incomplete run log.')
    checks['complete_successful_run_log'] = True
    counts = predictions.groupby('run_id').size().rename('actual_rows')
    compared = logs.set_index('run_id').join(counts)
    require(compared['actual_rows'].eq(compared['n_eval']).all(), 'Saved prediction count differs from run evaluation.')
    checks['saved_counts_match_logged_evaluation'] = True
    return checks


def execute_seed_package(
    locked_cfg: dict,
    stage8_cfg: dict,
    seed: int,
    output: Path,
    daily: pd.DataFrame,
    archive_checks: dict,
    target_checks: dict,
    prechecks: dict,
    history_checks: dict,
) -> None:
    """Run and verify one full locked-test seed directory."""
    months = locked_cfg['selection_months']
    horizon = locked_cfg['horizon_end_exclusive']
    output.mkdir(parents=True, exist_ok=True)
    require(not any(output.iterdir()), f'Output directory is not empty: {output}')

    plan = make_locked_plan(stage8_cfg, months, seed, horizon)
    write_csv(plan, output / 'experiment_matrix.csv')
    write_json(output / 'run_settings.json', dict(
        locked_config=locked_cfg,
        frozen_stage8_config=stage8_cfg,
        seed=seed,
        months=months,
        planned_runs=len(plan),
        mode='locked_final_test',
        prediction_key=PRED_KEYS,
        score_group=GROUP,
        frozen_at_utc=stamp(),
    ))
    env = environment(ROOT / locked_cfg['base_stage8_config'])
    env['locked_test_config_sha256'] = digest(DEFAULT_CONFIG.read_bytes())
    env['data_sha256'] = {
        'data/raw/beijing.zip': digest((ROOT / 'data/raw/beijing.zip').read_bytes()),
        'data/processed/daily_targets.csv': digest((ROOT / 'data/processed/daily_targets.csv').read_bytes()),
    }
    write_json(output / 'environment.json', env)
    write_json(output / 'status.json', {'status': 'running', 'planned_runs': len(plan)})
    try:
        matrices, dictionary = build_locked_matrices(daily, stage8_cfg, seed, horizon)
        write_csv(dictionary, output / 'feature_dictionary.csv')
        checks = run_locked_experiments(plan, matrices, daily, stage8_cfg, output, horizon)
        checks.update(
            stage6_preprocessing_checks=prechecks,
            history_preprocessing_checks=history_checks,
            stage4_target_agreement=target_checks,
            raw_data=archive_checks,
            feature_matrix_rows={str(h): len(m[0]) for h, m in matrices.items()},
            synthetic_metric_check=True,
        )
        write_json(output / 'checks.json', checks)
        write_json(output / 'status.json', {'status': 'complete', 'planned_runs': len(plan), 'completed_runs': len(plan)})
    except BaseException as exc:
        write_json(output / 'status.json', {'status': 'incomplete', 'planned_runs': len(plan), 'error': f'{type(exc).__name__}: {exc}'})
        raise
    finally:
        env['finished_at_utc'] = stamp()
        write_json(output / 'environment.json', env)


def validate_locked_package_for_analysis(
    input_dir: Path,
    locked_cfg: dict,
    protocol_cfg: dict,
    expected_seed: int,
) -> tuple[dict, dict]:
    """Adapt Person 2 fail-closed validation to the 6 locked test months."""
    adapted_protocol = dict(protocol_cfg)
    adapted_protocol['selection_months'] = list(locked_cfg['selection_months'])
    adapted_protocol['locked_test_start'] = locked_cfg['horizon_end_exclusive']
    adapted_protocol['missing_or_failed_run_policy'] = dict(protocol_cfg['missing_or_failed_run_policy'])
    n_months = len(locked_cfg['selection_months'])
    adapted_protocol['missing_or_failed_run_policy'].update(
        expected_total_runs=n_months * 32,
        expected_validation_macro_rows=n_months * 7 * 4,
        expected_forward_macro_rows=n_months * 4,
    )
    from analyze_stage8_kisi2 import validate_and_load_run_package
    return validate_and_load_run_package(input_dir, adapted_protocol, expected_seed=expected_seed), adapted_protocol


def summarize_locked_test(
    primary_dir: Path,
    sens_dir: Path,
    out_dir: Path,
    locked_cfg: dict,
    protocol_cfg: dict,
) -> dict:
    """Compute frozen A/B/C, F(t), R(t), RMSE, and seed-43 sensitivity on the 6 test months."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle42, adapted = validate_locked_package_for_analysis(primary_dir, locked_cfg, protocol_cfg, expected_seed=42)
    tables42 = build_selection_and_forward_tables(bundle42, adapted)
    blindness = verify_selection_blindness_counterfactual(bundle42, adapted, tables42)

    fr_df = tables42['fr_table']
    abc_df = tables42['abc_forward_mae_table']
    paired_df = tables42['paired_differences_table']
    sel_df = tables42['monthly_selection_table']

    fwd_macro = bundle42['fwd_macro']
    rmse_piv = fwd_macro.pivot(index='selection_month', columns='model', values='rmse').loc[locked_cfg['selection_months']]
    for rule in ('A', 'B', 'C'):
        expected_rmse = [float(rmse_piv.loc[row.selection_month, getattr(row, rule)]) for row in abc_df.itertuples(index=False)]
        np.testing.assert_allclose(abc_df[f'{rule}_forward_rmse'].to_numpy(), expected_rmse, atol=1e-12)

    bundle43, _ = validate_locked_package_for_analysis(sens_dir, locked_cfg, protocol_cfg, expected_seed=43)
    tables43 = build_selection_and_forward_tables(bundle43, adapted)
    p42 = tables42['reconciliation_table'].set_index('selection_month')
    p43 = tables43['reconciliation_table'].set_index('selection_month')
    seed43_rows = []
    for month in locked_cfg['selection_months']:
        r42, r43 = p42.loc[month], p43.loc[month]
        seed43_rows.append({
            'selection_month': month,
            'A_seed42': r42['A'], 'A_seed43': r43['A'], 'A_changed': r42['A'] != r43['A'],
            'B_seed42': r42['B'], 'B_seed43': r43['B'], 'B_changed': r42['B'] != r43['B'],
            'C_seed42': r42['C'], 'C_seed43': r43['C'], 'C_changed': r42['C'] != r43['C'],
            'F_seed42': float(r42['F']), 'F_seed43': float(r43['F']),
            'F_changed': not np.isclose(float(r42['F']), float(r43['F']), atol=1e-12),
            'R_seed42': float(r42['R']), 'R_seed43': float(r43['R']),
            'delta_R_seed43_minus_seed42': float(r43['R']) - float(r42['R']),
        })
    seed43_df = pd.DataFrame(seed43_rows)

    write_csv(tables42['setup_validation_details'], out_dir / 'setup_validation_details.csv')
    write_csv(sel_df, out_dir / 'monthly_selection_table.csv')
    write_csv(fr_df, out_dir / 'fr_table.csv')
    write_csv(abc_df, out_dir / 'abc_forward_mae_table.csv')
    write_csv(paired_df, out_dir / 'paired_differences_table.csv')
    write_csv(rmse_piv.reset_index(), out_dir / 'forward_rmse_table.csv')
    write_csv(seed43_df, out_dir / 'seed43_sensitivity_comparison.csv')

    n_months = len(locked_cfg['selection_months'])
    models = protocol_cfg['simplicity_order']
    cand_mae = {m: float(abc_df[f"{m.replace(' ', '_')}_forward_mae"].mean()) for m in models}
    cand_rmse = {m: float(rmse_piv[m].mean()) for m in models}
    rule_mae = {r: float(abc_df[f'{r}_forward_mae'].mean()) for r in ('A', 'B', 'C')}
    rule_mae['retrospective_oracle'] = float(abc_df['retrospective_min_forward_mae'].mean())
    rule_rmse = {r: float(abc_df[f'{r}_forward_rmse'].mean()) for r in ('A', 'B', 'C')}
    rule_rmse['retrospective_oracle'] = float(rmse_piv.min(axis=1).mean())

    summary = {
        'n_months': n_months,
        'months': locked_cfg['selection_months'],
        'total_forward_rows': int(abc_df['n_rows'].sum()),
        'selection_counts': {r: dict(Counter(sel_df[r])) for r in ('A', 'B', 'C')},
        'fragility_F': {
            'mean': float(fr_df['F'].mean()),
            'median': float(fr_df['F'].median()),
            'min': float(fr_df['F'].min()),
            'max': float(fr_df['F'].max()),
            'nonzero_months': int((fr_df['F'] > 0).sum()),
        },
        'regret_R': {
            'mean': float(fr_df['R'].mean()),
            'median': float(fr_df['R'].median()),
            'min': float(fr_df['R'].min()),
            'max': float(fr_df['R'].max()),
            'zero_months': int((fr_df['R'] == 0).sum()),
        },
        'spearman_F_vs_R_descriptive_n6': safe_spearman(fr_df['F'].to_numpy(), fr_df['R'].to_numpy()),
        'candidate_forward_mae_mean': cand_mae,
        'candidate_forward_rmse_mean': cand_rmse,
        'rule_forward_mae_mean': rule_mae,
        'rule_forward_rmse_mean': rule_rmse,
        'mean_paired_deltas': {
            col: float(paired_df[col].mean())
            for col in (
                'delta_mae_B_minus_A',
                'delta_mae_C_minus_A',
                'delta_mae_C_minus_B',
                'delta_mae_A_minus_Persistence',
                'delta_mae_B_minus_Persistence',
                'delta_mae_C_minus_Persistence',
            )
        },
        'seed43_changes': {
            'A_changed_months': int(seed43_df['A_changed'].sum()),
            'B_changed_months': int(seed43_df['B_changed'].sum()),
            'C_changed_months': int(seed43_df['C_changed'].sum()),
            'F_changed_months': int(seed43_df['F_changed'].sum()),
        },
        'verification': {**bundle42['checks'], **blindness},
    }
    write_json(out_dir / 'summary.json', summary)

    lines = [
        '# Locked 6-Month Final Test Evaluation (2016-09 – 2017-02)',
        '',
        f"**Status:** Complete (`seed = 42` primary + `seed = 43` sensitivity; `192/192` model runs per seed; `{summary['total_forward_rows']}` forward target station-days across 12 stations).",
        '',
        'Executed under the **frozen Stage 8 protocol** (`configs/stage8.json`, `configs/stage8_kisi2_protocol.json`) with chronological rolling rollout (`target_date < 2017-03-01`; prior months enter subsequent training/validation strictly causally). Note that with `n = 6` months, correlations and summaries are descriptive out-of-sample checks.',
        '',
        '## 1. Monthly Selections, Fragility F(t), Forward Loss R(t), and A/B/C MAE (µg/m³)',
        '',
        '| Month | Rows | A | B | C | F(t) | Pers | Ridge | RF | XGB | MAE(A) | MAE(B) | MAE(C) | R(t) |',
        '|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    short = {'Persistence': 'Pers', 'Ridge': 'Ridge', 'Random Forest': 'RF', 'XGBoost': 'XGB'}
    for abc, fr in zip(abc_df.itertuples(index=False), fr_df.itertuples(index=False)):
        lines.append(
            f'| {abc.selection_month} | {abc.n_rows} | {short[abc.A]} | {short[abc.B]} | {short[abc.C]} | '
            f'{fr.F:.3f} | {abc.Persistence_forward_mae:.3f} | {abc.Ridge_forward_mae:.3f} | '
            f'{abc.Random_Forest_forward_mae:.3f} | {abc.XGBoost_forward_mae:.3f} | '
            f'{abc.A_forward_mae:.3f} | {abc.B_forward_mae:.3f} | {abc.C_forward_mae:.3f} | {fr.R:.3f} |'
        )
    lines.extend([
        '',
        '## 2. 6-Month Mean Forward MAE & RMSE Summary',
        '',
        f"- **Candidates (MAE / RMSE):** Persistence `{cand_mae['Persistence']:.3f}` / `{cand_rmse['Persistence']:.3f}`, "
        f"Ridge `{cand_mae['Ridge']:.3f}` / `{cand_rmse['Ridge']:.3f}`, "
        f"Random Forest `{cand_mae['Random Forest']:.3f}` / `{cand_rmse['Random Forest']:.3f}`, "
        f"XGBoost `{cand_mae['XGBoost']:.3f}` / `{cand_rmse['XGBoost']:.3f}`.",
        f"- **Selection Rules (MAE / RMSE):** Rule A `{rule_mae['A']:.3f}` / `{rule_rmse['A']:.3f}`, "
        f"Rule B `{rule_mae['B']:.3f}` / `{rule_rmse['B']:.3f}`, "
        f"Rule C `{rule_mae['C']:.3f}` / `{rule_rmse['C']:.3f}` (retrospective oracle MAE: `{rule_mae['retrospective_oracle']:.3f}`).",
        f"- **Paired ΔMAE means:** `B - A = {summary['mean_paired_deltas']['delta_mae_B_minus_A']:+.3f}`, "
        f"`C - A = {summary['mean_paired_deltas']['delta_mae_C_minus_A']:+.3f}`, "
        f"`A - Persistence = {summary['mean_paired_deltas']['delta_mae_A_minus_Persistence']:+.3f}` µg/m³.",
        f"- **Fragility & Regret (`n = 6`):** Mean `F(t) = {summary['fragility_F']['mean']:.3f}`, "
        f"Mean `R(t) = {summary['regret_R']['mean']:.3f}` µg/m³, descriptive Spearman `(F, R) = {summary['spearman_F_vs_R_descriptive_n6']:.3f}`.",
        f"- **Seed 43 sensitivity (`6` months):** A changed `{summary['seed43_changes']['A_changed_months']}/6`, "
        f"B `{summary['seed43_changes']['B_changed_months']}/6`, C `{summary['seed43_changes']['C_changed_months']}/6`, "
        f"F(t) `{summary['seed43_changes']['F_changed_months']}/6`.",
        '',
    ])
    (out_dir / 'README.md').write_text('\n'.join(lines), encoding='utf-8')
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--output-root', type=Path)
    args = parser.parse_args()

    locked_cfg, stage8_cfg, protocol_cfg = load_frozen_configs(args.config)
    out_root = args.output_root or (ROOT / locked_cfg['output_root'])
    if args.plan_only:
        out_root.mkdir(parents=True, exist_ok=True)
        plan42 = make_locked_plan(stage8_cfg, locked_cfg['selection_months'], 42, locked_cfg['horizon_end_exclusive'])
        write_csv(plan42, out_root / 'experiment_matrix_plan.csv')
        print(f'Locked test plan validated: {len(plan42)} runs -> {out_root}')
        return

    prechecks = check_data_and_preprocessing(stage8_cfg)
    check_metric_math()
    history_checks = check_all_histories(stage8_cfg)
    hourly, _, _, archive_checks = load_hourly_data(ROOT)
    daily = build_daily_inputs(hourly, stage8_cfg['features']['wind_direction_order'])
    targets = pd.read_csv(ROOT / 'data/processed/daily_targets.csv', parse_dates=['date', 'target_date'])
    target_checks = verify_targets_match(targets, daily)

    primary_dir = out_root / 'primary'
    sens_dir = out_root / 'sensitivity_seed43'
    analysis_dir = out_root / 'analysis'

    execute_seed_package(locked_cfg, stage8_cfg, 42, primary_dir, daily, archive_checks, target_checks, prechecks, history_checks)
    execute_seed_package(locked_cfg, stage8_cfg, 43, sens_dir, daily, archive_checks, target_checks, prechecks, history_checks)
    summary = summarize_locked_test(primary_dir, sens_dir, analysis_dir, locked_cfg, protocol_cfg)
    print(f"Locked 6-month final test complete -> {analysis_dir}")
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

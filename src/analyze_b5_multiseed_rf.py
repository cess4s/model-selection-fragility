"""Step B5: Multi-seed (42..51) Random Forest variance analysis vs. analytic selection fragility."""
import json
import os
import pickle
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from analyze_b4_ridge_and_refit import macro_mae_rmse_from_frame  # noqa: E402
from analyze_stage8_kisi2 import (  # noqa: E402
    rank_candidates_within_setup,
    safe_spearman,
    select_abc_for_month,
    validate_and_load_run_package,
)
from features import TARGET, build_daily_inputs, build_features  # noqa: E402
from rawdata import load_hourly_data  # noqa: E402
from run_locked_test import (  # noqa: E402
    ROOT,
    load_frozen_configs,
    validate_locked_package_for_analysis,
)
from stage6 import fit_predict, split_bounds  # noqa: E402
from stage8 import window_config  # noqa: E402

DEFAULT_OUTPUT = ROOT / 'reports' / 'b5_multiseed_rf'
ALL_SEEDS = tuple(range(42, 52))  # 10 seeds total: committed 42, 43 + simulated 44..51
SIMULATED_SEEDS = tuple(range(44, 52))

_WORKER_MATRICES = None
_WORKER_STAGE8_CFG = None


def _init_worker(matrices_or_path: dict | str | Path, stage8_cfg: dict | None = None) -> None:
    global _WORKER_MATRICES, _WORKER_STAGE8_CFG
    if isinstance(matrices_or_path, (str, Path)):
        with open(matrices_or_path, 'rb') as f:
            _WORKER_MATRICES, _WORKER_STAGE8_CFG = pickle.load(f)
    else:
        _WORKER_MATRICES = matrices_or_path
        _WORKER_STAGE8_CFG = stage8_cfg


def _run_rf_month_seed_worker(task: tuple) -> list[dict]:
    """Run all 8 frozen setups (Random Forest, n_jobs=1, threadpool=1) for one (month, seed)."""
    month, period, setups, seed = task
    results = []
    for setup_id, phase, train_months, val_months, history_days in setups:
        matrix, columns = _WORKER_MATRICES[history_days]
        dates_cfg = dict(
            _WORKER_STAGE8_CFG['dates'],
            training_months=train_months,
            validation_months=val_months,
        )
        bounds = split_bounds(month, dates_cfg)
        fit_start, fit_end = bounds['refit' if phase == 'forward' else 'train']
        eval_start, eval_end = bounds[phase]

        train = matrix.loc[matrix['target_date'].ge(fit_start) & matrix['target_date'].lt(fit_end)]
        evaluation = matrix.loc[matrix['target_date'].ge(eval_start) & matrix['target_date'].lt(eval_end)]
        spec = window_config(_WORKER_STAGE8_CFG, history_days, int(seed))
        with threadpool_limits(limits=1):
            preds, _ = fit_predict('Random Forest', train, evaluation, columns, spec)

        frame = evaluation[['station', 'target_date', TARGET]].rename(columns={TARGET: 'y_true'}).assign(y_pred=preds)
        mae, rmse, bias = macro_mae_rmse_from_frame(frame)
        results.append({
            'period': period,
            'selection_month': month,
            'setup_id': setup_id,
            'phase': phase,
            'seed': int(seed),
            'n_rows': int(len(evaluation)),
            'mae': mae,
            'rmse': rmse,
            'mean_bias': bias,
            'y_pred': np.asarray(preds, dtype=float),
        })
    return results


def pairwise_seed_flip_rate(labels: list[str]) -> float:
    """Exact fraction of distinct seed pairs whose selected model differs."""
    n = len(labels)
    if n < 2:
        return 0.0
    diffs = sum(1 for a, b in combinations(labels, 2) if a != b)
    return float(diffs / (n * (n - 1) / 2))


def summarize_multiseed_selections(
    det_macro: pd.DataFrame,
    rf_macro: pd.DataFrame,
    protocol_by_period: dict[str, dict],
    period_months: dict[str, list[str]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run A/B/C/F/R selection across every seed (42..51) under MAE and RMSE."""
    models = list(next(iter(protocol_by_period.values()))['simplicity_order'])
    tie_atol = float(next(iter(protocol_by_period.values()))['ranking_and_selection']['tie_atol'])

    # Lookup deterministic scores (Persistence, Ridge, XGBoost) once per (month, setup_id, phase, model)
    det_lookup: dict[tuple[str, str, str, str], tuple[float, float]] = {}
    for r in det_macro.itertuples(index=False):
        det_lookup[(r.selection_month, r.setup_id, r.phase, r.model)] = (float(r.mae), float(r.rmse))

    rf_lookup: dict[tuple[int, str, str, str], tuple[float, float]] = {}
    for r in rf_macro.itertuples(index=False):
        rf_lookup[(int(r.seed), r.selection_month, r.setup_id, r.phase)] = (float(r.mae), float(r.rmse))

    seeds = sorted(rf_macro['seed'].unique().tolist())
    monthly_seed_rows: list[dict] = []

    for period_name, months in period_months.items():
        prot = protocol_by_period[period_name]
        val_setups = list(prot['validation_setups'])
        fwd_id = prot['forward_setup']['id']
        for seed in seeds:
            for month in months:
                val_mae_map: dict[str, dict[str, float]] = {s: {} for s in val_setups}
                val_rmse_map: dict[str, dict[str, float]] = {s: {} for s in val_setups}
                for s in val_setups:
                    for mdl in models:
                        if mdl == 'Random Forest':
                            mae_v, rmse_v = rf_lookup[(seed, month, s, 'validation')]
                        else:
                            mae_v, rmse_v = det_lookup[(month, s, 'validation', mdl)]
                        val_mae_map[s][mdl] = mae_v
                        val_rmse_map[s][mdl] = rmse_v

                fwd_mae_map = {
                    mdl: (
                        rf_lookup[(seed, month, fwd_id, 'forward')][0]
                        if mdl == 'Random Forest'
                        else det_lookup[(month, fwd_id, 'forward', mdl)][0]
                    )
                    for mdl in models
                }
                fwd_rmse_map = {
                    mdl: (
                        rf_lookup[(seed, month, fwd_id, 'forward')][1]
                        if mdl == 'Random Forest'
                        else det_lookup[(month, fwd_id, 'forward', mdl)][1]
                    )
                    for mdl in models
                }

                sel_mae, setup_rows_mae = select_abc_for_month(val_mae_map, prot)
                sel_rmse, _ = select_abc_for_month(val_rmse_map, prot)
                base_mae_gap = float(next(sr['top2_gap_mae'] for sr in setup_rows_mae if sr['is_base']))

                orc_mae_mdl = rank_candidates_within_setup(fwd_mae_map, models, tie_atol)[0][0]
                orc_rmse_mdl = rank_candidates_within_setup(fwd_rmse_map, models, tie_atol)[0][0]
                orc_mae = fwd_mae_map[orc_mae_mdl]
                orc_rmse = fwd_rmse_map[orc_rmse_mdl]

                monthly_seed_rows.append({
                    'period': period_name,
                    'seed': int(seed),
                    'selection_month': month,
                    'A_mae': sel_mae['A'],
                    'B_mae': sel_mae['B'],
                    'C_mae': sel_mae['C'],
                    'F_mae': float(sel_mae['F']),
                    'R_mae': float(fwd_mae_map[sel_mae['A']] - orc_mae),
                    'A_rmse': sel_rmse['A'],
                    'B_rmse': sel_rmse['B'],
                    'C_rmse': sel_rmse['C'],
                    'F_rmse': float(sel_rmse['F']),
                    'R_rmse': float(fwd_rmse_map[sel_rmse['A']] - orc_rmse),
                    'base_val_top2_gap_mae': base_mae_gap,
                    'fwd_mae_A': float(fwd_mae_map[sel_mae['A']]),
                    'fwd_mae_B': float(fwd_mae_map[sel_mae['B']]),
                    'fwd_mae_C': float(fwd_mae_map[sel_mae['C']]),
                    'fwd_mae_RF': float(fwd_mae_map['Random Forest']),
                    'fwd_mae_oracle': float(orc_mae),
                    'fwd_rmse_RF': float(fwd_rmse_map['Random Forest']),
                    'fwd_rmse_A_rmse': float(fwd_rmse_map[sel_rmse['A']]),
                    'fwd_rmse_B_rmse': float(fwd_rmse_map[sel_rmse['B']]),
                    'fwd_rmse_C_rmse': float(fwd_rmse_map[sel_rmse['C']]),
                    'fwd_rmse_oracle': float(orc_rmse),
                    'B_minus_A_mae': float(fwd_mae_map[sel_mae['B']] - fwd_mae_map[sel_mae['A']]),
                    'C_minus_A_mae': float(fwd_mae_map[sel_mae['C']] - fwd_mae_map[sel_mae['A']]),
                })

    ms_df = pd.DataFrame(monthly_seed_rows)

    # Seed-level macro summary (one row per period x seed)
    seed_summary_rows: list[dict] = []
    comb_df = ms_df.assign(period='combined_21m')
    for period_label, df_p in [('dev_15m', ms_df.loc[ms_df['period'].eq('dev_15m')]),
                               ('locked_6m', ms_df.loc[ms_df['period'].eq('locked_6m')]),
                               ('combined_21m', comb_df)]:
        for seed, grp in df_p.groupby('seed', sort=True):
            seed_summary_rows.append({
                'period': period_label,
                'seed': int(seed),
                'n_months': int(len(grp)),
                'F_mae_mean': float(grp['F_mae'].mean()),
                'R_mae_mean': float(grp['R_mae'].mean()),
                'spearman_F_R_mae': safe_spearman(grp['F_mae'].to_numpy(), grp['R_mae'].to_numpy()),
                'F_rmse_mean': float(grp['F_rmse'].mean()),
                'R_rmse_mean': float(grp['R_rmse'].mean()),
                'spearman_F_R_rmse': safe_spearman(grp['F_rmse'].to_numpy(), grp['R_rmse'].to_numpy()),
                'mean_fwd_mae_A': float(grp['fwd_mae_A'].mean()),
                'mean_fwd_mae_B': float(grp['fwd_mae_B'].mean()),
                'mean_fwd_mae_C': float(grp['fwd_mae_C'].mean()),
                'mean_fwd_mae_RF': float(grp['fwd_mae_RF'].mean()),
                'mean_fwd_mae_oracle': float(grp['fwd_mae_oracle'].mean()),
                'mean_B_minus_A_mae': float(grp['B_minus_A_mae'].mean()),
                'mean_C_minus_A_mae': float(grp['C_minus_A_mae'].mean()),
                'mean_fwd_rmse_RF': float(grp['fwd_rmse_RF'].mean()),
                'mean_fwd_rmse_A_rmse': float(grp['fwd_rmse_A_rmse'].mean()),
                'mean_fwd_rmse_B_rmse': float(grp['fwd_rmse_B_rmse'].mean()),
            })

    # Per-month stability summary across the 10 seeds (42..51)
    stability_rows: list[dict] = []
    for (period_name, month), grp in ms_df.groupby(['period', 'selection_month'], sort=False):
        a_list = grp['A_mae'].tolist()
        b_list = grp['B_mae'].tolist()
        c_list = grp['C_mae'].tolist()
        ar_list = grp['A_rmse'].tolist()
        br_list = grp['B_rmse'].tolist()
        cr_list = grp['C_rmse'].tolist()
        stability_rows.append({
            'period': period_name,
            'selection_month': month,
            'A_mae_counts': json.dumps(dict(Counter(a_list))),
            'B_mae_counts': json.dumps(dict(Counter(b_list))),
            'C_mae_counts': json.dumps(dict(Counter(c_list))),
            'A_mae_unique': len(set(a_list)),
            'B_mae_unique': len(set(b_list)),
            'C_mae_unique': len(set(c_list)),
            'A_mae_pairwise_flip_rate': pairwise_seed_flip_rate(a_list),
            'B_mae_pairwise_flip_rate': pairwise_seed_flip_rate(b_list),
            'C_mae_pairwise_flip_rate': pairwise_seed_flip_rate(c_list),
            'A_rmse_pairwise_flip_rate': pairwise_seed_flip_rate(ar_list),
            'B_rmse_pairwise_flip_rate': pairwise_seed_flip_rate(br_list),
            'C_rmse_pairwise_flip_rate': pairwise_seed_flip_rate(cr_list),
            'F_mae_mean': float(grp['F_mae'].mean()),
            'F_mae_std': float(grp['F_mae'].std(ddof=0)),
            'F_mae_min': float(grp['F_mae'].min()),
            'F_mae_max': float(grp['F_mae'].max()),
            'R_mae_mean': float(grp['R_mae'].mean()),
            'R_mae_std': float(grp['R_mae'].std(ddof=0)),
            'fwd_RF_mae_mean': float(grp['fwd_mae_RF'].mean()),
            'fwd_RF_mae_std': float(grp['fwd_mae_RF'].std(ddof=0)),
            'fwd_RF_mae_range': float(grp['fwd_mae_RF'].max() - grp['fwd_mae_RF'].min()),
            'base_val_top2_gap_mae_mean': float(grp['base_val_top2_gap_mae'].mean()),
        })

    return ms_df, pd.DataFrame(seed_summary_rows), pd.DataFrame(stability_rows)


def compute_mae_variance_decomposition(rf_macro: pd.DataFrame) -> pd.DataFrame:
    """Decompose total RF MAE variance into between-month, between-setup, and within-cell seed noise."""
    val = rf_macro.loc[rf_macro['phase'].eq('validation')].copy()
    fwd = rf_macro.loc[rf_macro['phase'].eq('forward')].copy()
    rows: list[dict] = []

    for period_name, v_sub, f_sub in [
        ('dev_15m', val.loc[val['period'].eq('dev_15m')], fwd.loc[fwd['period'].eq('dev_15m')]),
        ('locked_6m', val.loc[val['period'].eq('locked_6m')], fwd.loc[fwd['period'].eq('locked_6m')]),
        ('combined_21m', val, fwd),
    ]:
        if v_sub.empty or f_sub.empty:
            continue
        # Validation ANOVA across (month x setup_id x seed) with exact ddof=0 additivity
        y = v_sub['mae'].to_numpy(dtype=float)
        grand_var = float(np.var(y, ddof=0))
        cell_vars = v_sub.groupby(['selection_month', 'setup_id'])['mae'].var(ddof=0).fillna(0.0)
        within_seed_var = float(cell_vars.mean()) if not cell_vars.empty else 0.0
        between_month_var = float(np.var(v_sub.groupby('selection_month')['mae'].mean().to_numpy(), ddof=0))
        # Setup effect centered within month
        cell_means = v_sub.groupby(['selection_month', 'setup_id'], as_index=False)['mae'].mean()
        month_means = cell_means.groupby('selection_month')['mae'].transform('mean')
        within_month_setup_var = float(np.var((cell_means['mae'] - month_means).to_numpy(), ddof=0))

        rows.append({
            'period': period_name,
            'scope': 'validation_7_setups',
            'n_obs': int(len(v_sub)),
            'total_mae_var': grand_var,
            'between_month_var': between_month_var,
            'within_month_between_setup_var': within_month_setup_var,
            'within_month_setup_seed_var': within_seed_var,
            'seed_mae_std_rms': float(np.sqrt(within_seed_var)),
            'seed_share_of_total_pct': float(100.0 * within_seed_var / grand_var) if grand_var > 0 else 0.0,
            'seed_share_of_within_month_pct': float(
                100.0 * within_seed_var / (within_month_setup_var + within_seed_var)
            ) if (within_month_setup_var + within_seed_var) > 0 else 0.0,
        })

        # Forward_common ANOVA across (month x seed)
        yf = f_sub['mae'].to_numpy(dtype=float)
        fwd_total = float(np.var(yf, ddof=0))
        fwd_seed_var = float(f_sub.groupby('selection_month')['mae'].var(ddof=0).mean())
        rows.append({
            'period': period_name,
            'scope': 'forward_common',
            'n_obs': int(len(f_sub)),
            'total_mae_var': fwd_total,
            'between_month_var': float(np.var(f_sub.groupby('selection_month')['mae'].mean().to_numpy(), ddof=0)),
            'within_month_between_setup_var': 0.0,
            'within_month_setup_seed_var': fwd_seed_var,
            'seed_mae_std_rms': float(np.sqrt(fwd_seed_var)),
            'seed_share_of_total_pct': float(100.0 * fwd_seed_var / fwd_total) if fwd_total > 0 else 0.0,
            'seed_share_of_within_month_pct': 100.0,
        })

    return pd.DataFrame(rows)


def run_b5_analysis(
    output_dir: Path = DEFAULT_OUTPUT,
    max_workers: int = 16,
) -> dict:
    """Execute complete Step B5 10-seed RF variance and 1,000-tree ensemble analysis."""
    output_dir.mkdir(parents=True, exist_ok=True)
    locked_cfg, stage8_cfg, protocol = load_frozen_configs(ROOT / 'configs' / 'locked_test.json')

    # 1. Load committed seed=42 and seed=43 packages
    dev42 = validate_and_load_run_package(ROOT / protocol['primary_input_dir'], protocol, expected_seed=42)
    dev43 = validate_and_load_run_package(ROOT / protocol['sensitivity_input_dir'], protocol, expected_seed=43)
    test42, adapted_test = validate_locked_package_for_analysis(
        ROOT / locked_cfg['output_root'] / 'primary', locked_cfg, protocol, expected_seed=42
    )
    test43, _ = validate_locked_package_for_analysis(
        ROOT / locked_cfg['output_root'] / 'sensitivity_seed43', locked_cfg, protocol, expected_seed=43
    )

    # Assert non-RF models are strictly invariant across seed=42 and seed=43
    for name, b42, b43 in [('dev_15m', dev42, dev43), ('locked_6m', test42, test43)]:
        m42 = pd.concat([b42['val_macro'], b42['fwd_macro']], ignore_index=True)
        m43 = pd.concat([b43['val_macro'], b43['fwd_macro']], ignore_index=True)
        det42 = m42.loc[m42['model'].ne('Random Forest')]
        det43 = m43.loc[m43['model'].ne('Random Forest')]
        chk = det42.merge(det43, on=['selection_month', 'setup_id', 'model', 'phase'], suffixes=('_42', '_43'))
        diff = float((chk['mae_42'] - chk['mae_43']).abs().max())
        if diff > 1e-12:
            raise ValueError(f'{name}: non-RF model changed between seeds 42 and 43 (max diff={diff})')

    det_macro = pd.concat([
        dev42['val_macro'].loc[dev42['val_macro']['model'].ne('Random Forest')],
        dev42['fwd_macro'].loc[dev42['fwd_macro']['model'].ne('Random Forest')],
        test42['val_macro'].loc[test42['val_macro']['model'].ne('Random Forest')],
        test42['fwd_macro'].loc[test42['fwd_macro']['model'].ne('Random Forest')],
    ], ignore_index=True)

    # Collect committed RF rows & predictions for seeds 42 and 43
    rf_score_rows: list[dict] = []
    pred_accum: dict[tuple[str, str], list[np.ndarray]] = {}
    template_frames: dict[tuple[str, str], pd.DataFrame] = {}

    for period_name, bundle in [('dev_15m', dev42), ('dev_15m', dev43), ('locked_6m', test42), ('locked_6m', test43)]:
        macro = pd.concat([bundle['val_macro'], bundle['fwd_macro']], ignore_index=True)
        rf_m = macro.loc[macro['model'].eq('Random Forest')]
        for r in rf_m.itertuples(index=False):
            rf_score_rows.append({
                'period': period_name,
                'selection_month': r.selection_month,
                'setup_id': r.setup_id,
                'phase': r.phase,
                'seed': int(r.seed),
                'n_rows': int(r.n_rows),
                'mae': float(r.mae),
                'rmse': float(r.rmse),
                'mean_bias': np.nan,
            })
        rf_p = bundle['predictions'].loc[bundle['predictions']['model'].eq('Random Forest')]
        for (month, setup_id), grp in rf_p.groupby(['selection_month', 'setup_id'], sort=False):
            # Sort strictly by (station, target_date) to match build_features order!
            grp_sorted = grp.sort_values(['station', 'target_date']).reset_index(drop=True)
            key = (month, setup_id)
            pred_accum.setdefault(key, []).append(grp_sorted['y_pred'].to_numpy(dtype=float))
            if key not in template_frames:
                template_frames[key] = grp_sorted[['selection_month', 'setup_id', 'phase', 'station', 'target_date', 'y_true']].assign(period=period_name)

    # 2. Build causal 7d/14d/28d matrices once and verify worker reproduction on committed seed=42
    raw, _, _, _ = load_hourly_data(ROOT)
    daily = build_daily_inputs(raw, stage8_cfg['features']['wind_direction_order'])
    daily_horizon = daily.loc[daily['target_date'].lt(pd.Timestamp(locked_cfg['horizon_end_exclusive']))].copy()
    matrices: dict[int, tuple[pd.DataFrame, list[str]]] = {}
    for hist in (7, 14, 28):
        spec = window_config(stage8_cfg, hist, int(stage8_cfg['seed']))
        mat, dict_df = build_features(daily_horizon, spec)
        mat = mat.sort_values(['station', 'target_date']).reset_index(drop=True)
        matrices[hist] = (mat, dict_df['feature'].tolist())

    setups_spec = [
        (s['id'], 'validation', int(s['training_months']), int(s['validation_months']), int(s['history_days']))
        for s in stage8_cfg['setups']
    ] + [
        (
            stage8_cfg['forward_setup']['id'],
            'forward',
            int(stage8_cfg['forward_setup']['refit_months']),
            0,
            int(stage8_cfg['forward_setup']['history_days']),
        )
    ]

    # Exact verification check on 2015-06 & 2016-09 seed=42
    _init_worker(matrices, stage8_cfg)
    for verify_month, verify_period, ref_bundle in [('2015-06', 'dev_15m', dev42), ('2016-09', 'locked_6m', test42)]:
        verify_res = _run_rf_month_seed_worker((verify_month, verify_period, setups_spec, 42))
        ref_rf = pd.concat([ref_bundle['val_macro'], ref_bundle['fwd_macro']], ignore_index=True)
        ref_rf = ref_rf.loc[ref_rf['model'].eq('Random Forest') & ref_rf['selection_month'].eq(verify_month)].set_index('setup_id')['mae']
        for item in verify_res:
            diff = abs(item['mae'] - float(ref_rf.loc[item['setup_id']]))
            vec_diff = float(np.max(np.abs(item['y_pred'] - pred_accum[(verify_month, item['setup_id'])][0])))
            if diff > 1e-12 or vec_diff > 1e-12:
                raise ValueError(f'Worker seed=42 mismatch on {verify_month}/{item["setup_id"]}: diff={diff}, vec_diff={vec_diff}')

    # 3. Run seeds 44..51 in parallel across worker processes (each fit n_jobs=1, threadpool=1)
    all_months = [(m, 'dev_15m') for m in protocol['selection_months']] + [
        (m, 'locked_6m') for m in locked_cfg['selection_months']
    ]
    tasks = [(month, period, setups_spec, seed) for seed in SIMULATED_SEEDS for month, period in all_months]
    print(f'Launching {len(tasks)} RF (month x seed) tasks across {max_workers} workers...', flush=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        cache_path = tmp_path / 'b5_matrices.pkl'
        with open(cache_path, 'wb') as f:
            pickle.dump((matrices, stage8_cfg), f, protocol=pickle.HIGHEST_PROTOCOL)
        mpl_dir = tmp_path / 'mpl'
        mpl_dir.mkdir(parents=True, exist_ok=True)
        prev_mpl = os.environ.get('MPLCONFIGDIR')
        os.environ['MPLCONFIGDIR'] = str(mpl_dir)
        try:
            with ProcessPoolExecutor(
                max_workers=max_workers,
                initializer=_init_worker,
                initargs=(str(cache_path),),
            ) as ex:
                for idx, task_res in enumerate(ex.map(_run_rf_month_seed_worker, tasks), start=1):
                    for item in task_res:
                        y_pred = item.pop('y_pred')
                        key = (item['selection_month'], item['setup_id'])
                        pred_accum[key].append(y_pred)
                        rf_score_rows.append(item)
                    if idx % 16 == 0 or idx == len(tasks):
                        print(f'Completed {idx}/{len(tasks)} RF tasks', flush=True)
        finally:
            if prev_mpl is None:
                os.environ.pop('MPLCONFIGDIR', None)
            else:
                os.environ['MPLCONFIGDIR'] = prev_mpl

    rf_macro_df = pd.DataFrame(rf_score_rows).sort_values(
        ['period', 'seed', 'selection_month', 'setup_id']
    ).reset_index(drop=True)

    # 4. Evaluate 10-seed bagged ensemble (seed=-1 placeholder representing 1,000-tree mean prediction)
    ens_macro_rows: list[dict] = []
    for (month, setup_id), tpl in template_frames.items():
        preds_stack = np.vstack(pred_accum[(month, setup_id)])
        if len(preds_stack) != len(ALL_SEEDS):
            raise ValueError(f'{month}/{setup_id}: expected 10 seeds, got {len(preds_stack)}')
        ens_pred = np.mean(preds_stack, axis=0)
        ens_frame = tpl.assign(y_pred=ens_pred)
        mae, rmse, bias = macro_mae_rmse_from_frame(ens_frame)
        ens_macro_rows.append({
            'period': str(tpl['period'].iloc[0]),
            'selection_month': month,
            'setup_id': setup_id,
            'phase': str(tpl['phase'].iloc[0]),
            'seed': -1,
            'n_rows': int(len(ens_frame)),
            'mae': mae,
            'rmse': rmse,
            'mean_bias': bias,
        })
    ens_macro_df = pd.DataFrame(ens_macro_rows)
    rf_with_ens_df = pd.concat([rf_macro_df, ens_macro_df], ignore_index=True)

    protocol_by_period = {'dev_15m': protocol, 'locked_6m': adapted_test}
    period_months = {'dev_15m': list(protocol['selection_months']), 'locked_6m': list(adapted_test['selection_months'])}

    monthly_seed_df, seed_summary_df, monthly_stability_df = summarize_multiseed_selections(
        det_macro, rf_with_ens_df, protocol_by_period, period_months
    )
    var_decomp_df = compute_mae_variance_decomposition(rf_macro_df)

    # Separate single-seed summary (seeds 42..51) vs ensemble (-1)
    single_seed_summary = seed_summary_df.loc[seed_summary_df['seed'].isin(ALL_SEEDS)].copy()
    ens_summary = seed_summary_df.loc[seed_summary_df['seed'].eq(-1)].copy()
    single_monthly_seed = monthly_seed_df.loc[monthly_seed_df['seed'].isin(ALL_SEEDS)].copy()
    _, _, stability_10_df = summarize_multiseed_selections(
        det_macro, rf_macro_df, protocol_by_period, period_months
    )

    rf_macro_df.to_csv(output_dir / 'rf_multiseed_scores.csv', index=False)
    ens_macro_df.to_csv(output_dir / 'rf_10seed_ensemble_scores.csv', index=False)
    single_monthly_seed.to_csv(output_dir / 'monthly_selections_by_seed.csv', index=False)
    seed_summary_df.to_csv(output_dir / 'seed_summary_comparison.csv', index=False)
    stability_10_df.to_csv(output_dir / 'monthly_selection_stability.csv', index=False)
    var_decomp_df.to_csv(output_dir / 'mae_variance_decomposition.csv', index=False)

    # Build concise high-level summary
    agg_rules_by_period = {}
    for p_name, grp in single_seed_summary.groupby('period', sort=False):
        stab_sub = stability_10_df if p_name == 'combined_21m' else stability_10_df.loc[stability_10_df['period'].eq(p_name)]
        ens_row = ens_summary.loc[ens_summary['period'].eq(p_name)].iloc[0]
        agg_rules_by_period[p_name] = {
            'n_seeds': int(len(grp)),
            'F_mae_seed_mean_min_max': [float(grp['F_mae_mean'].mean()), float(grp['F_mae_mean'].min()), float(grp['F_mae_mean'].max())],
            'R_mae_seed_mean_min_max': [float(grp['R_mae_mean'].mean()), float(grp['R_mae_mean'].min()), float(grp['R_mae_mean'].max())],
            'spearman_F_R_mae_min_median_max': [float(grp['spearman_F_R_mae'].min()), float(grp['spearman_F_R_mae'].median()), float(grp['spearman_F_R_mae'].max())],
            'spearman_F_R_mae_all_negative_or_below': bool((grp['spearman_F_R_mae'] <= 0.25).all()),
            'Rule_A_fwd_mae_mean_std_range': [float(grp['mean_fwd_mae_A'].mean()), float(grp['mean_fwd_mae_A'].std(ddof=0)), float(grp['mean_fwd_mae_A'].max() - grp['mean_fwd_mae_A'].min())],
            'Rule_B_fwd_mae_mean_std_range': [float(grp['mean_fwd_mae_B'].mean()), float(grp['mean_fwd_mae_B'].std(ddof=0)), float(grp['mean_fwd_mae_B'].max() - grp['mean_fwd_mae_B'].min())],
            'Rule_C_fwd_mae_mean_std_range': [float(grp['mean_fwd_mae_C'].mean()), float(grp['mean_fwd_mae_C'].std(ddof=0)), float(grp['mean_fwd_mae_C'].max() - grp['mean_fwd_mae_C'].min())],
            'Fixed_RF_fwd_mae_mean_std_range': [float(grp['mean_fwd_mae_RF'].mean()), float(grp['mean_fwd_mae_RF'].std(ddof=0)), float(grp['mean_fwd_mae_RF'].max() - grp['mean_fwd_mae_RF'].min())],
            'mean_pairwise_flip_rate_A_mae': float(stab_sub['A_mae_pairwise_flip_rate'].mean()),
            'mean_pairwise_flip_rate_B_mae': float(stab_sub['B_mae_pairwise_flip_rate'].mean()),
            'mean_pairwise_flip_rate_C_mae': float(stab_sub['C_mae_pairwise_flip_rate'].mean()),
            'months_with_any_A_flip': int((stab_sub['A_mae_unique'] > 1).sum()),
            'months_with_any_B_flip': int((stab_sub['B_mae_unique'] > 1).sum()),
            'months_with_any_C_flip': int((stab_sub['C_mae_unique'] > 1).sum()),
            'ensemble_1000tree_F_mae': float(ens_row['F_mae_mean']),
            'ensemble_1000tree_R_mae': float(ens_row['R_mae_mean']),
            'ensemble_1000tree_spearman_F_R_mae': float(ens_row['spearman_F_R_mae']),
            'ensemble_1000tree_fwd_RF_mae': float(ens_row['mean_fwd_mae_RF']),
            'ensemble_1000tree_fwd_RF_rmse': float(ens_row['mean_fwd_rmse_RF']),
            'ensemble_1000tree_fwd_A_mae': float(ens_row['mean_fwd_mae_A']),
            'ensemble_1000tree_fwd_B_mae': float(ens_row['mean_fwd_mae_B']),
            'ensemble_1000tree_fwd_C_mae': float(ens_row['mean_fwd_mae_C']),
        }

    summary = {
        'seeds_evaluated': list(ALL_SEEDS),
        'total_rf_macro_rows': int(len(rf_macro_df)),
        'variance_decomposition': var_decomp_df.to_dict('records'),
        'period_summaries': agg_rules_by_period,
    }
    (output_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    write_b5_readme(output_dir / 'README.md', seed_summary_df, stability_10_df, var_decomp_df, summary)
    return summary


def write_b5_readme(
    path: Path,
    seed_summary_df: pd.DataFrame,
    stability_df: pd.DataFrame,
    var_decomp_df: pd.DataFrame,
    summary: dict,
) -> None:
    """Write concise Step B5 markdown summary."""
    lines = [
        '# Step B5 — Multi-Seed Random Forest Variance Analysis (`seeds 42..51`, 10 Seeds)',
        '',
        '## 1. Variance Decomposition (`Validation 7 Setups` vs. `forward_common`)',
        '',
        '| Period | Scope | Total MAE Var | Between-Month Var | Between-Setup Var (Within Month) | Cross-Seed Var (RF Noise) | Seed RMS Std (µg/m³) | Seed Share of Within-Month Var |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    for r in var_decomp_df.itertuples(index=False):
        lines.append(
            f'| {r.period} | {r.scope} | {r.total_mae_var:.3f} | {r.between_month_var:.3f} '
            f'| {r.within_month_between_setup_var:.3f} | {r.within_month_setup_seed_var:.4f} '
            f'| {r.seed_mae_std_rms:.3f} | {r.seed_share_of_within_month_pct:.2f}% |'
        )

    lines.extend([
        '',
        '## 2. Rule & Hypothesis Stability Across All 10 Seeds (`seed=-1` = 1,000-Tree Bagged RF Ensemble)',
        '',
        '| Period | Metric / Quantity | 10-Seed Mean (Single-Seed) | Min..Max Across Seeds | Pairwise Flip Rate | 1,000-Tree Ensemble |',
        '|---|---|---:|---|---:|---:|',
    ])
    for p_name in ('dev_15m', 'locked_6m', 'combined_21m'):
        p = summary['period_summaries'][p_name]
        f_m, f_lo, f_hi = p['F_mae_seed_mean_min_max']
        r_m, r_lo, r_hi = p['R_mae_seed_mean_min_max']
        s_lo, s_med, s_hi = p['spearman_F_R_mae_min_median_max']
        a_m, a_sd, a_rg = p['Rule_A_fwd_mae_mean_std_range']
        b_m, b_sd, b_rg = p['Rule_B_fwd_mae_mean_std_range']
        c_m, c_sd, c_rg = p['Rule_C_fwd_mae_mean_std_range']
        rf_m, rf_sd, rf_rg = p['Fixed_RF_fwd_mae_mean_std_range']
        lines.extend([
            f'| {p_name} | Mean Fragility $F_{{\\text{{MAE}}}}(t)$ | {f_m:.3f} | {f_lo:.3f} .. {f_hi:.3f} | - | {p["ensemble_1000tree_F_mae"]:.3f} |',
            f'| {p_name} | Mean Regret $R_{{\\text{{MAE}}}}(t)$ | {r_m:.3f} | {r_lo:.3f} .. {r_hi:.3f} | - | {p["ensemble_1000tree_R_mae"]:.3f} |',
            f'| {p_name} | Spearman $\\rho_S(F, R)$ | {s_med:+.3f} (med) | {s_lo:+.3f} .. {s_hi:+.3f} | - | {p["ensemble_1000tree_spearman_F_R_mae"]:+.3f} |',
            f'| {p_name} | Rule A Forward MAE | {a_m:.3f} (std {a_sd:.3f}) | range {a_rg:.3f} | {100*p["mean_pairwise_flip_rate_A_mae"]:.1f}% ({p["months_with_any_A_flip"]}m) | {p["ensemble_1000tree_fwd_A_mae"]:.3f} |',
            f'| {p_name} | Rule B Forward MAE | {b_m:.3f} (std {b_sd:.3f}) | range {b_rg:.3f} | {100*p["mean_pairwise_flip_rate_B_mae"]:.1f}% ({p["months_with_any_B_flip"]}m) | {p["ensemble_1000tree_fwd_B_mae"]:.3f} |',
            f'| {p_name} | Rule C Forward MAE | {c_m:.3f} (std {c_sd:.3f}) | range {c_rg:.3f} | {100*p["mean_pairwise_flip_rate_C_mae"]:.1f}% ({p["months_with_any_C_flip"]}m) | {p["ensemble_1000tree_fwd_C_mae"]:.3f} |',
            f'| {p_name} | Fixed RF Forward MAE | {rf_m:.3f} (std {rf_sd:.3f}) | range {rf_rg:.3f} | - | {p["ensemble_1000tree_fwd_RF_mae"]:.3f} (RMSE {p["ensemble_1000tree_fwd_RF_rmse"]:.3f}) |',
        ])

    lines.extend([
        '',
        '## 3. Monthly Winner Agreement Across 10 Seeds (`42..51`)',
        '',
        '| Period | Month | Base Gap | F Mean (Min..Max) | A Flips | B Flips | C Flips | Fwd RF Range | A Counts (10 seeds) |',
        '|---|---|---:|---|---:|---:|---:|---:|---|',
    ])
    for r in stability_df.itertuples(index=False):
        lines.append(
            f'| {r.period} | {r.selection_month} | {r.base_val_top2_gap_mae_mean:.3f} '
            f'| {r.F_mae_mean:.3f} ({r.F_mae_min:.3f}..{r.F_mae_max:.3f}) '
            f'| {100*r.A_mae_pairwise_flip_rate:.0f}% | {100*r.B_mae_pairwise_flip_rate:.0f}% | {100*r.C_mae_pairwise_flip_rate:.0f}% '
            f'| {r.fwd_RF_mae_range:.3f} | `{r.A_mae_counts}` |'
        )

    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    out = run_b5_analysis()
    print(f'Step B5 analysis complete -> {DEFAULT_OUTPUT}')
    print(json.dumps(out['period_summaries'], indent=2))

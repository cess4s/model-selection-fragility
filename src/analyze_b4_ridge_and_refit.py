"""Step B4: Ridge pathology (negatives, hist28 collapse, clipping/log1p) and forward refit ablation."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from analyze_b3_failure_diagnosis import compute_event_metrics_for_frame  # noqa: E402
from analyze_stage8_kisi2 import (  # noqa: E402
    build_selection_and_forward_tables,
    rank_candidates_within_setup,
    select_abc_for_month,
    validate_and_load_run_package,
)
from features import KEYS, TARGET, build_daily_inputs, build_features  # noqa: E402
from rawdata import load_hourly_data  # noqa: E402
from run_locked_test import (  # noqa: E402
    ROOT,
    load_frozen_configs,
    validate_locked_package_for_analysis,
)
from stage6 import fit_predict, make_pipeline, split_bounds  # noqa: E402
from stage8 import compute_scores, window_config  # noqa: E402

DEFAULT_OUTPUT = ROOT / 'reports' / 'b4_ridge_and_refit'
REFIT_WINDOWS = (6, 12, 18, 24)


def macro_mae_rmse_from_frame(df: pd.DataFrame) -> tuple[float, float, float]:
    """Return station-macro MAE, station-macro RMSE, and pooled signed bias from prediction rows."""
    err = df['y_pred'].to_numpy(dtype=float) - df['y_true'].to_numpy(dtype=float)
    tmp = df.assign(abs_err=np.abs(err), sq_err=err ** 2)
    by_st = tmp.groupby('station', as_index=False, sort=False).agg(
        mae=('abs_err', 'mean'),
        mse=('sq_err', 'mean'),
    )
    by_st['rmse'] = np.sqrt(by_st['mse'])
    return float(by_st['mae'].mean()), float(by_st['rmse'].mean()), float(np.mean(err))


def compute_committed_ridge_pathology(
    predictions: pd.DataFrame,
    period_label: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize negative predictions and post-hoc zero-clipping impact on committed Ridge runs."""
    ridge = predictions.loc[predictions['model'].eq('Ridge')].copy()
    monthly_rows: list[dict] = []
    for (month, setup_id, phase), grp in ridge.groupby(['selection_month', 'setup_id', 'phase'], sort=False):
        y_true = grp['y_true'].to_numpy(dtype=float)
        y_raw = grp['y_pred'].to_numpy(dtype=float)
        y_clip = np.maximum(y_raw, 0.0)
        raw_mae, raw_rmse, raw_bias = macro_mae_rmse_from_frame(grp)
        clip_mae, clip_rmse, clip_bias = macro_mae_rmse_from_frame(grp.assign(y_pred=y_clip))
        monthly_rows.append({
            'period': period_label,
            'selection_month': month,
            'setup_id': setup_id,
            'phase': phase,
            'n_rows': int(len(grp)),
            'n_negative': int((y_raw < 0.0).sum()),
            'pct_negative': float(100.0 * np.mean(y_raw < 0.0)),
            'min_y_pred': float(np.min(y_raw)),
            'p01_y_pred': float(np.quantile(y_raw, 0.01)),
            'max_y_pred': float(np.max(y_raw)),
            'raw_macro_mae': raw_mae,
            'clip0_macro_mae': clip_mae,
            'clip0_mae_delta': float(clip_mae - raw_mae),
            'raw_macro_rmse': raw_rmse,
            'clip0_macro_rmse': clip_rmse,
            'clip0_rmse_delta': float(clip_rmse - raw_rmse),
            'raw_mean_bias': raw_bias,
            'clip0_mean_bias': clip_bias,
            'raw_abs_err_gt150': int((np.abs(y_raw - y_true) > 150.0).sum()),
            'clip0_abs_err_gt150': int((np.abs(y_clip - y_true) > 150.0).sum()),
        })

    monthly_df = pd.DataFrame(monthly_rows)
    setup_rows: list[dict] = []
    for (setup_id, phase), grp in ridge.groupby(['setup_id', 'phase'], sort=False):
        m_sub = monthly_df.loc[monthly_df['setup_id'].eq(setup_id) & monthly_df['phase'].eq(phase)]
        y_raw = grp['y_pred'].to_numpy(dtype=float)
        setup_rows.append({
            'period': period_label,
            'setup_id': setup_id,
            'phase': phase,
            'n_months': int(len(m_sub)),
            'total_rows': int(len(grp)),
            'n_negative': int((y_raw < 0.0).sum()),
            'pct_negative': float(100.0 * np.mean(y_raw < 0.0)),
            'n_lt_minus10': int((y_raw < -10.0).sum()),
            'min_y_pred': float(np.min(y_raw)),
            'p01_y_pred': float(np.quantile(y_raw, 0.01)),
            'max_y_pred': float(np.max(y_raw)),
            'mean_macro_mae_raw': float(m_sub['raw_macro_mae'].mean()),
            'mean_macro_mae_clip0': float(m_sub['clip0_macro_mae'].mean()),
            'mean_clip0_mae_delta': float(m_sub['clip0_mae_delta'].mean()),
            'mean_macro_rmse_raw': float(m_sub['raw_macro_rmse'].mean()),
            'mean_macro_rmse_clip0': float(m_sub['clip0_macro_rmse'].mean()),
            'mean_clip0_rmse_delta': float(m_sub['clip0_rmse_delta'].mean()),
            'mean_bias_raw': float(m_sub['raw_mean_bias'].mean()),
            'mean_bias_clip0': float(m_sub['clip0_mean_bias'].mean()),
        })
    return pd.DataFrame(setup_rows), monthly_df


def evaluate_clip0_selection_impact(
    bundle: dict,
    protocol: dict,
    period_label: str,
) -> pd.DataFrame:
    """Re-run A/B/C selection if Ridge validation and forward predictions are zero-clipped."""
    models = list(protocol['simplicity_order'])
    tie_atol = float(protocol['ranking_and_selection']['tie_atol'])
    preds = bundle['predictions'].copy()
    raw_val = bundle['val_macro']
    raw_fwd = bundle['fwd_macro']

    clip_mask = preds['model'].eq('Ridge') & preds['y_pred'].lt(0.0)
    preds.loc[clip_mask, 'y_pred'] = 0.0
    re_scores = compute_scores(preds.assign(seed=int(preds['seed'].iloc[0])))
    clip_macro = re_scores.loc[re_scores['scope'].eq('all_stations')]
    clip_val = clip_macro.loc[clip_macro['phase'].eq('validation')]
    clip_fwd = clip_macro.loc[clip_macro['phase'].eq('forward') & clip_macro['setup_id'].eq('forward_common')]

    rows: list[dict] = []
    for month in protocol['selection_months']:
        raw_v_map: dict[str, dict[str, float]] = {}
        clip_v_map: dict[str, dict[str, float]] = {}
        for r in raw_val.loc[raw_val['selection_month'].eq(month)].itertuples(index=False):
            raw_v_map.setdefault(r.setup_id, {})[r.model] = float(r.mae)
        for r in clip_val.loc[clip_val['selection_month'].eq(month)].itertuples(index=False):
            clip_v_map.setdefault(r.setup_id, {})[r.model] = float(r.mae)

        sel_raw, _ = select_abc_for_month(raw_v_map, protocol)
        sel_clip, _ = select_abc_for_month(clip_v_map, protocol)

        rf_map = {r.model: float(r.mae) for r in raw_fwd.loc[raw_fwd['selection_month'].eq(month)].itertuples(index=False)}
        cf_map = {r.model: float(r.mae) for r in clip_fwd.loc[clip_fwd['selection_month'].eq(month)].itertuples(index=False)}
        orc_raw = rank_candidates_within_setup(rf_map, models, tie_atol)[0][0]
        orc_clip = rank_candidates_within_setup(cf_map, models, tie_atol)[0][0]

        rows.append({
            'period': period_label,
            'selection_month': month,
            'A_raw': sel_raw['A'],
            'B_raw': sel_raw['B'],
            'C_raw': sel_raw['C'],
            'F_raw': float(sel_raw['F']),
            'A_clip0': sel_clip['A'],
            'B_clip0': sel_clip['B'],
            'C_clip0': sel_clip['C'],
            'F_clip0': float(sel_clip['F']),
            'any_rule_changed': (sel_raw['A'] != sel_clip['A']) or (sel_raw['B'] != sel_clip['B']) or (sel_raw['C'] != sel_clip['C']),
            'fwd_A_raw_mae': float(rf_map[sel_raw['A']]),
            'fwd_A_clip0_mae': float(cf_map[sel_clip['A']]),
            'fwd_B_raw_mae': float(rf_map[sel_raw['B']]),
            'fwd_B_clip0_mae': float(cf_map[sel_clip['B']]),
            'fwd_R_raw': float(rf_map[sel_raw['A']] - rf_map[orc_raw]),
            'fwd_R_clip0': float(cf_map[sel_clip['A']] - cf_map[orc_clip]),
            'fwd_Ridge_raw_mae': float(rf_map['Ridge']),
            'fwd_Ridge_clip0_mae': float(cf_map['Ridge']),
        })
    return pd.DataFrame(rows)


def fit_predict_ridge_variant(
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
    columns: list[str],
    stage8_cfg: dict,
    history_days: int,
    variant_name: str,
    alpha: float,
    clip0: bool,
    log_target: bool,
    duan_smear: bool,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fit a causal Ridge variant and return (raw_preds, final_preds, diagnostics)."""
    spec = window_config(stage8_cfg, history_days, int(stage8_cfg['seed']))
    spec['models']['Ridge']['alpha'] = float(alpha)
    pipe = make_pipeline('Ridge', columns, spec)
    y_train = train[TARGET].to_numpy(dtype=float)
    y_fit = np.log1p(np.maximum(y_train, 0.0)) if log_target else y_train

    with threadpool_limits(limits=1):
        pipe.fit(train[columns], y_fit)
        x_train_trans = pipe.named_steps['preprocess'].transform(train[columns])
        raw_hat = pipe.predict(evaluation[columns])
        train_hat = pipe.predict(train[columns])

    if log_target:
        # Guard against extreme log extrapolations; track max raw z_hat explicitly.
        raw_scale_preds = np.expm1(raw_hat)
        if duan_smear:
            smear_factor = float(np.mean(np.exp(y_fit - train_hat)))
            final_preds = smear_factor * np.exp(raw_hat) - 1.0
        else:
            smear_factor = 1.0
            final_preds = raw_scale_preds.copy()
        if clip0:
            final_preds = np.maximum(final_preds, 0.0)
    else:
        smear_factor = 1.0
        raw_scale_preds = raw_hat
        final_preds = np.maximum(raw_hat, 0.0) if clip0 else raw_hat

    ridge_est = pipe.named_steps['model']
    coef = ridge_est.coef_.astype(float)
    feat_names = pipe.named_steps['preprocess'].get_feature_names_out()
    pm25_lag_mask = np.array(['__pm25_lag_' in name for name in feat_names])

    svals = np.linalg.svd(x_train_trans, compute_uv=False)
    cond_num = float(svals[0] / svals[-1]) if svals[-1] > 0 else float('inf')

    diag = {
        'variant': variant_name,
        'n_fit_rows': int(len(train)),
        'n_features_transformed': int(x_train_trans.shape[1]),
        'cond_number': cond_num,
        'coef_l2_norm': float(np.linalg.norm(coef)),
        'coef_max_abs': float(np.max(np.abs(coef))),
        'pm25_lag_coef_abs_sum': float(np.sum(np.abs(coef[pm25_lag_mask]))),
        'smear_factor': float(smear_factor),
        'max_log_pred': float(np.max(raw_hat)) if log_target else np.nan,
        'min_raw_scale_pred': float(np.min(raw_scale_preds)),
        'max_raw_scale_pred': float(np.max(raw_scale_preds)),
    }
    return raw_scale_preds, final_preds, diag


def run_ridge_variants_and_conditioning(
    matrices: dict[int, tuple[pd.DataFrame, list[str]]],
    stage8_cfg: dict,
    all_months: list[str],
    dev_months: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run 7 causal Ridge variants across forward_common (7d), base val (7d), and hist28 val (28d)."""
    variants = [
        ('Ridge_raw_a1', 1.0, False, False, False),
        ('Ridge_clip0_a1', 1.0, True, False, False),
        ('Ridge_clip0_a100', 100.0, True, False, False),
        ('Ridge_clip0_a1000', 1000.0, True, False, False),
        ('Ridge_log1p_a1', 1.0, True, True, False),
        ('Ridge_log1p_a100', 100.0, True, True, False),
        ('Ridge_log1p_a100_smear', 100.0, True, True, True),
    ]
    eval_setups = [
        ('forward_common', 'forward', 7, 12),
        ('base_val', 'validation', 7, 12),
        ('hist14_val', 'validation', 14, 12),
        ('hist28_val', 'validation', 28, 12),
    ]

    monthly_rows: list[dict] = []
    cond_rows: list[dict] = []
    pred_frames: list[pd.DataFrame] = []

    for month in all_months:
        period = 'dev_15m' if month in dev_months else 'locked_6m'
        for setup_label, phase, hist_days, train_months in eval_setups:
            matrix, columns = matrices[hist_days]
            dates_cfg = dict(stage8_cfg['dates'], training_months=train_months)
            bounds = split_bounds(month, dates_cfg)
            fit_start, fit_end = bounds['refit' if phase == 'forward' else 'train']
            eval_start, eval_end = bounds[phase]

            train = matrix.loc[matrix['target_date'].ge(fit_start) & matrix['target_date'].lt(fit_end)]
            evaluation = matrix.loc[matrix['target_date'].ge(eval_start) & matrix['target_date'].lt(eval_end)]

            for v_name, alpha, clip0, log_t, smear in variants:
                raw_s, final_p, diag = fit_predict_ridge_variant(
                    train, evaluation, columns, stage8_cfg, hist_days,
                    v_name, alpha, clip0, log_t, smear,
                )
                frame = evaluation[['station', 'date', 'target_date', TARGET]].rename(
                    columns={TARGET: 'y_true'}
                ).assign(
                    period=period,
                    selection_month=month,
                    setup_label=setup_label,
                    variant=v_name,
                    y_pred=final_p,
                    y_pred_raw_scale=raw_s,
                )
                mae, rmse, bias = macro_mae_rmse_from_frame(frame)
                y_true = frame['y_true'].to_numpy(dtype=float)
                monthly_rows.append({
                    'period': period,
                    'selection_month': month,
                    'setup_label': setup_label,
                    'history_days': hist_days,
                    'variant': v_name,
                    'n_rows': int(len(frame)),
                    'macro_mae': mae,
                    'macro_rmse': rmse,
                    'mean_bias': bias,
                    'pct_raw_negative': float(100.0 * np.mean(raw_s < 0.0)),
                    'min_raw_pred': float(np.min(raw_s)),
                    'max_final_pred': float(np.max(final_p)),
                    'max_abs_error': float(np.max(np.abs(final_p - y_true))),
                })
                if setup_label == 'forward_common':
                    pred_frames.append(frame)
                if v_name in ('Ridge_raw_a1', 'Ridge_clip0_a100', 'Ridge_log1p_a100'):
                    cond_rows.append({
                        'period': period,
                        'selection_month': month,
                        'setup_label': setup_label,
                        'history_days': hist_days,
                        **diag,
                    })

    monthly_df = pd.DataFrame(monthly_rows)
    cond_df = pd.DataFrame(cond_rows)
    fwd_all_preds = pd.concat(pred_frames, ignore_index=True)

    # Summarize variants across dev_15m, locked_6m, combined_21m (including event skill on forward_common)
    summary_rows: list[dict] = []
    period_slices = [
        ('dev_15m', monthly_df.loc[monthly_df['period'].eq('dev_15m')], fwd_all_preds.loc[fwd_all_preds['period'].eq('dev_15m')]),
        ('locked_6m', monthly_df.loc[monthly_df['period'].eq('locked_6m')], fwd_all_preds.loc[fwd_all_preds['period'].eq('locked_6m')]),
        ('combined_21m', monthly_df, fwd_all_preds),
    ]
    for p_name, m_slice, p_slice in period_slices:
        for (setup_label, v_name), grp in m_slice.groupby(['setup_label', 'variant'], sort=False):
            row = {
                'period': p_name,
                'setup_label': setup_label,
                'variant': v_name,
                'n_months': int(len(grp)),
                'mean_macro_mae': float(grp['macro_mae'].mean()),
                'mean_macro_rmse': float(grp['macro_rmse'].mean()),
                'mean_bias': float(grp['mean_bias'].mean()),
                'mean_pct_raw_negative': float(grp['pct_raw_negative'].mean()),
                'min_raw_pred': float(grp['min_raw_pred'].min()),
                'max_abs_error': float(grp['max_abs_error'].max()),
                'aqi_75_pod': np.nan,
                'aqi_75_csi': np.nan,
                'aqi_150_pod': np.nan,
                'aqi_150_csi': np.nan,
            }
            if setup_label == 'forward_common':
                sub_p = p_slice.loc[p_slice['variant'].eq(v_name)]
                ev75 = compute_event_metrics_for_frame(sub_p, 75.0)
                ev150 = compute_event_metrics_for_frame(sub_p, 150.0)
                row.update({
                    'aqi_75_pod': ev75['probability_of_detection'],
                    'aqi_75_csi': ev75['csi'],
                    'aqi_150_pod': ev150['probability_of_detection'],
                    'aqi_150_csi': ev150['csi'],
                })
            summary_rows.append(row)

    return pd.DataFrame(summary_rows), monthly_df, cond_df


def run_forward_refit_length_ablation(
    matrix_7d: pd.DataFrame,
    cols_7d: list[str],
    stage8_cfg: dict,
    all_months: list[str],
    dev_months: set[str],
    selection_by_month: dict[str, dict[str, str]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare forward_common refit_months in (6, 12, 18, 24) across all 4 frozen models and Rules A/B/C."""
    models = list(stage8_cfg['selection']['tie_order'])
    tie_atol = float(stage8_cfg['selection']['tie_atol'])
    spec = window_config(stage8_cfg, 7, int(stage8_cfg['seed']))

    monthly_rows: list[dict] = []
    for month in all_months:
        period = 'dev_15m' if month in dev_months else 'locked_6m'
        sel = selection_by_month[month]
        for refit_m in REFIT_WINDOWS:
            dates_cfg = dict(stage8_cfg['dates'], refit_months=refit_m)
            bounds = split_bounds(month, dates_cfg)
            fit_start, fit_end = bounds['refit']
            eval_start, eval_end = bounds['forward']
            train = matrix_7d.loc[matrix_7d['target_date'].ge(fit_start) & matrix_7d['target_date'].lt(fit_end)]
            evaluation = matrix_7d.loc[matrix_7d['target_date'].ge(eval_start) & matrix_7d['target_date'].lt(eval_end)]

            mae_map: dict[str, float] = {}
            rmse_map: dict[str, float] = {}
            for model in models:
                with threadpool_limits(limits=1):
                    preds, _ = fit_predict(model, train, evaluation, cols_7d, spec)
                frame = evaluation[['station', 'target_date', TARGET]].rename(columns={TARGET: 'y_true'}).assign(y_pred=preds)
                mae, rmse, bias = macro_mae_rmse_from_frame(frame)
                mae_map[model] = mae
                rmse_map[model] = rmse
                monthly_rows.append({
                    'period': period,
                    'selection_month': month,
                    'refit_months': int(refit_m),
                    'strategy': model,
                    'n_fit_rows': int(len(train)),
                    'n_eval_rows': int(len(evaluation)),
                    'macro_mae': mae,
                    'macro_rmse': rmse,
                    'mean_bias': bias,
                    'is_month_oracle_mae': False,
                })

            oracle_mdl = rank_candidates_within_setup(mae_map, models, tie_atol)[0][0]
            for r in monthly_rows[-len(models):]:
                if r['strategy'] == oracle_mdl:
                    r['is_month_oracle_mae'] = True

            for rule_key in ('A', 'B', 'C'):
                chosen = sel[rule_key]
                monthly_rows.append({
                    'period': period,
                    'selection_month': month,
                    'refit_months': int(refit_m),
                    'strategy': f'Rule {rule_key}',
                    'n_fit_rows': int(len(train)),
                    'n_eval_rows': int(len(evaluation)),
                    'macro_mae': mae_map[chosen],
                    'macro_rmse': rmse_map[chosen],
                    'mean_bias': np.nan,
                    'is_month_oracle_mae': chosen == oracle_mdl,
                })

    monthly_df = pd.DataFrame(monthly_rows)
    summary_rows: list[dict] = []
    for period_name, p_df in [
        ('dev_15m', monthly_df.loc[monthly_df['period'].eq('dev_15m')]),
        ('locked_6m', monthly_df.loc[monthly_df['period'].eq('locked_6m')]),
        ('combined_21m', monthly_df),
    ]:
        base12 = (
            p_df.loc[p_df['refit_months'].eq(12)]
            .groupby('strategy', as_index=False)
            .agg(mae12=('macro_mae', 'mean'), rmse12=('macro_rmse', 'mean'))
            .set_index('strategy')
        )
        for (refit_m, strat), grp in p_df.groupby(['refit_months', 'strategy'], sort=False):
            mean_mae = float(grp['macro_mae'].mean())
            mean_rmse = float(grp['macro_rmse'].mean())
            summary_rows.append({
                'period': period_name,
                'refit_months': int(refit_m),
                'strategy': strat,
                'n_months': int(len(grp)),
                'mean_fwd_mae': mean_mae,
                'mean_fwd_rmse': mean_rmse,
                'delta_vs_12m_mae': float(mean_mae - base12.loc[strat, 'mae12']),
                'delta_vs_12m_rmse': float(mean_rmse - base12.loc[strat, 'rmse12']),
                'oracle_mae_wins': int(grp['is_month_oracle_mae'].sum()),
            })
    return pd.DataFrame(summary_rows), monthly_df


def run_b4_analysis(
    output_dir: Path = DEFAULT_OUTPUT,
    protocol_path: Path = ROOT / 'configs' / 'stage8_kisi2_protocol.json',
    locked_cfg_path: Path = ROOT / 'configs' / 'locked_test.json',
) -> dict:
    """Execute complete Step B4 analysis and write CSV/JSON/Markdown outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    locked_cfg, stage8_cfg, _ = load_frozen_configs(locked_cfg_path)
    protocol = json.loads(protocol_path.read_text(encoding='utf-8'))

    dev42 = validate_and_load_run_package(ROOT / protocol['primary_input_dir'], protocol, expected_seed=42)
    test42, adapted_test = validate_locked_package_for_analysis(
        ROOT / locked_cfg['output_root'] / 'primary', locked_cfg, protocol, expected_seed=42
    )
    dev_tables = build_selection_and_forward_tables(dev42, protocol)
    test_tables = build_selection_and_forward_tables(test42, adapted_test)

    # 1. Committed Ridge pathology + zero-clipping selection impact
    setup_path_dev, m_path_dev = compute_committed_ridge_pathology(dev42['predictions'], 'dev_15m')
    setup_path_test, m_path_test = compute_committed_ridge_pathology(test42['predictions'], 'locked_6m')
    comb_preds = pd.concat([dev42['predictions'], test42['predictions']], ignore_index=True)
    setup_path_comb, _ = compute_committed_ridge_pathology(comb_preds, 'combined_21m')
    committed_path_setup = pd.concat([setup_path_dev, setup_path_test, setup_path_comb], ignore_index=True)
    committed_path_monthly = pd.concat([m_path_dev, m_path_test], ignore_index=True)

    clip_sel_dev = evaluate_clip0_selection_impact(dev42, protocol, 'dev_15m')
    clip_sel_test = evaluate_clip0_selection_impact(test42, adapted_test, 'locked_6m')
    clip_sel_all = pd.concat([clip_sel_dev, clip_sel_test], ignore_index=True)

    # 2. Causal hourly -> daily -> 7d/14d/28d feature matrices strictly < horizon_end_exclusive
    raw, _, _, _ = load_hourly_data(ROOT)
    daily = build_daily_inputs(raw, stage8_cfg['features']['wind_direction_order'])
    daily_horizon = daily.loc[daily['target_date'].lt(pd.Timestamp(locked_cfg['horizon_end_exclusive']))].copy()
    matrices: dict[int, tuple[pd.DataFrame, list[str]]] = {}
    for hist in (7, 14, 28):
        spec = window_config(stage8_cfg, hist, int(stage8_cfg['seed']))
        mat, dict_df = build_features(daily_horizon, spec)
        mat = mat.sort_values(['station', 'target_date']).reset_index(drop=True)
        matrices[hist] = (mat, dict_df['feature'].tolist())

    all_months = [*protocol['selection_months'], *locked_cfg['selection_months']]
    dev_month_set = set(protocol['selection_months'])

    # 3. Ridge causal variants + conditioning diagnostics
    variant_summary, variant_monthly, cond_df = run_ridge_variants_and_conditioning(
        matrices, stage8_cfg, all_months, dev_month_set
    )

    # Exact verification: Ridge_raw_a1 forward_common MUST match committed Stage 8 + B1 Ridge macro MAE
    committed_ridge_fwd = pd.concat([
        dev42['fwd_macro'].loc[dev42['fwd_macro']['model'].eq('Ridge'), ['selection_month', 'mae']],
        test42['fwd_macro'].loc[test42['fwd_macro']['model'].eq('Ridge'), ['selection_month', 'mae']],
    ], ignore_index=True).set_index('selection_month')['mae']
    repro_ridge_fwd = variant_monthly.loc[
        variant_monthly['setup_label'].eq('forward_common') & variant_monthly['variant'].eq('Ridge_raw_a1'),
        ['selection_month', 'macro_mae'],
    ].set_index('selection_month')['macro_mae']
    max_ridge_repro_diff = float((committed_ridge_fwd - repro_ridge_fwd).abs().max())
    if max_ridge_repro_diff > 1e-11:
        raise ValueError(f'Ridge_raw_a1 reproduction mismatch vs committed outputs: {max_ridge_repro_diff}')

    # 4. Forward refit-window ablation (6m, 12m, 18m, 24m) across all 4 frozen models + Rules A/B/C
    sel_by_month = {}
    for row in pd.concat([dev_tables['monthly_selection_table'], test_tables['monthly_selection_table']], ignore_index=True).itertuples(index=False):
        sel_by_month[row.selection_month] = {'A': row.A, 'B': row.B, 'C': row.C}

    refit_summary, refit_monthly = run_forward_refit_length_ablation(
        matrices[7][0], matrices[7][1], stage8_cfg, all_months, dev_month_set, sel_by_month
    )

    # Exact verification: refit_months=12 MUST match committed forward_common across all 21m x 4 models
    comm_fwd_all = pd.concat([dev42['fwd_macro'], test42['fwd_macro']], ignore_index=True)[
        ['selection_month', 'model', 'mae']
    ].rename(columns={'model': 'strategy'})
    repro_12 = refit_monthly.loc[
        refit_monthly['refit_months'].eq(12) & refit_monthly['strategy'].isin(stage8_cfg['selection']['tie_order']),
        ['selection_month', 'strategy', 'macro_mae'],
    ]
    merged_12 = comm_fwd_all.merge(repro_12, on=['selection_month', 'strategy'], validate='one_to_one')
    max_refit12_diff = float((merged_12['mae'] - merged_12['macro_mae']).abs().max())
    if max_refit12_diff > 1e-11:
        raise ValueError(f'refit_months=12 reproduction mismatch vs committed outputs: {max_refit12_diff}')

    committed_path_setup.to_csv(output_dir / 'committed_ridge_pathology_by_setup.csv', index=False)
    committed_path_monthly.to_csv(output_dir / 'committed_ridge_monthly_detail.csv', index=False)
    clip_sel_all.to_csv(output_dir / 'committed_clip0_selection_impact.csv', index=False)
    cond_df.to_csv(output_dir / 'ridge_condition_numbers.csv', index=False)
    variant_summary.to_csv(output_dir / 'ridge_variant_comparison.csv', index=False)
    variant_monthly.to_csv(output_dir / 'ridge_variant_monthly.csv', index=False)
    refit_summary.to_csv(output_dir / 'forward_refit_ablation_summary.csv', index=False)
    refit_monthly.to_csv(output_dir / 'forward_refit_ablation_monthly.csv', index=False)

    summary = {
        'exact_reproduction_checks': {
            'max_ridge_raw_forward_mae_diff': max_ridge_repro_diff,
            'max_refit12_all_models_forward_mae_diff': max_refit12_diff,
        },
        'committed_clip0_selection_changed_months': {
            'dev_15m': int(clip_sel_dev['any_rule_changed'].sum()),
            'locked_6m': int(clip_sel_test['any_rule_changed'].sum()),
        },
        'ridge_condition_summary_mean': (
            cond_df.loc[cond_df['variant'].eq('Ridge_raw_a1')]
            .groupby(['period', 'setup_label', 'history_days'], as_index=False)
            .agg(
                mean_cond_number=('cond_number', 'mean'),
                max_cond_number=('cond_number', 'max'),
                mean_coef_l2=('coef_l2_norm', 'mean'),
                mean_pm25_lag_coef_abs_sum=('pm25_lag_coef_abs_sum', 'mean'),
            )
            .to_dict('records')
        ),
        'ridge_variant_forward_21m': (
            variant_summary.loc[variant_summary['period'].eq('combined_21m') & variant_summary['setup_label'].eq('forward_common')]
            .to_dict('records')
        ),
        'forward_refit_summary_21m': (
            refit_summary.loc[refit_summary['period'].eq('combined_21m')].to_dict('records')
        ),
    }
    (output_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    write_b4_readme(output_dir / 'README.md', committed_path_setup, clip_sel_all, variant_summary, cond_df, refit_summary, summary)
    return summary


def write_b4_readme(
    path: Path,
    committed_path_setup: pd.DataFrame,
    clip_sel_all: pd.DataFrame,
    variant_summary: pd.DataFrame,
    cond_df: pd.DataFrame,
    refit_summary: pd.DataFrame,
    summary: dict,
) -> None:
    """Write Step B4 markdown report."""
    lines = [
        '# Step B4 — Ridge Pathology (`hist28` & Negative Predictions) and Forward Refit Length Ablation',
        '',
        f"- Exact baseline checks: Ridge reproduction `max_abs_diff = {summary['exact_reproduction_checks']['max_ridge_raw_forward_mae_diff']:.3e}`; "
        f"`12m` refit reproduction across 84 runs `max_abs_diff = {summary['exact_reproduction_checks']['max_refit12_all_models_forward_mae_diff']:.3e}`.",
        '',
        '## 1. Committed Ridge Negative Predictions & Zero-Clipping by Setup',
        '',
        '| Period | Setup | Negative % | Min Pred | Mean MAE (Raw) | Mean MAE (Clip>=0) | Mean RMSE (Raw) | Mean RMSE (Clip>=0) |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    for r in committed_path_setup.itertuples(index=False):
        lines.append(
            f'| {r.period} | {r.setup_id} | {r.pct_negative:.2f}% | {r.min_y_pred:.2f} '
            f'| {r.mean_macro_mae_raw:.3f} | {r.mean_macro_mae_clip0:.3f} '
            f'| {r.mean_macro_rmse_raw:.3f} | {r.mean_macro_rmse_clip0:.3f} |'
        )

    lines.extend([
        '',
        f"- Validation zero-clipping selection flips (`any_rule_changed`): "
        f"`dev_15m` = **{summary['committed_clip0_selection_changed_months']['dev_15m']}/15**, "
        f"`locked_6m` = **{summary['committed_clip0_selection_changed_months']['locked_6m']}/6**.",
        '',
        '## 2. Design-Matrix Conditioning Across History Windows (`Ridge_raw_a1`)',
        '',
        '| Period | Setup | History Days | Mean Cond Num | Max Cond Num | Mean ||coef||_2 | Mean sum|lag_coef| |',
        '|---|---|---:|---:|---:|---:|---:|',
    ])
    for r in summary['ridge_condition_summary_mean']:
        lines.append(
            f"| {r['period']} | {r['setup_label']} | {r['history_days']} "
            f"| {r['mean_cond_number']:.1f} | {r['max_cond_number']:.1f} "
            f"| {r['mean_coef_l2']:.2f} | {r['mean_pm25_lag_coef_abs_sum']:.2f} |"
        )

    lines.extend([
        '',
        '## 3. Causal Ridge Variants (`dev_15m`, `locked_6m`, `combined_21m`)',
        '',
        '| Period | Setup | Variant | Mean MAE | Mean RMSE | Mean Bias | Min Raw Pred | AQI>=150 POD |',
        '|---|---|---|---:|---:|---:|---:|---:|',
    ])
    show_v = variant_summary.loc[variant_summary['setup_label'].isin(['forward_common', 'base_val', 'hist28_val'])]
    for r in show_v.itertuples(index=False):
        pod_s = f'{r.aqi_150_pod:.3f}' if pd.notna(r.aqi_150_pod) else '-'
        lines.append(
            f'| {r.period} | {r.setup_label} | {r.variant} | {r.mean_macro_mae:.3f} '
            f'| {r.mean_macro_rmse:.3f} | {r.mean_bias:+.2f} | {r.min_raw_pred:.2f} | {pod_s} |'
        )

    lines.extend([
        '',
        '## 4. `forward_common` Refit-Window Length Ablation (`6m`, `12m`, `18m`, `24m`)',
        '',
        '| Period | Refit (m) | Strategy | Mean Fwd MAE | ΔMAE vs 12m | Mean Fwd RMSE | ΔRMSE vs 12m |',
        '|---|---:|---|---:|---:|---:|---:|',
    ])
    for r in refit_summary.itertuples(index=False):
        lines.append(
            f'| {r.period} | {r.refit_months} | {r.strategy} | {r.mean_fwd_mae:.3f} '
            f'| {r.delta_vs_12m_mae:+.3f} | {r.mean_fwd_rmse:.3f} | {r.delta_vs_12m_rmse:+.3f} |'
        )

    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    res = run_b4_analysis()
    print(f'Step B4 analysis complete -> {DEFAULT_OUTPUT}')
    print(json.dumps(res['exact_reproduction_checks'], indent=2))

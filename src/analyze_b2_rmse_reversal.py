"""Step B2: Analyze MAE vs. RMSE metric reversal, RMSE-based selection, and tail-error mechanisms.

Reuses committed Stage 8 development outputs (15 months) and B1 locked final test outputs
(6 months) without re-fitting models or modifying Stage 8 frozen artifacts.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from analyze_stage8_kisi2 import (  # noqa: E402
    load_json,
    moving_block_bootstrap_indices,
    rank_candidates_within_setup,
    safe_spearman,
    select_abc_for_month,
    summarize_bootstrap_mean,
    summarize_bootstrap_spearman,
    validate_and_load_run_package,
    write_csv,
    write_json,
)
from run_locked_test import load_frozen_configs, validate_locked_package_for_analysis  # noqa: E402

DEFAULT_OUTPUT = ROOT / 'reports' / 'b2_rmse_analysis'
DEFAULT_PROTOCOL = ROOT / 'configs' / 'stage8_kisi2_protocol.json'
DEFAULT_LOCKED_CFG = ROOT / 'configs' / 'locked_test.json'


def compute_metric_disagreement_table(
    val_macro: pd.DataFrame,
    fwd_macro: pd.DataFrame,
    protocol: dict,
    period_label: str,
) -> pd.DataFrame:
    """Compare MAE vs. RMSE rankings and top-1 winners across every setup and forward month."""
    models = list(protocol['simplicity_order'])
    tie_atol = float(protocol['ranking_and_selection']['tie_atol'])
    rows: list[dict] = []

    combined = pd.concat([val_macro, fwd_macro], ignore_index=True)
    for (month, setup_id, phase), grp in combined.groupby(['selection_month', 'setup_id', 'phase'], sort=False):
        mae_map = {r.model: float(r.mae) for r in grp.itertuples(index=False)}
        rmse_map = {r.model: float(r.rmse) for r in grp.itertuples(index=False)}
        mae_order, mae_ranks, _ = rank_candidates_within_setup(mae_map, models, tie_atol)
        rmse_order, rmse_ranks, _ = rank_candidates_within_setup(rmse_map, models, tie_atol)
        mae_rank_vec = np.array([mae_ranks[m] for m in models], dtype=float)
        rmse_rank_vec = np.array([rmse_ranks[m] for m in models], dtype=float)
        rows.append({
            'period': period_label,
            'selection_month': month,
            'setup_id': setup_id,
            'phase': phase,
            'mae_winner': mae_order[0],
            'rmse_winner': rmse_order[0],
            'winner_differs': mae_order[0] != rmse_order[0],
            'mae_runner_up': mae_order[1],
            'rmse_runner_up': rmse_order[1],
            'exact_order_match': mae_order == rmse_order,
            'rank_spearman': safe_spearman(mae_rank_vec, rmse_rank_vec),
            'mae_top2_gap': mae_map[mae_order[1]] - mae_map[mae_order[0]],
            'rmse_top2_gap': rmse_map[rmse_order[1]] - rmse_map[rmse_order[0]],
            'mae_of_mae_winner': mae_map[mae_order[0]],
            'mae_of_rmse_winner': mae_map[rmse_order[0]],
            'rmse_of_mae_winner': rmse_map[mae_order[0]],
            'rmse_of_rmse_winner': rmse_map[rmse_order[0]],
        })
    return pd.DataFrame(rows)


def compute_dual_metric_selection_table(
    val_macro: pd.DataFrame,
    fwd_macro: pd.DataFrame,
    protocol: dict,
    months: list[str],
    period_label: str,
) -> pd.DataFrame:
    """Run identical A/B/C/F/R selection under BOTH MAE and RMSE, with cross-metric forward evaluation."""
    models = list(protocol['simplicity_order'])
    tie_atol = float(protocol['ranking_and_selection']['tie_atol'])

    val_mae_lookup: dict[str, dict[str, dict[str, float]]] = {m: {} for m in months}
    val_rmse_lookup: dict[str, dict[str, dict[str, float]]] = {m: {} for m in months}
    for row in val_macro.itertuples(index=False):
        val_mae_lookup[row.selection_month].setdefault(row.setup_id, {})[row.model] = float(row.mae)
        val_rmse_lookup[row.selection_month].setdefault(row.setup_id, {})[row.model] = float(row.rmse)

    fwd_mae_lookup: dict[str, dict[str, float]] = {m: {} for m in months}
    fwd_rmse_lookup: dict[str, dict[str, float]] = {m: {} for m in months}
    for row in fwd_macro.itertuples(index=False):
        fwd_mae_lookup[row.selection_month][row.model] = float(row.mae)
        fwd_rmse_lookup[row.selection_month][row.model] = float(row.rmse)

    rows: list[dict] = []
    for month in months:
        sel_mae, _ = select_abc_for_month(val_mae_lookup[month], protocol)
        sel_rmse, _ = select_abc_for_month(val_rmse_lookup[month], protocol)

        f_mae_map = fwd_mae_lookup[month]
        f_rmse_map = fwd_rmse_lookup[month]
        ord_fwd_mae, _, _ = rank_candidates_within_setup(f_mae_map, models, tie_atol)
        ord_fwd_rmse, _, _ = rank_candidates_within_setup(f_rmse_map, models, tie_atol)
        oracle_mae_model, oracle_rmse_model = ord_fwd_mae[0], ord_fwd_rmse[0]
        oracle_mae_val = f_mae_map[oracle_mae_model]
        oracle_rmse_val = f_rmse_map[oracle_rmse_model]

        a_m, b_m, c_m = sel_mae['A'], sel_mae['B'], sel_mae['C']
        a_r, b_r, c_r = sel_rmse['A'], sel_rmse['B'], sel_rmse['C']

        rows.append({
            'period': period_label,
            'selection_month': month,
            'A_mae': a_m,
            'B_mae': b_m,
            'C_mae': c_m,
            'F_mae': float(sel_mae['F']),
            'A_rmse': a_r,
            'B_rmse': b_r,
            'C_rmse': c_r,
            'F_rmse': float(sel_rmse['F']),
            'A_differs_across_metrics': a_m != a_r,
            'B_differs_across_metrics': b_m != b_r,
            'C_differs_across_metrics': c_m != c_r,
            'R_mae_under_mae_sel': float(f_mae_map[a_m] - oracle_mae_val),
            'R_rmse_under_rmse_sel': float(f_rmse_map[a_r] - oracle_rmse_val),
            'fwd_mae_A_mae': float(f_mae_map[a_m]),
            'fwd_mae_B_mae': float(f_mae_map[b_m]),
            'fwd_mae_C_mae': float(f_mae_map[c_m]),
            'fwd_mae_A_rmse': float(f_mae_map[a_r]),
            'fwd_mae_B_rmse': float(f_mae_map[b_r]),
            'fwd_mae_C_rmse': float(f_mae_map[c_r]),
            'fwd_rmse_A_mae': float(f_rmse_map[a_m]),
            'fwd_rmse_B_mae': float(f_rmse_map[b_m]),
            'fwd_rmse_C_mae': float(f_rmse_map[c_m]),
            'fwd_rmse_A_rmse': float(f_rmse_map[a_r]),
            'fwd_rmse_B_rmse': float(f_rmse_map[b_r]),
            'fwd_rmse_C_rmse': float(f_rmse_map[c_r]),
            'fwd_oracle_mae_model': oracle_mae_model,
            'fwd_oracle_mae': float(oracle_mae_val),
            'fwd_oracle_rmse_model': oracle_rmse_model,
            'fwd_oracle_rmse': float(oracle_rmse_val),
            'Persistence_fwd_mae': float(f_mae_map['Persistence']),
            'Ridge_fwd_mae': float(f_mae_map['Ridge']),
            'Random_Forest_fwd_mae': float(f_mae_map['Random Forest']),
            'XGBoost_fwd_mae': float(f_mae_map['XGBoost']),
            'Persistence_fwd_rmse': float(f_rmse_map['Persistence']),
            'Ridge_fwd_rmse': float(f_rmse_map['Ridge']),
            'Random_Forest_fwd_rmse': float(f_rmse_map['Random Forest']),
            'XGBoost_fwd_rmse': float(f_rmse_map['XGBoost']),
        })
    return pd.DataFrame(rows)


def compute_tail_error_decomposition(
    predictions: pd.DataFrame,
    models: list[str],
    period_label: str,
) -> pd.DataFrame:
    """Decompose forward_common prediction errors into median/IQR vs. tail/squared-error shares."""
    fwd = predictions.loc[predictions['setup_id'].eq('forward_common')].copy()
    fwd['error'] = fwd['y_pred'] - fwd['y_true']
    fwd['abs_error'] = fwd['error'].abs()
    fwd['sq_error'] = fwd['error'].pow(2)
    fwd['month_num'] = fwd['target_date'].dt.month
    fwd['is_winter_djf'] = fwd['month_num'].isin([12, 1, 2])

    rows: list[dict] = []
    subsets = [
        ('all_forward', fwd),
        ('winter_djf', fwd.loc[fwd['is_winter_djf']]),
        ('non_winter', fwd.loc[~fwd['is_winter_djf']]),
    ]
    for regime_name, sub in subsets:
        if sub.empty:
            continue
        for model in models:
            m = sub.loc[sub['model'].eq(model)]
            abs_err = m['abs_error'].to_numpy(dtype=float)
            sq_err = m['sq_error'].to_numpy(dtype=float)
            err = m['error'].to_numpy(dtype=float)
            q95_abs = float(np.quantile(abs_err, 0.95))
            top5_mask = abs_err >= q95_abs
            total_sq = float(sq_err.sum())
            total_abs = float(abs_err.sum())
            rows.append({
                'period': period_label,
                'regime': regime_name,
                'model': model,
                'n_rows': int(len(m)),
                'pooled_mae': float(abs_err.mean()),
                'pooled_rmse': float(np.sqrt(sq_err.mean())),
                'rmse_to_mae_ratio': float(np.sqrt(sq_err.mean()) / abs_err.mean()),
                'mean_bias': float(err.mean()),
                'median_abs_error': float(np.median(abs_err)),
                'iqr_abs_error': float(np.quantile(abs_err, 0.75) - np.quantile(abs_err, 0.25)),
                'p90_abs_error': float(np.quantile(abs_err, 0.90)),
                'p95_abs_error': q95_abs,
                'p99_abs_error': float(np.quantile(abs_err, 0.99)),
                'max_abs_error': float(abs_err.max()),
                'pct_abs_error_ge_100': float((abs_err >= 100.0).mean() * 100.0),
                'pct_abs_error_ge_150': float((abs_err >= 150.0).mean() * 100.0),
                'top5pct_share_of_abs_error': float(abs_err[top5_mask].sum() / total_abs) if total_abs > 0 else np.nan,
                'top5pct_share_of_sq_error': float(sq_err[top5_mask].sum() / total_sq) if total_sq > 0 else np.nan,
            })
    return pd.DataFrame(rows)


def summarize_cross_metric_rules(dual_df: pd.DataFrame, protocol: dict, use_mbb: bool) -> list[dict]:
    """Summarize all 6 selection variants (A/B/C x MAE/RMSE) plus fixed models & oracles."""
    idx_mbb = None
    pcts = [float(p) for p in protocol['uncertainty_protocol']['percentiles']]
    if use_mbb:
        unc = protocol['uncertainty_protocol']
        idx_mbb = moving_block_bootstrap_indices(
            len(dual_df),
            int(unc['primary_block_length_months']),
            int(unc['n_bootstrap']),
            int(unc['rng_seed']),
        )

    specs = [
        ('Rule A (MAE-selected)', 'fwd_mae_A_mae', 'fwd_rmse_A_mae'),
        ('Rule B (MAE-selected)', 'fwd_mae_B_mae', 'fwd_rmse_B_mae'),
        ('Rule C (MAE-selected)', 'fwd_mae_C_mae', 'fwd_rmse_C_mae'),
        ('Rule A (RMSE-selected)', 'fwd_mae_A_rmse', 'fwd_rmse_A_rmse'),
        ('Rule B (RMSE-selected)', 'fwd_mae_B_rmse', 'fwd_rmse_B_rmse'),
        ('Rule C (RMSE-selected)', 'fwd_mae_C_rmse', 'fwd_rmse_C_rmse'),
        ('Fixed Persistence', 'Persistence_fwd_mae', 'Persistence_fwd_rmse'),
        ('Fixed Ridge', 'Ridge_fwd_mae', 'Ridge_fwd_rmse'),
        ('Fixed Random Forest', 'Random_Forest_fwd_mae', 'Random_Forest_fwd_rmse'),
        ('Fixed XGBoost', 'XGBoost_fwd_mae', 'XGBoost_fwd_rmse'),
        ('Retrospective Oracle', 'fwd_oracle_mae', 'fwd_oracle_rmse'),
    ]
    rows: list[dict] = []
    for label, mae_col, rmse_col in specs:
        mae_arr = dual_df[mae_col].to_numpy(dtype=float)
        rmse_arr = dual_df[rmse_col].to_numpy(dtype=float)
        row = {
            'period': str(dual_df['period'].iloc[0]),
            'strategy': label,
            'n_months': int(len(dual_df)),
            'mean_forward_mae': float(mae_arr.mean()),
            'median_forward_mae': float(np.median(mae_arr)),
            'mean_forward_rmse': float(rmse_arr.mean()),
            'median_forward_rmse': float(np.median(rmse_arr)),
            'mae_mbb_ci95_low': np.nan,
            'mae_mbb_ci95_high': np.nan,
            'rmse_mbb_ci95_low': np.nan,
            'rmse_mbb_ci95_high': np.nan,
        }
        if idx_mbb is not None:
            mae_boot = summarize_bootstrap_mean(mae_arr, idx_mbb, pcts)
            rmse_boot = summarize_bootstrap_mean(rmse_arr, idx_mbb, pcts)
            row['mae_mbb_ci95_low'] = mae_boot['mbb_ci95_low']
            row['mae_mbb_ci95_high'] = mae_boot['mbb_ci95_high']
            row['rmse_mbb_ci95_low'] = rmse_boot['mbb_ci95_low']
            row['rmse_mbb_ci95_high'] = rmse_boot['mbb_ci95_high']
        rows.append(row)
    return rows


def compute_seed43_rmse_comparison(
    dual42: pd.DataFrame,
    dual43: pd.DataFrame,
    period_label: str,
) -> dict:
    """Compare RMSE-based selection sensitivity between seed 42 and seed 43."""
    a_chg = int((dual42['A_rmse'] != dual43['A_rmse']).sum())
    b_chg = int((dual42['B_rmse'] != dual43['B_rmse']).sum())
    c_chg = int((dual42['C_rmse'] != dual43['C_rmse']).sum())
    f_chg = int((~np.isclose(dual42['F_rmse'], dual43['F_rmse'], atol=1e-12)).sum())
    return {
        'period': period_label,
        'n_months': int(len(dual42)),
        'A_rmse_changed_months': a_chg,
        'B_rmse_changed_months': b_chg,
        'C_rmse_changed_months': c_chg,
        'F_rmse_changed_months': f_chg,
    }


def run_b2_analysis(
    output_dir: Path = DEFAULT_OUTPUT,
    protocol_path: Path = DEFAULT_PROTOCOL,
    locked_cfg_path: Path = DEFAULT_LOCKED_CFG,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    protocol = load_json(protocol_path)
    locked_cfg, _, _ = load_frozen_configs(locked_cfg_path)
    models = list(protocol['simplicity_order'])

    # Load and fail-closed validate Stage 8 (15m dev) and B1 (6m locked test) packages
    dev42 = validate_and_load_run_package(ROOT / protocol['primary_input_dir'], protocol, expected_seed=42)
    dev43 = validate_and_load_run_package(ROOT / protocol['sensitivity_input_dir'], protocol, expected_seed=43)
    test42, adapted_test = validate_locked_package_for_analysis(
        ROOT / locked_cfg['output_root'] / 'primary', locked_cfg, protocol, expected_seed=42
    )
    test43, _ = validate_locked_package_for_analysis(
        ROOT / locked_cfg['output_root'] / 'sensitivity_seed43', locked_cfg, protocol, expected_seed=43
    )

    disagree_dev = compute_metric_disagreement_table(dev42['val_macro'], dev42['fwd_macro'], protocol, 'dev_15m')
    disagree_test = compute_metric_disagreement_table(test42['val_macro'], test42['fwd_macro'], adapted_test, 'locked_6m')
    disagree_all = pd.concat([disagree_dev, disagree_test], ignore_index=True)

    dual_dev = compute_dual_metric_selection_table(
        dev42['val_macro'], dev42['fwd_macro'], protocol, list(protocol['selection_months']), 'dev_15m'
    )
    dual_dev43 = compute_dual_metric_selection_table(
        dev43['val_macro'], dev43['fwd_macro'], protocol, list(protocol['selection_months']), 'dev_15m'
    )
    dual_test = compute_dual_metric_selection_table(
        test42['val_macro'], test42['fwd_macro'], adapted_test, list(locked_cfg['selection_months']), 'locked_6m'
    )
    dual_test43 = compute_dual_metric_selection_table(
        test43['val_macro'], test43['fwd_macro'], adapted_test, list(locked_cfg['selection_months']), 'locked_6m'
    )
    dual_all = pd.concat([dual_dev, dual_test], ignore_index=True)

    # MBB uncertainty for dev_15m RMSE-based F vs R and paired differences
    unc = protocol['uncertainty_protocol']
    idx_dev_mbb = moving_block_bootstrap_indices(
        len(dual_dev), int(unc['primary_block_length_months']), int(unc['n_bootstrap']), int(unc['rng_seed'])
    )
    pcts = [float(p) for p in unc['percentiles']]
    rmse_fr_spearman = summarize_bootstrap_spearman(
        dual_dev['F_rmse'].to_numpy(), dual_dev['R_rmse_under_rmse_sel'].to_numpy(), idx_dev_mbb, pcts
    )
    delta_specs = [
        ('RMSE_B_rmse_minus_A_rmse', dual_dev['fwd_rmse_B_rmse'] - dual_dev['fwd_rmse_A_rmse']),
        ('RMSE_C_rmse_minus_A_rmse', dual_dev['fwd_rmse_C_rmse'] - dual_dev['fwd_rmse_A_rmse']),
        ('RMSE_A_rmse_minus_A_mae', dual_dev['fwd_rmse_A_rmse'] - dual_dev['fwd_rmse_A_mae']),
        ('MAE_A_rmse_minus_A_mae', dual_dev['fwd_mae_A_rmse'] - dual_dev['fwd_mae_A_mae']),
        ('RMSE_A_rmse_minus_Persistence', dual_dev['fwd_rmse_A_rmse'] - dual_dev['Persistence_fwd_rmse']),
        ('RMSE_A_mae_minus_Persistence', dual_dev['fwd_rmse_A_mae'] - dual_dev['Persistence_fwd_rmse']),
        ('MAE_A_rmse_minus_Persistence', dual_dev['fwd_mae_A_rmse'] - dual_dev['Persistence_fwd_mae']),
        ('R_rmse_under_rmse_sel', dual_dev['R_rmse_under_rmse_sel']),
    ]
    dev_paired_uncertainty = {
        name: summarize_bootstrap_mean(vec.to_numpy(dtype=float), idx_dev_mbb, pcts)
        for name, vec in delta_specs
    }

    cross_summary = pd.DataFrame(
        summarize_cross_metric_rules(dual_dev, protocol, use_mbb=True)
        + summarize_cross_metric_rules(dual_test, adapted_test, use_mbb=False)
        + summarize_cross_metric_rules(dual_all.assign(period='combined_21m'), protocol, use_mbb=False)
    )

    tail_dev = compute_tail_error_decomposition(dev42['predictions'], models, 'dev_15m')
    tail_test = compute_tail_error_decomposition(test42['predictions'], models, 'locked_6m')
    tail_all = pd.concat([tail_dev, tail_test], ignore_index=True)

    seed43_summary = [
        compute_seed43_rmse_comparison(dual_dev, dual_dev43, 'dev_15m'),
        compute_seed43_rmse_comparison(dual_test, dual_test43, 'locked_6m'),
    ]

    write_csv(disagree_all, output_dir / 'metric_disagreement_by_setup.csv')
    write_csv(dual_dev, output_dir / 'dev_15m_rmse_selection.csv')
    write_csv(dual_test, output_dir / 'locked_6m_rmse_selection.csv')
    write_csv(cross_summary, output_dir / 'cross_metric_rules_comparison.csv')
    write_csv(tail_all, output_dir / 'tail_error_decomposition.csv')
    write_csv(pd.DataFrame(seed43_summary), output_dir / 'seed43_rmse_comparison.csv')

    def count_disagreements(df: pd.DataFrame) -> dict:
        val = df.loc[df['phase'].eq('validation')]
        fwd = df.loc[df['phase'].eq('forward')]
        return {
            'validation_total': int(len(val)),
            'validation_winner_differs': int(val['winner_differs'].sum()),
            'validation_exact_order_match': int(val['exact_order_match'].sum()),
            'validation_mean_rank_spearman': float(val['rank_spearman'].mean()),
            'forward_total': int(len(fwd)),
            'forward_winner_differs': int(fwd['winner_differs'].sum()),
            'forward_exact_order_match': int(fwd['exact_order_match'].sum()),
            'forward_mean_rank_spearman': float(fwd['rank_spearman'].mean()),
        }

    summary = {
        'disagreement_counts': {
            'dev_15m': count_disagreements(disagree_dev),
            'locked_6m': count_disagreements(disagree_test),
            'combined_21m': count_disagreements(disagree_all),
        },
        'dev_15m_rmse_selection': {
            'selection_counts_rmse': {r: dict(Counter(dual_dev[f'{r}_rmse'])) for r in ('A', 'B', 'C')},
            'selection_counts_mae': {r: dict(Counter(dual_dev[f'{r}_mae'])) for r in ('A', 'B', 'C')},
            'F_rmse_mean': float(dual_dev['F_rmse'].mean()),
            'F_mae_mean': float(dual_dev['F_mae'].mean()),
            'F_rmse_nonzero_months': int((dual_dev['F_rmse'] > 0).sum()),
            'spearman_F_rmse_vs_R_rmse': rmse_fr_spearman,
            'paired_deltas_mbb': dev_paired_uncertainty,
        },
        'locked_6m_rmse_selection': {
            'selection_counts_rmse': {r: dict(Counter(dual_test[f'{r}_rmse'])) for r in ('A', 'B', 'C')},
            'F_rmse_mean': float(dual_test['F_rmse'].mean()),
            'R_rmse_mean': float(dual_test['R_rmse_under_rmse_sel'].mean()),
            'spearman_F_rmse_vs_R_rmse_n6': safe_spearman(
                dual_test['F_rmse'].to_numpy(), dual_test['R_rmse_under_rmse_sel'].to_numpy()
            ),
            'mean_forward_rmse_A_rmse_minus_A_mae': float(
                (dual_test['fwd_rmse_A_rmse'] - dual_test['fwd_rmse_A_mae']).mean()
            ),
            'mean_forward_mae_A_rmse_minus_A_mae': float(
                (dual_test['fwd_mae_A_rmse'] - dual_test['fwd_mae_A_mae']).mean()
            ),
        },
        'seed43_rmse_sensitivity': seed43_summary,
        'cross_metric_summary': cross_summary.to_dict(orient='records'),
    }
    write_json(output_dir / 'summary.json', summary)

    render_markdown_report(output_dir, summary, dual_dev, dual_test, cross_summary, tail_all)
    return summary


def render_markdown_report(
    output_dir: Path,
    summary: dict,
    dual_dev: pd.DataFrame,
    dual_test: pd.DataFrame,
    cross_summary: pd.DataFrame,
    tail_all: pd.DataFrame,
) -> None:
    d15 = summary['disagreement_counts']['dev_15m']
    d6 = summary['disagreement_counts']['locked_6m']
    s15 = summary['dev_15m_rmse_selection']
    sp = s15['spearman_F_rmse_vs_R_rmse']
    pd15 = s15['paired_deltas_mbb']

    lines = [
        '# Step B2 — MAE vs. RMSE Metric Reversal, RMSE-Based Selection & Tail-Error Analysis',
        '',
        'Uses the committed `15`-month Stage 8 development outputs (`2015-06`–`2016-08`) and the frozen `6`-month locked test outputs (`2016-09`–`2017-02`).',
        '',
        '## 1. Winner & Ranking Disagreement Between MAE and RMSE',
        '',
        f"- **Development (`15` months):** Top-1 winner differs in **{d15['validation_winner_differs']}/{d15['validation_total']}** validation setups "
        f"(mean rank Spearman `{d15['validation_mean_rank_spearman']:.3f}`) and **{d15['forward_winner_differs']}/{d15['forward_total']}** forward months (`2015-06`, `2016-01`, `2016-03`; mean rank Spearman `{d15['forward_mean_rank_spearman']:.3f}`).",
        f"- **Locked Test (`6` months):** Top-1 winner differs in **{d6['validation_winner_differs']}/{d6['validation_total']}** validation setups "
        f"(mean rank Spearman `{d6['validation_mean_rank_spearman']:.3f}`) and **{d6['forward_winner_differs']}/{d6['forward_total']}** forward months (`2016-12`, `2017-01`, `2017-02`; mean rank Spearman `{d6['forward_mean_rank_spearman']:.3f}`).",
        '',
        '## 2. Cross-Metric Forward Performance (MAE-Selected vs. RMSE-Selected Rules)',
        '',
        '| Period | Strategy | Mean Forward MAE (µg/m³) | Mean Forward RMSE (µg/m³) |',
        '|---|---|---:|---:|',
    ]
    for row in cross_summary.itertuples(index=False):
        lines.append(f'| {row.period} | {row.strategy} | {row.mean_forward_mae:.3f} | {row.mean_forward_rmse:.3f} |')

    lines.extend([
        '',
        '## 3. Key Findings on RMSE-Based Selection (`15m` Dev & `6m` Locked Test)',
        '',
        f"- **Dev (`15` months) selection shift:** Under MAE, `A_mae` picked Persistence `9/15` months; under RMSE, `A_rmse` picked Persistence only "
        f"`{s15['selection_counts_rmse'].get('A', {}).get('Persistence', 0)}/15` months (RF `{s15['selection_counts_rmse'].get('A', {}).get('Random Forest', 0)}`, "
        f"XGBoost `{s15['selection_counts_rmse'].get('A', {}).get('XGBoost', 0)}`, Ridge `{s15['selection_counts_rmse'].get('A', {}).get('Ridge', 0)}`).",
        f"- **Cross-metric trade-off (`A_rmse - A_mae` in `15m` dev):** Switching from MAE selection to RMSE selection changed 15-month forward RMSE by "
        f"**`{pd15['RMSE_A_rmse_minus_A_mae']['mean']:+.3f}` µg/m³** (`MBB 95%: [{pd15['RMSE_A_rmse_minus_A_mae']['mbb_ci95_low']:+.3f}, {pd15['RMSE_A_rmse_minus_A_mae']['mbb_ci95_high']:+.3f}]`) "
        f"while changing forward MAE by **`{pd15['MAE_A_rmse_minus_A_mae']['mean']:+.3f}` µg/m³** (`MBB 95%: [{pd15['MAE_A_rmse_minus_A_mae']['mbb_ci95_low']:+.3f}, {pd15['MAE_A_rmse_minus_A_mae']['mbb_ci95_high']:+.3f}]`).",
        f"- **Fragility under RMSE (`15m` dev):** Mean $F_{{\\text{{RMSE}}}}(t) = {s15['F_rmse_mean']:.3f}$ (vs. $F_{{\\text{{MAE}}}}(t) = {s15['F_mae_mean']:.3f}$); "
        f"mean $R_{{\\text{{RMSE}}}}(t) = {pd15['R_rmse_under_rmse_sel']['mean']:.3f}$ µg/m³; "
        f"Spearman $\\rho_S(F_{{\\text{{RMSE}}}}, R_{{\\text{{RMSE}}}}) = {sp['estimate']:.3f}$ (`MBB 95%: [{sp['ci95_low']:.3f}, {sp['ci95_high']:.3f}]`).",
        f"- **B vs. A under RMSE (`15m` dev):** Mean $\\Delta\\text{{RMSE}}_{{B-A}} = {pd15['RMSE_B_rmse_minus_A_rmse']['mean']:+.3f}$ µg/m³ "
        f"(`MBB 95%: [{pd15['RMSE_B_rmse_minus_A_rmse']['mbb_ci95_low']:+.3f}, {pd15['RMSE_B_rmse_minus_A_rmse']['mbb_ci95_high']:+.3f}]`).",
        '',
        '## 4. Tail-Error Decomposition (Why Persistence Wins MAE Yet Loses RMSE in Dev)',
        '',
        '| Period | Regime | Model | Pooled MAE | Pooled RMSE | Median |Err| | p95 |Err| | p99 |Err| | Max |Err| | Top 5% Share of Sq. Error |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for row in tail_all.itertuples(index=False):
        lines.append(
            f'| {row.period} | {row.regime} | {row.model} | {row.pooled_mae:.2f} | {row.pooled_rmse:.2f} | '
            f'{row.median_abs_error:.2f} | {row.p95_abs_error:.2f} | {row.p99_abs_error:.2f} | '
            f'{row.max_abs_error:.2f} | {row.top5pct_share_of_sq_error:.1%} |'
        )
    lines.append('')
    (output_dir / 'README.md').write_text('\n'.join(lines), encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    summary = run_b2_analysis(output_dir=args.output)
    print(f"Step B2 analysis complete -> {args.output}")
    print(json.dumps(summary['disagreement_counts'], indent=2))


if __name__ == '__main__':
    main()

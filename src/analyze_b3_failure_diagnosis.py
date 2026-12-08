"""Step B3: Diagnose H1 failure, regime shifts, Rule B losses, station errors, and high-event skill."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

import sys
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from analyze_stage6 import event_scores  # noqa: E402
from analyze_stage8_kisi2 import (  # noqa: E402
    build_selection_and_forward_tables,
    rank_candidates_within_setup,
    safe_spearman,
    validate_and_load_run_package,
)
from run_locked_test import (  # noqa: E402
    ROOT,
    load_frozen_configs,
    validate_locked_package_for_analysis,
)

DEFAULT_OUTPUT = ROOT / 'reports' / 'b3_failure_diagnosis'
DEFAULT_PROTOCOL = ROOT / 'configs' / 'stage8_kisi2_protocol.json'
DEFAULT_LOCKED_CFG = ROOT / 'configs' / 'locked_test.json'
DEFAULT_TARGETS = ROOT / 'data' / 'processed' / 'daily_targets.csv'

AQI_THRESHOLDS = (75.0, 115.0, 150.0)
CASE_STUDY_MONTHS = ('2015-10', '2015-12', '2016-01', '2016-07', '2016-08', '2016-10', '2017-01')


def classify_fr_quadrant(f_val: float, r_val: float, f_thresh: float = 0.5, r_thresh: float = 2.0) -> str:
    """Classify a selection month into a 2x2 fragility-vs-regret diagnostic quadrant."""
    high_f = f_val >= f_thresh
    high_r = r_val >= r_thresh
    if not high_f and not high_r:
        return 'lowF_lowR'
    if not high_f and high_r:
        return 'lowF_highR_unanimous_miss'
    if high_f and not high_r:
        return 'highF_lowR_benign_flip'
    return 'highF_highR'


def compute_distribution_stats(pers_preds: pd.DataFrame) -> pd.DataFrame:
    """Summarize observed target distribution and day-to-day persistence error per (month, setup_id)."""
    rows: list[dict] = []
    for (month, setup_id), grp in pers_preds.groupby(['selection_month', 'setup_id'], sort=False):
        y_true = grp['y_true'].to_numpy(dtype=float)
        y_pred = grp['y_pred'].to_numpy(dtype=float)
        abs_err = np.abs(y_pred - y_true)
        rows.append({
            'selection_month': month,
            'setup_id': setup_id,
            'n_obs': int(len(grp)),
            'y_mean': float(np.mean(y_true)),
            'y_std': float(np.std(y_true, ddof=0)),
            'y_q90': float(np.quantile(y_true, 0.90)),
            'pct_ge_75': float(100.0 * np.mean(y_true >= 75.0)),
            'pct_ge_150': float(100.0 * np.mean(y_true >= 150.0)),
            'pers_pooled_mae': float(np.mean(abs_err)),
            'pers_pooled_rmse': float(np.sqrt(np.mean(abs_err ** 2))),
        })
    return pd.DataFrame(rows)


def compute_monthly_h1_diagnostics(
    bundle: dict,
    tables: dict,
    protocol: dict,
    period_label: str,
) -> pd.DataFrame:
    """Build per-month H1 failure diagnostics connecting validation fragility/gaps to forward shifts."""
    models = list(protocol['simplicity_order'])
    tie_atol = float(protocol['ranking_and_selection']['tie_atol'])
    pers_preds = bundle['predictions'].loc[bundle['predictions']['model'].eq('Persistence')]
    dist_df = compute_distribution_stats(pers_preds).set_index(['selection_month', 'setup_id'])

    monthly_df = tables['monthly_selection_table'].set_index('selection_month')
    fr_df = tables['fr_table'].set_index('selection_month')
    abc_df = tables['abc_forward_mae_table'].set_index('selection_month')
    paired_df = tables['paired_differences_table'].set_index('selection_month')
    setup_df = tables['setup_validation_details']

    fwd_macro = bundle['fwd_macro']
    fwd_winners: dict[str, str] = {}
    for month, grp in fwd_macro.groupby('selection_month', sort=False):
        mae_map = {r.model: float(r.mae) for r in grp.itertuples(index=False)}
        ordered, _, _ = rank_candidates_within_setup(mae_map, models, tie_atol)
        fwd_winners[month] = ordered[0]

    val1_winners = setup_df.loc[setup_df['setup_id'].eq('val1')].set_index('selection_month')['winner'].to_dict()
    val2_winners = setup_df.loc[setup_df['setup_id'].eq('val2')].set_index('selection_month')['winner'].to_dict()

    out_rows: list[dict] = []
    for month in protocol['selection_months']:
        m_sel = monthly_df.loc[month]
        m_fr = fr_df.loc[month]
        m_abc = abc_df.loc[month]
        m_pair = paired_df.loc[month]
        base_d = dist_df.loc[(month, 'base')]
        val1_d = dist_df.loc[(month, 'val1')]
        fwd_d = dist_df.loc[(month, 'forward_common')]

        f_val = float(m_fr['F'])
        r_val = float(m_fr['R'])
        val_to_fwd_mean = float(fwd_d['y_mean'] - base_d['y_mean'])
        val_to_fwd_std = float(fwd_d['y_std'] - base_d['y_std'])
        val_to_fwd_pers = float(fwd_d['pers_pooled_mae'] - base_d['pers_pooled_mae'])
        val1_to_fwd_pers = float(fwd_d['pers_pooled_mae'] - val1_d['pers_pooled_mae'])

        out_rows.append({
            'period': period_label,
            'selection_month': month,
            'A': m_sel['A'],
            'B': m_sel['B'],
            'C': m_sel['C'],
            'fwd_oracle_model': m_fr['retrospective_best_model'],
            'base_val_winner': m_sel['base_winner'],
            'base_val_runner_up': m_sel['base_runner_up'],
            'base_val_top2_gap': float(m_sel['base_val_top2_gap_mae']),
            'val1_winner': val1_winners[month],
            'val2_winner': val2_winners[month],
            'A_equals_oracle': m_sel['A'] == m_fr['retrospective_best_model'],
            'F_mae': f_val,
            'R_mae': r_val,
            'quadrant': classify_fr_quadrant(f_val, r_val),
            'fwd_A_mae': float(m_abc['A_forward_mae']),
            'fwd_B_mae': float(m_abc['B_forward_mae']),
            'fwd_C_mae': float(m_abc['C_forward_mae']),
            'fwd_oracle_mae': float(m_fr['retrospective_min_forward_mae']),
            'B_minus_A_mae': float(m_pair['delta_mae_B_minus_A']),
            'C_minus_A_mae': float(m_pair['delta_mae_C_minus_A']),
            'base_val_y_mean': float(base_d['y_mean']),
            'base_val_y_std': float(base_d['y_std']),
            'base_val_pers_mae': float(base_d['pers_pooled_mae']),
            'val1_y_mean': float(val1_d['y_mean']),
            'val1_pers_mae': float(val1_d['pers_pooled_mae']),
            'fwd_y_mean': float(fwd_d['y_mean']),
            'fwd_y_std': float(fwd_d['y_std']),
            'fwd_y_q90': float(fwd_d['y_q90']),
            'fwd_pct_ge_75': float(fwd_d['pct_ge_75']),
            'fwd_pct_ge_150': float(fwd_d['pct_ge_150']),
            'fwd_pers_mae': float(fwd_d['pers_pooled_mae']),
            'val_to_fwd_mean_shift': val_to_fwd_mean,
            'abs_val_to_fwd_mean_shift': abs(val_to_fwd_mean),
            'val_to_fwd_std_shift': val_to_fwd_std,
            'abs_val_to_fwd_std_shift': abs(val_to_fwd_std),
            'val_to_fwd_pers_jump_shift': val_to_fwd_pers,
            'abs_val_to_fwd_pers_jump_shift': abs(val_to_fwd_pers),
            'val1_to_fwd_pers_jump_shift': val1_to_fwd_pers,
            'abs_val1_to_fwd_pers_jump_shift': abs(val1_to_fwd_pers),
        })
    return pd.DataFrame(out_rows)


def compute_h1_predictor_correlations(diag_all: pd.DataFrame) -> pd.DataFrame:
    """Correlate regret R(t) and |B - A| against validation vs. distribution-shift predictors."""
    predictors = [
        'F_mae',
        'base_val_top2_gap',
        'abs_val_to_fwd_mean_shift',
        'val_to_fwd_mean_shift',
        'abs_val_to_fwd_std_shift',
        'val_to_fwd_std_shift',
        'abs_val_to_fwd_pers_jump_shift',
        'val_to_fwd_pers_jump_shift',
        'abs_val1_to_fwd_pers_jump_shift',
        'fwd_y_mean',
        'fwd_y_std',
        'fwd_pct_ge_150',
        'fwd_pers_mae',
        'base_val_pers_mae',
    ]
    subsets = [
        ('dev_15m', diag_all.loc[diag_all['period'].eq('dev_15m')]),
        ('locked_6m', diag_all.loc[diag_all['period'].eq('locked_6m')]),
        ('combined_21m', diag_all),
    ]
    rows: list[dict] = []
    for period_name, df in subsets:
        r_vec = df['R_mae'].to_numpy(dtype=float)
        ba_vec = df['B_minus_A_mae'].abs().to_numpy(dtype=float)
        for pred in predictors:
            x = df[pred].to_numpy(dtype=float)
            pr, pp = pearsonr(x, r_vec) if np.std(x) > 0 and np.std(r_vec) > 0 else (np.nan, np.nan)
            rows.append({
                'period': period_name,
                'n_months': int(len(df)),
                'predictor': pred,
                'spearman_with_R_mae': safe_spearman(x, r_vec),
                'pearson_with_R_mae': float(pr),
                'pearson_p_with_R_mae': float(pp),
                'spearman_with_abs_B_minus_A': safe_spearman(x, ba_vec),
            })
    return pd.DataFrame(rows)


def compute_setup_forward_alignment(
    bundle: dict,
    tables: dict,
    protocol: dict,
    period_label: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Measure how well each individual perturbation setup anticipates the forward winner and ranking."""
    models = list(protocol['simplicity_order'])
    tie_atol = float(protocol['ranking_and_selection']['tie_atol'])
    val_setups = list(protocol['validation_setups'])
    setup_df = tables['setup_validation_details'].copy()

    fwd_scores: dict[str, dict[str, float]] = {}
    fwd_orders: dict[str, list[str]] = {}
    fwd_ranks: dict[str, dict[str, int]] = {}
    for month, grp in bundle['fwd_macro'].groupby('selection_month', sort=False):
        mae_map = {r.model: float(r.mae) for r in grp.itertuples(index=False)}
        ordered, ranks, _ = rank_candidates_within_setup(mae_map, models, tie_atol)
        fwd_scores[month] = mae_map
        fwd_orders[month] = ordered
        fwd_ranks[month] = ranks

    case_rows: list[dict] = []
    align_rows: list[dict] = []
    for setup_id in val_setups:
        sub = setup_df.loc[setup_df['setup_id'].eq(setup_id)]
        fwd_maes = []
        regrets = []
        oracle_hits = 0
        spearmans = []
        top2_gaps = []
        for row in sub.itertuples(index=False):
            m = row.selection_month
            f_mae = fwd_scores[m][row.winner]
            orc = fwd_orders[m][0]
            orc_mae = fwd_scores[m][orc]
            reg = f_mae - orc_mae
            s_ranks = np.array([getattr(row, f"{mdl.replace(' ', '_')}_rank") for mdl in models], dtype=float)
            f_ranks = np.array([fwd_ranks[m][mdl] for mdl in models], dtype=float)
            sp = safe_spearman(s_ranks, f_ranks)
            fwd_maes.append(f_mae)
            regrets.append(reg)
            oracle_hits += int(row.winner == orc)
            spearmans.append(sp)
            top2_gaps.append(float(row.top2_gap_mae))

            if m in CASE_STUDY_MONTHS:
                case_rows.append({
                    'period': period_label,
                    'selection_month': m,
                    'setup_id': setup_id,
                    'setup_winner': row.winner,
                    'setup_runner_up': row.runner_up,
                    'setup_top2_gap_mae': float(row.top2_gap_mae),
                    'differs_from_base': bool(row.differs_from_base_winner),
                    'fwd_oracle_model': orc,
                    'setup_matches_fwd_oracle': row.winner == orc,
                    'Persistence_val_mae': float(row.Persistence_val_mae),
                    'Ridge_val_mae': float(row.Ridge_val_mae),
                    'Random_Forest_val_mae': float(row.Random_Forest_val_mae),
                    'XGBoost_val_mae': float(row.XGBoost_val_mae),
                    'Persistence_rank': int(row.Persistence_rank),
                    'Ridge_rank': int(row.Ridge_rank),
                    'Random_Forest_rank': int(row.Random_Forest_rank),
                    'XGBoost_rank': int(row.XGBoost_rank),
                    'fwd_mae_of_setup_winner': float(f_mae),
                    'fwd_regret_of_setup_winner': float(reg),
                })

        align_rows.append({
            'period': period_label,
            'setup_id': setup_id,
            'n_months': int(len(sub)),
            'oracle_hit_count': int(oracle_hits),
            'oracle_hit_rate': float(oracle_hits / len(sub)),
            'mean_fwd_mae_if_used_alone': float(np.mean(fwd_maes)),
            'mean_fwd_regret_if_used_alone': float(np.mean(regrets)),
            'mean_val_to_fwd_rank_spearman': float(np.mean(spearmans)),
            'mean_val_top2_gap': float(np.mean(top2_gaps)),
        })

    # Append forward_common rows to case_rows for easy side-by-side inspection.
    for m in protocol['selection_months']:
        if m in CASE_STUDY_MONTHS:
            mae_map = fwd_scores[m]
            ordered = fwd_orders[m]
            ranks = fwd_ranks[m]
            case_rows.append({
                'period': period_label,
                'selection_month': m,
                'setup_id': 'forward_common',
                'setup_winner': ordered[0],
                'setup_runner_up': ordered[1],
                'setup_top2_gap_mae': float(mae_map[ordered[1]] - mae_map[ordered[0]]),
                'differs_from_base': np.nan,
                'fwd_oracle_model': ordered[0],
                'setup_matches_fwd_oracle': True,
                'Persistence_val_mae': float(mae_map['Persistence']),
                'Ridge_val_mae': float(mae_map['Ridge']),
                'Random_Forest_val_mae': float(mae_map['Random Forest']),
                'XGBoost_val_mae': float(mae_map['XGBoost']),
                'Persistence_rank': int(ranks['Persistence']),
                'Ridge_rank': int(ranks['Ridge']),
                'Random_Forest_rank': int(ranks['Random Forest']),
                'XGBoost_rank': int(ranks['XGBoost']),
                'fwd_mae_of_setup_winner': float(mae_map[ordered[0]]),
                'fwd_regret_of_setup_winner': 0.0,
            })

    return pd.DataFrame(align_rows), pd.DataFrame(case_rows)


def compute_station_breakdown(
    predictions: pd.DataFrame,
    scores_recomputed: pd.DataFrame,
    protocol: dict,
    period_label: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute station-by-station forward MAE/RMSE/Bias and cross-station monthly winner agreement."""
    models = list(protocol['simplicity_order'])
    tie_atol = float(protocol['ranking_and_selection']['tie_atol'])
    fwd_id = protocol['forward_setup']['id']

    fwd_st = scores_recomputed.loc[
        scores_recomputed['setup_id'].eq(fwd_id) & scores_recomputed['scope'].eq('station')
    ].copy()
    fwd_preds = predictions.loc[predictions['setup_id'].eq(fwd_id)].copy()
    fwd_preds['signed_err'] = fwd_preds['y_pred'] - fwd_preds['y_true']

    # Station pollution level & model signed bias on pooled forward rows
    pers_st = fwd_preds.loc[fwd_preds['model'].eq('Persistence')]
    st_climate = pers_st.groupby('station', as_index=False).agg(
        total_fwd_rows=('y_true', 'size'),
        mean_y_true=('y_true', 'mean'),
        pct_y_ge_75=('y_true', lambda s: float(100.0 * np.mean(s >= 75.0))),
        pct_y_ge_150=('y_true', lambda s: float(100.0 * np.mean(s >= 150.0))),
    ).set_index('station')

    bias_map = fwd_preds.groupby(['station', 'model'])['signed_err'].mean().to_dict()
    monthly_means = fwd_st.groupby(['station', 'model'], as_index=False).agg(
        n_months=('selection_month', 'nunique'),
        mean_mae=('mae', 'mean'),
        mean_rmse=('rmse', 'mean'),
    )

    station_rows: list[dict] = []
    for station, grp in monthly_means.groupby('station', sort=True):
        mae_map = {r.model: float(r.mean_mae) for r in grp.itertuples(index=False)}
        rmse_map = {r.model: float(r.mean_rmse) for r in grp.itertuples(index=False)}
        mae_order, _, _ = rank_candidates_within_setup(mae_map, models, tie_atol)
        rmse_order, _, _ = rank_candidates_within_setup(rmse_map, models, tie_atol)
        best_ml_mae = min(mae_map[m] for m in ('Ridge', 'Random Forest', 'XGBoost'))
        best_ml_rmse = min(rmse_map[m] for m in ('Ridge', 'Random Forest', 'XGBoost'))
        clim = st_climate.loc[station]
        row = {
            'period': period_label,
            'station': station,
            'n_months': int(grp['n_months'].iloc[0]),
            'total_fwd_rows': int(clim['total_fwd_rows']),
            'mean_y_true': float(clim['mean_y_true']),
            'pct_y_ge_75': float(clim['pct_y_ge_75']),
            'pct_y_ge_150': float(clim['pct_y_ge_150']),
            'mae_winner': mae_order[0],
            'rmse_winner': rmse_order[0],
            'pers_minus_best_ml_mae': float(mae_map['Persistence'] - best_ml_mae),
            'pers_minus_best_ml_rmse': float(rmse_map['Persistence'] - best_ml_rmse),
        }
        for mdl in models:
            k = mdl.replace(' ', '_')
            row[f'{k}_mae'] = float(mae_map[mdl])
            row[f'{k}_rmse'] = float(rmse_map[mdl])
            row[f'{k}_mean_bias'] = float(bias_map[(station, mdl)])
        station_rows.append(row)

    # Monthly cross-station agreement on winner
    agree_rows: list[dict] = []
    for month, grp in fwd_st.groupby('selection_month', sort=False):
        mae_winners = []
        rmse_winners = []
        for _, st_grp in grp.groupby('station', sort=False):
            m_map = {r.model: float(r.mae) for r in st_grp.itertuples(index=False)}
            r_map = {r.model: float(r.rmse) for r in st_grp.itertuples(index=False)}
            mae_winners.append(rank_candidates_within_setup(m_map, models, tie_atol)[0][0])
            rmse_winners.append(rank_candidates_within_setup(r_map, models, tie_atol)[0][0])
        m_counts = {mdl: mae_winners.count(mdl) for mdl in models}
        r_counts = {mdl: rmse_winners.count(mdl) for mdl in models}
        top_m_mdl = max(models, key=lambda mdl: m_counts[mdl])
        top_r_mdl = max(models, key=lambda mdl: r_counts[mdl])
        st_std = grp.groupby('model')['mae'].std(ddof=0).to_dict()
        agree_rows.append({
            'period': period_label,
            'selection_month': month,
            'modal_station_mae_winner': top_m_mdl,
            'modal_station_mae_count_of_12': int(m_counts[top_m_mdl]),
            'modal_station_rmse_winner': top_r_mdl,
            'modal_station_rmse_count_of_12': int(r_counts[top_r_mdl]),
            **{f"{mdl.replace(' ', '_')}_mae_wins": int(m_counts[mdl]) for mdl in models},
            **{f"{mdl.replace(' ', '_')}_cross_station_mae_std": float(st_std[mdl]) for mdl in models},
        })

    return pd.DataFrame(station_rows), pd.DataFrame(agree_rows)


def compute_causal_refit_q90_cutoffs(
    splits: pd.DataFrame,
    predictions: pd.DataFrame,
    daily_targets_path: Path,
    months: list[str],
) -> dict[str, float]:
    """Compute Stage-6 causal q90 event cutoffs from valid >=18h refit targets strictly before forward_start."""
    daily = pd.read_csv(daily_targets_path, parse_dates=['date', 'target_date'])
    fwd_id = 'forward_common'
    cutoffs: dict[str, float] = {}
    for month in months:
        fit_row = splits.loc[
            splits['selection_month'].eq(month)
            & splits['setup_id'].eq(fwd_id)
            & splits['split'].eq('fit')
        ]
        eval_row = splits.loc[
            splits['selection_month'].eq(month)
            & splits['setup_id'].eq(fwd_id)
            & splits['split'].eq('evaluation')
        ]
        if len(fit_row) != 1 or len(eval_row) != 1:
            raise ValueError(f'{month}: missing forward_common fit/evaluation split row.')
        fit_start = fit_row.iloc[0]['start_inclusive']
        fit_end = fit_row.iloc[0]['end_exclusive']
        eval_start = eval_row.iloc[0]['start_inclusive']
        eval_end = eval_row.iloc[0]['end_exclusive']
        if fit_end > eval_start:
            raise ValueError(f'{month}: fit_end {fit_end} exceeds eval_start {eval_start}.')

        # Cross-check that daily_targets reproduces the forward target values verbatim.
        daily_fwd = daily.loc[
            daily['target_date'].ge(eval_start) & daily['target_date'].lt(eval_end),
            ['station', 'target_date', 'target_pm25_next_day'],
        ].sort_values(['station', 'target_date']).reset_index(drop=True)
        pred_fwd = predictions.loc[
            predictions['selection_month'].eq(month)
            & predictions['setup_id'].eq(fwd_id)
            & predictions['model'].eq('Persistence'),
            ['station', 'target_date', 'y_true'],
        ].sort_values(['station', 'target_date']).reset_index(drop=True)
        if len(daily_fwd) != len(pred_fwd) or not np.allclose(
            daily_fwd['target_pm25_next_day'].to_numpy(dtype=float),
            pred_fwd['y_true'].to_numpy(dtype=float),
            rtol=1e-9,
            atol=1e-9,
        ):
            raise ValueError(f'{month}: daily_targets.csv disagrees with forward predictions y_true.')

        refit_vals = daily.loc[
            daily['target_date'].ge(fit_start) & daily['target_date'].lt(fit_end),
            'target_pm25_next_day',
        ].to_numpy(dtype=float)
        cutoffs[month] = float(np.quantile(refit_vals, 0.90, method='linear'))
    return cutoffs


def compute_event_metrics_for_frame(df: pd.DataFrame, cutoff_col_or_val: str | float) -> dict:
    """Compute POD, FAR, CSI, Frequency Bias, and conditional event/calm MAE & bias."""
    y_true = df['y_true'].to_numpy(dtype=float)
    y_pred = df['y_pred'].to_numpy(dtype=float)
    cutoff = df[cutoff_col_or_val].to_numpy(dtype=float) if isinstance(cutoff_col_or_val, str) else float(cutoff_col_or_val)
    obs = y_true >= cutoff
    fcst = y_pred >= cutoff
    errors = y_pred - y_true
    abs_errors = np.abs(errors)
    es = event_scores(obs, fcst, errors)
    hits = es['hits']
    misses = es['misses']
    fa = es['false_alarms']
    obs_cnt = es['observed_event_count']
    fcst_cnt = es['forecast_event_count']
    union = hits + misses + fa
    csi = hits / union if union else np.nan
    freq_bias = fcst_cnt / obs_cnt if obs_cnt else np.nan
    return {
        **es,
        'csi': float(csi),
        'frequency_bias': float(freq_bias),
        'event_mae': float(abs_errors[obs].mean()) if obs.any() else np.nan,
        'calm_mae': float(abs_errors[~obs].mean()) if (~obs).any() else np.nan,
    }


def build_strategy_predictions(
    fwd_predictions: pd.DataFrame,
    monthly_selection_df: pd.DataFrame,
    models: list[str],
) -> pd.DataFrame:
    """Assemble row-level forward predictions for the 4 fixed models plus Rule A, B, and C."""
    sel_map = monthly_selection_df.set_index('selection_month')[['A', 'B', 'C']].to_dict('index')
    frames = [fwd_predictions.assign(strategy=fwd_predictions['model'])]
    for rule in ('A', 'B', 'C'):
        parts = []
        for month, grp in fwd_predictions.groupby('selection_month', sort=False):
            chosen = sel_map[month][rule]
            parts.append(grp.loc[grp['model'].eq(chosen)].assign(strategy=f'Rule {rule}'))
        frames.append(pd.concat(parts, ignore_index=True))
    return pd.concat(frames, ignore_index=True)


def run_b3_analysis(
    output_dir: Path = DEFAULT_OUTPUT,
    protocol_path: Path = DEFAULT_PROTOCOL,
    locked_cfg_path: Path = DEFAULT_LOCKED_CFG,
    targets_path: Path = DEFAULT_TARGETS,
) -> dict:
    """Execute complete Step B3 diagnostics across dev (15m), locked test (6m), and combined (21m)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    locked_cfg, _, _ = load_frozen_configs(locked_cfg_path)
    protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
    models = list(protocol['simplicity_order'])

    dev42 = validate_and_load_run_package(ROOT / protocol['primary_input_dir'], protocol, expected_seed=42)
    test42, adapted_test = validate_locked_package_for_analysis(
        ROOT / locked_cfg['output_root'] / 'primary', locked_cfg, protocol, expected_seed=42
    )
    dev_tables = build_selection_and_forward_tables(dev42, protocol)
    test_tables = build_selection_and_forward_tables(test42, adapted_test)

    diag_dev = compute_monthly_h1_diagnostics(dev42, dev_tables, protocol, 'dev_15m')
    diag_test = compute_monthly_h1_diagnostics(test42, test_tables, adapted_test, 'locked_6m')
    diag_all = pd.concat([diag_dev, diag_test], ignore_index=True)
    corr_df = compute_h1_predictor_correlations(diag_all)

    align_dev, case_dev = compute_setup_forward_alignment(dev42, dev_tables, protocol, 'dev_15m')
    align_test, case_test = compute_setup_forward_alignment(test42, test_tables, adapted_test, 'locked_6m')
    align_all = pd.concat([align_dev, align_test], ignore_index=True)
    case_all = pd.concat([case_dev, case_test], ignore_index=True)

    st_dev, st_agree_dev = compute_station_breakdown(dev42['predictions'], dev42['scores_recomputed'], protocol, 'dev_15m')
    st_test, st_agree_test = compute_station_breakdown(test42['predictions'], test42['scores_recomputed'], adapted_test, 'locked_6m')
    comb_preds = pd.concat([
        dev42['predictions'].assign(period='dev_15m'),
        test42['predictions'].assign(period='locked_6m'),
    ], ignore_index=True)
    comb_scores = pd.concat([dev42['scores_recomputed'], test42['scores_recomputed']], ignore_index=True)
    st_comb, _ = compute_station_breakdown(comb_preds, comb_scores, protocol, 'combined_21m')
    station_all = pd.concat([st_dev, st_test, st_comb], ignore_index=True)
    station_agree_all = pd.concat([st_agree_dev, st_agree_test], ignore_index=True)

    # High-pollution event detection verification across 4 fixed models + Rules A/B/C
    q90_dev = compute_causal_refit_q90_cutoffs(dev42['splits'], dev42['predictions'], targets_path, protocol['selection_months'])
    q90_test = compute_causal_refit_q90_cutoffs(test42['splits'], test42['predictions'], targets_path, adapted_test['selection_months'])
    q90_all = {**q90_dev, **q90_test}

    fwd_dev = dev42['predictions'].loc[dev42['predictions']['setup_id'].eq('forward_common')].copy()
    fwd_test = test42['predictions'].loc[test42['predictions']['setup_id'].eq('forward_common')].copy()
    strat_dev = build_strategy_predictions(fwd_dev, dev_tables['monthly_selection_table'], models).assign(period='dev_15m')
    strat_test = build_strategy_predictions(fwd_test, test_tables['monthly_selection_table'], models).assign(period='locked_6m')
    strat_comb = pd.concat([strat_dev, strat_test], ignore_index=True).assign(period='combined_21m')
    for df_tmp in (strat_dev, strat_test, strat_comb):
        df_tmp['q90_cutoff'] = df_tmp['selection_month'].map(q90_all)
        df_tmp['target_month_num'] = df_tmp['target_date'].dt.month
        df_tmp['is_winter_djf'] = df_tmp['target_month_num'].isin([12, 1, 2])

    strategies = [*models, 'Rule A', 'Rule B', 'Rule C']
    threshold_specs: list[tuple[str, str | float]] = [
        ('causal_refit_q90', 'q90_cutoff'),
        *[(f'aqi_{int(t)}', t) for t in AQI_THRESHOLDS],
    ]

    overall_event_rows: list[dict] = []
    for period_name, p_df in [('dev_15m', strat_dev), ('locked_6m', strat_test), ('combined_21m', strat_comb)]:
        regime_slices = [
            ('all_forward', p_df),
            ('winter_djf', p_df.loc[p_df['is_winter_djf']]),
            ('non_winter', p_df.loc[~p_df['is_winter_djf']]),
        ]
        for regime_name, r_df in regime_slices:
            for thresh_label, thresh_arg in threshold_specs:
                for strat in strategies:
                    sub = r_df.loc[r_df['strategy'].eq(strat)]
                    ev = compute_event_metrics_for_frame(sub, thresh_arg)
                    overall_event_rows.append({
                        'period': period_name,
                        'regime': regime_name,
                        'threshold_type': thresh_label,
                        'threshold_value': np.nan if isinstance(thresh_arg, str) else float(thresh_arg),
                        'strategy': strat,
                        'n_rows': int(len(sub)),
                        **ev,
                    })

    monthly_event_rows: list[dict] = []
    for p_label, p_df in [('dev_15m', strat_dev), ('locked_6m', strat_test)]:
        for month, m_grp in p_df.groupby('selection_month', sort=False):
            for thresh_label, thresh_arg in [('causal_refit_q90', 'q90_cutoff'), ('aqi_75', 75.0), ('aqi_150', 150.0)]:
                for strat in [*models, 'Rule A', 'Rule B']:
                    sub = m_grp.loc[m_grp['strategy'].eq(strat)]
                    ev = compute_event_metrics_for_frame(sub, thresh_arg)
                    monthly_event_rows.append({
                        'period': p_label,
                        'selection_month': month,
                        'threshold_type': thresh_label,
                        'threshold_value': float(q90_all[month]) if isinstance(thresh_arg, str) else float(thresh_arg),
                        'strategy': strat,
                        'n_rows': int(len(sub)),
                        **ev,
                    })

    diag_all.to_csv(output_dir / 'h1_failure_monthly_diagnostics.csv', index=False)
    corr_df.to_csv(output_dir / 'h1_predictor_correlations.csv', index=False)
    align_all.to_csv(output_dir / 'setup_forward_alignment.csv', index=False)
    case_all.to_csv(output_dir / 'case_study_setup_votes.csv', index=False)
    station_all.to_csv(output_dir / 'station_level_forward_breakdown.csv', index=False)
    station_agree_all.to_csv(output_dir / 'station_monthly_winner_agreement.csv', index=False)
    pd.DataFrame(overall_event_rows).to_csv(output_dir / 'high_event_verification_overall.csv', index=False)
    pd.DataFrame(monthly_event_rows).to_csv(output_dir / 'high_event_verification_monthly.csv', index=False)

    overall_ev_df = pd.DataFrame(overall_event_rows)
    quad_counts = {
        p: diag_all.loc[diag_all['period'].eq(p), 'quadrant'].value_counts().to_dict()
        for p in ('dev_15m', 'locked_6m')
    }
    quad_counts['combined_21m'] = diag_all['quadrant'].value_counts().to_dict()

    summary = {
        'quadrant_counts': quad_counts,
        'top_h1_correlations_combined_21m': (
            corr_df.loc[corr_df['period'].eq('combined_21m')]
            .sort_values('spearman_with_R_mae', key=lambda s: s.abs(), ascending=False)
            .head(8)
            .to_dict('records')
        ),
        'top_h1_correlations_dev_15m': (
            corr_df.loc[corr_df['period'].eq('dev_15m')]
            .sort_values('spearman_with_R_mae', key=lambda s: s.abs(), ascending=False)
            .head(8)
            .to_dict('records')
        ),
        'setup_alignment': align_all.to_dict('records'),
        'station_best_ml_mae_beats_pers_count': {
            p: int((station_all.loc[station_all['period'].eq(p), 'pers_minus_best_ml_mae'] > 0).sum())
            for p in ('dev_15m', 'locked_6m', 'combined_21m')
        },
        'high_event_aqi75_all_forward': (
            overall_ev_df.loc[
                overall_ev_df['regime'].eq('all_forward') & overall_ev_df['threshold_type'].eq('aqi_75')
            ].to_dict('records')
        ),
        'high_event_aqi150_all_forward': (
            overall_ev_df.loc[
                overall_ev_df['regime'].eq('all_forward') & overall_ev_df['threshold_type'].eq('aqi_150')
            ].to_dict('records')
        ),
        'high_event_q90_all_forward': (
            overall_ev_df.loc[
                overall_ev_df['regime'].eq('all_forward') & overall_ev_df['threshold_type'].eq('causal_refit_q90')
            ].to_dict('records')
        ),
    }
    (output_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    write_b3_readme(output_dir / 'README.md', diag_all, corr_df, align_all, station_all, overall_ev_df)
    return summary


def write_b3_readme(
    path: Path,
    diag_all: pd.DataFrame,
    corr_df: pd.DataFrame,
    align_all: pd.DataFrame,
    station_all: pd.DataFrame,
    overall_ev_df: pd.DataFrame,
) -> None:
    """Write a concise summary report for Step B3."""
    lines = [
        '# Step B3 — Failure Diagnosis of H1, Setup Alignment, Station Breakdown & High-Event Skill',
        '',
        '## 1. Monthly Fragility vs. Regret Taxonomy (`F >= 0.5`, `R >= 2.0 µg/m³`)',
        '',
        '| Period | Month | A | B | C | Oracle | F | R (µg/m³) | Quadrant | `val->fwd` Pers Jump Δ | Base Top-2 Gap |',
        '|---|---|---|---|---|---|---:|---:|---|---:|---:|',
    ]
    for r in diag_all.itertuples(index=False):
        lines.append(
            f'| {r.period} | {r.selection_month} | {r.A} | {r.B} | {r.C} | {r.fwd_oracle_model} '
            f'| {r.F_mae:.3f} | {r.R_mae:.3f} | {r.quadrant} '
            f'| {r.val_to_fwd_pers_jump_shift:+.2f} | {r.base_val_top2_gap:.3f} |'
        )

    lines.extend([
        '',
        '## 2. Top Predictors of Forward Regret $R(t)$ Across `21` Months',
        '',
        '| Predictor | Spearman w/ $R$ (`21m`) | Pearson w/ $R$ (`21m`) | Spearman w/ $R$ (`15m` dev) | Spearman w/ $|B-A|$ (`21m`) |',
        '|---|---:|---:|---:|---:|',
    ])
    c21 = corr_df.loc[corr_df['period'].eq('combined_21m')].set_index('predictor')
    c15 = corr_df.loc[corr_df['period'].eq('dev_15m')].set_index('predictor')
    for pred in c21.sort_values('spearman_with_R_mae', key=lambda s: s.abs(), ascending=False).index:
        lines.append(
            f'| `{pred}` | {c21.loc[pred, "spearman_with_R_mae"]:+.3f} '
            f'| {c21.loc[pred, "pearson_with_R_mae"]:+.3f} '
            f'| {c15.loc[pred, "spearman_with_R_mae"]:+.3f} '
            f'| {c21.loc[pred, "spearman_with_abs_B_minus_A"]:+.3f} |'
        )

    lines.extend([
        '',
        '## 3. Individual Setup vs. Forward Oracle Alignment',
        '',
        '| Period | Setup | Oracle Hit Rate | Mean Fwd MAE | Mean Fwd Regret | Mean Rank Spearman |',
        '|---|---|---:|---:|---:|---:|',
    ])
    for r in align_all.itertuples(index=False):
        lines.append(
            f'| {r.period} | {r.setup_id} | {r.oracle_hit_count}/{r.n_months} ({100*r.oracle_hit_rate:.1f}%) '
            f'| {r.mean_fwd_mae_if_used_alone:.3f} | {r.mean_fwd_regret_if_used_alone:.3f} '
            f'| {r.mean_val_to_fwd_rank_spearman:+.3f} |'
        )

    lines.extend([
        '',
        '## 4. Station-Level Forward MAE (`dev_15m` and `locked_6m`)',
        '',
        '| Period | Station | Mean PM2.5 | Pers MAE | Ridge MAE | RF MAE | XGB MAE | MAE Winner | RMSE Winner |',
        '|---|---|---:|---:|---:|---:|---:|---|---|',
    ])
    for r in station_all.loc[station_all['period'].isin(['dev_15m', 'locked_6m'])].itertuples(index=False):
        lines.append(
            f'| {r.period} | {r.station} | {r.mean_y_true:.1f} | {r.Persistence_mae:.2f} | {r.Ridge_mae:.2f} '
            f'| {r.Random_Forest_mae:.2f} | {r.XGBoost_mae:.2f} | {r.mae_winner} | {r.rmse_winner} |'
        )

    lines.extend([
        '',
        '## 5. High-Pollution Event Verification (`all_forward`)',
        '',
        '| Period | Threshold | Strategy | Obs Events | POD | FAR | CSI | Freq Bias | Event MAE | Calm MAE |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ])
    ev_show = overall_ev_df.loc[
        overall_ev_df['regime'].eq('all_forward')
        & overall_ev_df['threshold_type'].isin(['causal_refit_q90', 'aqi_75', 'aqi_150'])
    ]
    for r in ev_show.itertuples(index=False):
        lines.append(
            f'| {r.period} | {r.threshold_type} | {r.strategy} | {r.observed_event_count} '
            f'| {r.probability_of_detection:.3f} | {r.false_alarm_ratio:.3f} | {r.csi:.3f} '
            f'| {r.frequency_bias:.3f} | {r.event_mae:.2f} | {r.calm_mae:.2f} |'
        )

    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    out = run_b3_analysis()
    print(f'Step B3 analysis complete -> {DEFAULT_OUTPUT}')
    print(json.dumps({
        'quadrant_counts': out['quadrant_counts'],
        'top_h1_correlations_combined_21m': out['top_h1_correlations_combined_21m'][:4],
    }, indent=2))

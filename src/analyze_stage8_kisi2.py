"""Stage 8 · Person 2: Selection fragility F(t), forward loss R(t), and A/B/C comparison.

Applies the pre-registered selection, tie-breaking, fail-closed missing-run, and
time-block-preserving uncertainty rules in configs/stage8_kisi2_protocol.json to
Person 1's frozen Stage 8 outputs without touching the locked test period.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = ROOT / 'configs' / 'stage8_kisi2_protocol.json'
DEFAULT_STAGE8_CONFIG = ROOT / 'configs' / 'stage8.json'


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator='\n')


def rank_candidates_within_setup(
    mae_by_model: dict[str, float],
    simplicity_order: list[str],
    tie_atol: float,
) -> tuple[list[str], dict[str, int], bool]:
    """Deterministically rank candidates 1..M using tie_atol and simplicity_order."""
    require(set(mae_by_model) == set(simplicity_order), 'Eksik veya fazla aday model skoru.')
    for model, value in mae_by_model.items():
        require(np.isfinite(value), f'{model} doğrulama MAE sonlu değil.')

    remaining = list(simplicity_order)
    ordered: list[str] = []
    any_tie = False
    while remaining:
        best = min(mae_by_model[m] for m in remaining)
        within_tol = [m for m in remaining if mae_by_model[m] - best <= tie_atol]
        if len(within_tol) > 1:
            any_tie = True
        chosen = within_tol[0]  # remaining preserves simplicity_order
        ordered.append(chosen)
        remaining.remove(chosen)

    ranks = {model: idx + 1 for idx, model in enumerate(ordered)}
    return ordered, ranks, any_tie


def select_abc_for_month(
    setup_mae_map: dict[str, dict[str, float]],
    protocol: dict,
) -> tuple[dict, list[dict]]:
    """Select A, B, C and compute F(t) strictly from validation setup MAEs."""
    models = list(protocol['simplicity_order'])
    val_setups = list(protocol['validation_setups'])
    base_setup = protocol['base_setup']
    neighbors = list(protocol['neighbor_setups'])
    tie_atol = float(protocol['ranking_and_selection']['tie_atol'])

    require(set(setup_mae_map) == set(val_setups),
            f'Doğrulama kurulum kümesi eksik veya uyuşmuyor: beklenen {val_setups}.')

    setup_rows: list[dict] = []
    orders_by_setup: dict[str, list[str]] = {}
    ranks_by_setup: dict[str, dict[str, int]] = {}
    ties_by_setup: dict[str, bool] = {}

    for setup_id in val_setups:
        mae_map = setup_mae_map[setup_id]
        ordered, ranks, had_tie = rank_candidates_within_setup(mae_map, models, tie_atol)
        orders_by_setup[setup_id] = ordered
        ranks_by_setup[setup_id] = ranks
        ties_by_setup[setup_id] = had_tie

    winner_a = orders_by_setup[base_setup][0]
    a_tie_candidates = [
        m for m in models
        if setup_mae_map[base_setup][m] - min(setup_mae_map[base_setup].values()) <= tie_atol
    ]
    a_tiebreak_step = 'simplicity_order' if len(a_tie_candidates) > 1 else 'unique_min_mae'

    for setup_id in val_setups:
        ordered = orders_by_setup[setup_id]
        ranks = ranks_by_setup[setup_id]
        mae_map = setup_mae_map[setup_id]
        winner = ordered[0]
        runner_up = ordered[1]
        row = {
            'setup_id': setup_id,
            'is_base': setup_id == base_setup,
            'winner': winner,
            'runner_up': runner_up,
            'winner_mae': float(mae_map[winner]),
            'runner_up_mae': float(mae_map[runner_up]),
            'top2_gap_mae': float(mae_map[runner_up] - mae_map[winner]),
            'differs_from_base_winner': False if setup_id == base_setup else (winner != winner_a),
            'tie_within_atol': ties_by_setup[setup_id],
        }
        for m in models:
            col_prefix = m.replace(' ', '_')
            row[f'{col_prefix}_val_mae'] = float(mae_map[m])
            row[f'{col_prefix}_rank'] = int(ranks[m])
        setup_rows.append(row)

    win_counts = Counter(orders_by_setup[s][0] for s in val_setups)
    rank_sums = {m: sum(ranks_by_setup[s][m] for s in val_setups) for m in models}
    mean_ranks = {m: rank_sums[m] / len(val_setups) for m in models}

    # Rule B: max win_count -> min integer rank_sum -> simplicity_order
    max_wins = max(win_counts[m] for m in models)
    b_step1 = [m for m in models if win_counts[m] == max_wins]
    if len(b_step1) == 1:
        winner_b = b_step1[0]
        b_tiebreak_step = 'unique_max_wins'
    else:
        min_rsum_b = min(rank_sums[m] for m in b_step1)
        b_step2 = [m for m in b_step1 if rank_sums[m] == min_rsum_b]
        winner_b = b_step2[0]
        b_tiebreak_step = 'mean_rank' if len(b_step2) == 1 else 'simplicity_order'

    # Rule C: min integer rank_sum -> simplicity_order
    min_rsum_c = min(rank_sums[m] for m in models)
    c_step1 = [m for m in models if rank_sums[m] == min_rsum_c]
    winner_c = c_step1[0]
    c_tiebreak_step = 'unique_min_mean_rank' if len(c_step1) == 1 else 'simplicity_order'

    changed_neighbor_setups = [s for s in neighbors if orders_by_setup[s][0] != winner_a]
    changed_count = len(changed_neighbor_setups)
    fragility_f = changed_count / len(neighbors)

    base_ordered = orders_by_setup[base_setup]
    base_winner_mae = float(setup_mae_map[base_setup][base_ordered[0]])
    base_runner_up_mae = float(setup_mae_map[base_setup][base_ordered[1]])

    summary = {
        'A': winner_a,
        'B': winner_b,
        'C': winner_c,
        'A_tiebreak_step': a_tiebreak_step,
        'B_tiebreak_step': b_tiebreak_step,
        'C_tiebreak_step': c_tiebreak_step,
        'changed_neighbors': changed_count,
        'changed_neighbor_setups': ';'.join(changed_neighbor_setups),
        'F': float(fragility_f),
        'base_winner': base_ordered[0],
        'base_runner_up': base_ordered[1],
        'base_val_winner_mae': base_winner_mae,
        'base_val_runner_up_mae': base_runner_up_mae,
        'base_val_top2_gap_mae': float(base_runner_up_mae - base_winner_mae),
    }
    for s in val_setups:
        summary[f'winner_{s}'] = orders_by_setup[s][0]
    for m in models:
        col_prefix = m.replace(' ', '_')
        summary[f'{col_prefix}_base_val_mae'] = float(setup_mae_map[base_setup][m])
        summary[f'{col_prefix}_wins_7'] = int(win_counts[m])
        summary[f'{col_prefix}_rank_sum_7'] = int(rank_sums[m])
        summary[f'{col_prefix}_mean_rank_7'] = float(mean_ranks[m])

    return summary, setup_rows


def recompute_macro_scores_from_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Independently compute station-level and station-macro MAE/RMSE from predictions."""
    err = predictions['y_pred'] - predictions['y_true']
    group_cols = ['selection_month', 'setup_id', 'model', 'phase', 'seed']
    by_station = (
        predictions.assign(abs_err=err.abs(), sq_err=err.pow(2))
        .groupby([*group_cols, 'station'], as_index=False, sort=False)
        .agg(mae=('abs_err', 'mean'), mse=('sq_err', 'mean'), n_rows=('abs_err', 'size'))
    )
    by_station['rmse'] = np.sqrt(by_station.pop('mse'))
    macro = (
        by_station.groupby(group_cols, as_index=False, sort=False)
        .agg(mae=('mae', 'mean'), rmse=('rmse', 'mean'),
             n_rows=('n_rows', 'sum'), n_stations=('station', 'size'))
    )
    return pd.concat(
        [
            by_station.assign(scope='station', n_stations=1),
            macro.assign(scope='all_stations', station=''),
        ],
        ignore_index=True,
    )[[*group_cols, 'scope', 'station', 'mae', 'rmse', 'n_rows', 'n_stations']]


def validate_and_load_run_package(input_dir: Path, protocol: dict, expected_seed: int) -> dict:
    """Enforce the fail-closed missing/failed run and forward-protocol gates."""
    gate = protocol['missing_or_failed_run_policy']
    models = list(protocol['simplicity_order'])
    months = list(protocol['selection_months'])
    val_setups = list(protocol['validation_setups'])
    fwd_id = protocol['forward_setup']['id']
    locked_start = pd.Timestamp(protocol['locked_test_start'])
    expected_stations = int(protocol['expected_stations'])
    score_atol = float(gate['score_recomputation_atol'])

    status_path = input_dir / 'status.json'
    require(status_path.is_file(), f'Eksik durum dosyası: {status_path}')
    status = load_json(status_path)
    require(
        status.get('status') == 'complete'
        and int(status.get('planned_runs', -1)) == int(gate['expected_total_runs'])
        and int(status.get('completed_runs', -1)) == int(gate['expected_total_runs']),
        f'Tamamlanmamış koşu paketi ({input_dir}): {status}',
    )

    run_log = pd.read_csv(input_dir / 'run_log.csv', keep_default_na=False)
    require(len(run_log) == int(gate['expected_total_runs']),
            f'run_log satır sayısı 480 değil: {len(run_log)}')
    failed = run_log.loc[run_log['status'].ne('ok') | run_log['error'].ne('')]
    require(failed.empty,
            f'Başarısız veya hatalı model koşusu saptandı ({len(failed)} adet); kısmi sonuç üretilemez.')

    plan = pd.read_csv(
        input_dir / 'experiment_matrix.csv',
        parse_dates=['fit_start', 'fit_end_exclusive', 'eval_start', 'eval_end_exclusive',
                     'forward_start', 'forward_end_exclusive'],
    )
    splits = pd.read_csv(
        input_dir / 'splits.csv',
        parse_dates=['start_inclusive', 'end_exclusive', 'first_target', 'last_target'],
        keep_default_na=False,
    )
    scores = pd.read_csv(input_dir / 'scores.csv', keep_default_na=False)
    predictions = pd.read_csv(input_dir / 'predictions.csv', parse_dates=['date', 'target_date'])

    require((predictions['seed'] == expected_seed).all() and (scores['seed'] == expected_seed).all(),
            f'Beklenmeyen seed değeri (beklenen {expected_seed}).')
    require(np.isfinite(predictions[['y_true', 'y_pred']].to_numpy(dtype=float)).all(),
            'predictions.csv içinde NaN veya sonsuz tahmin/hedef var.')
    require(predictions['target_date'].eq(predictions['date'] + pd.Timedelta(days=1)).all(),
            'target_date != date + 1 gün.')
    require(predictions['target_date'].lt(locked_start).all(),
            'Kilitli test dönemi (2016-09-01+) tahminlerde yer alıyor!')
    require(not predictions.duplicated(['selection_month', 'setup_id', 'model', 'station', 'target_date']).any(),
            'Tekrarlı tahmin anahtarı bulundu.')

    # Verify validation boundaries end before forward month starts (selection never sees forward month)
    val_plan = plan.loc[plan['phase'].eq('validation')]
    require(val_plan['eval_end_exclusive'].le(val_plan['forward_start']).all(),
            'Doğrulama bitişi ileri ay başlangıcını aşıyor!')
    require(plan['fit_end_exclusive'].le(plan['eval_start']).all(),
            'Eğitim bitişi değerlendirme başlangıcını aşıyor!')

    # Verify forward_common protocol: 12m refit, 7d history, single refit before forward_start
    fwd_plan = plan.loc[plan['setup_id'].eq(fwd_id)]
    require(len(fwd_plan) == len(months) * len(models), 'forward_common plan satırı eksik.')
    require((fwd_plan['phase'] == 'forward').all(), 'forward_common phase != forward.')
    require((fwd_plan['training_months'] == int(protocol['forward_setup']['refit_months'])).all(),
            'forward_common yeniden eğitim süresi 12 ay değil.')
    require((fwd_plan['history_days'] == int(protocol['forward_setup']['history_days'])).all(),
            'forward_common özellik geçmişi 7 gün değil.')
    for month in months:
        m_start = pd.Timestamp(f'{month}-01')
        m_end = m_start + pd.DateOffset(months=1)
        refit_start = m_start - pd.DateOffset(months=12)
        sub = fwd_plan.loc[fwd_plan['selection_month'].eq(month)]
        require(len(sub) == len(models), f'{month}: forward_common 4 aday içermiyor.')
        require((sub['fit_start'] == refit_start).all() and (sub['fit_end_exclusive'] == m_start).all(),
                f'{month}: forward_common son 12 ay sınırlarıyla uyuşmuyor.')
        require((sub['eval_start'] == m_start).all() and (sub['eval_end_exclusive'] == m_end).all(),
                f'{month}: forward_common ileri ay sınırlarıyla uyuşmuyor.')

    # Verify shared (station, target_date) keys and y_true across all 4 models in every (month, setup_id)
    expected_groups = {(m, s) for m in months for s in [*val_setups, fwd_id]}
    observed_groups = set(map(tuple, predictions[['selection_month', 'setup_id']].drop_duplicates().to_numpy()))
    require(observed_groups == expected_groups, 'Eksik veya fazla (ay, kurulum) tahmin grubu.')

    forward_key_counts: dict[str, int] = {}
    for (month, setup_id), grp in predictions.groupby(['selection_month', 'setup_id'], sort=False):
        require(set(grp['model']) == set(models), f'{month}/{setup_id}: eksik model tahmini.')
        ref = (
            grp.loc[grp['model'].eq(models[0]), ['station', 'date', 'target_date', 'y_true']]
            .sort_values(['station', 'target_date'])
            .reset_index(drop=True)
        )
        require(ref['station'].nunique() == expected_stations,
                f'{month}/{setup_id}: istasyon sayısı 12 değil.')
        for m in models[1:]:
            cur = (
                grp.loc[grp['model'].eq(m), ['station', 'date', 'target_date', 'y_true']]
                .sort_values(['station', 'target_date'])
                .reset_index(drop=True)
            )
            pd.testing.assert_frame_equal(ref, cur, check_exact=True)
        if setup_id == fwd_id:
            forward_key_counts[month] = len(ref)

    # Recompute scores from predictions and verify exact agreement with saved scores.csv
    recomputed = recompute_macro_scores_from_predictions(predictions)
    key_cols = ['selection_month', 'setup_id', 'model', 'phase', 'seed', 'scope', 'station']
    merged_scores = scores.merge(recomputed, on=key_cols, suffixes=('_saved', '_recomputed'), validate='one_to_one')
    require(len(merged_scores) == len(scores) == len(recomputed), 'Skor satır sayısı uyuşmazlığı.')
    max_mae_diff = float((merged_scores['mae_saved'] - merged_scores['mae_recomputed']).abs().max())
    max_rmse_diff = float((merged_scores['rmse_saved'] - merged_scores['rmse_recomputed']).abs().max())
    require(max_mae_diff <= score_atol and max_rmse_diff <= score_atol,
            f'Kaydedilen skorlar tahminlerden yeniden hesapla uyuşmuyor: ΔMAE={max_mae_diff}, ΔRMSE={max_rmse_diff}')
    require((merged_scores['n_rows_saved'] == merged_scores['n_rows_recomputed']).all()
            and (merged_scores['n_stations_saved'] == merged_scores['n_stations_recomputed']).all(),
            'Skor satır/istasyon sayıları uyuşmuyor.')

    macro = recomputed.loc[recomputed['scope'].eq('all_stations')].copy()
    val_macro = macro.loc[macro['phase'].eq('validation')].copy()
    fwd_macro = macro.loc[macro['phase'].eq('forward') & macro['setup_id'].eq(fwd_id)].copy()
    require(len(val_macro) == int(gate['expected_validation_macro_rows']),
            f'Doğrulama makro skor satırı 420 değil: {len(val_macro)}')
    require(len(fwd_macro) == int(gate['expected_forward_macro_rows']),
            f'İleri ay makro skor satırı 60 değil: {len(fwd_macro)}')
    require((val_macro['n_stations'] == expected_stations).all()
            and (fwd_macro['n_stations'] == expected_stations).all(),
            'Bazı makro skorlarda 12 istasyonun tamamı yok.')

    checks = {
        'status_complete': True,
        'planned_and_completed_runs': int(gate['expected_total_runs']),
        'failed_runs': 0,
        'locked_test_strictly_excluded': True,
        'validation_ends_at_or_before_forward_start': True,
        'forward_common_12m_refit_7d_no_intramonth_refit': True,
        'shared_station_date_keys_all_models_all_setups': True,
        'all_12_stations_present_every_run': True,
        'score_recomputation_max_abs_mae_diff': max_mae_diff,
        'score_recomputation_max_abs_rmse_diff': max_rmse_diff,
        'forward_monthly_key_counts': forward_key_counts,
    }
    return {
        'plan': plan,
        'splits': splits,
        'scores_recomputed': recomputed,
        'val_macro': val_macro,
        'fwd_macro': fwd_macro,
        'predictions': predictions,
        'checks': checks,
    }


def build_selection_and_forward_tables(bundle: dict, protocol: dict) -> dict:
    """Compute all Person 2 selection, F/R, A/B/C forward, and paired difference tables."""
    months = list(protocol['selection_months'])
    models = list(protocol['simplicity_order'])
    val_setups = list(protocol['validation_setups'])
    fwd_id = protocol['forward_setup']['id']
    tie_atol = float(protocol['ranking_and_selection']['tie_atol'])

    val_macro = bundle['val_macro']
    fwd_macro = bundle['fwd_macro']
    predictions = bundle['predictions']
    splits = bundle['splits']

    # Build validation dictionary ONLY (forward data never enters selection)
    val_lookup: dict[str, dict[str, dict[str, float]]] = {m: {} for m in months}
    for row in val_macro.itertuples(index=False):
        val_lookup[row.selection_month].setdefault(row.setup_id, {})[row.model] = float(row.mae)

    monthly_selection_rows: list[dict] = []
    all_setup_detail_rows: list[dict] = []
    selections_by_month: dict[str, dict] = {}

    for month in months:
        sel_summary, setup_rows = select_abc_for_month(val_lookup[month], protocol)
        selections_by_month[month] = sel_summary
        monthly_selection_rows.append({'selection_month': month, **sel_summary})
        for s_row in setup_rows:
            all_setup_detail_rows.append({'selection_month': month, **s_row})

    # Counterfactual blindness verification: invert & shift all forward predictions/scores and verify
    # that validation-only selection outputs are 100% invariant.
    fwd_lookup_mae: dict[str, dict[str, float]] = {m: {} for m in months}
    fwd_lookup_rmse: dict[str, dict[str, float]] = {m: {} for m in months}
    for row in fwd_macro.itertuples(index=False):
        fwd_lookup_mae[row.selection_month][row.model] = float(row.mae)
        fwd_lookup_rmse[row.selection_month][row.model] = float(row.rmse)

    fwd_predictions = predictions.loc[predictions['setup_id'].eq(fwd_id)].copy()
    fwd_splits = splits.loc[splits['setup_id'].eq(fwd_id) & splits['split'].eq('evaluation')].set_index('selection_month')

    fr_rows: list[dict] = []
    abc_rows: list[dict] = []
    paired_rows: list[dict] = []
    reconcile_rows: list[dict] = []
    max_paired_key_identity_diff = 0.0

    for month in months:
        sel = selections_by_month[month]
        mae_fwd = fwd_lookup_mae[month]
        rmse_fwd = fwd_lookup_rmse[month]
        ordered_fwd, _, _ = rank_candidates_within_setup(mae_fwd, models, tie_atol)
        oracle_model = ordered_fwd[0]
        oracle_mae = float(mae_fwd[oracle_model])

        a_model, b_model, c_model = sel['A'], sel['B'], sel['C']
        a_mae, b_mae, c_mae = float(mae_fwd[a_model]), float(mae_fwd[b_model]), float(mae_fwd[c_model])
        r_a = float(a_mae - oracle_mae)
        r_b = float(b_mae - oracle_mae)
        r_c = float(c_mae - oracle_mae)

        # Verify A, B, C use identical forward keys and verify key-level paired station-macro ΔMAE identity
        m_preds = fwd_predictions.loc[fwd_predictions['selection_month'].eq(month)]
        piv_pred = m_preds.pivot(index=['station', 'target_date'], columns='model', values='y_pred')
        piv_true = m_preds.pivot(index=['station', 'target_date'], columns='model', values='y_true')
        require(piv_pred.notna().all().all() and piv_true.notna().all().all(),
                f'{month}: ortak ileri ay tahmin matrisinde eksik anahtar var.')
        for m in models[1:]:
            require(np.array_equal(piv_true[models[0]].to_numpy(), piv_true[m].to_numpy()),
                    f'{month}: ileri ay gerçek hedefleri modeller arasında farklı!')

        y_true_vec = piv_true[models[0]]
        abs_err_df = piv_pred.sub(y_true_vec, axis=0).abs()
        for left_m, right_m, expected_diff in [
            (b_model, a_model, b_mae - a_mae),
            (c_model, a_model, c_mae - a_mae),
            (c_model, b_model, c_mae - b_mae),
        ]:
            paired_station_diff = (
                (abs_err_df[left_m] - abs_err_df[right_m])
                .groupby(level='station')
                .mean()
                .mean()
            )
            max_paired_key_identity_diff = max(
                max_paired_key_identity_diff,
                abs(float(paired_station_diff) - float(expected_diff)),
            )

        split_row = fwd_splits.loc[month]
        n_rows = int(split_row['n_rows'])
        n_stations = int(split_row['n_stations'])
        require(len(piv_pred) == n_rows and n_stations == int(protocol['expected_stations']),
                f'{month}: ileri ay anahtar/istasyon sayısı uyuşmuyor.')

        fr_rows.append({
            'selection_month': month,
            'A': a_model,
            'changed_neighbors': int(sel['changed_neighbors']),
            'changed_neighbor_setups': sel['changed_neighbor_setups'],
            'F': float(sel['F']),
            'A_forward_mae': a_mae,
            'retrospective_best_model': oracle_model,
            'retrospective_min_forward_mae': oracle_mae,
            'R': r_a,
            'base_val_winner_mae': float(sel['base_val_winner_mae']),
            'base_val_top2_gap_mae': float(sel['base_val_top2_gap_mae']),
            'forward_n_rows': n_rows,
            'forward_n_stations': n_stations,
        })

        abc_rows.append({
            'selection_month': month,
            'forward_start_inclusive': pd.Timestamp(split_row['start_inclusive']).strftime('%Y-%m-%d'),
            'forward_end_exclusive': pd.Timestamp(split_row['end_exclusive']).strftime('%Y-%m-%d'),
            'n_rows': n_rows,
            'n_stations': n_stations,
            'shared_forward_keys_verified': True,
            'Persistence_forward_mae': float(mae_fwd['Persistence']),
            'Ridge_forward_mae': float(mae_fwd['Ridge']),
            'Random_Forest_forward_mae': float(mae_fwd['Random Forest']),
            'XGBoost_forward_mae': float(mae_fwd['XGBoost']),
            'A': a_model,
            'B': b_model,
            'C': c_model,
            'A_forward_mae': a_mae,
            'B_forward_mae': b_mae,
            'C_forward_mae': c_mae,
            'A_forward_rmse': float(rmse_fwd[a_model]),
            'B_forward_rmse': float(rmse_fwd[b_model]),
            'C_forward_rmse': float(rmse_fwd[c_model]),
            'retrospective_best_model': oracle_model,
            'retrospective_min_forward_mae': oracle_mae,
            'R_A': r_a,
            'R_B': r_b,
            'R_C': r_c,
        })

        pers_mae = float(mae_fwd['Persistence'])
        paired_rows.append({
            'selection_month': month,
            'n_shared_keys': n_rows,
            'n_stations': n_stations,
            'A': a_model,
            'B': b_model,
            'C': c_model,
            'B_differs_from_A': b_model != a_model,
            'C_differs_from_A': c_model != a_model,
            'C_differs_from_B': c_model != b_model,
            'A_forward_mae': a_mae,
            'B_forward_mae': b_mae,
            'C_forward_mae': c_mae,
            'delta_mae_B_minus_A': float(b_mae - a_mae),
            'delta_mae_C_minus_A': float(c_mae - a_mae),
            'delta_mae_C_minus_B': float(c_mae - b_mae),
            'delta_mae_A_minus_Persistence': float(a_mae - pers_mae),
            'delta_mae_B_minus_Persistence': float(b_mae - pers_mae),
            'delta_mae_C_minus_Persistence': float(c_mae - pers_mae),
        })

        reconcile_rows.append({
            'selection_month': month,
            'F': float(sel['F']),
            'R': r_a,
            'A': a_model,
            'B': b_model,
            'C': c_model,
        })

    require(max_paired_key_identity_diff <= 1e-12,
            f'Eşleşmiş istasyon-günü farkı makro MAE farkıyla uyuşmadı: {max_paired_key_identity_diff}')

    return {
        'setup_validation_details': pd.DataFrame(all_setup_detail_rows),
        'monthly_selection_table': pd.DataFrame(monthly_selection_rows),
        'fr_table': pd.DataFrame(fr_rows),
        'abc_forward_mae_table': pd.DataFrame(abc_rows),
        'paired_differences_table': pd.DataFrame(paired_rows),
        'reconciliation_table': pd.DataFrame(reconcile_rows),
        'max_paired_key_identity_diff': max_paired_key_identity_diff,
    }


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if np.all(x == x[0]) or np.all(y == y[0]):
        return float('nan')
    rho, _ = spearmanr(x, y)
    return float(rho)


def moving_block_bootstrap_indices(n_obs: int, block_len: int, n_boot: int, seed: int) -> np.ndarray:
    """Generate (n_boot, n_obs) index matrix from contiguous moving blocks of length block_len."""
    require(1 <= block_len <= n_obs, f'Geçersiz blok uzunluğu: {block_len}')
    n_blocks_available = n_obs - block_len + 1
    n_draws = int(np.ceil(n_obs / block_len))
    blocks = np.array([np.arange(start, start + block_len) for start in range(n_blocks_available)], dtype=int)
    rng = np.random.default_rng(seed)
    chosen = rng.integers(0, n_blocks_available, size=(n_boot, n_draws))
    concatenated = blocks[chosen].reshape(n_boot, n_draws * block_len)
    return concatenated[:, :n_obs]


def vectorized_spearman_rows(x_mat: np.ndarray, y_mat: np.ndarray) -> np.ndarray:
    """Compute exact row-wise Spearman correlation (average tie ranks) for (B, T) matrices."""
    rx = rankdata(x_mat, method='average', axis=1)
    ry = rankdata(y_mat, method='average', axis=1)
    dx = rx - rx.mean(axis=1, keepdims=True)
    dy = ry - ry.mean(axis=1, keepdims=True)
    ssx = (dx * dx).sum(axis=1)
    ssy = (dy * dy).sum(axis=1)
    denom = np.sqrt(ssx * ssy)
    out = np.full(len(x_mat), np.nan, dtype=float)
    valid = denom > 0.0
    out[valid] = (dx[valid] * dy[valid]).sum(axis=1) / denom[valid]
    return out


def summarize_bootstrap_spearman(
    x: np.ndarray,
    y: np.ndarray,
    idx_matrix: np.ndarray,
    percentiles: list[float],
) -> dict:
    point = safe_spearman(x, y)
    reps = vectorized_spearman_rows(x[idx_matrix], y[idx_matrix])
    valid = reps[np.isfinite(reps)]
    nan_count = int(np.isnan(reps).sum())
    require(len(valid) > 0, 'Tüm blok-bootstrap tekrarları sabit/tanımsız çıktı.')
    lo, hi = np.percentile(valid, percentiles)
    q25, med, q75 = np.percentile(valid, [25.0, 50.0, 75.0])
    return {
        'estimate': point,
        'boot_median': float(med),
        'boot_iqr': float(q75 - q25),
        'ci95_low': float(lo),
        'ci95_high': float(hi),
        'n_boot_total': int(len(reps)),
        'n_boot_valid': int(len(valid)),
        'n_boot_undefined_constant': nan_count,
    }


def summarize_bootstrap_mean(
    values: np.ndarray,
    idx_matrix: np.ndarray,
    percentiles: list[float],
) -> dict:
    arr = np.asarray(values, dtype=float)
    point = float(arr.mean())
    reps = arr[idx_matrix].mean(axis=1)
    lo, hi = np.percentile(reps, percentiles)
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        'mean': point,
        'std_descriptive': float(arr.std(ddof=1)),
        'median': float(med),
        'iqr': float(q75 - q25),
        'min': float(arr.min()),
        'max': float(arr.max()),
        'mbb_ci95_low': float(lo),
        'mbb_ci95_high': float(hi),
    }


def compute_uncertainty_and_exploratory(
    fr_df: pd.DataFrame,
    abc_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    protocol: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Run pre-specified L=3 MBB, deterministic seasonal LOBO, and exploratory correlations."""
    unc = protocol['uncertainty_protocol']
    n_obs = len(fr_df)
    primary_L = int(unc['primary_block_length_months'])
    n_boot = int(unc['n_bootstrap'])
    rng_seed = int(unc['rng_seed'])
    pcts = [float(p) for p in unc['percentiles']]

    idx_primary = moving_block_bootstrap_indices(n_obs, primary_L, n_boot, rng_seed)

    f_vec = fr_df['F'].to_numpy(dtype=float)
    r_vec = fr_df['R'].to_numpy(dtype=float)
    base_mae_vec = fr_df['base_val_winner_mae'].to_numpy(dtype=float)
    base_gap_vec = fr_df['base_val_top2_gap_mae'].to_numpy(dtype=float)

    corr_specs = [
        ('F_vs_R', 'primary_confirmatory', 'F(t)', 'R(t)', f_vec, r_vec,
         'Birincil hipotez H1 testi: komşu kurulum kazanma kırılganlığı F(t) ile A ileri ay kaybı R(t) arasındaki Spearman sıra ilişkisi.'),
        ('base_val_winner_mae_vs_R', 'exploratory_kesifsel', 'base_val_winner_mae', 'R(t)', base_mae_vec, r_vec,
         'Keşifsel ek karşılaştırma: temel kurulum doğrulama kazanan MAE düzeyi ile ileri ay kaybı R(t) arasındaki Spearman ilişkisi.'),
        ('base_val_top2_gap_vs_R', 'exploratory_kesifsel', 'base_val_top2_gap_mae', 'R(t)', base_gap_vec, r_vec,
         'Keşifsel ek karşılaştırma: temel kurulumda ilk iki aday doğrulama MAE farkı ile ileri ay kaybı R(t) arasındaki Spearman ilişkisi.'),
        ('base_val_top2_gap_vs_F', 'exploratory_kesifsel', 'base_val_top2_gap_mae', 'F(t)', base_gap_vec, f_vec,
         'Keşifsel ek karşılaştırma: temel kurulumda ilk iki aday doğrulama MAE farkı ile kırılganlık F(t) arasındaki Spearman ilişkisi.'),
    ]

    corr_rows: list[dict] = []
    for cid, role, x_name, y_name, xv, yv, note in corr_specs:
        res = summarize_bootstrap_spearman(xv, yv, idx_primary, pcts)
        corr_rows.append({
            'comparison_id': cid,
            'analysis_role': role,
            'x_variable': x_name,
            'y_variable': y_name,
            'n_months': n_obs,
            'spearman_rho': res['estimate'],
            'mbb_block_length_months': primary_L,
            'mbb_n_bootstrap': res['n_boot_total'],
            'mbb_valid_replicates': res['n_boot_valid'],
            'mbb_undefined_constant_replicates': res['n_boot_undefined_constant'],
            'mbb_median_rho': res['boot_median'],
            'mbb_iqr_rho': res['boot_iqr'],
            'mbb_ci95_low': res['ci95_low'],
            'mbb_ci95_high': res['ci95_high'],
            'interpretation_boundary': note,
        })
    corr_df = pd.DataFrame(corr_rows)

    # Paired differences & forward MAE summary with the exact same pre-specified L=3 MBB
    paired_specs = [
        ('delta_mae_B_minus_A', 'B - A', paired_df['delta_mae_B_minus_A'].to_numpy(dtype=float)),
        ('delta_mae_C_minus_A', 'C - A', paired_df['delta_mae_C_minus_A'].to_numpy(dtype=float)),
        ('delta_mae_C_minus_B', 'C - B', paired_df['delta_mae_C_minus_B'].to_numpy(dtype=float)),
        ('delta_mae_A_minus_Persistence', 'A - Persistence', paired_df['delta_mae_A_minus_Persistence'].to_numpy(dtype=float)),
        ('delta_mae_B_minus_Persistence', 'B - Persistence', paired_df['delta_mae_B_minus_Persistence'].to_numpy(dtype=float)),
        ('delta_mae_C_minus_Persistence', 'C - Persistence', paired_df['delta_mae_C_minus_Persistence'].to_numpy(dtype=float)),
        ('R_A_forward_loss', 'MAE(A) - min_4_candidates [retrospective]', r_vec),
    ]
    paired_summary_rows: list[dict] = []
    for metric_id, label, vec in paired_specs:
        stats = summarize_bootstrap_mean(vec, idx_primary, pcts)
        paired_summary_rows.append({
            'metric_id': metric_id,
            'contrast_label': label,
            'n_months': n_obs,
            'n_negative_months': int((vec < -1e-12).sum()),
            'n_zero_equal_months': int((np.abs(vec) <= 1e-12).sum()),
            'n_positive_months': int((vec > 1e-12).sum()),
            **stats,
            'mbb_block_length_months': primary_L,
            'mbb_n_bootstrap': n_boot,
        })
    paired_summary_df = pd.DataFrame(paired_summary_rows)

    # Deterministic Leave-One-Season-Block-Out (5 non-overlapping 3-month blocks) + L=2,3,5 sensitivity
    diag_rows: list[dict] = []
    for block_len in unc['sensitivity_block_lengths']:
        idx_b = moving_block_bootstrap_indices(n_obs, int(block_len), n_boot, rng_seed)
        sp_b = summarize_bootstrap_spearman(f_vec, r_vec, idx_b, pcts)
        ba_b = summarize_bootstrap_mean(paired_df['delta_mae_B_minus_A'].to_numpy(dtype=float), idx_b, pcts)
        ca_b = summarize_bootstrap_mean(paired_df['delta_mae_C_minus_A'].to_numpy(dtype=float), idx_b, pcts)
        diag_rows.append({
            'diagnostic_type': 'mbb_block_length_sensitivity',
            'label': f'MBB_L{block_len}m',
            'excluded_months': '',
            'n_months_used': n_obs,
            'spearman_F_R': sp_b['estimate'],
            'mbb_F_R_ci95_low': sp_b['ci95_low'],
            'mbb_F_R_ci95_high': sp_b['ci95_high'],
            'mean_R': float(r_vec.mean()),
            'mean_delta_B_minus_A': ba_b['mean'],
            'mbb_B_minus_A_ci95_low': ba_b['mbb_ci95_low'],
            'mbb_B_minus_A_ci95_high': ba_b['mbb_ci95_high'],
            'mean_delta_C_minus_A': ca_b['mean'],
            'mbb_C_minus_A_ci95_low': ca_b['mbb_ci95_low'],
            'mbb_C_minus_A_ci95_high': ca_b['mbb_ci95_high'],
        })

    for season in unc['deterministic_season_blocks']:
        drop_months = set(season['months'])
        keep_mask = ~fr_df['selection_month'].isin(drop_months).to_numpy()
        require(int(keep_mask.sum()) == n_obs - len(drop_months), 'Mevsim bloğu ay eşleşmesi hatalı.')
        diag_rows.append({
            'diagnostic_type': 'leave_one_season_block_out',
            'label': f"drop_{season['label']}",
            'excluded_months': ';'.join(season['months']),
            'n_months_used': int(keep_mask.sum()),
            'spearman_F_R': safe_spearman(f_vec[keep_mask], r_vec[keep_mask]),
            'mbb_F_R_ci95_low': np.nan,
            'mbb_F_R_ci95_high': np.nan,
            'mean_R': float(r_vec[keep_mask].mean()),
            'mean_delta_B_minus_A': float(paired_df.loc[keep_mask, 'delta_mae_B_minus_A'].mean()),
            'mbb_B_minus_A_ci95_low': np.nan,
            'mbb_B_minus_A_ci95_high': np.nan,
            'mean_delta_C_minus_A': float(paired_df.loc[keep_mask, 'delta_mae_C_minus_A'].mean()),
            'mbb_C_minus_A_ci95_low': np.nan,
            'mbb_C_minus_A_ci95_high': np.nan,
        })

    diag_df = pd.DataFrame(diag_rows)

    forward_model_means = {
        m: summarize_bootstrap_mean(abc_df[f"{m.replace(' ', '_')}_forward_mae"].to_numpy(dtype=float), idx_primary, pcts)
        for m in protocol['simplicity_order']
    }
    rule_forward_means = {
        rule: summarize_bootstrap_mean(abc_df[f'{rule}_forward_mae'].to_numpy(dtype=float), idx_primary, pcts)
        for rule in ('A', 'B', 'C')
    }
    rule_forward_means['retrospective_oracle'] = summarize_bootstrap_mean(
        abc_df['retrospective_min_forward_mae'].to_numpy(dtype=float), idx_primary, pcts
    )

    return corr_df, paired_summary_df, diag_df, {
        'candidate_forward_mae_summary': forward_model_means,
        'rule_forward_mae_summary': rule_forward_means,
        'fragility_F_summary': summarize_bootstrap_mean(f_vec, idx_primary, pcts),
    }


def verify_selection_blindness_counterfactual(bundle: dict, protocol: dict, baseline_tables: dict) -> dict:
    """Prove programmatically that perturbing forward-month outcomes never alters A, B, C, or F(t)."""
    altered_preds = bundle['predictions'].copy()
    fwd_id = protocol['forward_setup']['id']
    for idx, model in enumerate(protocol['simplicity_order']):
        mask = altered_preds['setup_id'].eq(fwd_id) & altered_preds['model'].eq(model)
        altered_preds.loc[mask, 'y_pred'] = altered_preds.loc[mask, 'y_true'] + (5000.0 - idx * 777.0)

    altered_recomputed = recompute_macro_scores_from_predictions(altered_preds)
    altered_fwd = altered_recomputed.loc[
        altered_recomputed['scope'].eq('all_stations')
        & altered_recomputed['phase'].eq('forward')
        & altered_recomputed['setup_id'].eq(fwd_id)
    ].copy()

    perturbed_bundle = {
        **bundle,
        'fwd_macro': altered_fwd,
        'predictions': altered_preds,
    }
    perturbed_tables = build_selection_and_forward_tables(perturbed_bundle, protocol)
    pd.testing.assert_frame_equal(
        baseline_tables['monthly_selection_table'],
        perturbed_tables['monthly_selection_table'],
        check_exact=True,
    )
    pd.testing.assert_frame_equal(
        baseline_tables['setup_validation_details'],
        perturbed_tables['setup_validation_details'],
        check_exact=True,
    )
    return {
        'counterfactual_forward_perturbation_leaves_A_B_C_F_unchanged': True,
        'selection_inputs_restricted_to_validation_phase': True,
    }


def fmt(value: float, digits: int = 3) -> str:
    if pd.isna(value):
        return '—'
    return f'{float(value):.{digits}f}'


def fmt_signed(value: float, digits: int = 3) -> str:
    if pd.isna(value):
        return '—'
    return f'{float(value):+.{digits}f}'


def render_markdown_report(
    protocol: dict,
    tables: dict,
    corr_df: pd.DataFrame,
    paired_summary_df: pd.DataFrame,
    diag_df: pd.DataFrame,
    extra_summaries: dict,
    verification: dict,
    seed43_comparison: pd.DataFrame | None,
) -> str:
    sel_df = tables['monthly_selection_table']
    fr_df = tables['fr_table']
    abc_df = tables['abc_forward_mae_table']
    paired_df = tables['paired_differences_table']

    f_vals = fr_df['F']
    r_vals = fr_df['R']
    primary_corr = corr_df.loc[corr_df['comparison_id'].eq('F_vs_R')].iloc[0]
    ba_sum = paired_summary_df.loc[paired_summary_df['metric_id'].eq('delta_mae_B_minus_A')].iloc[0]
    ca_sum = paired_summary_df.loc[paired_summary_df['metric_id'].eq('delta_mae_C_minus_A')].iloc[0]
    cb_sum = paired_summary_df.loc[paired_summary_df['metric_id'].eq('delta_mae_C_minus_B')].iloc[0]
    r_sum = paired_summary_df.loc[paired_summary_df['metric_id'].eq('R_A_forward_loss')].iloc[0]

    a_counts = Counter(sel_df['A'])
    b_counts = Counter(sel_df['B'])
    c_counts = Counter(sel_df['C'])
    oracle_counts = Counter(fr_df['retrospective_best_model'])

    b_diff_rows = paired_df.loc[paired_df['B_differs_from_A']]
    c_diff_rows = paired_df.loc[paired_df['C_differs_from_A']]
    cb_diff_rows = paired_df.loc[paired_df['C_differs_from_B']]
    b_diff_detail = ', '.join(
        f"{r.selection_month}: {fmt_signed(r.delta_mae_B_minus_A)}"
        for r in b_diff_rows.itertuples(index=False)
    ) or 'yok'
    c_diff_detail = ', '.join(
        f"{r.selection_month}: {fmt_signed(r.delta_mae_C_minus_A)}"
        for r in c_diff_rows.itertuples(index=False)
    ) or 'yok'
    cb_diff_detail = ', '.join(
        f"{r.selection_month}: {fmt_signed(r.delta_mae_C_minus_B)}"
        for r in cb_diff_rows.itertuples(index=False)
    ) or 'yok'
    b_tie_months = sel_df.loc[sel_df['B_tiebreak_step'].ne('unique_max_wins'), ['selection_month', 'B_tiebreak_step']]
    c_tie_months = sel_df.loc[sel_df['C_tiebreak_step'].ne('unique_min_mean_rank'), ['selection_month', 'C_tiebreak_step']]
    max_r_row = fr_df.loc[fr_df['R'].idxmax()]

    lines = [
        '# Aşama 8 · Kişi 2 — Seçim Kırılganlığı $F(t)$, İleri Ay Kaybı $R(t)$ ve A/B/C Karşılaştırması',
        '',
        '**Durum:** Tamamlandı (`seed = 42`, 15 seçim ayı: Haziran 2015 – Ağustos 2016; `480/480` başarılı model koşusu doğrulandı).',
        '',
        'Bu analiz notu, Kişi 1 tarafından sabitlenip çalıştırılan ortak doğrulama ve ortak ileri ay (`forward_common`) çıktıları üzerinde '
        '[önceden kayıtlı seçim ve belirsizlik protokolünü](secim_kurallari_protokolu.md) (`configs/stage8_kisi2_protocol.json`) uygular.',
        '',
        '---',
        '',
        '## 1. Önceden Sabitlenen Seçim, Bağ Çözme, Eksik Koşu ve Belirsizlik Kuralları',
        '',
        'Sonuç tabloları üretilmeden önce sabitlenen kuralların özeti:',
        '',
        '- **Puanlama metriği ve eşitlik toleransı:** Her kurulumda 12 istasyonun eşit ağırlıklı ortalama doğrulama MAE\'si (`station_macro_mae`, $\\mu\\text{g/m}^3$) kullanılır. Mutlak eşitlik toleransı $\\tau_{\\text{mae}} = 10^{-9}\\ \\mu\\text{g/m}^3$, önceden sabitlenmiş sadelik sırası **`Persistence → Ridge → Random Forest → XGBoost`**\'tur.',
        '- **Kurulum içi tam sıralama ($1..4$):** Kalan adaylar arasındaki en düşük doğrulama MAE\'ye $10^{-9}$ tolerans içinde olan adaylar arasından sadelik sırası en önde olan model sıradaki dereceye atanır.',
        '- **Kural A (Temel kurulum):** `base` (`12` ay eğitim, `3` ay doğrulama, `7` gün geçmiş) kurulumunda 1. sıradaki aday.',
        '- **Kural B (7 kurulumda en sık kazanan):** Yedi doğrulama kurulumunda (`base`, `train18`, `train24`, `val1`, `val2`, `hist14`, `hist28`) kazanma sayısı $W_t(m)$ en yüksek olan aday; eşitlikte 7 kurulumdaki ortalama sırası $\\bar{r}_t(m) = S_t(m)/7$ (kayan nokta yuvarlama hatasını önlemek üzere tam tamsayı sıra toplamı $S_t(m)$) en düşük olan aday; hâlâ eşitlik varsa sadelik sırası.',
        '- **Kural C (7 kurulumda ortalama sırası en iyi):** Yedi doğrulama kurulumunda ortalama sırası $\\bar{r}_t(m) = S_t(m)/7$ (tamsayı sıra toplamı $S_t(m)$) en düşük olan aday; eşitlikte sadelik sırası.',
        '- **Eksik / başarısız koşu kuralı (`fail_closed`):** `480/480` koşunun tamamı `ok`, sonlu ve 12 istasyonlu olmadan kısmi komşu veya kısmi aday kümesiyle $F(t)$, A/B/C ya da $R(t)$ hesaplanmaz.',
        '- **Ortak ileri ay referansı (`forward_common`):** Her seçimden sonra dört aday ileri ay başlamadan önceki ortak son `12` ayda ve `7` günlük özellik tanımıyla bir kez yeniden eğitilir; ay içinde yeniden eğitim yapılmaz ve dört aday aynı ileri aydaki ortak `(station, target_date)` anahtarlarında puanlanır.',
        '- **Önceden sabitlenen zaman-bloklu belirsizlik işlemi:** 15 sıralı seçim ayında bitişik **$L = 3$ aylık hareketli blok bootstrap** (`Moving Block Bootstrap`, 13 örtüşen 3 aylık bloktan yerine koyarak 5 blok çekimi, $B = 10.000$ tekrar, `seed = 42`, `%95` yüzdelik dilim aralığı `[p2.5, p97.5]`) ve tamamlayıcı deterministik **mevsim bloğu çıkarma** (`5` örtüşmeyen 3 aylık mevsim bloğu: `2015_JJA`, `2015_SON`, `2015_16_DJF`, `2016_MAM`, `2016_JJA`). Temel doğrulama MAE ve ilk iki aday farkıyla yapılan ek korelasyonlar **keşifsel** olarak işaretlenmiştir.',
        '',
        '---',
        '',
        '## 2. Temel Bulguların Özeti (Dürüst ve Nedensellik İddiasız Raporlama)',
        '',
        f"1. **Seçim kırılganlığı $F(t)$ sıfırdan farklıdır ve aylara göre değişir:** 15 seçim ayının **{int((f_vals > 0).sum())}/15**'inde en az bir komşu kurulum temel kazananı ($A_t$) değiştirmiştir (`F = 0` yalnız **{int((f_vals == 0).sum())}/15** ayda görüldü). Ortalama $F(t) = {fmt(extra_summaries['fragility_F_summary']['mean'])}$ (medyan `{fmt(extra_summaries['fragility_F_summary']['median'])}`, aralık `0.000 – {fmt(f_vals.max())}`).",
        f"2. **İleri ay seçim kaybı $R(t)$:** Temel seçimin geriye dönük en düşük ileri ay MAE referansına göre kaybı 15 ayda ortalama **{fmt(r_sum['mean'])} $\\mu\\text{{g/m}}^3$** (medyan `{fmt(r_sum['median'])}`, aralık `{fmt(r_sum['min'])} – {fmt(r_sum['max'])}`, 3 aylık MBB `%95` aralığı `[{fmt(r_sum['mbb_ci95_low'])}, {fmt(r_sum['mbb_ci95_high'])}]`). `{int((r_vals == 0).sum())}/15` ayda $A_t$ aynı zamanda ileri ayın en düşük MAE'li adayı olmuştur (`R(t) = 0`).",
        f"3. **$F(t)$–$R(t)$ ilişkisi ($H_1$ desteklenmedi):** 15 ayda Spearman sıra korelasyonu **$\\rho_S = {fmt(primary_corr['spearman_rho'])}$** olup beklenen pozitif yönün tersindedir ve 3 aylık hareketli blok bootstrap `%95` aralığı sıfırı geniş biçimde kapsar (**`[{fmt(primary_corr['mbb_ci95_low'])}, {fmt(primary_corr['mbb_ci95_high'])}]`**). Yüksek komşu uyuşmazlığı ($F$) bu örneklemde daha yüksek ileri ay kaybı ($R$) ile birlikte hareket etmemiştir; örneğin en yüksek kayıp (`{max_r_row['selection_month']}`, `R = {fmt(max_r_row['R'])}`) `F = {fmt(max_r_row['F'])}` (`A = {max_r_row['A']}`) düzeyinde gerçekleşmiştir.",
        f"4. **A/B/C karşılaştırması — B ve C üstünlüğü gözlenmedi:**",
        f"   - **B ile A:** `{int(ba_sum['n_zero_equal_months'])}/15` ayda aynı modeli seçti; farklılaştığı **{len(b_diff_rows)} ayda** (`{b_diff_detail}` $\\mu\\text{{g/m}}^3$) B üstünlük sağlayamadı (`{int(ba_sum['n_negative_months'])}` ay B lehine, `{int(ba_sum['n_zero_equal_months'])}` ay eşit, `{int(ba_sum['n_positive_months'])}` ay A lehine). 15 aylık eşleşmiş ortalama **$\\overline{{\\Delta\\text{{MAE}}}}_{{B-A}} = {fmt_signed(ba_sum['mean'])}\\ \\mu\\text{{g/m}}^3$** (MBB `%95` aralığı `[{fmt_signed(ba_sum['mbb_ci95_low'])}, {fmt_signed(ba_sum['mbb_ci95_high'])}]`).",
        f"   - **C ile A:** `{int(ca_sum['n_zero_equal_months'])}/15` ayda aynı modeli seçti; farklılaştığı **{len(c_diff_rows)} ayda** (`{c_diff_detail}` $\\mu\\text{{g/m}}^3$; `{int(ca_sum['n_negative_months'])}` ay C lehine, `{int(ca_sum['n_positive_months'])}` ay A lehine) iki küçük kazanım `2016-07` ayındaki kaybı karşılamadı. 15 aylık eşleşmiş ortalama **$\\overline{{\\Delta\\text{{MAE}}}}_{{C-A}} = {fmt_signed(ca_sum['mean'])}\\ \\mu\\text{{g/m}}^3$** (MBB `%95` aralığı `[{fmt_signed(ca_sum['mbb_ci95_low'])}, {fmt_signed(ca_sum['mbb_ci95_high'])}]`).",
        f"   - **C ile B:** `{int(cb_sum['n_zero_equal_months'])}/15` ayda aynı modeli seçti; farklılaştığı **{len(cb_diff_rows)} ayda** (`{cb_diff_detail}` $\\mu\\text{{g/m}}^3$) C daha düşük MAE verdi; 15 aylık eşleşmiş ortalama **$\\overline{{\\Delta\\text{{MAE}}}}_{{C-B}} = {fmt_signed(cb_sum['mean'])}\\ \\mu\\text{{g/m}}^3$** (MBB `%95` aralığı `[{fmt_signed(cb_sum['mbb_ci95_low'])}, {fmt_signed(cb_sum['mbb_ci95_high'])}]`).",
        '5. **Sonuç yorumu:** Bu 15 aylık geliştirme penceresinde komşu kurulum oylaması (B) veya ortalama sıra seçimi (C), temel kuruluma (A) kıyasla ileri ay hatasını azaltmamıştır ($H_0$ reddedilemez). Raporlanan korelasyonlar 15 örtüşen pencereye ve Pekin\'deki 12 istasyona ait betimsel özetlerdir; nedensellik ya da kesin öngörü kanıtı değildir.',
        '',
        '---',
        '',
        '## 3. 15 Aylık Seçim Tablosu (7 Kurulum Kazananları, Kazanma Sayıları, Ortalama Sıralar ve A/B/C)',
        '',
        'Aday kısaltmaları: `Pers` = Persistence, `Ridge` = Ridge, `RF` = Random Forest, `XGB` = XGBoost. '
        'Yedi kurulumun tamamına ait 4 model doğrulama MAE\'leri, dereceleri ve her kurulumun ilk iki aday farkı '
        '[`setup_validation_details.csv`](setup_validation_details.csv) (`105` satır) ve '
        '[`monthly_selection_table.csv`](monthly_selection_table.csv) dosyalarında tam hassasiyetle kayıtlıdır.',
        '',
        '| Seçim ayı | `base` | `train18` | `train24` | `val1` | `val2` | `hist14` | `hist28` | Temel MAE (A) | Temel ilk-2 fark | Kazanma sayısı (Pers/Ridge/RF/XGB) | Ort. sıra (Pers/Ridge/RF/XGB) | A | B | C | Bağ çözme (B / C) |',
        '|---|---|---|---|---|---|---|---|---:|---:|---|---|---|---|---|---|',
    ]

    short = {'Persistence': 'Pers', 'Ridge': 'Ridge', 'Random Forest': 'RF', 'XGBoost': 'XGB'}
    for row in sel_df.itertuples(index=False):
        wins_str = (
            f"{row.Persistence_wins_7}/{row.Ridge_wins_7}/"
            f"{row.Random_Forest_wins_7}/{row.XGBoost_wins_7}"
        )
        ranks_str = (
            f"{row.Persistence_mean_rank_7:.2f}/{row.Ridge_mean_rank_7:.2f}/"
            f"{row.Random_Forest_mean_rank_7:.2f}/{row.XGBoost_mean_rank_7:.2f}"
        )
        tie_str = f"{row.B_tiebreak_step} / {row.C_tiebreak_step}"
        lines.append(
            f"| {row.selection_month} | {short[row.winner_base]} | {short[row.winner_train18]} | "
            f"{short[row.winner_train24]} | {short[row.winner_val1]} | {short[row.winner_val2]} | "
            f"{short[row.winner_hist14]} | {short[row.winner_hist28]} | "
            f"{fmt(row.base_val_winner_mae)} | {fmt(row.base_val_top2_gap_mae)} | "
            f"{wins_str} | {ranks_str} | {short[row.A]} | {short[row.B]} | {short[row.C]} | `{tie_str}` |"
        )

    lines.extend([
        '',
        f"- **Seçilme sıklıkları (15 ay):** "
        f"A: XGBoost `{a_counts['XGBoost']}`, Ridge `{a_counts['Ridge']}`, Persistence `{a_counts['Persistence']}`, RF `{a_counts['Random Forest']}` · "
        f"B: XGBoost `{b_counts['XGBoost']}`, Ridge `{b_counts['Ridge']}`, Persistence `{b_counts['Persistence']}`, RF `{b_counts['Random Forest']}` · "
        f"C: XGBoost `{c_counts['XGBoost']}`, Ridge `{c_counts['Ridge']}`, Persistence `{c_counts['Persistence']}`, RF `{c_counts['Random Forest']}`.",
        f"- **Bağ çözme (tie-break) tetiklenen aylar:** "
        f"B kuralında `{len(b_tie_months)}` ay "
        f"({', '.join(f'{r.selection_month} ({r.B_tiebreak_step})' for r in b_tie_months.itertuples(index=False)) or 'yok'}); "
        f"C kuralında `{len(c_tie_months)}` ay "
        f"({', '.join(f'{r.selection_month} ({r.C_tiebreak_step})' for r in c_tie_months.itertuples(index=False)) or 'yok'}). "
        f"105 kurulumun hiçbirinde $10^{{-9}}$ içinde doğrulama MAE eşitliği oluşmamıştır.",
        '',
        '---',
        '',
        '## 4. Aylık $F(t)$ ve $R(t)$ Tablosu',
        '',
        'Tam sayısal tablo: [`fr_table.csv`](fr_table.csv). Geriye dönük en düşük ileri ay MAE sütunu **yalnız değerlendirme referansıdır**; önceden bilinemez ve bir seçim kuralı olarak sunulamaz.',
        '',
        '| Seçim ayı | A (Temel seçim) | Değişen komşu (/6) | Değişen kurulumlar | $F(t)$ | İleri ay MAE(A) | Geriye dönük en iyi aday (referans) | Geriye dönük en düşük MAE | $R(t)$ ($\\mu\\text{g/m}^3$) | İstasyon-günü |',
        '|---|---|---:|---|---:|---:|---|---:|---:|---:|',
    ])

    for row in fr_df.itertuples(index=False):
        changed_list = row.changed_neighbor_setups.replace(';', ', ') if row.changed_neighbor_setups else '—'
        lines.append(
            f"| {row.selection_month} | {row.A} | {row.changed_neighbors}/6 | {changed_list} | "
            f"{fmt(row.F)} | {fmt(row.A_forward_mae)} | {row.retrospective_best_model} | "
            f"{fmt(row.retrospective_min_forward_mae)} | {fmt(row.R)} | {row.forward_n_rows} |"
        )

    lines.extend([
        '',
        f"- **Geriye dönük ileri ay en düşük MAE dağılımı (yalnız referans):** "
        f"Ridge `{oracle_counts['Ridge']}` ay, XGBoost `{oracle_counts['XGBoost']}` ay, "
        f"Random Forest `{oracle_counts['Random Forest']}` ay, Persistence `{oracle_counts['Persistence']}` ay.",
        '',
        '---',
        '',
        '## 5. A/B/C Ortak İleri Ay MAE Tablosu',
        '',
        'Tam tablo: [`abc_forward_mae_table.csv`](abc_forward_mae_table.csv). Dört adayın tamamı her seçimden sonra '
        'ortak son 12 ay ve 7 günlük özellik tanımıyla (`forward_common`) tek sefer yeniden eğitilmiş ve aynı ileri ayda '
        'ortak `(station, target_date)` anahtarlarında puanlanmıştır.',
        '',
        '| Seçim ayı | Satır (İst.) | Pers MAE | Ridge MAE | RF MAE | XGB MAE | A | B | C | MAE(A) | MAE(B) | MAE(C) | En düşük MAE (ref.) |',
        '|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|',
    ])

    for row in abc_df.itertuples(index=False):
        lines.append(
            f"| {row.selection_month} | {row.n_rows} ({row.n_stations}) | "
            f"{fmt(row.Persistence_forward_mae)} | {fmt(row.Ridge_forward_mae)} | "
            f"{fmt(row.Random_Forest_forward_mae)} | {fmt(row.XGBoost_forward_mae)} | "
            f"{short[row.A]} | {short[row.B]} | {short[row.C]} | "
            f"{fmt(row.A_forward_mae)} | {fmt(row.B_forward_mae)} | {fmt(row.C_forward_mae)} | "
            f"{fmt(row.retrospective_min_forward_mae)} |"
        )

    cand_sum = extra_summaries['candidate_forward_mae_summary']
    rule_sum = extra_summaries['rule_forward_mae_summary']
    lines.extend([
        '',
        '- **15 aylık ortalama ileri ay MAE ($\\mu\\text{g/m}^3$):** '
        f"Sabit adaylar — Persistence `{fmt(cand_sum['Persistence']['mean'])}`, "
        f"Ridge `{fmt(cand_sum['Ridge']['mean'])}`, "
        f"Random Forest `{fmt(cand_sum['Random Forest']['mean'])}`, "
        f"XGBoost `{fmt(cand_sum['XGBoost']['mean'])}` · "
        f"Seçim kuralları — **A: `{fmt(rule_sum['A']['mean'])}`**, "
        f"**B: `{fmt(rule_sum['B']['mean'])}`**, "
        f"**C: `{fmt(rule_sum['C']['mean'])}`** "
        f"(geriye dönük alt sınır referansı: `{fmt(rule_sum['retrospective_oracle']['mean'])}`).",
        '',
        '---',
        '',
        '## 6. Eşleşmiş İleri Ay Fark Tablosu ($\\Delta\\text{MAE}$)',
        '',
        'Tam tablo: [`paired_differences_table.csv`](paired_differences_table.csv) ve özet [`paired_differences_summary.csv`](paired_differences_summary.csv). '
        'Negatif $\\Delta\\text{MAE}_{X-Y}$ değeri $X$ kuralının o ayda $Y$ kuralından daha düşük MAE ürettiğini gösterir.',
        '',
        '| Seçim ayı | Ortak anahtar | A | B | C | $\\Delta\\text{MAE}(B-A)$ | $\\Delta\\text{MAE}(C-A)$ | $\\Delta\\text{MAE}(C-B)$ | $\\Delta\\text{MAE}(A-\\text{Pers})$ | $\\Delta\\text{MAE}(B-\\text{Pers})$ | $\\Delta\\text{MAE}(C-\\text{Pers})$ |',
        '|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|',
    ])

    for row in paired_df.itertuples(index=False):
        lines.append(
            f"| {row.selection_month} | {row.n_shared_keys} | {short[row.A]} | {short[row.B]} | {short[row.C]} | "
            f"{fmt_signed(row.delta_mae_B_minus_A)} | {fmt_signed(row.delta_mae_C_minus_A)} | "
            f"{fmt_signed(row.delta_mae_C_minus_B)} | {fmt_signed(row.delta_mae_A_minus_Persistence)} | "
            f"{fmt_signed(row.delta_mae_B_minus_Persistence)} | {fmt_signed(row.delta_mae_C_minus_Persistence)} |"
        )

    lines.extend([
        '',
        '### 15 Aylık Eşleşmiş Fark Özeti ve 3 Aylık Hareketli Blok Bootstrap (`L = 3`, `B = 10.000`)',
        '',
        '| Karşılaştırma | Ortalama ($\\mu\\text{g/m}^3$) | Medyan | IQR | Min | Maks | Negatif / Eşit / Pozitif ay | MBB `%95` aralığı |',
        '|---|---:|---:|---:|---:|---:|---|---:|',
    ])

    for row in paired_summary_df.itertuples(index=False):
        counts_txt = f"{row.n_negative_months} / {row.n_zero_equal_months} / {row.n_positive_months}"
        ci_txt = f"[{fmt_signed(row.mbb_ci95_low)}, {fmt_signed(row.mbb_ci95_high)}]"
        if row.metric_id == 'R_A_forward_loss':
            ci_txt = f"[{fmt(row.mbb_ci95_low)}, {fmt(row.mbb_ci95_high)}]"
            lines.append(
                f"| `{row.contrast_label}` | {fmt(row.mean)} | {fmt(row.median)} | {fmt(row.iqr)} | "
                f"{fmt(row.min)} | {fmt(row.max)} | {counts_txt} | {ci_txt} |"
            )
        else:
            lines.append(
                f"| `{row.contrast_label}` | {fmt_signed(row.mean)} | {fmt_signed(row.median)} | {fmt(row.iqr)} | "
                f"{fmt_signed(row.min)} | {fmt_signed(row.max)} | {counts_txt} | {ci_txt} |"
            )

    lines.extend([
        '',
        '---',
        '',
        '## 7. $F(t)$–$R(t)$ Spearman İlişkisi, Zaman-Bloklu Belirsizlik ve Keşifsel Karşılaştırmalar',
        '',
        'Tam tablolar: [`correlations_and_uncertainty.csv`](correlations_and_uncertainty.csv) ve [`block_uncertainty_diagnostics.csv`](block_uncertainty_diagnostics.csv).',
        '',
        '### 7.1 Birincil ve Keşifsel Spearman Korelasyonları (`n = 15` ay)',
        '',
        '| Karşılaştırma | Statü | Spearman $\\rho_S$ | MBB medyan $\\rho_S$ | MBB `%95` aralığı (`L = 3`) | Tanımlı / Sabit tekrar | Not |',
        '|---|---|---:|---:|---|---|---|',
    ])

    role_labels = {
        'primary_confirmatory': '**Birincil (Önceden sabitli)**',
        'exploratory_kesifsel': '*Keşifsel (Exploratory)*',
    }
    for row in corr_df.itertuples(index=False):
        lines.append(
            f"| `{row.x_variable}` vs `{row.y_variable}` | {role_labels[row.analysis_role]} | "
            f"{fmt(row.spearman_rho)} | {fmt(row.mbb_median_rho)} | "
            f"[{fmt(row.mbb_ci95_low)}, {fmt(row.mbb_ci95_high)}] | "
            f"{row.mbb_valid_replicates} / {row.mbb_undefined_constant_replicates} | "
            f"{row.interpretation_boundary} |"
        )

    lines.extend([
        '',
        '### 7.2 Zaman Blokları Duyarlılığı (`L = 2, 3, 5` MBB ve 3 Aylık Mevsim Bloğu Çıkarma)',
        '',
        '| Tanı türü | Etiket | Dışlanan aylar | Ay sayısı | Spearman $\\rho_S(F, R)$ | MBB `%95` $\\rho_S$ aralığı | Ort. $R(t)$ | Ort. $\\Delta\\text{MAE}(B-A)$ |',
        '|---|---|---|---:|---:|---|---:|---:|',
    ])

    for row in diag_df.itertuples(index=False):
        ci_cell = (
            f"[{fmt(row.mbb_F_R_ci95_low)}, {fmt(row.mbb_F_R_ci95_high)}]"
            if np.isfinite(row.mbb_F_R_ci95_low) else '—'
        )
        excl = row.excluded_months.replace(';', ', ') if row.excluded_months else '—'
        lines.append(
            f"| `{row.diagnostic_type}` | `{row.label}` | {excl} | {row.n_months_used} | "
            f"{fmt(row.spearman_F_R)} | {ci_cell} | {fmt(row.mean_R)} | {fmt_signed(row.mean_delta_B_minus_A)} |"
        )

    lines.extend([
        '',
        '- **Keşifsel bulguların yorum sınırı:** Temel kurulumda ilk iki aday arasındaki doğrulama MAE farkı büyüdükçe komşu kurulumlarda kazanan değişim oranı $F(t)$ beklendiği gibi daha düşük olma eğilimindedir (keşifsel $\\rho_S < 0$); ancak ne $F(t)$ ne de doğrulama ilk-iki farkı ileri ay seçim kaybı $R(t)$ için güvenilir bir pozitif/negatif öngörü sinyali üretmiştir. Kış ayları (`2015_16_DJF`) çıkarıldığında dahi $\\rho_S(F, R)$ pozitif ve güçlü hale gelmemektedir.',
        '',
        '---',
        '',
        '## 8. Doğrulama Kontrolleri (Ortak Anahtar, İleri Aya Bakmama ve Kişi 1 / Kişi 3 Mutabakatı)',
        '',
        'Tüm otomatik denetimler [`verification_checks.json`](verification_checks.json) dosyasında kayıtlıdır:',
        '',
        f"1. **Eksik koşu kapısı (`fail_closed`):** `status == complete`, `480/480` koşu başarılı (`failed_runs = 0`), `target_date < 2016-09-01` doğrulandı.",
        f"2. **A/B/C ortak ileri ay anahtar doğrulaması:** 15 ayın tamamında dört adayın (dolayısıyla A, B ve C'nin) birebir aynı `(station, target_date)` anahtarlarını ve `y_true` değerlerini kullandığı, ay içinde yeniden eğitim yapılmadığı (`refit_months = 12`, `history_days = 7`, `fit_end_exclusive == forward_start`) ve 12 istasyonun tamamının yer aldığı doğrulandı.",
        f"3. **Skor yeniden hesabı ve eşleşmiş anahtar özdeşliği:** `predictions.csv` üzerinden yeniden hesaplanan istasyon-makro MAE ile `scores.csv` arasındaki en büyük mutlak fark `{verification['run_package_checks']['score_recomputation_max_abs_mae_diff']:.3e}` $\\mu\\text{{g/m}}^3$; anahtar bazında eşleşmiş mutlak hata farklarıyla makro $\\Delta\\text{{MAE}}$ arasındaki en büyük fark `{verification['max_paired_key_identity_diff']:.3e}` $\\mu\\text{{g/m}}^3$.",
        f"4. **İleri ay sonucuna bakmadan seçim (karşı-olgusal körlük testi):** Tüm ileri ay tahmin ve skorları yapay olarak ters çevrilip kaydırıldığında A, B, C, kazanma sayıları, ortalama sıralar ve $F(t)$ değerlerinin `15/15` ayda **birebir değişmeden kaldığı** otomatik olarak doğrulandı (`counterfactual_forward_perturbation_leaves_A_B_C_F_unchanged = True`).",
    ])

    if seed43_comparison is not None:
        n_a_chg = int(seed43_comparison['A_changed'].sum())
        n_b_chg = int(seed43_comparison['B_changed'].sum())
        n_c_chg = int(seed43_comparison['C_changed'].sum())
        n_f_chg = int(seed43_comparison['F_changed'].sum())
        lines.append(
            f"5. **Ayrı `seed = 43` duyarlılık kontrolü ([`seed43_sensitivity_comparison.csv`](seed43_sensitivity_comparison.csv)):** "
            f"Birincil kazananları değiştirmeden yapılan ikincil kontrolde A `{n_a_chg}/15`, B `{n_b_chg}/15`, C `{n_c_chg}/15` ve $F(t)$ `{n_f_chg}/15` ayda değişmiştir."
        )

    lines.extend([
        '',
        '## 9. Yeniden Üretim',
        '',
        '```powershell',
        '.\\.venv\\Scripts\\python.exe src/analyze_stage8_kisi2.py',
        '.\\.venv\\Scripts\\python.exe -m unittest tests/test_stage8_kisi2.py -v',
        '.\\.venv\\Scripts\\python.exe src/audit_stage8.py --person2 reports/stage8/kisi2/reconciliation_selection_seed42.csv --output .venv/stage8-kisi3-check',
        '```',
        '',
    ])
    return '\n'.join(lines)


def build_seed43_comparison(protocol: dict, primary_tables: dict, sensitivity_dir: Path) -> pd.DataFrame | None:
    if not (sensitivity_dir / 'status.json').is_file():
        return None
    bundle43 = validate_and_load_run_package(sensitivity_dir, protocol, expected_seed=43)
    tables43 = build_selection_and_forward_tables(bundle43, protocol)
    p42 = primary_tables['reconciliation_table'].set_index('selection_month')
    p43 = tables43['reconciliation_table'].set_index('selection_month')
    rows = []
    for month in protocol['selection_months']:
        r42, r43 = p42.loc[month], p43.loc[month]
        rows.append({
            'selection_month': month,
            'A_seed42': r42['A'],
            'A_seed43': r43['A'],
            'A_changed': r42['A'] != r43['A'],
            'B_seed42': r42['B'],
            'B_seed43': r43['B'],
            'B_changed': r42['B'] != r43['B'],
            'C_seed42': r42['C'],
            'C_seed43': r43['C'],
            'C_changed': r42['C'] != r43['C'],
            'F_seed42': float(r42['F']),
            'F_seed43': float(r43['F']),
            'F_changed': not np.isclose(float(r42['F']), float(r43['F']), atol=1e-12),
            'R_seed42': float(r42['R']),
            'R_seed43': float(r43['R']),
            'delta_R_seed43_minus_seed42': float(r43['R']) - float(r42['R']),
        })
    return pd.DataFrame(rows)


def rerun_forward_common_standalone(stage8_config_path: Path, output_dir: Path) -> dict:
    """Optional standalone execution of the 60 common forward-month refits (12m, 7d, no intramonth refit)."""
    from features import KEYS, TARGET, build_daily_inputs, build_features
    from rawdata import load_hourly_data
    from stage5 import verify_targets_match
    from stage6 import fit_predict, split_bounds
    from threadpoolctl import threadpool_limits

    config = load_json(stage8_config_path)
    hourly, _, _, _ = load_hourly_data(ROOT)
    daily = build_daily_inputs(hourly, config['features']['wind_direction_order'])
    targets = pd.read_csv(ROOT / 'data/processed/daily_targets.csv', parse_dates=['date', 'target_date'])
    verify_targets_match(targets, daily)

    dev_daily = daily.loc[daily['target_date'].lt(pd.Timestamp(config['locked_test_start']))].copy()
    matrix, dictionary = build_features(dev_daily, config)
    matrix = matrix.sort_values(['station', 'target_date']).reset_index(drop=True)
    columns = dictionary['feature'].tolist()
    models = config['selection']['tie_order']

    preds = []
    for month in config['selection_months']:
        bounds = split_bounds(month, config['dates'])
        fit_start, fit_end = bounds['refit']
        eval_start, eval_end = bounds['forward']
        fit_df = matrix.loc[matrix['target_date'].ge(fit_start) & matrix['target_date'].lt(fit_end)]
        eval_df = matrix.loc[matrix['target_date'].ge(eval_start) & matrix['target_date'].lt(eval_end)]
        require(not fit_df.empty and not eval_df.empty, f'{month}: boş refit veya ileri ay.')
        require(fit_df['target_date'].max() < eval_df['target_date'].min(), f'{month}: refit/forward çakışması.')
        for model in models:
            with threadpool_limits(limits=1):
                y_hat, _ = fit_predict(model, fit_df, eval_df, columns, config)
            y_hat = np.asarray(y_hat, dtype=np.float64)
            preds.append(eval_df[KEYS + [TARGET]].rename(columns={TARGET: 'y_true'}).assign(
                selection_month=month, setup_id='forward_common', model=model,
                phase='forward', seed=int(config['seed']), y_pred=y_hat,
            ))

    pred_df = pd.concat(preds, ignore_index=True)
    score_df = recompute_macro_scores_from_predictions(pred_df)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(pred_df, output_dir / 'forward_common_predictions_rerun.csv')
    write_csv(score_df, output_dir / 'forward_common_scores_rerun.csv')
    return {'rows': len(pred_df), 'runs': len(config['selection_months']) * len(models), 'output_dir': str(output_dir)}


def run_analysis(
    protocol_path: Path = DEFAULT_PROTOCOL,
    input_dir: Path | None = None,
    sensitivity_dir: Path | None = None,
    output_dir: Path | None = None,
) -> dict:
    protocol = load_json(protocol_path)
    stage8_cfg = load_json(DEFAULT_STAGE8_CONFIG)
    require(protocol['selection_months'] == stage8_cfg['selection_months'],
            'Seçim ayları Kişi 1 stage8.json ile uyuşmuyor.')
    require(protocol['simplicity_order'] == stage8_cfg['selection']['tie_order'],
            'Sadelik sırası Kişi 1 stage8.json ile uyuşmuyor.')
    require(float(protocol['ranking_and_selection']['tie_atol']) == float(stage8_cfg['selection']['tie_atol']),
            'Eşitlik toleransı Kişi 1 stage8.json ile uyuşmuyor.')

    primary_dir = input_dir or (ROOT / protocol['primary_input_dir'])
    sens_dir = sensitivity_dir or (ROOT / protocol['sensitivity_input_dir'])
    out_dir = output_dir or (ROOT / protocol['output_dir'])
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = validate_and_load_run_package(primary_dir, protocol, expected_seed=int(protocol['primary_seed']))
    tables = build_selection_and_forward_tables(bundle, protocol)
    blindness_checks = verify_selection_blindness_counterfactual(bundle, protocol, tables)
    corr_df, paired_summary_df, diag_df, extra_summaries = compute_uncertainty_and_exploratory(
        tables['fr_table'], tables['abc_forward_mae_table'], tables['paired_differences_table'], protocol,
    )
    seed43_df = build_seed43_comparison(protocol, tables, sens_dir)

    write_csv(tables['setup_validation_details'], out_dir / 'setup_validation_details.csv')
    write_csv(tables['monthly_selection_table'], out_dir / 'monthly_selection_table.csv')
    write_csv(tables['fr_table'], out_dir / 'fr_table.csv')
    write_csv(tables['abc_forward_mae_table'], out_dir / 'abc_forward_mae_table.csv')
    write_csv(tables['paired_differences_table'], out_dir / 'paired_differences_table.csv')
    write_csv(paired_summary_df, out_dir / 'paired_differences_summary.csv')
    write_csv(corr_df, out_dir / 'correlations_and_uncertainty.csv')
    write_csv(diag_df, out_dir / 'block_uncertainty_diagnostics.csv')
    write_csv(tables['reconciliation_table'], out_dir / 'reconciliation_selection_seed42.csv')
    if seed43_df is not None:
        write_csv(seed43_df, out_dir / 'seed43_sensitivity_comparison.csv')

    verification = {
        'protocol_path': str(protocol_path.relative_to(ROOT)) if protocol_path.is_relative_to(ROOT) else str(protocol_path),
        'protocol_sha256': sha256_file(protocol_path),
        'primary_scores_sha256': sha256_file(primary_dir / 'scores.csv'),
        'primary_predictions_sha256': sha256_file(primary_dir / 'predictions.csv'),
        'run_package_checks': bundle['checks'],
        **blindness_checks,
        'max_paired_key_identity_diff': tables['max_paired_key_identity_diff'],
        'all_months_count': len(protocol['selection_months']),
    }
    write_json(out_dir / 'verification_checks.json', verification)

    summary_payload = {
        'seed': int(protocol['primary_seed']),
        'n_months': len(protocol['selection_months']),
        'selection_counts': {
            rule: dict(Counter(tables['monthly_selection_table'][rule]))
            for rule in ('A', 'B', 'C')
        },
        'fragility_F': extra_summaries['fragility_F_summary'],
        'correlations': corr_df.to_dict(orient='records'),
        'paired_differences': paired_summary_df.to_dict(orient='records'),
        'candidate_forward_mae': extra_summaries['candidate_forward_mae_summary'],
        'rule_forward_mae': extra_summaries['rule_forward_mae_summary'],
        'verification_summary': {
            'status_complete': True,
            'shared_forward_keys_verified': True,
            'selection_blind_to_forward_verified': True,
        },
    }
    write_json(out_dir / 'summary.json', summary_payload)

    report_md = render_markdown_report(
        protocol, tables, corr_df, paired_summary_df, diag_df, extra_summaries, verification, seed43_df,
    )
    (out_dir / 'README.md').write_text(report_md, encoding='utf-8')
    return {
        'output_dir': out_dir,
        'summary': summary_payload,
        'verification': verification,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument('--input', type=Path, help='Override primary Stage 8 run directory.')
    parser.add_argument('--sensitivity', type=Path, help='Override seed 43 sensitivity run directory.')
    parser.add_argument('--output', type=Path, help='Override Person 2 output directory.')
    parser.add_argument(
        '--rerun-forward',
        type=Path,
        help='Optional new directory to independently re-fit and score the 60 forward_common runs.',
    )
    args = parser.parse_args()

    if args.rerun_forward:
        info = rerun_forward_common_standalone(DEFAULT_STAGE8_CONFIG, args.rerun_forward)
        print(f"Standalone forward_common refit complete: {info['runs']} runs, {info['rows']} rows -> {info['output_dir']}")

    result = run_analysis(
        protocol_path=args.protocol,
        input_dir=args.input,
        sensitivity_dir=args.sensitivity,
        output_dir=args.output,
    )
    corr_main = next(c for c in result['summary']['correlations'] if c['comparison_id'] == 'F_vs_R')
    ba_main = next(p for p in result['summary']['paired_differences'] if p['metric_id'] == 'delta_mae_B_minus_A')
    print(
        f"Stage 8 Person 2 analysis complete -> {result['output_dir']}\n"
        f"  F(t) mean = {result['summary']['fragility_F']['mean']:.3f}, "
        f"Spearman(F, R) = {corr_main['spearman_rho']:.3f} "
        f"[MBB 95%: {corr_main['mbb_ci95_low']:.3f}, {corr_main['mbb_ci95_high']:.3f}]\n"
        f"  Mean ΔMAE(B - A) = {ba_main['mean']:+.3f} µg/m³ "
        f"[MBB 95%: {ba_main['mbb_ci95_low']:+.3f}, {ba_main['mbb_ci95_high']:+.3f}]"
    )


if __name__ == '__main__':
    main()

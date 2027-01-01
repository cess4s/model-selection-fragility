"""Step B6: Publication-ready visualizations synthesizing findings across Steps B1-B5."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

# Avoid noisy non-writable ~/.matplotlib permission errors on Windows sandboxes.
if 'MPLCONFIGDIR' not in os.environ:
    home_mpl = Path.home() / '.matplotlib'
    writable = False
    try:
        home_mpl.mkdir(parents=True, exist_ok=True)
        probe = home_mpl / '.write_probe'
        probe.write_text('ok', encoding='utf-8')
        probe.unlink()
        writable = True
    except OSError:
        writable = False
    if not writable:
        fallback_mpl = Path(tempfile.gettempdir()) / 'msf_mplconfig'
        fallback_mpl.mkdir(parents=True, exist_ok=True)
        os.environ['MPLCONFIGDIR'] = str(fallback_mpl)

import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / 'reports' / 'b6_figures'

MODELS = ['Persistence', 'Ridge', 'Random Forest', 'XGBoost']
MODEL_SHORT = {
    'Persistence': 'Pers',
    'Ridge': 'Ridge',
    'Random Forest': 'RF',
    'XGBoost': 'XGB',
}
MODEL_TINY = {
    'Persistence': 'P',
    'Ridge': 'Ri',
    'Random Forest': 'RF',
    'XGBoost': 'XG',
}
MODEL_COLORS = {
    'Persistence': '#6B7280',
    'Ridge': '#D55E00',
    'Random Forest': '#0072B2',
    'XGBoost': '#009E73',
}
RULE_COLORS = {
    'Rule A': '#1E3A8A',
    'Rule B': '#CC79A7',
    'Rule C': '#0F766E',
}


def apply_publication_style() -> None:
    """Configure clean, colorblind-safe publication matplotlib defaults."""
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 9.5,
        'axes.titlesize': 11,
        'axes.titleweight': 'bold',
        'axes.labelsize': 9.5,
        'xtick.labelsize': 8.5,
        'ytick.labelsize': 8.5,
        'legend.fontsize': 8.5,
        'figure.titlesize': 13.5,
        'figure.titleweight': 'bold',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.alpha': 0.25,
        'grid.linestyle': '--',
        'savefig.dpi': 300,
    })


def load_b1_to_b5_inputs(root: Path = ROOT) -> dict:
    """Load all verified Step B1-B5 tables needed for plotting."""
    s8_k2 = root / 'reports' / 'stage8' / 'kisi2'
    lt_an = root / 'reports' / 'locked_test' / 'analysis'
    b2 = root / 'reports' / 'b2_rmse_analysis'
    b3 = root / 'reports' / 'b3_failure_diagnosis'
    b4 = root / 'reports' / 'b4_ridge_and_refit'
    b5 = root / 'reports' / 'b5_multiseed_rf'

    return {
        'dev_sel': pd.read_csv(s8_k2 / 'monthly_selection_table.csv'),
        'locked_sel': pd.read_csv(lt_an / 'monthly_selection_table.csv'),
        'dev_fr': pd.read_csv(s8_k2 / 'fr_table.csv'),
        'locked_fr': pd.read_csv(lt_an / 'fr_table.csv'),
        'dev_abc': pd.read_csv(s8_k2 / 'abc_forward_mae_table.csv'),
        'locked_abc': pd.read_csv(lt_an / 'abc_forward_mae_table.csv'),
        'b2_rules': pd.read_csv(b2 / 'cross_metric_rules_comparison.csv'),
        'b2_dev_sel': pd.read_csv(b2 / 'dev_15m_rmse_selection.csv'),
        'b2_locked_sel': pd.read_csv(b2 / 'locked_6m_rmse_selection.csv'),
        'b2_tail': pd.read_csv(b2 / 'tail_error_decomposition.csv'),
        'b2_json': json.loads((b2 / 'summary.json').read_text(encoding='utf-8')),
        'b3_monthly': pd.read_csv(b3 / 'h1_failure_monthly_diagnostics.csv'),
        'b3_corr': pd.read_csv(b3 / 'h1_predictor_correlations.csv'),
        'b3_stations': pd.read_csv(b3 / 'station_level_forward_breakdown.csv'),
        'b3_events': pd.read_csv(b3 / 'high_event_verification_overall.csv'),
        'b4_ridge_path': pd.read_csv(b4 / 'committed_ridge_pathology_by_setup.csv'),
        'b4_ridge_var': pd.read_csv(b4 / 'ridge_variant_comparison.csv'),
        'b4_refit': pd.read_csv(b4 / 'forward_refit_ablation_summary.csv'),
        'b5_var': pd.read_csv(b5 / 'mae_variance_decomposition.csv'),
        'b5_stab': pd.read_csv(b5 / 'monthly_selection_stability.csv'),
        'b5_seed_sum': pd.read_csv(b5 / 'seed_summary_comparison.csv'),
        'b5_scores': pd.read_csv(b5 / 'rf_multiseed_scores.csv'),
        'b5_ens': pd.read_csv(b5 / 'rf_10seed_ensemble_scores.csv'),
        'b5_json': json.loads((b5 / 'summary.json').read_text(encoding='utf-8')),
    }


def _short_month_labels(months: list[str]) -> list[str]:
    return [m[2:] for m in months]


def _save_fig(fig: plt.Figure, out_path: Path) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0.16)
    plt.close(fig)
    sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return {'file': out_path.name, 'bytes': out_path.stat().st_size, 'sha256': sha256}


def plot_fig01_selection_timeline(data: dict, out_dir: Path) -> dict:
    """Fig 1: 21-month setup winner map, F(t) & R(t) timeline, and B1 dev vs locked reversal."""
    sel = pd.concat(
        [data['dev_sel'].assign(period='dev_15m'), data['locked_sel'].assign(period='locked_6m')],
        ignore_index=True,
    )
    fr = pd.concat(
        [data['dev_fr'].assign(period='dev_15m'), data['locked_fr'].assign(period='locked_6m')],
        ignore_index=True,
    )
    months = sel['selection_month'].tolist()
    short_m = _short_month_labels(months)
    n_m = len(months)
    split_x = len(data['dev_sel']) - 0.5  # boundary between 2016-08 and 2016-09

    row_specs = [
        ('winner_base', 'base (Rule A)'),
        ('winner_train18', 'train18'),
        ('winner_train24', 'train24'),
        ('winner_val1', 'val1'),
        ('winner_val2', 'val2'),
        ('winner_hist14', 'hist14'),
        ('winner_hist28', 'hist28'),
        ('B', 'Rule B (votes)'),
        ('C', 'Rule C (rank)'),
        ('retrospective_best_model', 'Fwd Oracle'),
    ]
    merged = sel.merge(fr[['selection_month', 'retrospective_best_model', 'F', 'R']], on='selection_month', suffixes=('', '_fr'))
    model_to_idx = {m: i for i, m in enumerate(MODELS)}
    mat = np.zeros((len(row_specs), n_m), dtype=int)
    for r_i, (col, _) in enumerate(row_specs):
        mat[r_i, :] = [model_to_idx[val] for val in merged[col]]

    fig = plt.figure(figsize=(16.0, 10.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.18, 1.0], hspace=0.40, wspace=0.38)
    ax_map = fig.add_subplot(gs[0, :])
    ax_fr = fig.add_subplot(gs[1, 0])
    ax_bar = fig.add_subplot(gs[1, 1])

    cmap = ListedColormap([MODEL_COLORS[m] for m in MODELS])
    ax_map.imshow(mat, aspect='auto', cmap=cmap, vmin=0, vmax=len(MODELS) - 1, alpha=0.90)
    ax_map.grid(False)
    for x in np.arange(-0.5, n_m, 1.0):
        ax_map.axvline(x, color='white', linewidth=1.0)
    for y in np.arange(-0.5, len(row_specs), 1.0):
        ax_map.axhline(y, color='white', linewidth=1.0)
    ax_map.axhline(6.5, color='#111827', linewidth=2.0)
    ax_map.axvline(split_x, color='#111827', linewidth=2.4, linestyle='--')

    for r_i, (col, _) in enumerate(row_specs):
        for c_i in range(n_m):
            lbl = MODEL_TINY[merged.iloc[c_i][col]]
            ax_map.text(c_i, r_i, lbl, ha='center', va='center', color='white', fontsize=8.0, fontweight='bold')

    ax_map.set_xticks(range(n_m))
    ax_map.set_xticklabels(short_m, rotation=35, ha='right')
    ax_map.set_yticks(range(len(row_specs)))
    ax_map.set_yticklabels([lbl for _, lbl in row_specs])
    ax_map.set_title('A. Winning Candidate Across 7 Setups, Consensus Rules, and Forward Oracle (seed=42)', loc='left', pad=30)
    ax_map.text(7.0, -0.78, 'Development Window (dev_15m: 2015-06 .. 2016-08)', ha='center', va='bottom', fontsize=9, fontweight='bold', color='#1F2937')
    ax_map.text(17.5, -0.78, 'Locked Test (locked_6m)', ha='center', va='bottom', fontsize=9, fontweight='bold', color='#9A3412')

    legend_handles = [Patch(facecolor=MODEL_COLORS[m], label=m) for m in MODELS]
    ax_map.legend(handles=legend_handles, loc='lower right', bbox_to_anchor=(1.0, 1.09), ncol=4, frameon=False)

    # Panel B: F(t) and R(t) time series
    x = np.arange(n_m)
    ax_fr.axvspan(split_x, n_m - 0.4, color='#FFF7ED', zorder=0)
    ax_fr.axvline(split_x, color='#9A3412', linestyle='--', linewidth=1.3, zorder=1)
    ax_fr.bar(x, merged['F'], width=0.58, color='#60A5FA', alpha=0.58, edgecolor='#2563EB', linewidth=0.7, label='Fragility F(t)', zorder=2)
    ax_fr.set_ylabel('Selection Fragility F(t) [fraction flipped / 6]', color='#1D4ED8')
    ax_fr.set_ylim(0, 1.08)
    ax_fr.set_xticks(x)
    ax_fr.set_xticklabels(short_m, rotation=45, ha='right')
    ax_fr.set_title('B. Monthly Fragility F(t) vs. Realized Forward Loss R(t)', loc='left')

    ax_r = ax_fr.twinx()
    ax_r.spines['top'].set_visible(False)
    ax_r.grid(False)
    ax_r.plot(x, merged['R'], color='#B91C1C', marker='o', markersize=5.2, linewidth=2.0, label='Forward Regret R(t)', zorder=4)
    ax_r.set_ylabel('Forward Loss R(t) [µg/m³]', color='#B91C1C')
    ax_r.set_ylim(-0.3, 10.6)

    callout_specs = [
        (4, (-34, 12), '2015-10\nF=0.17, R=6.75'),
        (6, (4, 13), '2015-12\nF=0.00, R=8.58'),
        (7, (38, 6), '2016-01\nF=0.67, R=7.11'),
        (16, (-14, 18), '2016-10\nF=0.67, R=2.50'),
    ]
    for idx_pt, offset, txt in callout_specs:
        ax_r.annotate(
            txt,
            xy=(idx_pt, merged.iloc[idx_pt]['R']),
            xytext=offset,
            textcoords='offset points',
            ha='center',
            fontsize=7.4,
            bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='#DC2626', alpha=0.92),
            arrowprops=dict(arrowstyle='->', color='#991B1B', lw=0.8),
        )
    ax_fr.text(17.5, 1.00, 'locked_6m\n(B1 freeze)', ha='center', va='top', fontsize=8, color='#9A3412', fontweight='bold')

    # Panel C: dev_15m vs locked_6m forward MAE reversal
    b2 = data['b2_rules']
    strat_order = [
        ('Retrospective Oracle', 'Fwd Oracle'),
        ('Rule A (MAE-selected)', 'Rule A (MAE)'),
        ('Rule C (MAE-selected)', 'Rule C (MAE)'),
        ('Rule B (MAE-selected)', 'Rule B (MAE)'),
        ('Fixed XGBoost', 'Fixed XGBoost'),
        ('Fixed Random Forest', 'Fixed RF'),
        ('Fixed Persistence', 'Fixed Pers.'),
        ('Fixed Ridge', 'Fixed Ridge'),
    ]
    y_pos = np.arange(len(strat_order))
    h = 0.36
    dev_vals = [float(b2.loc[(b2['period'] == 'dev_15m') & (b2['strategy'] == k), 'mean_forward_mae'].iloc[0]) for k, _ in strat_order]
    lock_vals = [float(b2.loc[(b2['period'] == 'locked_6m') & (b2['strategy'] == k), 'mean_forward_mae'].iloc[0]) for k, _ in strat_order]

    ax_bar.barh(y_pos - h / 2, dev_vals, height=h, color='#2563EB', alpha=0.85, label='dev_15m (15m)')
    ax_bar.barh(y_pos + h / 2, lock_vals, height=h, color='#D97706', alpha=0.88, label='locked_6m (6m)')
    for yp, dv, lv in zip(y_pos, dev_vals, lock_vals):
        ax_bar.text(dv + 0.4, yp - h / 2, f'{dv:.2f}', va='center', fontsize=7.6, color='#1E3A8A')
        ax_bar.text(lv + 0.4, yp + h / 2, f'{lv:.2f}', va='center', fontsize=7.6, color='#9A3412')

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([lbl for _, lbl in strat_order])
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0, 62.5)
    ax_bar.set_xlabel('Mean Monthly Forward Macro MAE [µg/m³]')
    ax_bar.set_title('C. Stage 8 Dev vs. Step B1 Locked Test Forward MAE Reversal', loc='left', pad=22)
    ax_bar.legend(loc='lower left', bbox_to_anchor=(0.0, 1.01), ncol=2, frameon=False, fontsize=8.2)

    fig.suptitle('Figure 1 · 21-Month Selection Fragility Map, Forward Loss Timeline, and Locked Test Generalization (Stage 8 + Step B1)', y=1.01)
    return _save_fig(fig, out_dir / 'fig01_selection_fragility_timeline.png')


def plot_fig02_mae_vs_rmse_reversal(data: dict, out_dir: Path) -> dict:
    """Fig 2: Step B2 MAE vs RMSE selection flips, strategy trade-offs, and tail error decomposition."""
    b2_sel = pd.concat([data['b2_dev_sel'], data['b2_locked_sel']], ignore_index=True)
    b2_rules = data['b2_rules']
    b2_tail = data['b2_tail']

    fig = plt.figure(figsize=(15.5, 9.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.40, wspace=0.28)
    ax_f = fig.add_subplot(gs[0, 0])
    gs_pareto = gs[0, 1].subgridspec(1, 2, wspace=0.28)
    ax_p_dev = fig.add_subplot(gs_pareto[0, 0])
    ax_p_lock = fig.add_subplot(gs_pareto[0, 1])
    ax_tail = fig.add_subplot(gs[1, 0])
    ax_share = fig.add_subplot(gs[1, 1])

    # Panel A: F_mae vs F_rmse and Rule A cross-metric flips
    months = b2_sel['selection_month'].tolist()
    short_m = _short_month_labels(months)
    x = np.arange(len(months))
    w = 0.38
    split_x = 14.5
    ax_f.axvspan(split_x, len(months) - 0.35, color='#FFF7ED', zorder=0)
    ax_f.axvline(split_x, color='#9A3412', linestyle='--', linewidth=1.2)
    ax_f.bar(x - w / 2, b2_sel['F_mae'], width=w, color='#2563EB', alpha=0.85, label='$F_{\\mathrm{MAE}}(t)$')
    ax_f.bar(x + w / 2, b2_sel['F_rmse'], width=w, color='#DC2626', alpha=0.82, label='$F_{\\mathrm{RMSE}}(t)$')

    flips = b2_sel['A_differs_across_metrics'].astype(bool)
    n_rule_a_flips = int(flips.sum())
    n_total_months = len(flips)
    b2_dis = data['b2_json']['disagreement_counts']
    dev_f = int(b2_dis['dev_15m']['validation_winner_differs'])
    dev_n = int(b2_dis['dev_15m']['validation_total'])
    lock_f = int(b2_dis['locked_6m']['validation_winner_differs'])
    lock_n = int(b2_dis['locked_6m']['validation_total'])
    ax_f.scatter(x[flips], np.full(n_rule_a_flips, 1.07), marker='v', color='#7C2D12', s=38, label=f'Rule A flips MAE vs. RMSE ({n_rule_a_flips}/{n_total_months}m)')
    ax_f.text(10.0, 1.15, f'Setup flips: {dev_f}/{dev_n} dev ({100.0 * dev_f / dev_n:.1f}%), {lock_f}/{lock_n} locked ({100.0 * lock_f / lock_n:.1f}%)', ha='center', fontsize=8.0, fontweight='bold', color='#7C2D12', bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='#FDBA74', alpha=0.92))
    ax_f.set_ylim(0, 1.25)
    ax_f.set_xticks(x)
    ax_f.set_xticklabels(short_m, rotation=45, ha='right')
    ax_f.set_ylabel('Fragility F(t)')
    ax_f.set_title('A. Metric-Induced Fragility Increase ($F_{\\mathrm{MAE}}$ vs. $F_{\\mathrm{RMSE}}$)', loc='left', pad=22)
    ax_f.legend(loc='lower left', bbox_to_anchor=(0.0, 1.01), ncol=3, fontsize=7.6, frameon=False)

    # Panel B: Two-period Pareto trade-off (Forward MAE vs Forward RMSE)
    points_cfg = [
        ('Fixed Persistence', 'Pers', MODEL_COLORS['Persistence'], 'o', 58),
        ('Fixed Ridge', 'Ridge', MODEL_COLORS['Ridge'], 'o', 58),
        ('Fixed Random Forest', 'RF', MODEL_COLORS['Random Forest'], 'o', 58),
        ('Fixed XGBoost', 'XGB', MODEL_COLORS['XGBoost'], 'o', 58),
        ('Rule A (MAE-selected)', 'A-MAE', '#1E3A8A', 's', 52),
        ('Rule A (RMSE-selected)', 'A-RMSE', '#B91C1C', '^', 62),
        ('Rule B (MAE-selected)', 'B-MAE', '#CC79A7', 'D', 44),
        ('Rule B (RMSE-selected)', 'B-RMSE', '#9D174D', 'v', 52),
        ('Retrospective Oracle', 'Oracle', '#111827', '*', 105),
    ]
    dev_offsets = {
        'Pers': (5, 3), 'Ridge': (-8, -12), 'RF': (-18, 4), 'XGB': (5, 2),
        'A-MAE': (-22, -10), 'A-RMSE': (6, -6), 'B-MAE': (6, 3), 'B-RMSE': (6, 3), 'Oracle': (5, -4),
    }
    lock_offsets = {
        'Pers': (-30, -9), 'Ridge': (-30, 8), 'RF': (-28, -5), 'XGB': (16, 4),
        'A-MAE': (-40, 10), 'A-RMSE': (-46, -2), 'B-MAE': (16, -6), 'B-RMSE': (10, -7), 'Oracle': (8, -10),
    }
    for ax_p, per, title_p, offs in [
        (ax_p_dev, 'dev_15m', 'B1. dev_15m Pareto Plane', dev_offsets),
        (ax_p_lock, 'locked_6m', 'B2. locked_6m Pareto Plane', lock_offsets),
    ]:
        sub = b2_rules.loc[b2_rules['period'] == per].set_index('strategy')
        for strat, lbl, col, mk, sz in points_cfg:
            xv = float(sub.loc[strat, 'mean_forward_mae'])
            yv = float(sub.loc[strat, 'mean_forward_rmse'])
            ax_p.scatter(xv, yv, color=col, marker=mk, s=sz, zorder=4, edgecolors='white', linewidths=0.6)
            dx, dy = offs[lbl]
            need_arrow = per == 'locked_6m' and lbl in {'A-MAE', 'A-RMSE', 'B-MAE', 'B-RMSE', 'RF', 'XGB'}
            ap = dict(arrowstyle='-', color=col, lw=0.6, alpha=0.7) if need_arrow else None
            ax_p.annotate(lbl, xy=(xv, yv), xytext=(dx, dy), textcoords='offset points', fontsize=7.0, color=col, fontweight='bold', arrowprops=ap)
        # Arrow A-MAE -> A-RMSE
        ax_p.annotate(
            '',
            xy=(float(sub.loc['Rule A (RMSE-selected)', 'mean_forward_mae']), float(sub.loc['Rule A (RMSE-selected)', 'mean_forward_rmse'])),
            xytext=(float(sub.loc['Rule A (MAE-selected)', 'mean_forward_mae']), float(sub.loc['Rule A (MAE-selected)', 'mean_forward_rmse'])),
            arrowprops=dict(arrowstyle='->', color='#6B7280', lw=1.2, ls='--'),
        )
        ax_p.set_xlabel('Forward MAE [µg/m³]')
        ax_p.set_title(title_p, loc='left', fontsize=10)
    ax_p_dev.set_ylabel('Forward RMSE [µg/m³]')
    ax_p_dev.set_xlim(34.8, 43.3)
    ax_p_dev.set_ylim(46.8, 55.2)
    ax_p_lock.set_xlim(46.2, 56.8)
    ax_p_lock.set_ylim(62.4, 76.8)

    # Panel C: Pooled Tail Error Quantiles (Median, p90, p95) in dev_15m vs locked_6m
    t_all = b2_tail.loc[b2_tail['regime'] == 'all_forward'].copy()
    x_m = np.arange(len(MODELS))
    w_q = 0.25
    dev_sub = t_all.loc[t_all['period'] == 'dev_15m'].set_index('model').loc[MODELS]
    lock_sub = t_all.loc[t_all['period'] == 'locked_6m'].set_index('model').loc[MODELS]
    ax_tail.bar(x_m - w_q, dev_sub['median_abs_error'], width=w_q, color='#93C5FD', edgecolor='#1D4ED8', label='dev_15m Median |e|')
    ax_tail.bar(x_m, dev_sub['p95_abs_error'], width=w_q, color='#2563EB', label='dev_15m p95 |e|')
    ax_tail.bar(x_m + w_q, lock_sub['p95_abs_error'], width=w_q, color='#D97706', label='locked_6m p95 |e|')
    for i, m in enumerate(MODELS):
        ax_tail.text(i - w_q, dev_sub.loc[m, 'median_abs_error'] + 3, f"{dev_sub.loc[m, 'median_abs_error']:.1f}", ha='center', fontsize=7.4)
        ax_tail.text(i, dev_sub.loc[m, 'p95_abs_error'] + 3, f"{dev_sub.loc[m, 'p95_abs_error']:.0f}", ha='center', fontsize=7.5, fontweight='bold', color='#1E3A8A')
        ax_tail.text(i + w_q, lock_sub.loc[m, 'p95_abs_error'] + 3, f"{lock_sub.loc[m, 'p95_abs_error']:.0f}", ha='center', fontsize=7.5, fontweight='bold', color='#9A3412')
    ax_tail.set_xticks(x_m)
    ax_tail.set_xticklabels(MODELS)
    ax_tail.set_ylim(0, 215)
    ax_tail.set_ylabel('Absolute Error Magnitude [µg/m³]')
    ax_tail.set_title('C. Median vs. 95th-Pct Tail Error (All Rows)', loc='left')
    ax_tail.legend(loc='upper right', frameon=True, facecolor='white', fontsize=8.0)

    # Panel D: Top-5% concentration (Share of Sum |e| vs Sum e^2) & RMSE/MAE ratio
    y_pos = np.arange(len(MODELS))
    h_d = 0.25
    ax_share.barh(y_pos - h_d, dev_sub['top5pct_share_of_abs_error'] * 100, height=h_d, color='#60A5FA', label='dev_15m Top-5% share of Sum |e|')
    ax_share.barh(y_pos, dev_sub['top5pct_share_of_sq_error'] * 100, height=h_d, color='#1D4ED8', label='dev_15m Top-5% share of Sum e²')
    ax_share.barh(y_pos + h_d, lock_sub['top5pct_share_of_sq_error'] * 100, height=h_d, color='#D97706', label='locked_6m Top-5% share of Sum e²')
    for i, m in enumerate(MODELS):
        v1 = dev_sub.loc[m, 'top5pct_share_of_abs_error'] * 100
        v2 = dev_sub.loc[m, 'top5pct_share_of_sq_error'] * 100
        v3 = lock_sub.loc[m, 'top5pct_share_of_sq_error'] * 100
        ax_share.text(v1 + 0.8, i - h_d, f'{v1:.1f}%', va='center', fontsize=7.3)
        ax_share.text(v2 + 0.8, i, f'{v2:.1f}%', va='center', fontsize=7.4, fontweight='bold', color='#1E3A8A')
        ax_share.text(v3 + 0.8, i + h_d, f'{v3:.1f}%', va='center', fontsize=7.4, fontweight='bold', color='#9A3412')
    ax_share.set_yticks(y_pos)
    ax_share.set_yticklabels(MODELS)
    ax_share.invert_yaxis()
    ax_share.set_xlim(0, 74)
    ax_share.set_ylim(3.8, -1.15)
    ax_share.set_xlabel('Share of Pooled Error Total Contributed by Worst 5% of Days [%]')
    ax_share.set_title('D. Extreme-Tail Leverage Driving RMSE vs. MAE Divergence', loc='left')
    ax_share.legend(loc='upper right', frameon=True, facecolor='white', fontsize=7.6)

    fig.suptitle('Figure 2 · Step B2 MAE–RMSE Metric Reversal, Pareto Trade-offs, and Extreme-Tail Error Concentration', y=1.01)
    return _save_fig(fig, out_dir / 'fig02_mae_vs_rmse_reversal.png')


def plot_fig03_h1_failure_and_extremes(data: dict, out_dir: Path) -> dict:
    """Fig 3: Step B3 H1 failure quadrants, regime-shift predictors, station edge, and high-event skill."""
    m_df = data['b3_monthly']
    c_df = data['b3_corr']
    s_df = data['b3_stations']
    ev_df = data['b3_events']

    fig = plt.figure(figsize=(16.0, 10.0))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.38)
    ax_q = fig.add_subplot(gs[0, 0])
    ax_c = fig.add_subplot(gs[0, 1])
    ax_st = fig.add_subplot(gs[1, 0])
    ax_ev = fig.add_subplot(gs[1, 1])

    # Panel A: Diagnostic quadrants F(t) vs R(t)
    ax_q.axvline(0.42, color='#6B7280', linestyle='--', linewidth=1.1)
    ax_q.axhline(2.00, color='#6B7280', linestyle='--', linewidth=1.1)
    ax_q.axvspan(0.42, 0.92, ymin=0.18, ymax=1.0, color='#FEF2F2', alpha=0.45, zorder=0)
    ax_q.axvspan(-0.04, 0.42, ymin=0.18, ymax=1.0, color='#FFFBEB', alpha=0.55, zorder=0)

    for per, mk, lbl in [('dev_15m', 'o', 'dev_15m (n=15, ρS = -0.263)'), ('locked_6m', 'D', 'locked_6m (n=6, ρS = +0.172)')]:
        sub = m_df.loc[m_df['period'] == per]
        for row in sub.itertuples(index=False):
            col = MODEL_COLORS[row.A]
            ax_q.scatter(row.F_mae, row.R_mae, color=col, marker=mk, s=72, edgecolors='#111827', linewidths=0.7, zorder=4)

    handles_q = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#374151', markersize=7, label='dev (ρS=-0.26)'),
        plt.Line2D([0], [0], marker='D', color='w', markerfacecolor='#374151', markersize=6.5, label='locked (ρS=+0.17)'),
    ] + [Patch(facecolor=MODEL_COLORS[m], label=f'A={MODEL_SHORT[m]}') for m in MODELS]
    ax_q.legend(handles=handles_q, loc='upper right', fontsize=7.2, ncol=2, frameon=True, facecolor='white')

    label_offsets = {
        '2015-12': (6, 4),
        '2016-01': (-24, 7),
        '2015-10': (6, -3),
        '2016-05': (6, 4),
        '2016-04': (6, -4),
        '2016-03': (6, 3),
        '2017-01': (-28, 7),
        '2016-10': (7, 4),
        '2015-07': (-26, 4),
        '2016-06': (-24, -10),
        '2016-08': (-22, 6),
    }
    for row in m_df.itertuples(index=False):
        if row.selection_month in label_offsets:
            dx, dy = label_offsets[row.selection_month]
            ax_q.annotate(row.selection_month[2:], xy=(row.F_mae, row.R_mae), xytext=(dx, dy), textcoords='offset points', fontsize=7.4)

    ax_q.text(0.01, 9.5, 'Unanimous Miss\n(low F, high R)', fontsize=7.8, fontweight='bold', color='#92400E')
    ax_q.text(0.45, 5.2, 'High F, High R', fontsize=7.8, fontweight='bold', color='#991B1B')
    ax_q.text(0.71, 1.35, 'Benign Flips\n(high F, low R)', fontsize=7.6, fontweight='bold', color='#065F46')
    ax_q.set_xlim(-0.04, 0.90)
    ax_q.set_ylim(-0.4, 10.6)
    ax_q.set_xlabel('Selection Fragility $F_{\\mathrm{MAE}}(t)$')
    ax_q.set_ylabel('Realized Forward Regret $R_{\\mathrm{MAE}}(t)$ [µg/m³]')
    ax_q.set_title('A. Why H1 Fails: Diagnostic F–R Quadrants (combined ρS = -0.209)', loc='left')

    # Panel B: Predictor correlations with R(t) in dev_15m
    pred_order = [
        ('abs_val1_to_fwd_pers_jump_shift', '|val1 -> fwd Pers MAE shift|'),
        ('abs_val_to_fwd_std_shift', '|val -> fwd y std shift|'),
        ('fwd_pers_mae', 'Forward Persistence MAE'),
        ('fwd_y_std', 'Forward Target Std Dev'),
        ('fwd_y_mean', 'Forward Target Mean'),
        ('abs_val_to_fwd_pers_jump_shift', '|val -> fwd Pers MAE shift|'),
        ('base_val_top2_gap', 'Base Validation Top-2 Gap'),
        ('F_mae', 'Fragility F_MAE (H1 predictor)'),
    ]
    sub_c = c_df.loc[c_df['period'] == 'dev_15m'].set_index('predictor')
    y_c = np.arange(len(pred_order))
    sp_vals = [float(sub_c.loc[k, 'spearman_with_R_mae']) for k, _ in pred_order]
    pe_vals = [float(sub_c.loc[k, 'pearson_with_R_mae']) for k, _ in pred_order]
    h_c = 0.36
    ax_c.axvline(0, color='#111827', linewidth=0.9)
    ax_c.barh(y_c - h_c / 2, sp_vals, height=h_c, color=['#DC2626' if k == 'F_mae' else '#2563EB' for k, _ in pred_order], alpha=0.88, label='Spearman ρS with R(t)')
    ax_c.barh(y_c + h_c / 2, pe_vals, height=h_c, color=['#FCA5A5' if k == 'F_mae' else '#93C5FD' for k, _ in pred_order], label='Pearson r with R(t)')
    for yp, sv, pv in zip(y_c, sp_vals, pe_vals):
        off_s = 0.02 if sv >= 0 else -0.02
        ha_s = 'left' if sv >= 0 else 'right'
        ax_c.text(sv + off_s, yp - h_c / 2, f'{sv:+.2f}', va='center', ha=ha_s, fontsize=7.4, fontweight='bold')
        off_p = 0.02 if pv >= 0 else -0.02
        ha_p = 'left' if pv >= 0 else 'right'
        ax_c.text(pv + off_p, yp + h_c / 2, f'{pv:+.2f}', va='center', ha=ha_p, fontsize=7.3)
    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels([lbl for _, lbl in pred_order])
    ax_c.invert_yaxis()
    ax_c.set_xlim(-0.45, 0.96)
    ax_c.set_xlabel('Correlation with Realized Forward Regret R(t) [dev_15m, n=15]')
    ax_c.set_title('B. Regime-Shift Volatility Predicts Regret Far Better Than F(t)', loc='left')
    ax_c.legend(loc='lower right', fontsize=8.0, frameon=True, facecolor='white')

    # Panel C: Station-level Pers MAE minus best ML MAE across 12 stations
    dev_st = s_df.loc[s_df['period'] == 'dev_15m'].sort_values('station').set_index('station')
    lock_st = s_df.loc[s_df['period'] == 'locked_6m'].set_index('station').loc[dev_st.index]
    stations = dev_st.index.tolist()
    y_st = np.arange(len(stations))
    ax_st.axvline(0, color='#111827', linewidth=1.0)
    ax_st.barh(y_st - 0.18, dev_st['pers_minus_best_ml_mae'], height=0.35, color='#2563EB', alpha=0.85, label='dev_15m (9/12 Persistence wins)')
    ax_st.barh(y_st + 0.18, lock_st['pers_minus_best_ml_mae'], height=0.35, color='#D97706', alpha=0.88, label='locked_6m (12/12 ML wins)')
    ax_st.set_yticks(y_st)
    ax_st.set_yticklabels(stations)
    ax_st.invert_yaxis()
    ax_st.set_xlim(-2.8, 13.4)
    ax_st.set_xlabel('Persistence Forward MAE - Best ML Forward MAE [µg/m³] (>0 = ML beats Persistence)')
    ax_st.set_title('C. Consistency Across All 12 Beijing Stations (Dev vs. Locked Flip)', loc='left')
    ax_st.legend(loc='lower right', fontsize=8.0, frameon=True, facecolor='white')

    # Panel D: Roebber Performance Diagram (Success Ratio = 1 - FAR vs POD, CSI contours & Bias diagonals)
    grid_sr = np.linspace(0.35, 0.85, 200)
    grid_pod = np.linspace(0.20, 0.72, 200)
    SR, POD = np.meshgrid(grid_sr, grid_pod)
    CSI_grid = 1.0 / (1.0 / SR + 1.0 / POD - 1.0)
    cs = ax_ev.contour(SR, POD, CSI_grid, levels=[0.2, 0.3, 0.4, 0.5], colors='#9CA3AF', linestyles='--', linewidths=0.9)
    ax_ev.clabel(cs, fmt='CSI=%.1f', fontsize=7.5, colors='#4B5563')
    bias_label_coords = {
        0.5: (0.560, 0.255),
        1.0: (0.705, 0.695),
        1.5: (0.470, 0.695),
    }
    for bias_val in [0.5, 1.0, 1.5]:
        xs = np.linspace(0.35, 0.85, 80)
        ys = bias_val * xs
        mask_in = (ys >= 0.20) & (ys <= 0.72)
        ax_ev.plot(xs[mask_in], ys[mask_in], color='#D1D5DB', linestyle=':', linewidth=1.0)
        bx, by = bias_label_coords[bias_val]
        ax_ev.text(bx, by, f'Bias={bias_val:.1f}', fontsize=7.3, color='#6B7280', ha='right', va='bottom', clip_on=True)

    comb_q90 = ev_df.loc[(ev_df['period'] == 'combined_21m') & (ev_df['regime'] == 'all_forward') & (ev_df['threshold_type'] == 'causal_refit_q90')].set_index('strategy')
    comb_150 = ev_df.loc[(ev_df['period'] == 'combined_21m') & (ev_df['regime'] == 'all_forward') & (ev_df['threshold_type'] == 'aqi_150')].set_index('strategy')

    strat_plot = [
        ('Persistence', 'Pers', MODEL_COLORS['Persistence']),
        ('Ridge', 'Ridge', MODEL_COLORS['Ridge']),
        ('Random Forest', 'RF', MODEL_COLORS['Random Forest']),
        ('XGBoost', 'XGB', MODEL_COLORS['XGBoost']),
        ('Rule A', 'Rule A', RULE_COLORS['Rule A']),
        ('Rule B', 'Rule B', RULE_COLORS['Rule B']),
    ]
    q90_offsets = {'Pers': (-22, 6), 'Ridge': (-28, -9), 'RF': (6, 5), 'XGB': (6, -8), 'Rule A': (-34, -8), 'Rule B': (6, 4)}
    for st_name, lbl, col in strat_plot:
        r_q = comb_q90.loc[st_name]
        sr_q = 1.0 - float(r_q['false_alarm_ratio'])
        pod_q = float(r_q['probability_of_detection'])
        r_15 = comb_150.loc[st_name]
        sr_15 = 1.0 - float(r_15['false_alarm_ratio'])
        pod_15 = float(r_15['probability_of_detection'])
        ax_ev.scatter(sr_q, pod_q, color=col, marker='o', s=68, edgecolors='#111827', linewidths=0.7, zorder=5)
        ax_ev.scatter(sr_15, pod_15, color=col, marker='^', s=58, alpha=0.75, edgecolors='#111827', linewidths=0.5, zorder=4)
        dx, dy = q90_offsets[lbl]
        ax_ev.annotate(lbl, xy=(sr_q, pod_q), xytext=(dx, dy), textcoords='offset points', fontsize=7.5, fontweight='bold', color=col)

    ev_handles = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#374151', markersize=7, label='Causal Refit q90'),
        plt.Line2D([0], [0], marker='^', color='w', markerfacecolor='#374151', markersize=7, label='AQI >= 150 µg/m³'),
    ]
    ax_ev.legend(handles=ev_handles, loc='lower left', fontsize=8.0, frameon=True, facecolor='white')
    ax_ev.set_xlim(0.35, 0.85)
    ax_ev.set_ylim(0.20, 0.72)
    ax_ev.set_xlabel('Success Ratio (1 - False Alarm Ratio)')
    ax_ev.set_ylabel('Probability of Detection (POD)')
    ax_ev.set_title('D. High-Pollution Event Verification (combined_21m Performance Diagram)', loc='left')

    fig.suptitle('Figure 3 · Step B3 Failure Diagnosis of H1, Station Breakdown, and High-Pollution Event Verification', y=1.01)
    return _save_fig(fig, out_dir / 'fig03_h1_failure_and_extremes.png')


def plot_fig04_ridge_pathology_and_refit(data: dict, out_dir: Path) -> dict:
    """Fig 4: Step B4 Ridge ill-conditioning, clip0/alpha/log1p fixes, and forward refit ablation."""
    rp = data['b4_ridge_path']
    rv = data['b4_ridge_var']
    rf_ab = data['b4_refit']

    fig = plt.figure(figsize=(15.5, 9.5))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.28)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # Panel A: Committed Ridge MAE degradation & negative prediction % across setups
    setup_ord = ['train24', 'train18', 'base', 'hist14', 'hist28']
    x_s = np.arange(len(setup_ord))
    rp_dev = rp.loc[(rp['period'] == 'dev_15m') & (rp['setup_id'].isin(setup_ord))].set_index('setup_id').loc[setup_ord]
    rp_lock = rp.loc[(rp['period'] == 'locked_6m') & (rp['setup_id'].isin(setup_ord))].set_index('setup_id').loc[setup_ord]

    ax_a.plot(x_s, rp_dev['mean_macro_mae_raw'], marker='o', linewidth=2.2, color='#1D4ED8', label='dev_15m Raw MAE')
    ax_a.plot(x_s, rp_dev['mean_macro_mae_clip0'], marker='o', linestyle='--', linewidth=1.6, color='#60A5FA', label='dev_15m Clip>=0 MAE')
    ax_a.plot(x_s, rp_lock['mean_macro_mae_raw'], marker='s', linewidth=2.2, color='#D97706', label='locked_6m Raw MAE')
    ax_a.plot(x_s, rp_lock['mean_macro_mae_clip0'], marker='s', linestyle='--', linewidth=1.6, color='#FBBF24', label='locked_6m Clip>=0 MAE')
    ax_a.set_xticks(x_s)
    ax_a.set_xticklabels(setup_ord)
    ax_a.set_ylim(36.0, 50.5)
    ax_a.set_ylabel('Ridge Validation Macro MAE [µg/m³]')
    ax_a.set_title('A. Committed Ridge Collapse (cond ≈ 6×10¹⁷–5×10²⁰)', loc='left')

    ax_neg = ax_a.twinx()
    ax_neg.spines['top'].set_visible(False)
    ax_neg.grid(False)
    ax_neg.bar(x_s - 0.16, rp_dev['pct_negative'], width=0.30, color='#93C5FD', alpha=0.40, label='dev % < 0')
    ax_neg.bar(x_s + 0.16, rp_lock['pct_negative'], width=0.30, color='#FDE68A', alpha=0.45, label='locked % < 0')
    ax_neg.set_ylim(0, 4.2)
    ax_neg.set_ylabel('Negative Raw Predictions [%]', color='#6B7280')
    ax_a.annotate('hist28 min=-116.2 µg/m³\n(2.43% negative)', xy=(4, float(rp_dev.loc['hist28', 'mean_macro_mae_raw'])), xytext=(-105, -24), textcoords='offset points', fontsize=7.6, bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='#1D4ED8'), arrowprops=dict(arrowstyle='->', lw=0.8))
    ax_a.legend(loc='upper left', fontsize=7.6, frameon=True, facecolor='white')

    # Panel B: Remediation variants on forward_common & hist28_val (combined_21m)
    var_order = [
        ('Ridge_raw_a1', 'raw a=1'),
        ('Ridge_clip0_a1', 'clip0 a=1'),
        ('Ridge_clip0_a100', 'clip0 a=100'),
        ('Ridge_clip0_a1000', 'clip0 a=1000'),
        ('Ridge_log1p_a1', 'log1p a=1'),
        ('Ridge_log1p_a100', 'log1p a=100'),
        ('Ridge_log1p_a100_smear', 'log1p+smear'),
    ]
    sub_fwd = rv.loc[(rv['period'] == 'combined_21m') & (rv['setup_label'] == 'forward_common')].set_index('variant')
    sub_h28 = rv.loc[(rv['period'] == 'combined_21m') & (rv['setup_label'] == 'hist28_val')].set_index('variant')
    y_v = np.arange(len(var_order))
    h_v = 0.36
    fwd_v = [float(sub_fwd.loc[k, 'mean_macro_mae']) for k, _ in var_order]
    h28_v = [float(sub_h28.loc[k, 'mean_macro_mae']) for k, _ in var_order]
    bias_v = [float(sub_fwd.loc[k, 'mean_bias']) for k, _ in var_order]

    ax_b.barh(y_v - h_v / 2, h28_v, height=h_v, color='#DC2626', alpha=0.82, label='hist28_val MAE (combined 21m)')
    ax_b.barh(y_v + h_v / 2, fwd_v, height=h_v, color='#2563EB', alpha=0.85, label='forward_common MAE (combined 21m)')
    for yp, hv, fv, bv in zip(y_v, h28_v, fwd_v, bias_v):
        ax_b.text(hv + 0.25, yp - h_v / 2, f'{hv:.2f}', va='center', fontsize=7.3, color='#991B1B')
        ax_b.text(fv + 0.25, yp + h_v / 2, f'{fv:.2f} (bias {bv:+.1f})', va='center', fontsize=7.3, color='#1E3A8A')
    ax_b.set_yticks(y_v)
    ax_b.set_yticklabels([lbl for _, lbl in var_order])
    ax_b.invert_yaxis()
    ax_b.set_xlim(38, 56.5)
    ax_b.set_xlabel('Macro MAE [µg/m³] (with forward_common Mean Bias annotated)')
    ax_b.set_title('B. Ridge Remedies: Clipping + alpha=100 vs. log1p Under-Bias', loc='left', pad=22)
    ax_b.legend(loc='lower left', bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=7.8, frameon=False)

    # Panels C & D: Refit window ablation across 6m, 12m, 18m, 24m
    refit_lens = [6, 12, 18, 24]
    strats_ref = [
        ('Persistence', 'Persistence', MODEL_COLORS['Persistence'], ':', 'o'),
        ('Ridge', 'Ridge', MODEL_COLORS['Ridge'], '-', 's'),
        ('Random Forest', 'Random Forest', MODEL_COLORS['Random Forest'], '-', 'o'),
        ('XGBoost', 'XGBoost', MODEL_COLORS['XGBoost'], '-', '^'),
        ('Rule A', 'Rule A', RULE_COLORS['Rule A'], '--', 'D'),
        ('Rule C', 'Rule C', RULE_COLORS['Rule C'], '--', 'v'),
    ]
    for ax_r, per, title_r in [
        (ax_c, 'dev_15m', 'C. Forward Refit Length Ablation: dev_15m (18–24m Helps)'),
        (ax_d, 'locked_6m', 'D. Forward Refit Length Ablation: locked_6m (12m Optimal for Trees)'),
    ]:
        sub_ab = rf_ab.loc[rf_ab['period'] == per]
        for st_key, lbl, col, ls, mk in strats_ref:
            s_sub = sub_ab.loc[sub_ab['strategy'] == st_key].set_index('refit_months').loc[refit_lens]
            ax_r.plot(refit_lens, s_sub['mean_fwd_mae'], linestyle=ls, marker=mk, linewidth=2.0, markersize=5.5, color=col, label=lbl)
        ax_r.axvline(12, color='#6B7280', linestyle=':', linewidth=1.1)
        ax_r.set_xticks(refit_lens)
        ax_r.set_xticklabels([f'{m}m' for m in refit_lens])
        ax_r.set_xlabel('Common Forward Refit Window Length [months]')
        ax_r.set_ylabel('Mean Forward Macro MAE [µg/m³]')
        ax_r.set_title(title_r, loc='left')
    ax_c.set_ylim(35.5, 59.5)
    ax_d.set_ylim(47.2, 60.5)
    ax_c.legend(loc='upper right', ncol=2, fontsize=7.8, frameon=True, facecolor='white')
    ax_d.legend(loc='upper right', ncol=2, fontsize=7.8, frameon=True, facecolor='white')

    fig.suptitle('Figure 4 · Step B4 Ridge Pathology Diagnosis, Regularization/Clipping Remedies, and Forward Refit Ablation', y=1.01)
    return _save_fig(fig, out_dir / 'fig04_ridge_pathology_and_refit.png')


def plot_fig05_multiseed_rf_variance(data: dict, out_dir: Path) -> dict:
    """Fig 5: Step B5 10-seed RF ANOVA variance decomposition, flip rates, H1 stability, and 1,000-tree ensemble."""
    vd = data['b5_var']
    stab = data['b5_stab']
    ss = data['b5_seed_sum']
    scores = data['b5_scores']
    ens = data['b5_ens']

    fig = plt.figure(figsize=(15.5, 9.6))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.28)
    ax_v = fig.add_subplot(gs[0, 0])
    ax_fl = fig.add_subplot(gs[0, 1])
    ax_sd = fig.add_subplot(gs[1, 0])
    ax_ts = fig.add_subplot(gs[1, 1])

    # Panel A: Within-month ANOVA variance share (Setup Choice vs RF Seed Noise)
    vd_val = vd.loc[vd['scope'] == 'validation_7_setups'].set_index('period').loc[['dev_15m', 'locked_6m', 'combined_21m']]
    pers_lbl = ['dev_15m\n(15m x 7 setups)', 'locked_6m\n(6m x 7 setups)', 'combined_21m\n(21m x 7 setups)']
    y_v = np.arange(3) * 1.15
    seed_pct = vd_val['seed_share_of_within_month_pct'].to_numpy(dtype=float)
    setup_pct = 100.0 - seed_pct
    ax_v.barh(y_v, setup_pct, height=0.52, color='#1D4ED8', alpha=0.86, label='Setup Choice Share of Within-Month Variance')
    ax_v.barh(y_v, seed_pct, height=0.52, left=setup_pct, color='#F59E0B', label='RF Seed Noise Share (42..51)')
    for yp, per, su_p, se_p in zip(y_v, ['dev_15m', 'locked_6m', 'combined_21m'], setup_pct, seed_pct):
        row = vd_val.loc[per]
        ax_v.text(50.0, yp, f"Setup Var={row['within_month_between_setup_var']:.2f} ({su_p:.2f}%)", ha='center', va='center', color='white', fontweight='bold', fontsize=8.4)
        ax_v.text(50.0, yp + 0.43, f"Seed RMS std={row['seed_mae_std_rms']:.3f} µg/m³ ({se_p:.2f}% within-month | {row['seed_share_of_total_pct']:.3f}% total)", ha='center', va='center', fontsize=7.7, color='#92400E', fontweight='bold')
    ax_v.set_yticks(y_v)
    ax_v.set_yticklabels(pers_lbl)
    ax_v.invert_yaxis()
    ax_v.set_xlim(0, 102)
    ax_v.set_ylim(2.95, -0.55)
    ax_v.set_xlabel('Share of Within-Month Validation MAE Variance [%]')
    ax_v.set_title('A. ANOVA Decomposition: Setup Choice (~99%) vs. RF Seed Noise (<2%)', loc='left', pad=22)
    ax_v.legend(loc='lower left', bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=7.6, frameon=False)

    # Panel B: Pairwise seed flip rate vs base top-2 gap
    gaps = stab['base_val_top2_gap_mae_mean'].to_numpy(dtype=float)
    ax_fl.axvline(0.45, color='#6B7280', linestyle='--', linewidth=1.1)
    ax_fl.axvspan(-0.05, 0.45, color='#FEF2F2', alpha=0.55, zorder=0)
    ax_fl.scatter(gaps, stab['A_mae_pairwise_flip_rate'] * 100, color=RULE_COLORS['Rule A'], marker='o', s=64, alpha=0.88, label='Rule A (11.3% mean)')
    ax_fl.scatter(gaps, stab['B_mae_pairwise_flip_rate'] * 100, color=RULE_COLORS['Rule B'], marker='s', s=58, alpha=0.88, label='Rule B (12.4% mean)')
    ax_fl.scatter(gaps, stab['C_mae_pairwise_flip_rate'] * 100, color=RULE_COLORS['Rule C'], marker='^', s=62, alpha=0.88, label='Rule C (5.8% mean)')

    flip_offsets = {
        '2016-06': (-28, 6),
        '2016-11': (8, 4),
        '2016-10': (-32, 6),
        '2016-01': (9, -3),
        '2016-09': (-30, -10),
        '2016-08': (8, 2),
        '2017-02': (7, 3),
    }
    for row in stab.itertuples(index=False):
        if row.selection_month in flip_offsets:
            max_r = max(row.A_mae_pairwise_flip_rate, row.B_mae_pairwise_flip_rate) * 100
            dx, dy = flip_offsets[row.selection_month]
            ax_fl.annotate(row.selection_month[2:], xy=(row.base_val_top2_gap_mae_mean, max_r), xytext=(dx, dy), textcoords='offset points', fontsize=7.4)
    zero_a_months = int((stab['A_mae_pairwise_flip_rate'] == 0).sum())
    ax_fl.text(2.45, 22, f'Only 2017-02 Rule B flips above 0.45 gap;\n{zero_a_months}/{len(stab)} months have 0% Rule A flips', fontsize=8.0, color='#374151', bbox=dict(boxstyle='round,pad=0.28', fc='white', ec='#D1D5DB'))
    ax_fl.set_xlim(-0.08, 4.65)
    ax_fl.set_ylim(-4, 65)
    ax_fl.set_xlabel('Mean Base Validation Top-2 Candidate Gap [µg/m³]')
    ax_fl.set_ylabel('Pairwise Seed Flip Rate Across 45 Seed Pairs [%]')
    ax_fl.set_title('B. Seed Winner Flips Concentrate Strictly on Near-Tie Validation Months', loc='left')
    ax_fl.legend(loc='upper right', fontsize=8.0, frameon=True, facecolor='white')

    # Panel C: Seed-by-seed Spearman rho(F, R) & B - A across seeds 42..51 + 1000-tree ensemble
    pers = ['dev_15m', 'locked_6m', 'combined_21m']
    single_ss = ss.loc[ss['seed'].between(42, 51)]
    ens_ss = ss.loc[ss['seed'] == -1].set_index('period')
    rng = np.random.default_rng(42)

    ax_sd.axhline(0, color='#111827', linewidth=1.1, linestyle='--')
    for i, per in enumerate(pers):
        sub_s = single_ss.loc[single_ss['period'] == per]
        jit_l = rng.uniform(-0.08, 0.08, size=len(sub_s))
        jit_r = rng.uniform(-0.08, 0.08, size=len(sub_s))
        # Left pair: spearman rho_S(F, R); Right pair: B_minus_A MAE
        ax_sd.scatter(np.full(len(sub_s), i - 0.17) + jit_l, sub_s['spearman_F_R_mae'], color='#2563EB', alpha=0.80, s=46, label='Seeds 42..51: ρS(F, R)' if i == 0 else None)
        ax_sd.scatter(np.full(len(sub_s), i + 0.17) + jit_r, sub_s['mean_B_minus_A_mae'], color='#CC79A7', alpha=0.85, marker='s', s=44, label='Seeds 42..51: B - A MAE' if i == 0 else None)
        # Highlight seed=42 specifically
        s42 = sub_s.loc[sub_s['seed'] == 42].iloc[0]
        ax_sd.scatter(i - 0.17, s42['spearman_F_R_mae'], edgecolors='#111827', facecolors='none', s=95, linewidths=1.3)
        ax_sd.scatter(i + 0.17, s42['mean_B_minus_A_mae'], edgecolors='#111827', facecolors='none', marker='s', s=90, linewidths=1.3)
        # Highlight 1000-tree ensemble
        e_row = ens_ss.loc[per]
        ax_sd.scatter(i - 0.17, e_row['spearman_F_R_mae'], color='#1E3A8A', marker='*', s=130, zorder=5, label='1,000-tree Ens' if i == 0 else None)
        ax_sd.scatter(i + 0.17, e_row['mean_B_minus_A_mae'], color='#831843', marker='*', s=130, zorder=5)

    ax_sd.annotate('seed=42 locked outlier\n(B-A = -0.204; 43..51 > +0.10)', xy=(1 + 0.17, -0.204), xytext=(-15, -34), textcoords='offset points', ha='center', fontsize=7.4, bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='#831843'), arrowprops=dict(arrowstyle='->', lw=0.8))
    ax_sd.set_xticks([0, 1, 2])
    ax_sd.set_xticklabels(['dev_15m', 'locked_6m', 'combined_21m'])
    ax_sd.set_ylim(-0.58, 0.72)
    ax_sd.set_ylabel('Spearman ρS(F, R)   /   Forward ΔMAE(B - A) [µg/m³]')
    ax_sd.set_title('C. 10-Seed Robustness of H1 Rejection & Rule Contrast (circles = seed 42)', loc='left')
    ax_sd.legend(loc='upper left', fontsize=7.6, frameon=True, facecolor='white')

    # Panel D: Monthly Fixed RF seed range vs 1,000-tree ensemble vs Rule A forward MAE
    fwd_single = scores.loc[(scores['phase'] == 'forward') & (scores['seed'].between(42, 51))]
    rf_stats = fwd_single.groupby('selection_month')['mae'].agg(['min', 'mean', 'max']).reset_index()
    fwd_ens = ens.loc[ens['phase'] == 'forward', ['selection_month', 'mae']].rename(columns={'mae': 'ens_mae'})
    months_ord = stab['selection_month'].tolist()
    rf_m = pd.DataFrame({'selection_month': months_ord}).merge(rf_stats, on='selection_month').merge(fwd_ens, on='selection_month')

    x_t = np.arange(len(months_ord))
    ax_ts.axvspan(14.5, len(months_ord) - 0.35, color='#FFF7ED', zorder=0)
    ax_ts.axvline(14.5, color='#9A3412', linestyle='--', linewidth=1.2)
    ax_ts.fill_between(x_t, rf_m['min'], rf_m['max'], color='#93C5FD', alpha=0.45, label='Fixed RF min..max across 10 seeds')
    ax_ts.plot(x_t, rf_m['mean'], color='#2563EB', linewidth=1.6, linestyle='--', label='Fixed RF 10-seed mean (41.41)')
    ax_ts.plot(x_t, rf_m['ens_mae'], color='#1E3A8A', linewidth=2.2, marker='o', markersize=4.0, label='1,000-tree bagged RF (41.34)')
    ax_ts.set_xticks(x_t)
    ax_ts.set_xticklabels(_short_month_labels(months_ord), rotation=45, ha='right')
    ax_ts.set_ylabel('Forward Macro MAE [µg/m³]')
    ax_ts.set_title('D. Monthly Fixed RF Seed Envelope vs. 1,000-Tree Bagged Ensemble', loc='left')
    ax_ts.legend(loc='upper left', fontsize=8.0, frameon=True, facecolor='white')

    fig.suptitle('Figure 5 · Step B5 Multi-Seed Random Forest Variance Analysis (Seeds 42..51) & 1,000-Tree Bagging', y=1.01)
    return _save_fig(fig, out_dir / 'fig05_multiseed_rf_variance.png')


def plot_fig06_cross_stage_synthesis(data: dict, out_dir: Path) -> dict:
    """Fig 6: Executive synthesis across Steps B1-B5: strategy ledger, factor scales, and scientific scorecard."""
    b2 = data['b2_rules']
    rv = data['b4_ridge_var']
    vd = data['b5_var']
    b5j = data['b5_json']
    rf_ab = data['b4_refit']

    fig = plt.figure(figsize=(15.5, 9.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.40, wspace=0.28)
    ax_top = fig.add_subplot(gs[0, :])
    ax_bl = fig.add_subplot(gs[1, 0])
    ax_br = fig.add_subplot(gs[1, 1])

    # Top panel: Unified comparison of baseline, fixed models, B4 Ridge clip0+a100, B5 1000-tree RF, MAE rules, RMSE Rule A, Oracle
    def _get_b2(per: str, st: str) -> float:
        return float(b2.loc[(b2['period'] == per) & (b2['strategy'] == st), 'mean_forward_mae'].iloc[0])

    def _get_ridge_clip100(per: str) -> float:
        return float(rv.loc[(rv['period'] == per) & (rv['setup_label'] == 'forward_common') & (rv['variant'] == 'Ridge_clip0_a100'), 'mean_macro_mae'].iloc[0])

    rows_top = [
        ('Persistence (Fixed)', _get_b2('dev_15m', 'Fixed Persistence'), _get_b2('locked_6m', 'Fixed Persistence'), _get_b2('combined_21m', 'Fixed Persistence')),
        ('Ridge raw a=1 (Fixed)', _get_b2('dev_15m', 'Fixed Ridge'), _get_b2('locked_6m', 'Fixed Ridge'), _get_b2('combined_21m', 'Fixed Ridge')),
        ('Ridge clip0+a=100 (B4)', _get_ridge_clip100('dev_15m'), _get_ridge_clip100('locked_6m'), _get_ridge_clip100('combined_21m')),
        ('RF 100-tree seed42', _get_b2('dev_15m', 'Fixed Random Forest'), _get_b2('locked_6m', 'Fixed Random Forest'), _get_b2('combined_21m', 'Fixed Random Forest')),
        ('RF 1,000-tree Ens (B5)', float(b5j['period_summaries']['dev_15m']['ensemble_1000tree_fwd_RF_mae']), float(b5j['period_summaries']['locked_6m']['ensemble_1000tree_fwd_RF_mae']), float(b5j['period_summaries']['combined_21m']['ensemble_1000tree_fwd_RF_mae'])),
        ('XGBoost (Fixed)', _get_b2('dev_15m', 'Fixed XGBoost'), _get_b2('locked_6m', 'Fixed XGBoost'), _get_b2('combined_21m', 'Fixed XGBoost')),
        ('Rule A (MAE-selected)', _get_b2('dev_15m', 'Rule A (MAE-selected)'), _get_b2('locked_6m', 'Rule A (MAE-selected)'), _get_b2('combined_21m', 'Rule A (MAE-selected)')),
        ('Rule B (MAE-selected)', _get_b2('dev_15m', 'Rule B (MAE-selected)'), _get_b2('locked_6m', 'Rule B (MAE-selected)'), _get_b2('combined_21m', 'Rule B (MAE-selected)')),
        ('Rule C (MAE-selected)', _get_b2('dev_15m', 'Rule C (MAE-selected)'), _get_b2('locked_6m', 'Rule C (MAE-selected)'), _get_b2('combined_21m', 'Rule C (MAE-selected)')),
        ('Rule A (RMSE-sel, B2)', _get_b2('dev_15m', 'Rule A (RMSE-selected)'), _get_b2('locked_6m', 'Rule A (RMSE-selected)'), _get_b2('combined_21m', 'Rule A (RMSE-selected)')),
        ('Retrospective Oracle', _get_b2('dev_15m', 'Retrospective Oracle'), _get_b2('locked_6m', 'Retrospective Oracle'), _get_b2('combined_21m', 'Retrospective Oracle')),
    ]
    x_s = np.arange(len(rows_top))
    w_s = 0.26
    ax_top.bar(x_s - w_s, [r[1] for r in rows_top], width=w_s, color='#2563EB', alpha=0.86, label='dev_15m (15m)')
    ax_top.bar(x_s, [r[2] for r in rows_top], width=w_s, color='#D97706', alpha=0.88, label='locked_6m (6m)')
    ax_top.bar(x_s + w_s, [r[3] for r in rows_top], width=w_s, color='#0F766E', alpha=0.88, label='combined_21m (21m)')
    for i, r in enumerate(rows_top):
        ax_top.text(i + w_s, r[3] + 0.5, f'{r[3]:.2f}', ha='center', va='bottom', fontsize=7.2, fontweight='bold', color='#065F46')
    ax_top.set_xticks(x_s)
    ax_top.set_xticklabels([r[0] for r in rows_top], rotation=22, ha='right')
    ax_top.set_ylim(30, 59.5)
    ax_top.set_ylabel('Mean Monthly Forward Macro MAE [µg/m³]')
    ax_top.set_title('A. Unified Model, Rule, Remediation, and Ensemble Comparison Across All Evaluation Periods', loc='left')
    ax_top.legend(loc='upper right', ncol=3, frameon=True, facecolor='white')

    # Bottom-Left: Empirical Magnitude of Fragility Drivers & Fixes [ug/m3 MAE scale]
    vd_comb_val = vd.loc[(vd['period'] == 'combined_21m') & (vd['scope'] == 'validation_7_setups')].iloc[0]
    vd_comb_fwd = vd.loc[(vd['period'] == 'combined_21m') & (vd['scope'] == 'forward_common')].iloc[0]
    rf_ab_comb = rf_ab.loc[rf_ab['period'] == 'combined_21m'].set_index(['refit_months', 'strategy'])['mean_fwd_mae']

    factors = [
        ('Month-to-Month Val Regime Std (B5)', float(np.sqrt(vd_comb_val['between_month_var'])), '#374151'),
        ('Ridge Refit 6m vs 24m Span (B4)', abs(float(rf_ab_comb.loc[(6, 'Ridge')]) - float(rf_ab_comb.loc[(24, 'Ridge')])), '#D55E00'),
        ('Dev -> Locked Period Shift (Rule A, B1)', abs(_get_b2('locked_6m', 'Rule A (MAE-selected)') - _get_b2('dev_15m', 'Rule A (MAE-selected)')), '#9A3412'),
        ('Ridge clip0+a100 Gain on hist28 (B4)', abs(float(rv.loc[(rv['period'] == 'combined_21m') & (rv['setup_label'] == 'hist28_val') & (rv['variant'] == 'Ridge_raw_a1'), 'mean_macro_mae'].iloc[0]) - float(rv.loc[(rv['period'] == 'combined_21m') & (rv['setup_label'] == 'hist28_val') & (rv['variant'] == 'Ridge_clip0_a100'), 'mean_macro_mae'].iloc[0])), '#D97706'),
        ('RF Refit 6m vs 18m Span (B4)', abs(float(rf_ab_comb.loc[(6, 'Random Forest')]) - float(rf_ab_comb.loc[(18, 'Random Forest')])), '#0072B2'),
        ('Within-Month Val Setup Choice Std (B5)', float(np.sqrt(vd_comb_val['within_month_between_setup_var'])), '#2563EB'),
        ('Metric Swap |Rule B MAE-RMSE| Locked (B2)', abs(_get_b2('locked_6m', 'Rule B (RMSE-selected)') - _get_b2('locked_6m', 'Rule B (MAE-selected)')), '#B91C1C'),
        ('RF Cross-Seed Noise RMS Std Fwd (B5)', float(vd_comb_fwd['seed_mae_std_rms']), '#F59E0B'),
        ('RF 10-Seed vs 1,000-Tree Gain (B5)', abs(float(b5j['period_summaries']['combined_21m']['Fixed_RF_fwd_mae_mean_std_range'][0]) - float(b5j['period_summaries']['combined_21m']['ensemble_1000tree_fwd_RF_mae'])), '#10B981'),
    ]
    y_fac = np.arange(len(factors))
    vals_fac = [f[1] for f in factors]
    cols_fac = [f[2] for f in factors]
    ax_bl.barh(y_fac, vals_fac, color=cols_fac, alpha=0.88)
    for i, val in enumerate(vals_fac):
        ax_bl.text(val + 0.25, i, f'{val:.2f} µg/m³', va='center', fontsize=8.0, fontweight='bold')
    ax_bl.set_yticks(y_fac)
    ax_bl.set_yticklabels([f[0] for f in factors])
    ax_bl.invert_yaxis()
    ax_bl.set_xlim(0, 17.8)
    ax_bl.set_xlabel('Observed MAE Effect Size / Spread [µg/m³]')
    ax_bl.set_title('B. Comparative Scale of Regime, Setup, Engineering, and Noise Effects', loc='left')

    # Bottom-Right: Structured B1-B5 Evidence Scorecard with wrapped text (zero clipping)
    ax_br.axis('off')
    ax_br.set_title('C. Quantitative Verdict Ledger Across Steps B1–B5', loc='left', pad=10)
    b2_dis = data['b2_json']['disagreement_counts']
    dev_flip_pct = 100.0 * b2_dis['dev_15m']['validation_winner_differs'] / b2_dis['dev_15m']['validation_total']
    lock_flip_pct = 100.0 * b2_dis['locked_6m']['validation_winner_differs'] / b2_dis['locked_6m']['validation_total']
    scorecard_rows = [
        ['Step', 'Core Question', 'Empirical Verdict'],
        ['B1', 'Does dev finding hold\nin locked test?', 'Partial: Pers fails (55.39);\nA vs B flips by seed'],
        ['B2', 'Do MAE & RMSE select\nthe same model?', f'No: {dev_flip_pct:.1f}% dev / {lock_flip_pct:.1f}% lock setup\nflips; tail-error driven'],
        ['B3', 'H1: Does F(t) predict\nforward regret R(t)?', 'Rejected: ρS=-0.26 dev; regime\nvolatility predicts R(t)'],
        ['B3', 'Event & station\ngeneralization?', 'ML under-predicts q90; wins\n12/12 stations in locked'],
        ['B4', 'Why does Ridge\nhist28 collapse?', 'cond~10^18 + neg preds (-116);\nclip0 + alpha=100 fixes'],
        ['B4', 'Does longer forward\nrefit always help?', 'Dev yes (18-24m); Locked no\n(12m optimum for trees)'],
        ['B5', 'Is fragility driven by\nRF seed noise?', 'No: seed var = 0.80% within-m;\nρS < 0 across 10/10 seeds'],
        ['B5', 'Does 1,000-tree bagging\neliminate F(t)?', 'No: RF MAE -0.08 µg/m³;\nfragility F=0.397 persists'],
    ]
    tbl = ax_br.table(
        cellText=scorecard_rows[1:],
        colLabels=scorecard_rows[0],
        loc='center',
        cellLoc='left',
        colWidths=[0.09, 0.38, 0.53],
        bbox=[0.0, 0.0, 1.0, 0.94],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.6)
    for (row_i, col_i), cell in tbl.get_celld().items():
        cell.set_edgecolor('#E5E7EB')
        if row_i == 0:
            cell.set_facecolor('#1E3A8A')
            cell.set_text_props(color='white', fontweight='bold')
        else:
            cell.set_facecolor('#F9FAFB' if row_i % 2 == 1 else 'white')
            if col_i == 0:
                cell.set_text_props(fontweight='bold', color='#1E3A8A')

    fig.suptitle('Figure 6 · Cross-Stage Synthesis (Steps B1–B5): Strategy Performance, Driver Magnitudes, and Verdicts', y=1.01)
    return _save_fig(fig, out_dir / 'fig06_cross_stage_synthesis.png')


def render_b6_markdown(manifest: list[dict], out_dir: Path) -> str:
    """Create concise README index for all Step B6 publication figures."""
    lines = [
        '# Step B6 — Publication-Ready Visualizations (Steps B1–B5)',
        '',
        'Generated deterministically from verified Stage 8, `locked_test` (B1), and B2–B5 CSV/JSON outputs (`300 DPI` colorblind-safe PNGs).',
        '',
        '| Figure | File | Dimensions & Size | Covered Scope |',
        '|---|---|---|---|',
    ]
    descriptions = {
        'fig01_selection_fragility_timeline.png': '21-month 7-setup winning model heatmap, `F(t)`/`R(t)` timeline, and Stage 8 vs. Step B1 forward MAE reversal.',
        'fig02_mae_vs_rmse_reversal.png': 'Step B2 `F_MAE` vs. `F_RMSE` setup flips, dev/locked MAE–RMSE Pareto planes, and pooled tail-error quantile/concentration breakdown.',
        'fig03_h1_failure_and_extremes.png': 'Step B3 `H1` failure quadrants, regime-shift vs. `F(t)` correlation comparison, 12-station forward breakdown, and high-event Performance Diagram.',
        'fig04_ridge_pathology_and_refit.png': 'Step B4 Ridge `hist28` collapse & negative prediction share, regularization/clipping/`log1p` remediation comparison, and `6m/12m/18m/24m` refit ablation.',
        'fig05_multiseed_rf_variance.png': 'Step B5 10-seed RF ANOVA variance decomposition (`0.80%` seed share vs. `99.20%` setup share), seed flip rate vs. gap, `H1`/rule stability (`seeds 42..51`), and `1,000`-tree ensemble.',
        'fig06_cross_stage_synthesis.png': 'Integrated B1–B5 executive scoreboard: strategy comparison across dev/locked/combined, driver effect sizes, and verified empirical verdicts.',
    }
    for idx, item in enumerate(manifest, start=1):
        fname = item['file']
        size_kb = item['bytes'] / 1024.0
        dims = f"{item['width']}x{item['height']} px"
        lines.append(f"| Fig {idx} | [`{fname}`]({fname}) | {dims} ({size_kb:.0f} KB) | {descriptions[fname]} |")
    return '\n'.join(lines) + '\n'


def generate_b6_figures(output_dir: Path = DEFAULT_OUTPUT, root: Path = ROOT) -> dict:
    """Generate all 6 Step B6 figures, figure_manifest.json, and README.md."""
    from PIL import Image

    apply_publication_style()
    data = load_b1_to_b5_inputs(root=root)
    output_dir.mkdir(parents=True, exist_ok=True)

    generators = [
        plot_fig01_selection_timeline,
        plot_fig02_mae_vs_rmse_reversal,
        plot_fig03_h1_failure_and_extremes,
        plot_fig04_ridge_pathology_and_refit,
        plot_fig05_multiseed_rf_variance,
        plot_fig06_cross_stage_synthesis,
    ]
    manifest: list[dict] = []
    for gen in generators:
        info = gen(data, output_dir)
        img_path = output_dir / info['file']
        with Image.open(img_path) as im:
            info['width'], info['height'] = im.size
        manifest.append(info)

    manifest_path = output_dir / 'figure_manifest.json'
    manifest_path.write_text(json.dumps({'figures': manifest}, indent=2) + '\n', encoding='utf-8')
    (output_dir / 'README.md').write_text(render_b6_markdown(manifest, output_dir), encoding='utf-8')
    return {'output_dir': str(output_dir), 'figures': manifest}


if __name__ == '__main__':
    res = generate_b6_figures()
    print(f"Step B6 complete -> {res['output_dir']}")
    for item in res['figures']:
        print(f"  {item['file']}: {item['width']}x{item['height']} ({item['bytes'] // 1024} KB)")

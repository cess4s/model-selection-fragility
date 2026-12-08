"""Regenerate Stage 5 Fig 2 and Fig 5 with D3 visual clarifications without editing frozen src/stage5.py.

`src/stage5.py` is included in the SHA-256 source manifest checked by `src/audit_stage8.py`
(`reports/stage8/*/environment.json`), so this standalone script imports its helper functions
to refresh only the two EDA figures that received D3 refinements:
- fig2 panel C: clarify bar 4 label as non-final PM2.5 ffill candidate coverage.
- fig5 panel A: preserve all >=900 observations alongside strided samples and mark >=999 ceiling points.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

import rawdata
import stage5


def refresh_figures(output_dir: Path = stage5.REPORT) -> list[str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'axes.edgecolor': '#444444',
        'axes.linewidth': 0.8,
        'axes.titlesize': 11,
        'axes.labelsize': 9.5,
        'xtick.labelsize': 8.5,
        'ytick.labelsize': 8.5,
    })

    data, _, _, _ = rawdata.load_hourly_data(ROOT, download=False)
    daily = stage5.build_daily_frame(data)
    missing_df = pd.read_csv(stage5.REPORT / 'missingness_summary.csv')
    station_df = pd.read_csv(stage5.REPORT / 'station_missingness_and_regimes.csv')
    summary = json.loads((stage5.REPORT / 'summary.json').read_text(encoding='utf-8'))
    window_cov = summary['window_coverage_audit']

    # Figure 2: Missingness structure, station <18h exclusions, and 7/14/28d window sample loss
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=160)
    miss_sub = missing_df[missing_df['hourly_missing'] > 0].sort_values('hourly_missing_pct', ascending=True)
    role_colors = [
        '#d95f02' if r.startswith('hedef')
        else ('#7570b3' if r.startswith('yardimci') else '#1b9e77')
        for r in miss_sub['pilot_role']
    ]
    bars = axes[0].barh(miss_sub['column'], miss_sub['hourly_missing_pct'], color=role_colors, alpha=0.9)
    axes[0].set_title('A) Saatlik Eksik Veri Oranı (%) ve Rolü')
    axes[0].set_xlabel('Eksik Saat Oranı (%)')
    axes[0].set_xlim(0, 5.8)
    for bar, val in zip(bars, miss_sub['hourly_missing_pct']):
        axes[0].text(val + 0.08, bar.get_y() + bar.get_height() / 2, f'{stage5.tr_float(val)}%', va='center', fontsize=8)
    axes[0].legend(
        handles=[
            Patch(facecolor='#d95f02', label='Hedef / Ana Girdi (PM2.5)'),
            Patch(facecolor='#1b9e77', label='Pilot Meteoroloji Girdisi'),
            Patch(facecolor='#7570b3', label='Kapsam Dışı Yardımcı Kirletici'),
        ],
        loc='lower right',
        fontsize=8,
    )
    axes[0].grid(axis='x', alpha=0.25)

    st_sorted = station_df.sort_values('days_below_18h', ascending=True)
    y_pos = np.arange(len(st_sorted))
    excluded_days = int(st_sorted['days_below_18h'].sum())
    axes[1].barh(
        y_pos - 0.18,
        st_sorted['days_below_18h'],
        height=0.36,
        color='#e45756',
        label=f'<18 Saat Elenen Gün (Toplam: {excluded_days})',
    )
    axes[1].barh(
        y_pos + 0.18,
        st_sorted['max_pm25_gap_hours'] / 24.0,
        height=0.36,
        color='#4c78a8',
        label='En Uzun Kesinti (Gün Eşdeğeri)',
    )
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(st_sorted['station'])
    axes[1].set_title('B) İstasyon Bazlı Elenen Gün ve Maks Kesinti')
    axes[1].set_xlabel('Gün Sayısı')
    axes[1].legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8)
    axes[1].grid(axis='x', alpha=0.25)

    w_labels = [
        '7 Gün\nEksiksiz PM2.5',
        '14 Gün\nEksiksiz PM2.5',
        '28 Gün\nEksiksiz PM2.5',
        'PM2.5 ffill Aday\n(Isınma Sonrası;\nNihai Değil)',
    ]
    w_vals = [
        window_cov['window_7d']['complete_window_after_28d_warmup'],
        window_cov['window_14d']['complete_window_after_28d_warmup'],
        window_cov['window_28d']['complete_window_after_28d_warmup'],
        window_cov['unified_common_sample_after_28d_warmup'],
    ]
    w_colors = ['#72b7b2', '#f58518', '#e45756', '#2b5c8f']
    wbars = axes[2].bar(w_labels, w_vals, color=w_colors, alpha=0.9, width=0.58)
    axes[2].set_ylim(0, max(w_vals) * 1.13)
    axes[2].set_title('C) Eksiksiz Pencereler ve Aday Örneklem Kapsamı')
    axes[2].set_ylabel('İstasyon-Gün Sayısı')
    for bar, value in zip(wbars, w_vals):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2,
            value + 280,
            f'{value:,}'.replace(',', '.'),
            ha='center',
            va='bottom',
            fontsize=9,
            fontweight='bold',
        )
    axes[2].grid(axis='y', alpha=0.25)

    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.text(
        0.5, 0.025,
        'Not (C): İlk üç sütun, 28 günlük ortak ısınma sonrası eksiksiz gözlemlenen PM2.5 geçmişini;\n'
        'son sütun, ileri doldurma varsayımıyla elde edilen aday kapsamı gösterir. '
        f'{stage5.tr_int(w_vals[-1])} nihai modelleme örneklemi değildir.',
        ha='center',
        va='bottom',
        fontsize=8.5,
        color='#333333',
        bbox={'boxstyle': 'round,pad=0.35', 'facecolor': '#f7f7f7', 'edgecolor': '#cccccc'},
    )
    fig2_path = output_dir / 'fig2_missingness_and_window_coverage.png'
    fig.savefig(fig2_path, dpi=160, metadata={'Software': 'refresh_stage5_figures.py'})
    plt.close(fig)

    # Figure 5: Physical consistency (PM2.5 vs PM10) with >=900 tail preservation and >=999 ceiling stars
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), dpi=160)
    both_pm = data[['PM2.5', 'PM10']].dropna()
    viol = both_pm[both_pm['PM2.5'] > both_pm['PM10']]
    ok = both_pm[both_pm['PM2.5'] <= both_pm['PM10']]
    ok_idx = ok.index[::15].union(ok.index[(ok['PM2.5'] >= 900) | (ok['PM10'] >= 900)])
    viol_idx = viol.index[::5].union(viol.index[(viol['PM2.5'] >= 900) | (viol['PM10'] >= 900)])
    ok_plot = ok.loc[ok_idx]
    viol_plot = viol.loc[viol_idx]
    axes[0].scatter(
        ok_plot['PM10'], ok_plot['PM2.5'],
        s=4, alpha=0.18, color='#4c78a8',
        label='Normal: PM2.5 <= PM10 (1/15 örneklem + >=900)',
    )
    axes[0].scatter(
        viol_plot['PM10'], viol_plot['PM2.5'],
        s=6, alpha=0.35, color='#e45756',
        label=f'Terslik: PM2.5 > PM10 (n={stage5.tr_int(len(viol))}, %{stage5.tr_float(100 * len(viol) / len(both_pm))})',
    )
    ceil_pts = both_pm[(both_pm['PM2.5'] >= 999) | (both_pm['PM10'] >= 999)]
    if len(ceil_pts) > 0:
        axes[0].scatter(
            ceil_pts['PM10'], ceil_pts['PM2.5'],
            s=45, marker='*', color='#111827', zorder=5,
            label=f'Tavan gözlem (>=999, n={len(ceil_pts)})',
        )
    axes[0].plot([0, 1000], [0, 1000], color='black', linestyle='--', linewidth=1.2, label='Fiziksel Sınır (PM2.5 = PM10)')
    axes[0].set_xlim(0, 1020)
    axes[0].set_ylim(0, 1020)
    axes[0].set_title('A) Saatlik PM2.5 ve PM10 Fiziksel Tutarlılık ve Tavan Değerler')
    axes[0].set_xlabel('Saatlik PM10 (µg/m³)')
    axes[0].set_ylabel('Saatlik PM2.5 (µg/m³)')
    axes[0].legend(loc='upper left', fontsize=8)
    axes[0].grid(alpha=0.25)

    wspm_bins = pd.cut(
        daily['wspm_mean'],
        bins=[-0.01, 1.0, 1.5, 2.0, 3.0, 20.0],
        labels=['<=1.0\n(Durgun)', '1.0-1.5', '1.5-2.0', '2.0-3.0', '>3.0\n(Rüzgarlı)'],
    )
    w_groups = [
        daily.loc[(wspm_bins == lbl) & daily['target_pm25_next_day'].notna(), 'target_pm25_next_day'].to_numpy()
        for lbl in ['<=1.0\n(Durgun)', '1.0-1.5', '1.5-2.0', '2.0-3.0', '>3.0\n(Rüzgarlı)']
    ]
    bp2 = axes[1].boxplot(
        w_groups,
        tick_labels=['<=1.0\n(Durgun)', '1.0-1.5', '1.5-2.0', '2.0-3.0', '>3.0\n(Rüzgarlı)'],
        patch_artist=True,
        showfliers=True,
        flierprops={'marker': '.', 'markersize': 3, 'alpha': 0.3},
    )
    for patch in bp2['boxes']:
        patch.set_facecolor('#72b7b2')
        patch.set_alpha(0.85)
    axes[1].set_title('B) Günlük Rüzgar Hızı (WSPM) Dilimlerine Göre Ertesi Gün PM2.5')
    axes[1].set_xlabel('Günlük Ortalama Rüzgar Hızı WSPM (m/s)')
    axes[1].set_ylabel('Ertesi Gün PM2.5 (µg/m³)')
    axes[1].grid(axis='y', alpha=0.25)
    fig.tight_layout()
    fig5_path = output_dir / 'fig5_anomalies_and_physical_consistency.png'
    fig.savefig(fig5_path, dpi=160, metadata={'Software': 'refresh_stage5_figures.py'})
    plt.close(fig)

    return [fig2_path.relative_to(ROOT).as_posix(), fig5_path.relative_to(ROOT).as_posix()]


def main() -> None:
    paths = refresh_figures()
    print('Refreshed Stage 5 figures:', ', '.join(paths))


if __name__ == '__main__':
    main()

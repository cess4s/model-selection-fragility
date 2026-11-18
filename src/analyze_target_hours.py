"""Measure how observed missing-hour patterns alter complete PM2.5 daily means."""

from pathlib import Path

import numpy as np
import pandas as pd

from rawdata import load_hourly_data


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'reports' / 'stage6'
HOUR_COUNTS = (18, 21, 23)
END_EXCLUSIVE = pd.Timestamp('2015-06-01')


def summarize(differences):
    absolute = np.abs(differences)
    return {
        'simulated_days': len(differences),
        'mean_difference_ug_m3': float(np.mean(differences)),
        'mean_absolute_difference_ug_m3': float(np.mean(absolute)),
        'median_absolute_difference_ug_m3': float(np.median(absolute)),
        'p95_absolute_difference_ug_m3': float(np.quantile(absolute, 0.95)),
        'fraction_partial_mean_above_full': float(np.mean(differences > 0)),
    }


def main():
    hourly, _, _, _ = load_hourly_data(ROOT)
    hourly = hourly.loc[hourly['date'].lt(END_EXCLUSIVE)].copy()
    panel = hourly.pivot(index=['station', 'date'], columns='hour', values='PM2.5')
    assert panel.columns.tolist() == list(range(24))
    observed = panel.notna()
    counts = observed.sum(axis=1)
    assert len(panel) == hourly.groupby(['station', 'date']).ngroups
    assert (counts <= 24).all()
    complete = panel.loc[counts.eq(24)]
    assert len(complete) > 0

    by_hour = hourly.groupby('hour')['PM2.5'].agg(total_hours='size', missing_hours=lambda x: int(x.isna().sum()))
    by_hour['missing_fraction'] = by_hour['missing_hours'] / by_hour['total_hours']
    by_hour.index.name = 'hour_local'
    by_hour.reset_index().to_csv(OUTPUT / 'target_hours_missing_by_hour.csv', index=False, float_format='%.12g')

    results = []
    for hours in HOUR_COUNTS:
        patterns = observed.loc[counts.eq(hours)]
        assert len(patterns) > 0, f'No real missing-hour patterns for {hours} hours'
        values = []
        for station, station_complete in complete.groupby(level='station', sort=True):
            station_patterns = patterns.loc[patterns.index.get_level_values('station') == station]
            if station_patterns.empty:
                station_patterns = patterns
            masks = station_patterns.to_numpy(dtype=bool)
            chosen = masks[np.arange(len(station_complete)) % len(masks)]
            full = station_complete.to_numpy(dtype=float)
            partial_mean = np.where(chosen, full, 0).sum(axis=1) / hours
            difference = partial_mean - full.mean(axis=1)
            assert chosen.sum(axis=1).min() == chosen.sum(axis=1).max() == hours
            values.append(difference)
            results.append({'station': station, 'retained_hours': hours,
                            'source_pattern_days': len(station_patterns), **summarize(difference)})
        results.append({'station': 'all_stations', 'retained_hours': hours,
                        'source_pattern_days': len(patterns), **summarize(np.concatenate(values))})

    summary = pd.DataFrame(results)
    summary.to_csv(OUTPUT / 'target_hours_simulation.csv', index=False, float_format='%.12g')
    lines = [
        '# Daily PM2.5 target sensitivity to missing hours', '',
        'The source is the manifest-verified hourly archive restricted to dates before 2015-06-01, the first '
        'pilot forward month. The first table counts missing PM2.5 observations '
        'at each local clock hour across all 12 stations in this interval. The second table simulates partial '
        'observation on station-days whose 24 PM2.5 hours are genuinely observed.', '',
        'For each retained-hour count, the script selects the observed-hour patterns from real incomplete '
        'station-days with exactly that count. It sorts complete days and source patterns by date and cycles '
        'through same-station patterns deterministically. A pooled pattern fallback is used only if a station '
        'has no pattern at that count. The partial mean uses the selected hours, and the difference equals '
        'partial mean minus the original 24-hour mean on the same station-day. Every complete day is used once '
        'per retained-hour count. This is a sensitivity simulation, so its results describe the chosen pattern '
        'assignment and the distribution of complete days.', '',
        '| Retained hours | Complete days simulated | Source pattern days | Mean difference | Mean absolute difference | 95th percentile absolute difference |',
        '|---:|---:|---:|---:|---:|---:|',
    ]
    for row in summary.loc[summary.station.eq('all_stations')].itertuples(index=False):
        lines.append(f'| {row.retained_hours} | {row.simulated_days} | {row.source_pattern_days} | '
                     f'{row.mean_difference_ug_m3:+.3f} | {row.mean_absolute_difference_ug_m3:.3f} | '
                     f'{row.p95_absolute_difference_ug_m3:.3f} |')
    lines += ['', 'All differences are in µg/m³. Station-level results are in '
              '[target_hours_simulation.csv](target_hours_simulation.csv). Missingness by clock hour is in '
              '[target_hours_missing_by_hour.csv](target_hours_missing_by_hour.csv).', '',
              'The unobserved hours of genuinely incomplete days have unknown PM2.5 values, so this simulation '
              'cannot measure their true 24-hour means or establish that missingness is random. Cycling patterns '
              'across complete days preserves the observed hour combinations, while it may miss associations '
              'between high pollution and sensor outages. Only 19 source days have exactly 18 observed hours '
              'before the first forward month, with some stations contributing one pattern, so the 18-hour '
              'simulation is particularly sensitive to this pattern choice. The 18-hour threshold remains '
              'the recorded pilot rule.', '',
              'Run `python src/analyze_target_hours.py` from the repository root.', '']
    (OUTPUT / 'target_hours.md').write_text('\n'.join(lines), encoding='utf-8')
    print('Wrote target-hours missingness and simulation results.')


if __name__ == '__main__':
    main()

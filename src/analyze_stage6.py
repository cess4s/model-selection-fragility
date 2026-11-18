"""Reproduce retrospective coverage and sensitivity analyses for Stage 6."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rawdata import MIN_PM25_HOURS, load_hourly_data


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / 'reports' / 'stage6'
PREDICTIONS_PATH = REPORT_DIR / 'predictions.csv'
METRICS_PATH = REPORT_DIR / 'metrics.csv'
SPLITS_PATH = REPORT_DIR / 'splits.csv'
CONFIG_PATH = ROOT / 'configs' / 'stage6.json'
THRESHOLDS = (18, 21, 24)
KEYS = ['station', 'target_date']
GROUPS = ['selection_month', 'model', 'phase']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def event_scores(observed, forecast, errors):
    observed = np.asarray(observed, dtype=bool)
    forecast = np.asarray(forecast, dtype=bool)
    errors = np.asarray(errors, dtype=float)
    hits = int((observed & forecast).sum())
    misses = int((observed & ~forecast).sum())
    false_alarms = int((~observed & forecast).sum())
    correct_negatives = int((~observed & ~forecast).sum())
    observed_events = hits + misses
    forecast_events = hits + false_alarms
    bias = float(errors[observed].mean()) if observed_events else np.nan
    return {
        'observed_event_count': observed_events,
        'forecast_event_count': forecast_events,
        'hits': hits,
        'misses': misses,
        'false_alarms': false_alarms,
        'correct_negatives': correct_negatives,
        'probability_of_detection': hits / observed_events if observed_events else np.nan,
        'false_alarm_ratio': false_alarms / forecast_events if forecast_events else np.nan,
        'observed_event_signed_bias': bias,
    }


def check_event_scores():
    hand = event_scores([True, True, False, False], [True, False, True, False], [2, -2, 3, 4])
    require(hand == {
        'observed_event_count': 2, 'forecast_event_count': 2, 'hits': 1, 'misses': 1,
        'false_alarms': 1, 'correct_negatives': 1, 'probability_of_detection': 0.5,
        'false_alarm_ratio': 0.5, 'observed_event_signed_bias': 0.0,
    }, 'Hand calculation for event verification metrics failed.')
    zero = event_scores([False, False], [False, False], [0, 0])
    require(np.isnan(zero['probability_of_detection']) and np.isnan(zero['false_alarm_ratio'])
            and np.isnan(zero['observed_event_signed_bias']),
            'Undefined event rates and bias must remain blank for zero denominators.')


def calendar_blocks(start, end, width_days=7):
    blocks = []
    cursor = pd.Timestamp(start)
    end = pd.Timestamp(end)
    while cursor < end:
        block_end = min(cursor + pd.Timedelta(days=width_days), end)
        blocks.append((cursor, block_end))
        cursor = block_end
    require(bool(blocks) and blocks[0][0] == pd.Timestamp(start) and blocks[-1][1] == end,
            'Calendar blocks do not match the requested interval bounds.')
    require(all(left[1] == right[0] for left, right in zip(blocks, blocks[1:])),
            'Calendar blocks contain a gap or overlap.')
    require(sum((right - left).days for left, right in blocks) == (end - pd.Timestamp(start)).days,
            'Calendar block lengths do not cover the interval exactly.')
    return blocks


def station_macro_mae(frame):
    data = frame.assign(absolute_error=(frame['y_pred'] - frame['y_true']).abs())
    by_station = data.groupby(['model', 'station'], sort=False)['absolute_error'].mean()
    return by_station.groupby(level='model', sort=False).mean()


def main():
    check_event_scores()
    config = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
    min_hours = int(config['dates']['min_target_pm25_hours'])
    require(min_hours == MIN_PM25_HOURS, 'Stage 6 minimum target hours do not match rawdata.py.')
    tolerance = config['reproducibility']
    rtol, atol = float(tolerance['rtol']), float(tolerance['atol'])

    predictions = pd.read_csv(PREDICTIONS_PATH, parse_dates=['date', 'target_date'])
    committed_metrics = pd.read_csv(METRICS_PATH)
    splits = pd.read_csv(SPLITS_PATH, parse_dates=['start_inclusive', 'end_exclusive'])
    raw, _, _, _ = load_hourly_data(ROOT)
    target_hours = raw.groupby(['station', 'date'], as_index=False).agg(
        valid_pm25_hours=('PM2.5', 'count'), raw_pm25_mean=('PM2.5', 'mean')
    ).rename(columns={'date': 'target_date'})
    raw_stations = set(raw['station'].unique())

    forward = predictions.loc[predictions['phase'].eq('forward')].copy()
    require(not forward.duplicated([*GROUPS, *KEYS]).any(), 'Duplicate forward prediction keys.')
    require(np.isfinite(forward[['y_true', 'y_pred']].to_numpy(dtype=float)).all(),
            'Forward predictions contain non-finite targets or predictions.')
    forward = forward.merge(target_hours, on=KEYS, how='left', validate='many_to_one')
    require(forward['valid_pm25_hours'].notna().all(), 'Prediction target keys missing in raw archive.')
    require(forward['valid_pm25_hours'].ge(min_hours).all(), 'A scored prediction has an invalid raw target.')
    require(np.isclose(forward['y_true'], forward['raw_pm25_mean'], rtol=rtol, atol=atol).all(),
            'Prediction y_true differs from raw target-day mean.')

    # Each model must score the same station/target keys and targets within a month.
    for month, rows in forward.groupby('selection_month', sort=False):
        reference = rows.loc[rows['model'].eq('Persistence'), KEYS + ['y_true']].sort_values(KEYS).reset_index(drop=True)
        for model, model_rows in rows.groupby('model', sort=False):
            actual = model_rows[KEYS + ['y_true']].sort_values(KEYS).reset_index(drop=True)
            pd.testing.assert_frame_equal(actual, reference, check_dtype=False,
                                          obj=f'{month} {model} forward target grid')

    coverage_records = []
    score_records = []
    comparison_records = []
    negative_records = []
    event_records = []
    block_records = []
    for month, rows in forward.groupby('selection_month', sort=False):
        split = splits.loc[splits['selection_month'].eq(month) & splits['split'].eq('forward')]
        require(len(split) == 1, f'{month}: expected one recorded forward split.')
        split = split.iloc[0]
        calendar_days = int((split['end_exclusive'] - split['start_inclusive']).days)
        expected_stations = int(split['expected_stations'])
        require(len(raw_stations) == expected_stations,
                f'{month}: raw archive station count differs from recorded expected_stations.')
        require(set(rows['station'].unique()) == raw_stations,
                f'{month}: forward predictions do not cover the raw archive station set.')
        require(rows['target_date'].ge(split['start_inclusive']).all()
                and rows['target_date'].lt(split['end_exclusive']).all(),
                f'{month}: forward target dates fall outside recorded split bounds.')
        potential = calendar_days * expected_stations
        observed_hours = target_hours.loc[
            target_hours['target_date'].ge(split['start_inclusive'])
            & target_hours['target_date'].lt(split['end_exclusive'])
            & target_hours['station'].isin(raw_stations)
        ]
        refit_split = splits.loc[splits['selection_month'].eq(month) & splits['split'].eq('refit')]
        require(len(refit_split) == 1, f'{month}: expected one recorded refit split.')
        refit_split = refit_split.iloc[0]
        refit_hours = target_hours.loc[
            target_hours['target_date'].ge(refit_split['start_inclusive'])
            & target_hours['target_date'].lt(refit_split['end_exclusive'])
            & target_hours['station'].isin(raw_stations)
            & target_hours['valid_pm25_hours'].ge(min_hours)
        ].copy()
        require(refit_hours['target_date'].ge(refit_split['start_inclusive']).all()
                and refit_hours['target_date'].lt(refit_split['end_exclusive']).all(),
                f'{month}: refit threshold dates fall outside recorded split bounds.')
        require(len(refit_hours) == int(refit_split['n_rows'])
                and refit_hours['station'].nunique() == int(refit_split['n_stations']),
                f'{month}: raw >=18-hour refit counts differ from recorded split.')
        event_cutoff = float(refit_hours['raw_pm25_mean'].quantile(0.9, interpolation='linear'))
        validation_winners = committed_metrics.loc[
            committed_metrics['selection_month'].eq(month)
            & committed_metrics['phase'].eq('validation')
            & committed_metrics['scope'].eq('all_stations')
            & committed_metrics['validation_winner'].astype(str).str.lower().eq('true'), 'model'
        ].tolist()
        require(len(validation_winners) == 1, f'{month}: expected one validation-selected model.')
        winner = validation_winners[0]

        baseline_predictions = rows.loc[rows['model'].eq('Persistence')]
        predicted_keys = set(map(tuple, baseline_predictions[KEYS].itertuples(index=False, name=None)))
        eligible_18 = observed_hours.loc[observed_hours['valid_pm25_hours'].ge(min_hours)]
        raw_eligible_keys = set(map(tuple, eligible_18[KEYS].itertuples(index=False, name=None)))
        require(raw_eligible_keys == predicted_keys,
                f'{month}: raw >=18-hour eligible keys differ from forward predictions.')
        require(len(baseline_predictions) == int(split['n_rows'])
                and baseline_predictions['station'].nunique() == expected_stations,
                f'{month}: >=18-hour raw counts differ from recorded forward split.')

        for model, model_rows in rows.groupby('model', sort=False):
            observed_event = model_rows['y_true'].ge(event_cutoff)
            forecast_event = model_rows['y_pred'].ge(event_cutoff)
            values = event_scores(observed_event, forecast_event,
                                  model_rows['y_pred'].to_numpy() - model_rows['y_true'].to_numpy())
            event_records.append({
                'selection_month': month,
                'event_cutoff_q90': event_cutoff,
                'cutoff_method': 'pooled valid refit station-days; linear quantile; inclusive event rule',
                'refit_start_inclusive': refit_split['start_inclusive'].date().isoformat(),
                'refit_end_exclusive': refit_split['end_exclusive'].date().isoformat(),
                'refit_station_days': len(refit_hours),
                'model': model,
                'forward_station_days': len(model_rows),
                **values,
            })

        blocks = calendar_blocks(split['start_inclusive'], split['end_exclusive'])
        original_counts = rows.groupby('model', sort=False).size()
        for block_number, (block_start, block_end) in enumerate(blocks, start=1):
            removed_mask = rows['target_date'].ge(block_start) & rows['target_date'].lt(block_end)
            removed = rows.loc[removed_mask].copy()
            retained = rows.loc[~removed_mask].copy()
            removed_dates = set(removed['target_date'].unique())
            require(removed_dates.issubset(set(pd.date_range(block_start, block_end - pd.Timedelta(days=1), freq='D'))),
                    f'{month} block {block_number}: removed dates extend outside block bounds.')
            removed_keys = set(map(tuple, rows.loc[removed_mask & rows['model'].eq('Persistence'), KEYS].itertuples(index=False, name=None)))
            retained_keys = set(map(tuple, rows.loc[~removed_mask & rows['model'].eq('Persistence'), KEYS].itertuples(index=False, name=None)))
            require(removed_keys.isdisjoint(retained_keys) and removed_keys | retained_keys == predicted_keys,
                    f'{month} block {block_number}: removed and retained keys do not partition the original keys.')
            removed_counts = removed.groupby('model', sort=False).size()
            retained_counts = retained.groupby('model', sort=False).size()
            require((removed_counts.add(retained_counts, fill_value=0).reindex(original_counts.index)
                     == original_counts).all(),
                    f'{month} block {block_number}: removed plus retained counts differ from baseline.')
            retained_scores = station_macro_mae(retained)
            require('Persistence' in retained_scores.index and retained_scores.notna().all(),
                    f'{month} block {block_number}: retained macro-MAE scores are missing.')
            retained_event_scores = {}
            for model, model_rows in retained.groupby('model', sort=False):
                observed_event = model_rows['y_true'].ge(event_cutoff)
                forecast_event = model_rows['y_pred'].ge(event_cutoff)
                retained_event_scores[model] = event_scores(observed_event, forecast_event, np.zeros(len(model_rows)))
            persistence_pod = retained_event_scores['Persistence']['probability_of_detection']
            for model in retained_scores.index:
                model_event = retained_event_scores[model]
                model_pod = model_event['probability_of_detection']
                block_records.append({
                    'selection_month': month,
                    'block_number': block_number,
                    'removed_start_inclusive': block_start.date().isoformat(),
                    'removed_end_exclusive': block_end.date().isoformat(),
                    'removed_calendar_days': (block_end - block_start).days,
                    'is_short_final_block': block_number == len(blocks) and (block_end - block_start).days < 7,
                    'event_cutoff_q90_fixed': event_cutoff,
                    'refit_event_cutoff_unchanged': True,
                    'model': model,
                    'removed_station_days': int(removed_counts.get(model, 0)),
                    'retained_station_days': int(retained_counts.get(model, 0)),
                    'original_station_days': int(original_counts[model]),
                    'removed_stations': removed.loc[removed['model'].eq(model), 'station'].nunique(),
                    'retained_stations': retained.loc[retained['model'].eq(model), 'station'].nunique(),
                    'retained_macro_mae': float(retained_scores[model]),
                    'retained_persistence_macro_mae': float(retained_scores['Persistence']),
                    'retained_macro_mae_minus_persistence': float(retained_scores[model] - retained_scores['Persistence']),
                    'retained_observed_event_count': model_event['observed_event_count'],
                    'retained_forecast_event_count': model_event['forecast_event_count'],
                    'retained_hits': model_event['hits'],
                    'retained_probability_of_detection': model_pod,
                    'retained_persistence_hits': retained_event_scores['Persistence']['hits'],
                    'retained_persistence_probability_of_detection': persistence_pod,
                    'retained_probability_of_detection_minus_persistence': (
                        model_pod - persistence_pod if pd.notna(model_pod) and pd.notna(persistence_pod) else np.nan
                    ),
                })

        for threshold in THRESHOLDS:
            eligible = observed_hours.loc[observed_hours['valid_pm25_hours'].ge(threshold)]
            coverage_records.append({
                'selection_month': month,
                'minimum_valid_hours': threshold,
                'calendar_days': calendar_days,
                'expected_stations': expected_stations,
                'potential_station_days': potential,
                'valid_target_station_days': len(eligible),
                'coverage_fraction': len(eligible) / potential if potential else np.nan,
                'stations_with_valid_targets': eligible['station'].nunique(),
            })

            selected = rows.loc[rows['valid_pm25_hours'].ge(threshold)].copy()
            selected['absolute_error'] = (selected['y_pred'] - selected['y_true']).abs()
            station_mae = selected.groupby(['model', 'station'], sort=False)['absolute_error'].mean()
            model_mae = station_mae.groupby(level='model', sort=False).mean()
            model_rows = selected.groupby('model', sort=False).size()
            model_stations = station_mae.groupby(level='model', sort=False).size()
            for model, macro_mae in model_mae.items():
                score_records.append({
                    'selection_month': month, 'minimum_valid_hours': threshold, 'model': model,
                    'macro_mae': macro_mae, 'n_rows': int(model_rows[model]),
                    'n_stations': int(model_stations[model]),
                    'potential_station_days': potential,
                    'coverage_fraction': len(eligible) / potential if potential else np.nan,
                })
            require(winner in model_mae.index and 'Persistence' in model_mae.index,
                    f'{month} ≥{threshold} hours: selected model or Persistence has no scores.')
            best_model = model_mae.idxmin()
            selected_mae = float(model_mae[winner])
            persistence_mae = float(model_mae['Persistence'])
            best_mae = float(model_mae[best_model])
            comparison_records.append({
                'selection_month': month, 'minimum_valid_hours': threshold,
                'validation_selected_model': winner, 'selected_macro_mae': selected_mae,
                'persistence_macro_mae': persistence_mae,
                'selected_minus_persistence': selected_mae - persistence_mae,
                'retrospective_forward_best_model': best_model,
                'retrospective_forward_best_macro_mae': best_mae,
                'selected_minus_retrospective_best': selected_mae - best_mae,
                'comparison_scope': 'same station/target-date keys and y_true; best is retrospective',
                'n_rows_per_model': int(model_rows[winner]), 'n_stations': int(model_stations[winner]),
            })

            if threshold == min_hours:
                ridge_rows = selected.loc[selected['model'].eq('Ridge')]
                clipped = ridge_rows['y_pred'].clip(lower=0)
                clipped_station_mae = (ridge_rows.assign(clipped_absolute_error=(clipped - ridge_rows['y_true']).abs())
                                       .groupby('station', sort=False)['clipped_absolute_error'].mean())
                negative_records.append({
                    'selection_month': month, 'model': 'Ridge',
                    'negative_prediction_count': int(ridge_rows['y_pred'].lt(0).sum()),
                    'n_predictions': len(ridge_rows), 'raw_macro_mae': float(model_mae['Ridge']),
                    'zero_clipped_macro_mae_post_hoc': float(clipped_station_mae.mean()),
                    'clipping_label': 'post hoc sensitivity; clipping was not part of the original pilot',
                })

    # Compare reproducible >=18 forward scores against the committed baseline metrics.
    baseline = pd.DataFrame(score_records)
    baseline = baseline.loc[baseline['minimum_valid_hours'].eq(min_hours)].merge(
        committed_metrics.loc[committed_metrics['phase'].eq('forward')
                              & committed_metrics['scope'].eq('all_stations'),
                              ['selection_month', 'model', 'mae', 'n_rows', 'n_stations']],
        on=['selection_month', 'model'], how='outer', validate='one_to_one', indicator=True
    )
    require(baseline['_merge'].eq('both').all(), 'Recomputed >=18 score set differs from committed metrics.')
    require(np.allclose(baseline['macro_mae'], baseline['mae'], rtol=rtol, atol=atol),
            'Recomputed >=18 MAE differs from committed metrics beyond recorded tolerance.')
    require(baseline['n_rows_x'].eq(baseline['n_rows_y']).all()
            and baseline['n_stations_x'].eq(baseline['n_stations_y']).all(),
            'Recomputed >=18 sample counts differ from committed metrics.')

    coverage = pd.DataFrame(coverage_records)
    scores = pd.DataFrame(score_records).sort_values(['selection_month', 'minimum_valid_hours', 'model'])
    comparisons = pd.DataFrame(comparison_records).sort_values(['selection_month', 'minimum_valid_hours'])
    negatives = pd.DataFrame(negative_records).sort_values('selection_month')
    coverage.to_csv(REPORT_DIR / 'analysis_coverage.csv', index=False, float_format='%.12g')
    scores.to_csv(REPORT_DIR / 'analysis_forward_scores.csv', index=False, float_format='%.12g')
    comparisons.to_csv(REPORT_DIR / 'analysis_comparisons.csv', index=False, float_format='%.12g')
    negatives.to_csv(REPORT_DIR / 'analysis_ridge_clipping.csv', index=False, float_format='%.12g')
    events = pd.DataFrame(event_records).sort_values(['selection_month', 'model'])
    events.to_csv(REPORT_DIR / 'analysis_high_events.csv', index=False, float_format='%.12g')
    block_sensitivity = pd.DataFrame(block_records).sort_values(
        ['selection_month', 'block_number', 'model'])
    block_sensitivity.to_csv(REPORT_DIR / 'analysis_block_sensitivity.csv', index=False, float_format='%.12g')
    write_note(coverage, scores, comparisons, negatives, events, block_sensitivity, rtol, atol)
    print('Stage 6 analysis complete: reports/stage6/analysis.md and six CSV tables.')
    print(f'Baseline >=18 metrics matched committed metrics within rtol={rtol:g}, atol={atol:g}.')


def write_note(coverage, scores, comparisons, negatives, events, block_sensitivity, rtol, atol):
    lines = [
        '# Stage 6 pilot: retrospective coverage and sensitivity analysis', '',
        '## Methods', '',
        'This analysis reuses the fixed June, September, and December 2015 Stage 6 predictions and fits no models. '
        'The verified local `data/raw/beijing.zip` hourly archive supplies valid PM2.5 observation counts on each '
        'target date. These counts are joined to predictions on `(station, target_date)`. The raw archive validates '
        'each forward `y_true` against the target-day PM2.5 mean. For each hour threshold (18, 21, 24), models are '
        'evaluated on the same target keys within each month. MAE is computed per station and averaged equally across '
        'stations. Coverage denominators use calendar days in the recorded forward split multiplied by the expected '
        'station count, which is checked against the raw archive.', '',
        'For high-event verification, each month has one cutoff equal to the pooled station-day 90th percentile of '
        'valid raw PM2.5 means in its recorded refit target-date interval. The refit sample uses the existing 18-hour '
        'target rule and linear quantile interpolation. We apply the fixed monthly cutoff inclusively to both observed '
        '`y_true` and forecast `y_pred`. Forward values do not contribute to cutoff selection. Event counts and rates '
        'pool station-days. POD is hits divided by hits plus misses. FAR is false alarms divided by hits plus false '
        'alarms. These contingency-table definitions follow the [ECMWF forecast verification guide](https://confluence.ecmwf.int/pages/viewpage.action?pageId=333775635). '
        'Signed bias is the mean `y_pred - y_true` over observed high-event station-days.', '',
        'For leave-one-calendar-block-out sensitivity, we remove all stations jointly for consecutive seven-day '
        'target-date blocks starting on the first of each forward month. The final block ends at the recorded '
        'exclusive split boundary and is marked when shorter than seven days. We recompute station-macro MAE and '
        'pooled event detection on retained ≥18-hour predictions. Each block uses the same fixed monthly refit q90 '
        'cutoff as the full-month event analysis.', '',
        'The validation-selected model comes from the original Stage 6 validation metrics at the configured 18-hour '
        'rule. Its forward differences from Persistence and from the best model observed in that same forward month '
        'use paired station/target keys and common targets. The forward best is retrospective. Ridge clipping is a '
        'post hoc sensitivity calculation. Original predictions are preserved.', '',
        '## Results', '',
        'The computed tables are in [analysis_coverage.csv](analysis_coverage.csv), '
        '[analysis_forward_scores.csv](analysis_forward_scores.csv), '
        '[analysis_comparisons.csv](analysis_comparisons.csv), and '
        '[analysis_ridge_clipping.csv](analysis_ridge_clipping.csv). High-event results are in '
        '[analysis_high_events.csv](analysis_high_events.csv), and '
        '[analysis_block_sensitivity.csv](analysis_block_sensitivity.csv).', '',
        '### Forward sample coverage', '',
        '| Month | Valid-hour rule | Valid target station-days / potential | Coverage | Stations |',
        '|---|---:|---:|---:|---:|',
    ]
    for row in coverage.itertuples(index=False):
        lines.append(f'| {row.selection_month} | ≥{row.minimum_valid_hours} | {row.valid_target_station_days}/{row.potential_station_days} | {row.coverage_fraction:.1%} | {row.stations_with_valid_targets}/{row.expected_stations} |')
    lines.extend(['', '### Forward model scores', '',
                  '| Month | Hours | Model | Station-macro MAE (µg/m³) | Station-days | Stations |',
                  '|---|---:|---|---:|---:|---:|'])
    for row in scores.itertuples(index=False):
        lines.append(f'| {row.selection_month} | ≥{row.minimum_valid_hours} | {row.model} | {row.macro_mae:.3f} | {row.n_rows} | {row.n_stations} |')
    lines.extend(['', '### Selection, retrospective best, and Ridge clipping', '',
                  '| Month | Hours | Validation pick | Pick − Persistence | Pick − forward best (retrospective) |',
                  '|---|---:|---|---:|---:|'])
    for row in comparisons.itertuples(index=False):
        lines.append(f'| {row.selection_month} | ≥{row.minimum_valid_hours} | {row.validation_selected_model} | {row.selected_minus_persistence:+.3f} | {row.selected_minus_retrospective_best:+.3f} ({row.retrospective_forward_best_model}) |')
    lines.extend(['', '| Month | Negative Ridge predictions | Raw MAE | Zero-clipped MAE (post hoc) |',
                  '|---|---:|---:|---:|'])
    for row in negatives.itertuples(index=False):
        lines.append(f'| {row.selection_month} | {row.negative_prediction_count}/{row.n_predictions} | {row.raw_macro_mae:.3f} | {row.zero_clipped_macro_mae_post_hoc:.3f} |')
    lines.extend(['', '### High-PM2.5 event verification', '',
                  'Counts and rates below pool station-days. The existing macro-MAE gives stations equal weight. '
                  'Observed and forecast events use the same monthly refit cutoff.', '',
                  '| Month | Model | Refit Q90 (µg/m³) | Refit station-days | Observed / forecast events | Hits / misses / false alarms / correct negatives | POD | FAR | Bias on observed events (µg/m³) |',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|'])
    for row in events.itertuples(index=False):
        pod = f'{row.probability_of_detection:.3f}' if pd.notna(row.probability_of_detection) else 'undefined'
        far = f'{row.false_alarm_ratio:.3f}' if pd.notna(row.false_alarm_ratio) else 'undefined'
        bias = f'{row.observed_event_signed_bias:+.3f}' if pd.notna(row.observed_event_signed_bias) else 'undefined'
        lines.append(f'| {row.selection_month} | {row.model} | {row.event_cutoff_q90:.3f} | {row.refit_station_days} | {row.observed_event_count} / {row.forecast_event_count} | {row.hits} / {row.misses} / {row.false_alarms} / {row.correct_negatives} | {pod} | {far} | {bias} |')
    baseline_scores = scores.loc[scores['minimum_valid_hours'].eq(MIN_PM25_HOURS)]
    baseline_persistence = baseline_scores.loc[baseline_scores['model'].eq('Persistence')].set_index('selection_month')['macro_mae']
    lines.extend(['', '### Full-month baseline and block sensitivity', '',
                  'The full-month baseline below uses ≥18-hour station-days. Block results remove one interval at a '
                  'time across all stations and retain the fixed monthly q90 cutoff. The paired MAE difference is '
                  'model minus Persistence on the same retained station-days.', '',
                  '| Month | Model | Baseline macro-MAE | Baseline minus Persistence | Observed events | Hits | POD |',
                  '|---|---|---:|---:|---:|---:|---:|'])
    for row in baseline_scores.itertuples(index=False):
        event = events.loc[events['selection_month'].eq(row.selection_month) & events['model'].eq(row.model)].iloc[0]
        lines.append(f'| {row.selection_month} | {row.model} | {row.macro_mae:.3f} | {row.macro_mae - baseline_persistence[row.selection_month]:+.3f} | {event.observed_event_count} | {event.hits} | {event.probability_of_detection:.3f} |')

    june_ridge = block_sensitivity.loc[
        block_sensitivity['selection_month'].eq('2015-06') & block_sensitivity['model'].eq('Ridge'),
        'retained_macro_mae_minus_persistence']
    june_ridge_full = float(baseline_scores.loc[
        baseline_scores['selection_month'].eq('2015-06') & baseline_scores['model'].eq('Ridge'), 'macro_mae'].iloc[0]
    ) - float(baseline_persistence['2015-06'])
    june_lower = int(june_ridge.lt(0).sum())
    dec_rf = block_sensitivity.loc[
        block_sensitivity['selection_month'].eq('2015-12') & block_sensitivity['model'].eq('Random Forest')]
    dec_pod_difference = (dec_rf['retained_persistence_probability_of_detection']
                          - dec_rf['retained_probability_of_detection']).dropna()
    dec_rf_baseline = events.loc[
        events['selection_month'].eq('2015-12') & events['model'].eq('Random Forest')].iloc[0]
    dec_persistence_baseline = events.loc[
        events['selection_month'].eq('2015-12') & events['model'].eq('Persistence')].iloc[0]
    dec_full_pod_difference = (dec_persistence_baseline['probability_of_detection']
                               - dec_rf_baseline['probability_of_detection'])
    dec_persistence_higher = int(dec_pod_difference.gt(0).sum())
    lines.extend(['', f'Across the June block removals, Ridge-minus-Persistence macro-MAE ranged from '
                  f'{june_ridge.min():+.3f} to {june_ridge.max():+.3f} µg/m³. The full-month difference was '
                  f'{june_ridge_full:+.3f}, and Ridge had lower retained MAE in {june_lower} of {len(june_ridge)} blocks. '
                  f'Across December block removals, Persistence-minus-Random-Forest POD ranged from '
                  f'{dec_pod_difference.min():+.3f} to {dec_pod_difference.max():+.3f}. The full-month difference '
                  f'was {dec_full_pod_difference:+.3f}, and Persistence POD was higher in '
                  f'{dec_persistence_higher} of {len(dec_pod_difference)} blocks with defined rates.', ''])
    lines.extend(['', '## Interpretation and limits', '',
                  'Coverage and the set of scored station-days change with the month and the minimum-hours rule. '
                  'Score differences across thresholds therefore include sample-composition changes. The forward-best '
                  'comparison is descriptive and selected after each forward month was observed. Zero clipping is an '
                  'exploratory sensitivity calculation. These three months and 12 stations do not establish causal '
                  'effects, general superiority, or population-level model-selection fragility. No uncertainty '
                  'intervals are estimated here. The q90 event threshold is an exploratory sample-relative '
                  'classification and has no clinical or regulatory meaning. The per-month cutoff and observed event '
                  'prevalence can vary. Station-days share temporal and station-level dependence, and each month '
                  'contains limited data, so these contingency metrics are descriptive. Block-removal results are '
                  'descriptive sensitivity checks. Blocks are dependent through the time series and stations. The '
                  'five blocks per month do not support confidence intervals or claims of independent replication '
                  'or generalization.', '',
                  'The analysis checks common station/target keys and `y_true` across models. It verifies all '
                  'recomputed ≥18-hour forward MAEs and counts against `metrics.csv` using configured tolerance '
                  f'`rtol={rtol:g}` and `atol={atol:g}`. Re-run from the repository root with '
                  '`python src/analyze_stage6.py` using the existing project environment.', ''])
    (REPORT_DIR / 'analysis.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()

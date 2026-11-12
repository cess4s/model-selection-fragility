"""Build causal daily features for the seven-day Stage 6 pilot."""
import numpy as np
import pandas as pd

from rawdata import MIN_PM25_HOURS
from stage5 import build_daily_frame, validate_daily_calendar_for_windows

KEYS = ['station', 'date', 'target_date']
TARGET = 'target_pm25_next_day'
PM25 = {'column': 'pm25_mean', 'hours': 'pm25_hours', 'unit': 'µg/m³'}


def build_daily_inputs(hourly: pd.DataFrame, wind_order: list[str]) -> pd.DataFrame:
    daily = build_daily_frame(hourly)
    direction = hourly['wd'].map({name: i for i, name in enumerate(wind_order)})
    unknown = hourly.loc[hourly['wd'].notna() & direction.isna(), 'wd'].unique()
    if len(unknown):
        raise ValueError(f'Bilinmeyen rüzgâr yönleri: {unknown.tolist()}')
    radians = direction * (2 * np.pi / len(wind_order))
    wind = hourly[['station', 'date']].assign(wd_sin=np.sin(radians), wd_cos=np.cos(radians))
    wind = wind.groupby(['station', 'date'], as_index=False)[['wd_sin', 'wd_cos']].mean()
    return daily.merge(wind, on=['station', 'date'], validate='one_to_one')


def build_features(daily: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return eligible keys, X and y, plus the feature names, units and source dates."""
    daily = validate_daily_calendar_for_windows(daily)
    spec = config['features']
    window = spec['history_days']
    window_dates = spec['history_interval']
    values, metadata = {}, []

    def add(name, series, unit, dates):
        values[name] = series
        metadata.append({'feature': name, 'unit': unit, 'dates': dates})

    add('station', daily['station'], 'category', 'd')
    add('month', daily['date'].dt.month, 'category (1–12)', 'd')
    add('day_of_week', daily['date'].dt.dayofweek, 'category (0=Monday)', 'd')
    station = daily['station']

    for source in [PM25, *spec['meteorology']]:
        col, hours, unit = source['column'], source['hours'], source['unit']
        observed = daily[col]
        if source == PM25:
            observed = observed.where(daily[hours].ge(MIN_PM25_HOURS))
        carried = observed.groupby(station).ffill()
        history = carried.groupby(station)
        if source == PM25:
            for lag in spec['pm25_lags_days']:
                date = f'd-{lag}' if lag else 'd'
                add(f'pm25_lag_{lag}', history.shift(lag), unit, f'{date} (ffill ≤ {date})')
            summaries = spec['pm25_summaries']
        else:
            summaries = [spec['meteorology_summary']]

        for summary in summaries:
            rolling = history.rolling(window, min_periods=1)
            statistic = rolling.std(ddof=0) if summary == 'std' else rolling.mean()
            add(f'{col}_{summary}_{window}d', statistic.droplevel(0).reindex(daily.index),
                unit, f'{window_dates} (ffill ≤ each day)')
        add(f'{col}_missing_d', observed.isna().astype(int), 'flag (0/1)', 'd')
        coverage = (daily[hours] / 24).groupby(station).rolling(window, min_periods=window).mean()
        add(f'{col}_coverage_{window}d', coverage.droplevel(0).reindex(daily.index),
            'fraction of hours', window_dates)
        last_observation = daily['date'].where(observed.notna()).groupby(station).ffill()
        add(f'{col}_days_since_observed', (daily['date'] - last_observation).dt.days, 'day', '≤ d')

    matrix = pd.DataFrame(values).assign(
        date=daily['date'], target_date=daily['target_date'], **{TARGET: daily[TARGET]},
        pm25_observed=daily['pm25_mean'].where(daily['pm25_hours'].ge(MIN_PM25_HOURS)),
    )
    full_window = daily.groupby('station').cumcount().ge(window - 1)
    eligible = full_window & matrix['date'].ge(config['dates']['first_feature_date']) & matrix[TARGET].notna()
    return matrix.loc[eligible].reset_index(drop=True), pd.DataFrame(metadata)

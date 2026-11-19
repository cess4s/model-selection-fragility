"""Run Stage 5 raw data diagnostics and exploratory data analysis (EDA)."""
import argparse
import io
import json
import os
import tempfile
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rawdata import build_daily_targets, ensure_output_dirs, load_hourly_data

ROOT = Path(__file__).resolve().parents[1]
DAILY_TARGETS = ROOT / 'data/processed/daily_targets.csv'
REPORT = ROOT / 'reports/stage5'

POLLUTANT_COLS = ['PM2.5', 'PM10', 'SO2', 'NO2', 'CO', 'O3']
AUX_POLLUTANT_COLS = ['PM10', 'SO2', 'NO2', 'CO', 'O3']
MET_NUM_COLS = ['TEMP', 'PRES', 'DEWP', 'RAIN', 'WSPM']
NUMERIC_COLS = POLLUTANT_COLS + MET_NUM_COLS
ID_TIME_COLS = ['No', 'year', 'month', 'day', 'hour', 'station']

# Ölçüm kolonu -> günlük geçerli saat kolonu eşlemesi.
HOURS_COLUMNS = {
    'PM2.5': 'pm25_hours', 'PM10': 'pm10_hours', 'SO2': 'so2_hours', 'NO2': 'no2_hours',
    'CO': 'co_hours', 'O3': 'o3_hours', 'TEMP': 'temp_hours', 'PRES': 'pres_hours',
    'DEWP': 'dewp_hours', 'RAIN': 'rain_hours', 'WSPM': 'wspm_hours', 'wd': 'wd_hours',
}
# Günlük kapsama: geçerli saat / beklenen 24 saat. 18 saat kuralı yalnız PM2.5
# hedefine uygulanır; diğer değişkenlerde kapsama yalnız bilgi amaçlı raporlanır.
COVERAGE_COLUMNS = {
    'pm25_hours': 'pm25_coverage_24h',
    'pm10_hours': 'pm10_coverage_24h',
    'so2_hours': 'so2_coverage_24h',
    'no2_hours': 'no2_coverage_24h',
    'co_hours': 'co_coverage_24h',
    'o3_hours': 'o3_coverage_24h',
    'temp_hours': 'temp_coverage_24h',
    'pres_hours': 'pres_coverage_24h',
    'dewp_hours': 'dewp_coverage_24h',
    'rain_hours': 'rain_coverage_24h',
    'wspm_hours': 'wspm_coverage_24h',
    'wd_hours': 'wd_coverage_24h',
}
# Aşama 4/5 hedef karşılaştırmasında kullanılan açık sayısal tolerans.
TARGET_TOLERANCE = {'rtol': 1e-9, 'atol': 1e-9}

# Isınma (warmup) dönemi sınırı sabiti ve tanımı:
# "Gün d dahil 28 günlük pencere" yorumu benimsenmiştir: ilk 27 özellik günü
# (01–27.03.2013) geçmiş penceresi 28 günden kısa olduğu için ısınma olarak
# dışlanır; d = 2013-03-28 günü [01..28 Mart] arasındaki tam 28 günlük
# pencereyi tamamlayan ilk geçerli özellik günüdür ve ilk değerlendirilen hedef
# günü target_date = 2013-03-29 olur. (Alternatif "ilk 28 özellik günü [01–28 Mart]
# dışlanır, başlangıç d >= 2013-03-29, hedef >= 2013-03-30" yorumunda aday satır
# sayısı 16.819 olur.)
WARMUP_DAYS = 28
WARMUP_EXCLUDED_FEATURE_START = '2013-03-01'
WARMUP_EXCLUDED_FEATURE_END = '2013-03-27'
FIRST_EVAL_FEATURE_DATE = '2013-03-28'
FIRST_EVAL_TARGET_DATE = '2013-03-29'
ALT_STRICT_28_EXCLUDED_FIRST_FEATURE_DATE = '2013-03-29'
ALT_STRICT_28_EXCLUDED_FIRST_TARGET_DATE = '2013-03-30'
WARMUP_INTERPRETATION = (
    'inclusive_day_d_28d_window: gun d dahil 28 gunluk pencere; ilk 27 ozellik gunu '
    '(2013-03-01..2013-03-27) isinma olarak dislanir, ilk degerlendirilen ozellik gunu '
    'd=2013-03-28 (pencere 2013-03-01..2013-03-28) ve ilk hedef gunu d+1=2013-03-29 olur.'
)


def load_raw_data(download: bool = False) -> pd.DataFrame:
    """Ham veriyi ortak modül kurallarıyla okur (Aşama 4 ile birebir aynı).

    Arşiv SHA-256'sı, 12 istasyon, beklenen satır sayısı, tekrarlı istasyon-saat
    anahtarı ve eksik zaman damgası kontrolleri src/rawdata.py üzerinden uygulanır;
    manifest eksikse hash kontrolü sessizce atlanmaz, açık hata verilir.
    """
    data, _, _, _ = load_hourly_data(ROOT, download=download)
    return data


def build_daily_frame(data: pd.DataFrame) -> pd.DataFrame:
    # PM2.5 günlük ortalaması, 18 saat kuralı, ertesi gün hedef eşleştirmesi ve
    # split değerleri Aşama 4 ile aynı ortak fonksiyondan gelir (src/rawdata.py).
    base = build_daily_targets(data)
    ext = data.groupby(['station', 'date'], as_index=False).agg(
        pm10_mean=('PM10', 'mean'),
        pm10_hours=('PM10', 'count'),
        so2_mean=('SO2', 'mean'),
        so2_hours=('SO2', 'count'),
        no2_mean=('NO2', 'mean'),
        no2_hours=('NO2', 'count'),
        co_mean=('CO', 'mean'),
        co_hours=('CO', 'count'),
        o3_mean=('O3', 'mean'),
        o3_hours=('O3', 'count'),
        temp_mean=('TEMP', 'mean'),
        temp_hours=('TEMP', 'count'),
        pres_mean=('PRES', 'mean'),
        pres_hours=('PRES', 'count'),
        dewp_mean=('DEWP', 'mean'),
        dewp_hours=('DEWP', 'count'),
        rain_sum=('RAIN', 'sum'),
        rain_hours=('RAIN', 'count'),
        wspm_mean=('WSPM', 'mean'),
        wspm_hours=('WSPM', 'count'),
        wd_hours=('wd', 'count'),
    )
    # Yağışın tamamı eksik günde toplam sıfır sayılmaz; bilinmez (NaN) kalır.
    # Kısmen gözlenen günlerde toplam yalnız gözlenen saatleri içerir; tam gün
    # yağışı gibi yorumlanmaması için rain_coverage_24h yanında tutulur.
    ext.loc[ext['rain_hours'] == 0, 'rain_sum'] = np.nan
    daily = base.merge(ext, on=['station', 'date'], how='left', validate='one_to_one')
    for hours_col, coverage_col in COVERAGE_COLUMNS.items():
        daily[coverage_col] = daily[hours_col] / 24.0
    daily = daily.sort_values(['station', 'date']).reset_index(drop=True)
    return daily


def compute_run_stats(is_na_series: pd.Series) -> dict:
    arr = is_na_series.to_numpy(dtype=np.int8)
    padded = np.concatenate([[0], arr, [0]])
    diffs = np.diff(padded)
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    lengths = ends - starts
    return {
        'run_count': int(len(lengths)),
        'max_run_hours': int(lengths.max()) if len(lengths) else 0,
        'runs_ge_6h': int((lengths >= 6).sum()),
        'runs_ge_24h': int((lengths >= 24).sum()),
        'runs_ge_72h': int((lengths >= 72).sum()),
    }


def compute_missingness_table(data: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    scope_map = {
        'No': 'kimlik_zaman (model disi)',
        'year': 'kimlik_zaman (takvim girdisi)',
        'month': 'kimlik_zaman (takvim girdisi)',
        'day': 'kimlik_zaman (takvim girdisi)',
        'hour': 'kimlik_zaman (gunluk ozette toplanir)',
        'station': 'kimlik_zaman (istasyon kimligi)',
        'PM2.5': 'hedef_ve_ana_girdi (pilot kapsaminda)',
        'PM10': 'yardimci_kirletici (pilot kapsam disi EDA teshisi)',
        'SO2': 'yardimci_kirletici (pilot kapsam disi EDA teshisi)',
        'NO2': 'yardimci_kirletici (pilot kapsam disi EDA teshisi)',
        'CO': 'yardimci_kirletici (pilot kapsam disi EDA teshisi)',
        'O3': 'yardimci_kirletici (pilot kapsam disi EDA teshisi)',
        'TEMP': 'meteoroloji_girdisi (pilot kapsaminda)',
        'PRES': 'meteoroloji_girdisi (pilot kapsaminda)',
        'DEWP': 'meteoroloji_girdisi (pilot kapsaminda)',
        'RAIN': 'meteoroloji_girdisi (pilot kapsaminda)',
        'wd': 'meteoroloji_girdisi (pilot kapsaminda, kategorik)',
        'WSPM': 'meteoroloji_girdisi (pilot kapsaminda)',
    }
    daily_col_map = {
        'PM2.5': 'pm25_mean',
        'PM10': 'pm10_mean',
        'SO2': 'so2_mean',
        'NO2': 'no2_mean',
        'CO': 'co_mean',
        'O3': 'o3_mean',
        'TEMP': 'temp_mean',
        'PRES': 'pres_mean',
        'DEWP': 'dewp_mean',
        'RAIN': 'rain_sum',
        'WSPM': 'wspm_mean',
    }
    rows = []
    total_hours = len(data)
    total_days = len(daily)
    for col in ID_TIME_COLS + POLLUTANT_COLS + MET_NUM_COLS + ['wd']:
        h_miss = int(data[col].isna().sum())
        h_pct = round(h_miss / total_hours * 100.0, 4)
        if col in daily_col_map:
            d_col = daily_col_map[col]
            d_miss = int(daily[d_col].isna().sum())
            d_pct = round(d_miss / total_days * 100.0, 4)
        elif col == 'wd':
            d_miss = int((daily['wd_hours'] == 0).sum())
            d_pct = round(d_miss / total_days * 100.0, 4)
        else:
            d_miss = 0
            d_pct = 0.0

        max_station_run = 0
        if h_miss > 0:
            # Kesinti uzunlukları istasyon sınırında sıfırlanır: koşular istasyon
            # içinde ayrı ayrı sayılır, iki istasyonun eksik blokları birleştirilmez.
            max_station_run = max(
                compute_run_stats(g[col].isna())['max_run_hours']
                for _, g in data.groupby('station', sort=False)
            )
        if col in HOURS_COLUMNS:
            mean_daily_coverage = float((daily[HOURS_COLUMNS[col]] / 24.0).mean())
        else:
            mean_daily_coverage = 1.0
        rows.append({
            'column': col,
            'dtype': str(data[col].dtype),
            'pilot_role': scope_map[col],
            'hourly_missing': h_miss,
            'hourly_missing_pct': h_pct,
            'daily_missing_or_invalid': d_miss,
            'daily_missing_pct': d_pct,
            'max_consecutive_missing_hours': max_station_run,
            'mean_daily_coverage_24h': round(mean_daily_coverage, 4),
        })
    return pd.DataFrame(rows)


def compute_station_table(data: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for station, g_hour in data.groupby('station'):
        g_day = daily[daily['station'] == station]
        g_valid = g_day[g_day['target_pm25_next_day'].notna()]
        runs = compute_run_stats(g_hour['PM2.5'].isna())
        s = g_valid['target_pm25_next_day']
        rows.append({
            'station': station,
            'hourly_rows': len(g_hour),
            'pm25_hourly_missing': int(g_hour['PM2.5'].isna().sum()),
            'pm25_hourly_missing_pct': round(float(g_hour['PM2.5'].isna().mean() * 100.0), 3),
            'max_pm25_gap_hours': runs['max_run_hours'],
            'pm25_gaps_ge_6h': runs['runs_ge_6h'],
            'pm25_gaps_ge_24h': runs['runs_ge_24h'],
            'pm25_gaps_ge_72h': runs['runs_ge_72h'],
            'days_below_18h': int((g_day['pm25_hours'] < 18).sum()),
            'usable_next_day_targets': int(len(g_valid)),
            'target_mean': round(float(s.mean()), 3),
            'target_std': round(float(s.std()), 3),
            'target_median': round(float(s.median()), 3),
            'target_iqr': round(float(s.quantile(0.75) - s.quantile(0.25)), 3),
            'target_p95': round(float(s.quantile(0.95)), 3),
            'target_max': round(float(s.max()), 3),
            'pm25_daily_coverage_mean': round(float((g_day['pm25_hours'] / 24.0).mean()), 4),
            'temp_daily_coverage_mean': round(float((g_day['temp_hours'] / 24.0).mean()), 4),
            'pres_daily_coverage_mean': round(float((g_day['pres_hours'] / 24.0).mean()), 4),
            'dewp_daily_coverage_mean': round(float((g_day['dewp_hours'] / 24.0).mean()), 4),
            'rain_daily_coverage_mean': round(float((g_day['rain_hours'] / 24.0).mean()), 4),
            'wspm_daily_coverage_mean': round(float((g_day['wspm_hours'] / 24.0).mean()), 4),
            'wd_daily_coverage_mean': round(float((g_day['wd_hours'] / 24.0).mean()), 4),
        })
    return pd.DataFrame(rows)


def compute_distributions_table(data: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def summarize_series(name: str, level: str, role: str, unit: str, series: pd.Series, total_n: int) -> dict:
        s = series.dropna()
        q = s.quantile([0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])
        miss = total_n - len(s)
        return {
            'variable': name,
            'level': level,
            'pilot_role': role,
            'unit': unit,
            'valid_n': int(len(s)),
            'missing_n': int(miss),
            'missing_pct': round(miss / total_n * 100.0, 3),
            'mean': round(float(s.mean()), 3),
            'std': round(float(s.std()), 3),
            'skewness': round(float(s.skew()), 3),
            'min': round(float(q[0.0]), 3),
            'p01': round(float(q[0.01]), 3),
            'p05': round(float(q[0.05]), 3),
            'p25': round(float(q[0.25]), 3),
            'median': round(float(q[0.5]), 3),
            'p75': round(float(q[0.75]), 3),
            'iqr': round(float(q[0.75] - q[0.25]), 3),
            'p95': round(float(q[0.95]), 3),
            'p99': round(float(q[0.99]), 3),
            'max': round(float(q[1.0]), 3),
        }

    units = {
        'PM2.5': 'ug/m3', 'PM10': 'ug/m3', 'SO2': 'ug/m3',
        'NO2': 'ug/m3', 'CO': 'ug/m3', 'O3': 'ug/m3',
        'TEMP': 'degC', 'PRES': 'hPa', 'DEWP': 'degC',
        'RAIN': 'mm', 'WSPM': 'm/s',
    }
    for col in NUMERIC_COLS:
        role = (
            'hedef_ve_ana_girdi' if col == 'PM2.5'
            else ('yardimci_kirletici_kapsam_disi' if col in AUX_POLLUTANT_COLS else 'pilot_meteoroloji_girdisi')
        )
        rows.append(summarize_series(col, 'hourly_raw', role, units[col], data[col], len(data)))

    daily_specs = [
        ('target_pm25_next_day', 'hedef_d_plus_1', 'ug/m3'),
        ('pm25_mean', 'ana_girdi_gunluk_d', 'ug/m3'),
        ('temp_mean', 'pilot_meteoroloji_gunluk', 'degC'),
        ('pres_mean', 'pilot_meteoroloji_gunluk', 'hPa'),
        ('dewp_mean', 'pilot_meteoroloji_gunluk', 'degC'),
        ('rain_sum', 'pilot_meteoroloji_gunluk', 'mm/day'),
        ('wspm_mean', 'pilot_meteoroloji_gunluk', 'm/s'),
        ('pm10_mean', 'yardimci_kirletici_kapsam_disi', 'ug/m3'),
        ('so2_mean', 'yardimci_kirletici_kapsam_disi', 'ug/m3'),
        ('no2_mean', 'yardimci_kirletici_kapsam_disi', 'ug/m3'),
        ('co_mean', 'yardimci_kirletici_kapsam_disi', 'ug/m3'),
        ('o3_mean', 'yardimci_kirletici_kapsam_disi', 'ug/m3'),
    ]
    for col, role, unit in daily_specs:
        rows.append(summarize_series(col, 'station_day', role, unit, daily[col], len(daily)))

    dev_sub = daily[daily['target_pm25_next_day'].notna() & (daily['split'] != 'test')]
    rows.append(
        summarize_series(
            'target_pm25_next_day [development: train+validation]',
            'split_subset',
            'hedef_bolme_dagilimi_gelistirme',
            'ug/m3',
            dev_sub['target_pm25_next_day'],
            len(dev_sub),
        )
    )
    for split_name in ['train', 'validation', 'test']:
        sub = daily[daily['target_pm25_next_day'].notna() & (daily['split'] == split_name)]
        role_lbl = (
            'hedef_bolme_dagilimi_test_betimsel_performans_olculmedi'
            if split_name == 'test'
            else 'hedef_bolme_dagilimi'
        )
        rows.append(
            summarize_series(
                f'target_pm25_next_day [{split_name}]',
                'split_subset',
                role_lbl,
                'ug/m3',
                sub['target_pm25_next_day'],
                len(sub),
            )
        )
    return pd.DataFrame(rows)


def compute_correlations_table(daily: pd.DataFrame) -> pd.DataFrame:
    """Korelasyon tablosunu dönem kapsamı ve geçerli çift sayılarıyla üretir.

    Not: Buradaki korelasyonlar 12 istasyonun birleştirilmiş (pooled) günlük
    serileri üzerinden hesaplanan betimsel ilişkilerdir; nedensellik veya saf
    istasyon içi ilişkinin kesin kanıtı olarak yorumlanmamalıdır. Modelleme
    kararlarını gerekçelendiren geliştirme dönemi (split != 'test', hedef tarihi
    <= 2016-08-31) korelasyonları ve geçerli çift sayıları ayrı kolonlarda
    raporlanır; tüm dönem (full_period_2013_03_to_2017_02) teşhisleri açık
    etiketle korunur.
    """
    daily = daily.sort_values(['station', 'date']).reset_index(drop=True)
    dev_mask = daily['split'] != 'test'
    rows = []
    feature_specs = [
        ('pm25_mean (lag 0, gun d)', daily['pm25_mean'], 'pilot_ana_girdi'),
        ('pm25_lag1 (gun d-1)', daily.groupby('station')['pm25_mean'].shift(1), 'pilot_gecmis_girdisi'),
        ('pm25_lag2 (gun d-2)', daily.groupby('station')['pm25_mean'].shift(2), 'pilot_gecmis_girdisi'),
        ('pm25_lag3 (gun d-3)', daily.groupby('station')['pm25_mean'].shift(3), 'pilot_gecmis_girdisi'),
        ('pm25_lag7 (gun d-7)', daily.groupby('station')['pm25_mean'].shift(7), 'pilot_gecmis_girdisi'),
        ('pm25_lag14 (gun d-14)', daily.groupby('station')['pm25_mean'].shift(14), 'pilot_gecmis_girdisi'),
        ('pm25_lag21 (gun d-21)', daily.groupby('station')['pm25_mean'].shift(21), 'pilot_gecmis_girdisi'),
        ('pm25_lag28 (gun d-28)', daily.groupby('station')['pm25_mean'].shift(28), 'pilot_gecmis_girdisi'),
        ('pm25_roll7_mean (7g ortalama)', daily.groupby('station')['pm25_mean'].transform(lambda s: s.rolling(7, min_periods=1).mean()), 'pilot_pencere_ozeti'),
        ('pm25_roll14_mean (14g ortalama)', daily.groupby('station')['pm25_mean'].transform(lambda s: s.rolling(14, min_periods=1).mean()), 'pilot_pencere_ozeti'),
        ('pm25_roll28_mean (28g ortalama)', daily.groupby('station')['pm25_mean'].transform(lambda s: s.rolling(28, min_periods=1).mean()), 'pilot_pencere_ozeti'),
        ('temp_mean (gun d)', daily['temp_mean'], 'pilot_meteoroloji_girdisi'),
        ('pres_mean (gun d)', daily['pres_mean'], 'pilot_meteoroloji_girdisi'),
        ('dewp_mean (gun d)', daily['dewp_mean'], 'pilot_meteoroloji_girdisi'),
        ('rain_sum (gun d)', daily['rain_sum'], 'pilot_meteoroloji_girdisi'),
        ('wspm_mean (gun d)', daily['wspm_mean'], 'pilot_meteoroloji_girdisi'),
        ('pm10_mean (gun d)', daily['pm10_mean'], 'yardimci_kirletici_kapsam_disi'),
        ('so2_mean (gun d)', daily['so2_mean'], 'yardimci_kirletici_kapsam_disi'),
        ('no2_mean (gun d)', daily['no2_mean'], 'yardimci_kirletici_kapsam_disi'),
        ('co_mean (gun d)', daily['co_mean'], 'yardimci_kirletici_kapsam_disi'),
        ('o3_mean (gun d)', daily['o3_mean'], 'yardimci_kirletici_kapsam_disi'),
    ]
    for label, series, role in feature_specs:
        pair_same = pd.DataFrame({'x': series, 'y': daily['pm25_mean']}).dropna()
        pair_next = pd.DataFrame({'x': series, 'y': daily['target_pm25_next_day']}).dropna()
        pair_same_dev = pd.DataFrame({'x': series[dev_mask], 'y': daily.loc[dev_mask, 'pm25_mean']}).dropna()
        pair_next_dev = pd.DataFrame({'x': series[dev_mask], 'y': daily.loc[dev_mask, 'target_pm25_next_day']}).dropna()
        rows.append({
            'feature': label,
            'pilot_role': role,
            'period_scope': 'full_period_2013_03_to_2017_02_and_dev_2013_03_to_2016_08',
            'aggregation_scope': 'pooled_across_12_stations_descriptive_not_causal',
            'n_pairs_same_day_d': int(len(pair_same)),
            'n_pairs_next_day': int(len(pair_next)),
            'pearson_same_day_d': round(float(pair_same['x'].corr(pair_same['y'], method='pearson')), 4),
            'spearman_same_day_d': round(float(pair_same['x'].corr(pair_same['y'], method='spearman')), 4),
            'pearson_target_d_plus_1': round(float(pair_next['x'].corr(pair_next['y'], method='pearson')), 4),
            'spearman_target_d_plus_1': round(float(pair_next['x'].corr(pair_next['y'], method='spearman')), 4),
            'dev_n_pairs_same_day_d': int(len(pair_same_dev)),
            'dev_n_pairs_next_day': int(len(pair_next_dev)),
            'dev_pearson_same_day_d': round(float(pair_same_dev['x'].corr(pair_same_dev['y'], method='pearson')), 4),
            'dev_spearman_same_day_d': round(float(pair_same_dev['x'].corr(pair_same_dev['y'], method='spearman')), 4),
            'dev_pearson_target_d_plus_1': round(float(pair_next_dev['x'].corr(pair_next_dev['y'], method='pearson')), 4),
            'dev_spearman_target_d_plus_1': round(float(pair_next_dev['x'].corr(pair_next_dev['y'], method='spearman')), 4),
        })
    return pd.DataFrame(rows)


def compute_monthly_regime_table(daily: pd.DataFrame) -> pd.DataFrame:
    valid = daily[daily['target_pm25_next_day'].notna()].copy()
    valid['year_month'] = valid['target_date'].dt.to_period('M').astype(str)
    all_ym = daily['date'].dt.to_period('M').astype(str)
    below18_by_ym = daily.assign(ym=all_ym).groupby('ym')['pm25_hours'].apply(lambda s: int((s < 18).sum()))

    rows = []
    for ym, g in valid.groupby('year_month'):
        s = g['target_pm25_next_day']
        if ym >= '2016-09':
            phase = 'test_6m_target_inspected_no_model_eval'
            period_scope = 'test_period'
        elif ym >= '2015-06':
            phase = 'pilot_eval_15m'
            period_scope = 'development_period'
        else:
            phase = 'initial_history'
            period_scope = 'development_period'
        rows.append({
            'target_year_month': ym,
            'period_scope': period_scope,
            'protocol_phase': phase,
            'usable_targets': int(len(s)),
            'days_below_18h_in_month': int(below18_by_ym.get(ym, 0)),
            'target_mean': round(float(s.mean()), 3),
            'target_std': round(float(s.std()), 3),
            'target_median': round(float(s.median()), 3),
            'target_iqr': round(float(s.quantile(0.75) - s.quantile(0.25)), 3),
            'target_p95': round(float(s.quantile(0.95)), 3),
            'target_max': round(float(s.max()), 3),
        })
    return pd.DataFrame(rows)


def validate_daily_calendar_for_windows(daily: pd.DataFrame) -> pd.DataFrame:
    """Pencere hesabı öncesi istasyon sırasını ve kesintisiz günlük takvimi doğrular.

    rolling(w) işleminin gerçekten ardışık w takvim gününü temsil etmesi için
    tablo (station, date) sırasına sokulur; tekrarlı (station, date) veya eksik
    takvim günü (tarih ızgarası deliği) varsa açık ValueError yükseltilir.
    """
    sorted_daily = daily.sort_values(['station', 'date']).reset_index(drop=True)
    if sorted_daily.duplicated(['station', 'date']).any():
        raise ValueError('Günlük tabloda tekrarlı (station, date) anahtarı var; pencere hesabı yapılamaz.')
    for station, g in sorted_daily.groupby('station', sort=False):
        dates = pd.to_datetime(g['date'])
        expected = pd.date_range(dates.min(), dates.max(), freq='D')
        missing_dates = expected.difference(dates)
        if len(missing_dates) > 0:
            raise ValueError(
                f'İstasyon {station} için günlük takvim kesintisiz değil; '
                f'{len(missing_dates)} eksik gün tespit edildi (ilk eksik: {missing_dates[0].date()}).'
            )
        if not dates.is_monotonic_increasing:
            raise ValueError(f'İstasyon {station} için günlük tarihler artan sırada değil.')
    return sorted_daily


def compute_window_coverage(daily: pd.DataFrame) -> dict:
    """7/14/28 günlük PM2.5 pencere kapsama sayılarını ve ısınma sınırlarını hesaplar.

    Önemli sınırlar:
      - Önce kesintisiz günlük takvim ve istasyon sırası doğrulanır.
      - Tam gözlenen pencere (complete_observed_pm25_window_*), en az bir gözlem
        içeren pencere (at_least_1_observed_pm25_in_window_*) ve geçmişten PM2.5
        değeri ileri taşınabilen gün sayısı (pm25_ffill_available_after_warmup)
        ayrı ve açık adlarla raporlanır.
      - 16.831 sayısı yalnız hedefi geçerli (target_pm25_next_day notna),
        d >= FIRST_EVAL_FEATURE_DATE (2013-03-28) ve istasyon içinde geçmişten
        en az bir geçerli PM2.5 değeri ileri taşınabilen (ffill) gün sayısıdır;
        tüm geçmiş günlerin veya tüm meteoroloji girdilerinin eksiksiz olduğunu
        kanıtlamaz ve tam özellik matrisiyle doğrulanmış modelleme örneklemi
        olarak adlandırılmaz. Tam X/y özellik matrisinin kurulması ve kesin
        modelleme örneklemi doğrulaması Aşama 6'ya açık iş olarak bırakılmıştır.
    """
    daily = validate_daily_calendar_for_windows(daily)
    has_target = daily['target_pm25_next_day'].notna()
    after_warmup = daily['date'] >= pd.Timestamp(FIRST_EVAL_FEATURE_DATE)
    after_strict_28_excluded = daily['date'] >= pd.Timestamp(ALT_STRICT_28_EXCLUDED_FIRST_FEATURE_DATE)
    dev_mask = daily['split'] != 'test'

    coverage = {
        'warmup_policy': {
            'adopted_interpretation': WARMUP_INTERPRETATION,
            'warmup_days': WARMUP_DAYS,
            'excluded_initial_feature_dates': f'{WARMUP_EXCLUDED_FEATURE_START}..{WARMUP_EXCLUDED_FEATURE_END} (27 ozellik gunu)',
            'first_evaluated_feature_date': FIRST_EVAL_FEATURE_DATE,
            'first_evaluated_target_date': FIRST_EVAL_TARGET_DATE,
            'alternative_strict_28_feature_days_excluded_first_feature_date': ALT_STRICT_28_EXCLUDED_FIRST_FEATURE_DATE,
            'alternative_strict_28_feature_days_excluded_first_target_date': ALT_STRICT_28_EXCLUDED_FIRST_TARGET_DATE,
        },
        'calendar_continuity_verified': True,
    }
    for w in [1, 7, 14, 28]:
        cnt_all = daily.groupby('station')['pm25_mean'].transform(lambda s: s.rolling(w, min_periods=w).count())
        cnt_any = daily.groupby('station')['pm25_mean'].transform(lambda s: s.rolling(w, min_periods=1).count())
        complete_all = int((has_target & (cnt_all == w)).sum())
        complete_warm = int((has_target & after_warmup & (cnt_all == w)).sum())
        at_least_1_warm = int((has_target & after_warmup & (cnt_any >= 1)).sum())
        complete_dev = int((has_target & after_warmup & dev_mask & (cnt_all == w)).sum())
        at_least_1_dev = int((has_target & after_warmup & dev_mask & (cnt_any >= 1)).sum())
        coverage[f'window_{w}d'] = {
            'complete_observed_pm25_window_all_dates': complete_all,
            'complete_observed_pm25_window_after_warmup': complete_warm,
            'at_least_1_observed_pm25_in_window_after_warmup': at_least_1_warm,
            'dev_complete_observed_pm25_window_after_warmup': complete_dev,
            'dev_at_least_1_observed_pm25_in_window_after_warmup': at_least_1_dev,
            # Geriye dönük anahtar uyumluluğu:
            'complete_window_all_dates': complete_all,
            'complete_window_after_28d_warmup': complete_warm,
            'at_least_1_valid_after_28d_warmup': at_least_1_warm,
        }
    ffill_pm25 = daily.groupby('station')['pm25_mean'].ffill()
    pm25_ffill_warm = int((has_target & after_warmup & ffill_pm25.notna()).sum())
    pm25_ffill_dev = int((has_target & after_warmup & dev_mask & ffill_pm25.notna()).sum())
    pm25_ffill_strict29 = int((has_target & after_strict_28_excluded & ffill_pm25.notna()).sum())

    coverage['pm25_ffill_available_after_warmup'] = pm25_ffill_warm
    coverage['dev_pm25_ffill_available_after_warmup'] = pm25_ffill_dev
    coverage['pm25_ffill_available_if_first_28_feature_days_excluded_from_2013_03_29'] = pm25_ffill_strict29
    # Geriye dönük anahtar uyumluluğu (eski rapor referansları için korunur, anlamı aşağıda sınırlandırılmıştır):
    coverage['unified_common_sample_after_28d_warmup'] = pm25_ffill_warm
    coverage['sample_boundary_note'] = (
        '16831 sayisi yalniz hedefi gecerli (target_pm25_next_day notna), d >= 2013-03-28 ve '
        'gecmisten ileri tasinmis (ffill) PM2.5 degeri mevcut olan istasyon-gun sayisidir. '
        'Butun gecmis pencere gunlerinin veya tum meteoroloji girdilerinin eksiksiz oldugunu '
        'kanitlamaz; tam ozellik matrisi (X/y) bu asamada kurulmamistir ve kesin modelleme '
        'orneklemi dogrulamasi Asama 6 acik isidir.'
    )
    return coverage


def compute_anomalies_and_leakage_table(
    data: pd.DataFrame, daily: pd.DataFrame, window_cov: dict
) -> pd.DataFrame:
    both_pm = data[['PM2.5', 'PM10']].dropna()
    pm25_gt_pm10 = int((both_pm['PM2.5'] > both_pm['PM10']).sum())
    pm25_gt_pm10_10 = int((both_pm['PM2.5'] - both_pm['PM10'] > 10.0).sum())
    both_td = data[['TEMP', 'DEWP']].dropna()
    dewp_gt_temp = int((both_td['DEWP'] > both_td['TEMP']).sum())
    all_poll_na = int(data[POLLUTANT_COLS].isna().all(axis=1).sum())
    all_met_na = int(data[MET_NUM_COLS].isna().all(axis=1).sum())
    rain_zero = int((data['RAIN'] == 0).sum())
    rain_valid = int(data['RAIN'].notna().sum())

    dev_daily = daily[daily['split'] != 'test']
    dev_valid = dev_daily[dev_daily['target_pm25_next_day'].notna()]['target_pm25_next_day']

    rows = [
        {
            'diagnostic_id': 'D1_TARGET_RIGHT_SKEW_AND_EXTREMES',
            'category': 'Dagilim ve Aykiri Deger',
            'period_scope': 'full_period_and_dev_period (modelleme karari gelistirme donemi n=15.036 uzerinden)',
            'scope': 'PM2.5 (saatlik ve gunluk hedef)',
            'observed_evidence': (
                f"[Bulgu] Saatlik PM2.5 carpiklik={data['PM2.5'].skew():.2f}, p95=242, p99=370, maks=999 ug/m3 (>=500: {int((data['PM2.5'] >= 500).sum())} saat, ==999: {int((data['PM2.5'] == 999).sum())} saat). "
                f"Gelistirme donemi gunluk hedefi (n={len(dev_valid)}) ortalama={dev_valid.mean():.2f}, medyan={dev_valid.median():.2f}, std={dev_valid.std():.2f}, carpiklik={dev_valid.skew():.2f}, p95={dev_valid.quantile(0.95):.2f}, maks={dev_valid.max():.2f} ug/m3 "
                f"(Tum donem n=17.152: ortalama=79.60, medyan=60.44, std=68.84, p95=224.04). "
                "[Sinir] Yuksek kirlilik degerlerinin tamaminin gercek atmosferik olay oldugu yalniz EDA'dan kesinlesmez (999 ug/m3 gibi sensor tavani ve PM2.5 > PM10 olcum gurultusu mevcuttur)."
            ),
            'modeling_impact_and_decision': (
                '[Yorum ve Planlanan Tasarim] Agir kis kirlilik ataklari ile olasi sensor tavanlarini keyfi esikle ayirmamak icin hedef degerler kirpilmayacak (winsorize edilmeyecek). '
                'Ana metrik uc degerlere daha dayanikli olan MAE, yardimci metrik kuyruk hatalarini izleyen RMSE olarak planlanmistir.'
            ),
        },
        {
            'diagnostic_id': 'D2_STRUCTURAL_MISSINGNESS_AND_GAPS',
            'category': 'Eksik Veri Yapisi',
            'period_scope': 'full_period_and_dev_period',
            'scope': '12 istasyon, saatlik ve gunluk seriler',
            'observed_evidence': (
                f"[Bulgu] Saatlik PM2.5 eksigi 8.739 (%2.08); 6 kirleticinin tamami ayni anda {all_poll_na} saatte eksik; 5 sayisal meteoroloji kolonu ayni anda {all_met_na} saatte eksik. "
                f"En uzun kesintisiz PM2.5 kopuklugu Aotizhongxin'de 343 saat (~14.3 gun), Huairou'da 208 saat, Shunyi'de 197 saat. "
                f"<18 gecerli saat nedeniyle 368 istasyon-gunu (%2.10) elendi. "
                "[Sinir] Bloklu eksiklik deseni tek basina eksiklik mekanizmasini (MCAR/MAR/MNAR) istatistiksel olarak kesin kanitlamaz; ancak bagimsiz tekil saat kaybi varsayimiyla uyumsuz uzun kesintiler gostermektedir."
            ),
            'modeling_impact_and_decision': (
                "[Yorum ve Planlanan Tasarim] Hedef (<18 saat) asla doldurulmaz (Asama 4-5'te uygulandi). "
                "Girdi tarafinda nedensel doldurma, pencere ici gecerli gun sayisi/orani ve eksiklik bayragi Asama 5'te henuz uygulanmamistir; Asama 6'da yalniz ilgili egitim penceresinde ogrenilerek uygulanacaktir."
            ),
        },
        {
            'diagnostic_id': 'D3_WINDOW_SAMPLE_MISMATCH_RISK',
            'category': 'Orneklem Tutarliligi / Kırılganlık Tuzagi',
            'period_scope': 'after_warmup_d_ge_2013_03_28 (inclusive_day_d_28d_window; ilk 27 ozellik gunu 01-27 Mart dislanir)',
            'scope': '7, 14 ve 28 gunluk gecmis pencereleri',
            'observed_evidence': (
                f"[Bulgu] d >= 2013-03-28 (hedef >= 2013-03-29) sinirinda tam gozlenen PM2.5 penceresi gecerli hedef sayisi: 7 gunde {window_cov['window_7d']['complete_observed_pm25_window_after_warmup']}, "
                f"14 gunde {window_cov['window_14d']['complete_observed_pm25_window_after_warmup']}, 28 gunde {window_cov['window_28d']['complete_observed_pm25_window_after_warmup']} (3.044 satirlik kayip). "
                f"Pencerede en az 1 gozlem iceren gun sayisi: 7g={window_cov['window_7d']['at_least_1_observed_pm25_in_window_after_warmup']}, 14g={window_cov['window_14d']['at_least_1_observed_pm25_in_window_after_warmup']}, 28g={window_cov['window_28d']['at_least_1_observed_pm25_in_window_after_warmup']}. "
                f"Gecmisten ileri tasinmis (ffill) PM2.5 degeri mevcut aday hedef sayisi {window_cov['pm25_ffill_available_after_warmup']} (gelistirme doneminde {window_cov['dev_pm25_ffill_available_after_warmup']}; ilk 28 ozellik gunu dislanirsa 16.819). "
                "[Sinir] 16.831 sayisi yalniz PM2.5 ffill varligini olcer; butun gecmis gunlerin veya tum meteoroloji girdilerinin hazir oldugunu kanitlamaz ve tam ozellik matrisiyle dogrulanmis modelleme orneklemi degildir."
            ),
            'modeling_impact_and_decision': (
                '[Planlanan Tasarim ve Acik Is] Modeller her kurulum icinde ayni satirlarda karsilastirilacak; W=7/14/28 gecmis penceresi degistiginde ayni dogrulama ayindaki satir kumesi ortak tutulacak, ancak dogrulama suresi (1/2/3 ay) degistiginde dogrulama tarih kumeleri dogal olarak farklilasacaktir. '
                'Tam X/y ozellik matrisinin kurulmasi ve modelleme ornekleminin kesin dogrulamasi Asama 6 acik isidir.'
            ),
        },
        {
            'diagnostic_id': 'D4_SEASONAL_REGIME_SHIFT',
            'category': 'Mevsimsellik ve Bolme Kaymasi',
            'period_scope': 'dev_period_and_test_target_descriptive_audit (test hedef dagilimi incelendi; testte model performansi olculmedi)',
            'scope': 'Gelistirme (01.03.2013-31.08.2016) ve test (01.09.2016-28.02.2017)',
            'observed_evidence': (
                '[Bulgu] Gelistirme donemi pilot aylarinda 2015-08 ortalamasi 44.15 iken 2015-12 ortalamasi 149.17 (std 125.61) ug/m3. '
                'Ornek statik bolmede dogrulama (Haz-Agu 2016) ortalamasi 57.22 (std 33.42, p95 117.75), test donemi (Eyl 2016-Sub 2017) hedef ortalamasi 92.31 (std 85.96, p95 259.56) ug/m3. '
                "[Sinir] Test donemi hedef dagilimi Asama 4 ve 5 EDA'da mevsimsel farki gostermek uzere incelenmistir ('hic gorulmemis test' ifadesi kullanilmaz); ancak test uzerinde hicbir model egitimi veya performans olcumu yapilmamistir."
            ),
            'modeling_impact_and_decision': (
                "[Planlanan Tasarim] Tek bir yaz dogrulama bolmesi kis rejimini temsil etmediginden (gelistirme donemi 2015-08 vs 2015-12 kanitiyla), Asama 6-8'de 15 aylik kayan secim protokolu, 1/2/3 aylik dogrulama ve 12/18/24 aylik egitim pencereleri uygulanacak; takvim ozellikleri modele eklenecektir."
            ),
        },
        {
            'diagnostic_id': 'D5_SPATIAL_DEPENDENCE_ACROSS_STATIONS',
            'category': 'Mekansal Bagimlilik',
            'period_scope': 'full_period_and_dev_period (fig3 hata cubuklari i.i.d. varsayimli std/sqrt(n) olup zaman bagimliligini icermez)',
            'scope': '12 istasyon gunluk PM2.5 serileri',
            'observed_evidence': (
                '[Bulgu] 12 istasyon arasindaki ciftli gunluk PM2.5 korelasyonu gelistirme doneminde ortalama Pearson r=0.9511 (min 0.8839, maks 0.9893), Spearman rho=0.9562 (tum donemde Pearson r=0.9509, Spearman rho=0.9583). '
                'Kuzey/arka plan istasyonlari (Dingling 65.79, Huairou 69.59) ile sehir merkezi (Dongsi 86.00, Nongzhanguan 84.64) arasinda seviye farki var. '
                '[Sinir] fig3_seasonality_and_station_regimes.png B panelindeki std/sqrt(n) hata cubuklari zaman icindeki otokorelasyonu hesaba katmaz; betimsel grafikte kaldirilmasi veya IQR (p25-p75) gibi dagilim ozetleriyle degistirilmesi onerilir.'
            ),
            'modeling_impact_and_decision': (
                '[Planlanan Tasarim] Istasyonlar bagimsiz tekrar (i.i.d.) sayilamaz. MAE once istasyon icinde, sonra istasyonlar arasinda esit agirlikla ozetlenecek; belirsizlik analizinde zaman bloklari korunacak ve istasyon kimligi girdi olarak kodlanacak.'
            ),
        },
        {
            'diagnostic_id': 'D6_PHYSICAL_CONSISTENCY_AND_AUX_POLLUTANTS',
            'category': 'Fiziksel Tutarlilik ve Yardimci Kirleticiler',
            'period_scope': 'full_period_and_dev_period (birlesik istasyon korelasyonu betimseldir)',
            'scope': 'PM10, SO2, NO2, CO, O3 ve meteoroloji',
            'observed_evidence': (
                f"[Bulgu] Saatlik kayitlarin {pm25_gt_pm10} tanesinde (%5.18) PM2.5 > PM10 ({pm25_gt_pm10_10} saatte fark >10 ug/m3); DEWP > TEMP sayisi {dewp_gt_temp}; RAIN %96.07 sifir ({rain_zero}/{rain_valid}). "
                'Birlesik 12 istasyon serisinde PM10 (dev r=0.9032, tum r=0.9183), CO (dev r=0.8093, tum r=0.8258), NO2 (dev r=0.6912, tum r=0.7184) ayni gun PM2.5 ile yuksek korelasyonlu; ertesi gun hedefiyle dev r=0.387-0.505 (tum r=0.360-0.526). '
                '[Sinir] Birlesik istasyon (pooled) korelasyonlari ortak mevsimsel/bolgesel dalgalanmayi da yansitir; nedensellik veya saf istasyon ici iliskinin kesin kaniti gibi yorumlanmamalidir.'
            ),
            'modeling_impact_and_decision': (
                '[Planlanan Tasarim] Diger 5 kirletici (PM10, SO2, NO2, CO, O3) pilot kapsam disi yardimci EDA teshisi olarak incelendi; pilot model girdilerine alinmayacak. '
                'RAIN degiskenindeki asiri sifir yigilmasi ve carpiklik nedeniyle toplam yagis ve yagisli saat/gun gostergesi birlikte degerlendirilecek.'
            ),
        },
        {
            'diagnostic_id': 'D7_TEMPORAL_LEAKAGE_BOUNDARIES',
            'category': 'Veri Sizintisi (Leakage) Denetimi',
            'period_scope': 'protocol_boundary_definition',
            'scope': 'Hedef eslestirme, pencereleme ve on isleme',
            'observed_evidence': (
                '[Bulgu ve Kavramsal Ayrim] Gun d sonunda bilinen d gunu meteorolojisiyle (orn. WSPM(d), TEMP(d)) d+1 hedefini tahmin etmek tek basina veri sizintisi degildir; gecerli bir tahmin girdisidir. '
                'Gercek veri sizintisi, tahmin ufkundaki d+1 gununun gozlenen meteorolojisini veya kirleticilerini d gunu tahmininde kullanmaktir. '
                'fig4 B panelindeki ayni gun [X(d) vs PM2.5(d)] korelasyonu yalnizca eszamanli iliskinin buyuklugunu gosterir; "Ayni Gun = Sizinti Riski" etiketi "Eszamanli X(d)-PM2.5(d) [d+1 degeri girilirse sizinti]" olarak netlestirilmelidir. '
                'Ayrica d gunu hedefi d+1 oldugundan, t secim ayi basinda d = t - 1 gununun etiketi t gunune sarkar.'
            ),
            'modeling_impact_and_decision': (
                '[Planlanan Tasarim] d+1 tahmininde yalnizca <= d gunu sonunda bilinen gecmis PM2.5 ve meteoroloji ozetleri kullanilacak. '
                'Egitim/dogrulama bolmesi target_date (d+1) uzerinden yapilacak; doldurma ve olcekleme parametreleri yalnizca ilgili egitim penceresinde ogrenilecek.'
            ),
        },
    ]
    return pd.DataFrame(rows)


def tr_int(value: int | float) -> str:
    """Turkish report formatting; analysis data stays numeric."""
    return f'{int(value):,}'.replace(',', '.')


def tr_float(value: float, digits: int = 2) -> str:
    return f'{value:.{digits}f}'.replace('.', ',')


def tr_corr(value: float) -> str:
    return tr_float(value, 3)


def generate_figures(
    data: pd.DataFrame,
    daily: pd.DataFrame,
    missing_df: pd.DataFrame,
    station_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
    window_cov: dict,
) -> list:
    plt.rcParams.update({
        'font.size': 10,
        'axes.titlesize': 11,
        'axes.labelsize': 10,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'figure.titlesize': 12,
    })
    valid = daily[daily['target_pm25_next_day'].notna()].copy()

    # Figure 1: Target distribution (linear + log1p) and split comparison
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=160)
    y = valid['target_pm25_next_day']
    axes[0].hist(y, bins=55, color='#2b5c8f', edgecolor='white', alpha=0.9)
    axes[0].axvline(y.mean(), color='#d95f02', linestyle='--', linewidth=1.8, label=f'Ortalama: {tr_float(y.mean(), 1)}')
    axes[0].axvline(y.median(), color='#1b9e77', linestyle='-', linewidth=1.8, label=f'Medyan: {tr_float(y.median(), 1)}')
    axes[0].axvline(y.quantile(0.95), color='#e7298a', linestyle=':', linewidth=1.8, label=f'p95: {tr_float(y.quantile(0.95), 1)}')
    axes[0].set_title(f'A) Günlük Hedef PM2.5 Dağılımı (n={tr_int(len(y))})')
    axes[0].set_xlabel('Ertesi Gün Ortalama PM2.5 (µg/m³)')
    axes[0].set_ylabel('İstasyon-Gün Sayısı')
    axes[0].legend(loc='upper right')
    axes[0].grid(axis='y', alpha=0.25)

    y_log = np.log1p(y)
    axes[1].hist(y_log, bins=45, color='#388e3c', edgecolor='white', alpha=0.9)
    axes[1].axvline(y_log.mean(), color='#d95f02', linestyle='--', linewidth=1.8, label=f'Ortalama: {tr_float(y_log.mean())}')
    axes[1].axvline(y_log.median(), color='#1b9e77', linestyle='-', linewidth=1.8, label=f'Medyan: {tr_float(y_log.median())}')
    axes[1].set_title(f'B) log(1 + PM2.5) Dönüşümü (Çarpıklık: {tr_float(y.skew())} → {tr_float(y_log.skew())})')
    axes[1].set_xlabel('log(1 + Ertesi Gün PM2.5)')
    axes[1].set_ylabel('İstasyon-Gün Sayısı')
    axes[1].legend(loc='upper left')
    axes[1].grid(axis='y', alpha=0.25)

    split_order = ['train', 'validation', 'test']
    split_labels = [
        f"Eğitim\n(n={tr_int(len(valid[valid['split']=='train']))}\nort={tr_float(valid[valid['split']=='train']['target_pm25_next_day'].mean(), 1)})",
        f"Doğrulama [Yaz]\n(n={tr_int(len(valid[valid['split']=='validation']))}\nort={tr_float(valid[valid['split']=='validation']['target_pm25_next_day'].mean(), 1)})",
        f"Test [Sonbahar/Kış]\n(n={tr_int(len(valid[valid['split']=='test']))}\nort={tr_float(valid[valid['split']=='test']['target_pm25_next_day'].mean(), 1)})",
    ]
    split_data = [valid.loc[valid['split'] == s, 'target_pm25_next_day'].to_numpy() for s in split_order]
    bp = axes[2].boxplot(
        split_data,
        tick_labels=split_labels,
        patch_artist=True,
        showfliers=True,
        flierprops={'marker': '.', 'markersize': 3, 'alpha': 0.35},
    )
    for patch, color in zip(bp['boxes'], ['#4c78a8', '#72b7b2', '#e45756']):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
    axes[2].set_title('C) Örnek Zaman Bölmelerinde Hedef Rejim Farkı')
    axes[2].set_ylabel('Ertesi Gün PM2.5 (µg/m³)')
    axes[2].grid(axis='y', alpha=0.25)
    fig.tight_layout()
    fig1_path = REPORT / 'fig1_target_distribution_and_splits.png'
    fig.savefig(fig1_path, dpi=160, metadata={'Software': 'stage5.py'})
    plt.close(fig)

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
        axes[0].text(val + 0.08, bar.get_y() + bar.get_height() / 2, f'{tr_float(val)}%', va='center', fontsize=8)
    from matplotlib.patches import Patch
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
        label=f'<18 Saat Elenen Gün (Toplam: {excluded_days})'
    )
    axes[1].barh(y_pos + 0.18, st_sorted['max_pm25_gap_hours'] / 24.0, height=0.36, color='#4c78a8', label='En Uzun Kesinti (Gün Eşdeğeri)')
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(st_sorted['station'])
    axes[1].set_title('B) İstasyon Bazlı Elenen Gün ve Maks Kesinti')
    axes[1].set_xlabel('Gün Sayısı')
    axes[1].legend(
        loc='upper center',
        bbox_to_anchor=(0.5, -0.13),
        ncol=2,
        fontsize=8
    )
    axes[1].grid(axis='x', alpha=0.25)


    w_labels = [
        '7 Gün\nEksiksiz PM2.5',
        '14 Gün\nEksiksiz PM2.5',
        '28 Gün\nEksiksiz PM2.5',
        'Ortak Aday\n(28g Isınma +\nİleri Doldurma)'
    ]

    w_vals = [
        window_cov['window_7d']['complete_window_after_28d_warmup'],
        window_cov['window_14d']['complete_window_after_28d_warmup'],
        window_cov['window_28d']['complete_window_after_28d_warmup'],
        window_cov['unified_common_sample_after_28d_warmup'],
    ]

    w_colors = ['#72b7b2', '#f58518', '#e45756', '#2b5c8f']

    wbars = axes[2].bar(
        w_labels, w_vals, color=w_colors,
        alpha=0.9, width=0.58
    )

    axes[2].set_ylim(0, max(w_vals) * 1.13)
    axes[2].set_title(
        'C) Eksiksiz Pencereler ve Aday Örneklem Kapsamı'
    )
    axes[2].set_ylabel('İstasyon-Gün Sayısı')

    for bar, value in zip(wbars, w_vals):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2,
            value + 280,
            f'{value:,}'.replace(',', '.'),
            ha='center',
            va='bottom',
            fontsize=9,
            fontweight='bold'
        )

    axes[2].grid(axis='y', alpha=0.25)

    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.text(
        0.5, 0.025,
        'Not (C): İlk üç sütun, 28 günlük ortak ısınma sonrası eksiksiz gözlemlenen PM2.5 geçmişini;\n'
        'son sütun, ileri doldurma varsayımıyla elde edilen aday kapsamı gösterir. '
        f"{tr_int(w_vals[-1])} nihai modelleme örneklemi değildir.",
        ha='center',
        va='bottom',
        fontsize=8,
        color='#444444'
    )

    fig2_path = REPORT / 'fig2_missingness_and_window_coverage.png'
    fig.savefig(fig2_path, dpi=160, metadata={'Software': 'stage5.py'})
    plt.close(fig)

    # Figure 3: Monthly seasonality / regime shifts across pilot & test + station dependence
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), dpi=160, gridspec_kw={'width_ratios': [1.45, 1.0]})
    m_dates = pd.to_datetime(monthly_df['target_year_month'] + '-01')
    axes[0].plot(m_dates, monthly_df['target_mean'], color='#1f4e78', marker='o', markersize=4, linewidth=1.8, label='Aylık Ortalama')
    axes[0].plot(m_dates, monthly_df['target_median'], color='#2ca02c', linestyle='--', linewidth=1.4, label='Aylık Medyan')
    axes[0].fill_between(
        m_dates,
        monthly_df['target_median'],
        monthly_df['target_p95'],
        color='#9ecae1',
        alpha=0.35,
        label='Medyan - p95 Aralığı',
    )
    axes[0].axvspan(pd.Timestamp('2015-06-01'), pd.Timestamp('2016-08-31'), color='#ffd92f', alpha=0.18, label='Geliştirme / pilot seçim (15 ay)')
    axes[0].axvspan(pd.Timestamp('2016-09-01'), pd.Timestamp('2017-02-28'), color='#fc8d62', alpha=0.22, label='Nihai test dönemi (6 ay; hedef EDA incelendi)')
    axes[0].set_title('A) Aylık PM2.5 Rejim Kaymaları (2013-03 – 2017-02)')
    axes[0].set_xlabel('Hedef Ay')
    axes[0].set_ylabel('Günlük PM2.5 (µg/m³)')
    axes[0].legend(loc='upper left', ncol=2, fontsize=8)
    axes[0].grid(alpha=0.25)

    # Correlation for modeling decisions is computed on development data only.
    dev_daily_fig = daily[daily['split'] != 'test']
    dev_pivot_fig = dev_daily_fig.pivot(index='date', columns='station', values='pm25_mean')
    corr_matrix_fig = dev_pivot_fig.corr(method='pearson').to_numpy()
    corr_pairs_fig = corr_matrix_fig[np.triu_indices_from(corr_matrix_fig, k=1)]
    dev_station_corr = float(np.nanmean(corr_pairs_fig))

    st_order = station_df.sort_values('target_mean', ascending=True)
    y_st = np.arange(len(st_order))
    axes[1].barh(y_st, st_order['target_mean'], color='#3182bd', alpha=0.85, label='Ortalama')
    axes[1].scatter(st_order['target_median'], y_st, color='#d95f02', zorder=4, s=36, label='Medyan')
    axes[1].set_yticks(y_st)
    axes[1].set_yticklabels(st_order['station'])
    axes[1].set_title(
        f'B) İstasyon Ortalamaları (Geliştirme Pearson r={tr_corr(dev_station_corr)})'
    )
    axes[1].set_xlabel('Ertesi Gün PM2.5 (µg/m³)')
    axes[1].legend(loc='lower right')
    axes[1].grid(axis='x', alpha=0.25)
    fig.tight_layout()
    fig3_path = REPORT / 'fig3_seasonality_and_station_regimes.png'
    fig.savefig(fig3_path, dpi=160, metadata={'Software': 'stage5.py'})
    plt.close(fig)

    # Figure 4: Autocorrelation decay & correlations (pilot meteorology vs auxiliary pollutants)
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), dpi=160)
    # Only explicitly tabulated lags are drawn; no invented intermediate points.
    lag_rows = corr_df[
        corr_df['feature'].str.match(r'^pm25_(?:mean \(lag 0|lag\d+ \()')
    ].copy()
    import re
    def day_gap(label: str) -> int:
        if label.startswith('pm25_mean (lag 0'):
            return 1
        match = re.search(r'pm25_lag(\d+)', label)
        if not match:
            raise ValueError(f'Bilinmeyen PM2.5 gecikmesi: {label}')
        return int(match.group(1)) + 1

    lag_rows['target_day_gap'] = lag_rows['feature'].map(day_gap)
    lag_rows = lag_rows.sort_values('target_day_gap')
    axes[0].plot(
        lag_rows['target_day_gap'], lag_rows['pearson_target_d_plus_1'],
        marker='o', linestyle=':', markersize=5, color='#1f77b4',
        linewidth=1.2, label='Pearson r (seçilmiş gecikmeler)'
    )
    axes[0].plot(
        lag_rows['target_day_gap'], lag_rows['spearman_target_d_plus_1'],
        marker='s', linestyle=':', markersize=4, color='#ff7f0e',
        linewidth=1.2, label='Spearman rho (seçilmiş gecikmeler)'
    )
    axes[0].set_xticks(lag_rows['target_day_gap'])
    axes[0].set_title('A) Seçilmiş Gecikmeler: PM2.5 ve Ertesi Gün Hedefi')
    axes[0].set_xlabel('Özellik günü ile hedef günü arasındaki fark (gün)')
    axes[0].set_ylabel('Korelasyon katsayısı (tüm dönem; betimsel)')
    axes[0].legend(loc='upper right', fontsize=8)
    axes[0].grid(alpha=0.25)

    cov_rows = corr_df[corr_df['pilot_role'].isin(['pilot_meteoroloji_girdisi', 'yardimci_kirletici_kapsam_disi'])].copy()
    cov_rows['short_name'] = [
        c.split(' ')[0].replace('_mean', '').replace('_sum', '').upper()
        + (' [Kapsam Dışı]' if r == 'yardimci_kirletici_kapsam_disi' else ' [Pilot Girdi]')
        for c, r in zip(cov_rows['feature'], cov_rows['pilot_role'])
    ]
    cov_rows = cov_rows.sort_values('spearman_target_d_plus_1', ascending=True)
    y_cov = np.arange(len(cov_rows))
    axes[1].barh(y_cov - 0.18, cov_rows['spearman_same_day_d'], height=0.35, color='#9ecae1', label='Eşzamanlı X(d)–PM2.5(d) [d+1 değeri girilirse sızıntı]')
    axes[1].barh(y_cov + 0.18, cov_rows['spearman_target_d_plus_1'], height=0.35, color='#2b5c8f', label='X(d)–PM2.5(d+1) [Tahmin sinyali]')
    axes[1].axvline(0, color='black', linewidth=0.8)
    axes[1].set_yticks(y_cov)
    axes[1].set_yticklabels(cov_rows['short_name'])
    axes[1].set_title('B) Meteoroloji ve Yardımcı Kirleticilerin Spearman Korelasyonu')
    axes[1].set_xlabel('Spearman rho')
    axes[1].legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=1, fontsize=7)
    axes[1].grid(axis='x', alpha=0.25)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig4_path = REPORT / 'fig4_meteorology_lags_and_auxiliary_pollutants.png'
    fig.savefig(fig4_path, dpi=160, metadata={'Software': 'stage5.py'})
    plt.close(fig)

    # Figure 5: Physical consistency (PM2.5 vs PM10) and extreme value / wind dispersion diagnostics
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), dpi=160)
    both_pm = data[['PM2.5', 'PM10']].dropna()
    viol = both_pm[both_pm['PM2.5'] > both_pm['PM10']]
    ok = both_pm[both_pm['PM2.5'] <= both_pm['PM10']]
    axes[0].scatter(ok['PM10'].iloc[::15], ok['PM2.5'].iloc[::15], s=4, alpha=0.18, color='#4c78a8', label='Normal: PM2.5 <= PM10 (1/15 örneklem)')
    axes[0].scatter(viol['PM10'].iloc[::5], viol['PM2.5'].iloc[::5], s=6, alpha=0.35, color='#e45756', label=f'Terslik: PM2.5 > PM10 (n={tr_int(len(viol))}, %{tr_float(100 * len(viol) / len(both_pm))})')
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
    fig5_path = REPORT / 'fig5_anomalies_and_physical_consistency.png'
    fig.savefig(fig5_path, dpi=160, metadata={'Software': 'stage5.py'})
    plt.close(fig)

    return [
        fig1_path.relative_to(ROOT).as_posix(),
        fig2_path.relative_to(ROOT).as_posix(),
        fig3_path.relative_to(ROOT).as_posix(),
        fig4_path.relative_to(ROOT).as_posix(),
        fig5_path.relative_to(ROOT).as_posix(),
    ]


def update_progress_docx(docx_path: Path) -> None:
    if not docx_path.exists():
        raise FileNotFoundError(f'Aşama 5 Word hedef belgesi bulunamadı: {docx_path}')
    import docx
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    def set_cell_text(cell, text: str, sz_val: str = '16') -> None:
        p = cell.paragraphs[0]
        for child in list(p._p):
            if child.tag != qn('w:pPr'):
                p._p.remove(child)
        r = OxmlElement('w:r')
        rPr = OxmlElement('w:rPr')
        sz = OxmlElement('w:sz')
        sz.set(qn('w:val'), sz_val)
        rPr.append(sz)
        r.append(rPr)
        t = OxmlElement('w:t')
        if text.startswith(' ') or text.endswith(' '):
            t.set(qn('xml:space'), 'preserve')
        t.text = text
        r.append(t)
        p._p.append(r)

    original_bytes = docx_path.read_bytes()
    doc = docx.Document(io.BytesIO(original_bytes))
    # Preflight ALL Stage 5 structures before mutating the in-memory document.
    profile_candidates = [
        t for t in doc.tables
        if len(t.columns) == 2 and len(t.rows) > 1
        and [c.text.strip() for c in t.rows[0].cells] == ['Özellik', 'Değer / gözlem']
        and {'Örnek sayısı', 'Feature sayısı', 'Target adı ve anlamı'}
        .issubset({r.cells[0].text.strip() for r in t.rows[1:]})
    ]
    eda_candidates = [
        t for t in doc.tables if len(t.columns) == 3 and len(t.rows) == 6
        and [c.text.strip() for c in t.rows[0].cells] == [
            'Figür / tablo', 'Ne gösteriyor?', 'Modelleme kararına etkisi'
        ]
    ]
    decision_candidates = [
        t for t in doc.tables if len(t.columns) == 1 and len(t.rows) == 1
        and t.cell(0, 0).text.strip().startswith('EDA sonucunda alınan kararlar')
    ]
    control_headings = [p for p in doc.paragraphs if p.text.strip() == 'Aşama 5 Kontrolü']
    control_candidates = []
    if len(control_headings) == 1:
        # A heading must point immediately to its own two-column control table.
        control_candidates = [
            t for t in doc.tables if t._tbl is control_headings[0]._p.getnext()
        ]
    expected_control = {
        'Durum', 'Teslim tarihi', 'Teslim edilen dosya/link',
        'En önemli kanıt', 'Açık kalan karar', 'Öğretim elemanı notu'
    }
    if (
        len(profile_candidates) != 1 or len(eda_candidates) != 1
        or len(decision_candidates) != 1 or len(control_candidates) != 1
    ):
        raise ValueError(
            'Aşama 5 Word şablon doğrulaması başarısız: '
            f'5.1={len(profile_candidates)}, 5.2={len(eda_candidates)}, '
            f'5.3={len(decision_candidates)}, kontrol={len(control_candidates)}'
        )
    control = control_candidates[0]
    if (len(control.columns) != 2 or len(control.rows) != 7
            or [c.text.strip() for c in control.rows[0].cells]
            != ['Alan', 'Doldurulacak bilgi']
            or {r.cells[0].text.strip() for r in control.rows[1:]} != expected_control
            or len({r.cells[0].text.strip() for r in control.rows[1:]}) != 6):
        raise ValueError('Aşama 5 Kontrol alanları eksik veya tekrarlı')
    profile_expected = {
        'Örnek sayısı', 'Feature sayısı', 'Target adı ve anlamı',
        'Sınıf dağılımı / target dağılımı', 'Eksik değer oranı',
        'Tekrarlı kayıt', 'Aykırı değer ihtimali', 'Dengesizlik var mı?',
        'Potansiyel leakage alanları', 'Veri ön işleme ihtiyacı'
    }
    profile_labels = [r.cells[0].text.strip() for r in profile_candidates[0].rows[1:]]
    if (not profile_expected.issubset(profile_labels)
            or len(profile_labels) != len(set(profile_labels))):
        raise ValueError('Aşama 5.1 profil alanları eksik veya tekrarlı')

    summary_path = ROOT / 'reports/stage5/summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    missingness_df = pd.read_csv(
        ROOT / 'reports/stage5/missingness_summary.csv'
    )
    distributions_df = pd.read_csv(
        ROOT / 'reports/stage5/feature_distributions.csv'
    )

    rain_rows = distributions_df[
        (distributions_df['variable'] == 'RAIN')
        & (distributions_df['level'] == 'hourly_raw')
    ]

    if len(rain_rows) != 1:
        raise ValueError("Saatlik RAIN istatistikleri bulunamadı veya tekrarlı")

    rain_row = rain_rows.iloc[0]
    monthly_df = pd.read_csv(
        ROOT / 'reports/stage5/monthly_regime_summary.csv'
    )

    december_2015 = monthly_df.loc[
        (monthly_df['target_year_month'] == '2015-12')
        & (monthly_df['period_scope'] == 'development_period'),
        'target_mean'
    ]

    if len(december_2015) != 1:
        raise ValueError("2015-12 aylık ortalaması bulunamadı veya tekrarlı")

    december_mean = float(december_2015.iloc[0])
    missing_by_column = missingness_df.set_index('column')
    correlations_df = pd.read_csv(ROOT / 'reports/stage5/correlations_and_lags.csv')

    def corr_value(feature_prefix: str, field: str) -> float:
        matches = correlations_df[
            correlations_df['feature'].str.startswith(feature_prefix, na=False)
        ]
        if len(matches) != 1:
            raise ValueError(f'Korelasyon CSV özelliği tekil değil: {feature_prefix}')
        return float(matches.iloc[0][field])

    def missing_detail(name: str) -> str:
        row = missing_by_column.loc[name]
        missing_count = int(row['hourly_missing'])
        missing_pct = float(row['hourly_missing_pct'])

        return (
            f"{name} %{tr_float(missing_pct)} "
            f"({tr_int(missing_count)})"
        )

    # 5.1 Veri Profil Tablosu
    matching_tables = []

    for table in doc.tables:
        if not table.rows or len(table.columns) != 2:
            continue

        headers = [cell.text.strip() for cell in table.rows[0].cells]

        labels = {
            row.cells[0].text.strip()
            for row in table.rows[1:]
        }

        if (
            headers == ['Özellik', 'Değer / gözlem']
            and {'Örnek sayısı', 'Feature sayısı',
                 'Target adı ve anlamı'}.issubset(labels)
        ):
            matching_tables.append(table)

    if len(matching_tables) != 1:
        raise ValueError(
            f"Aşama 5.1 profil tablosu bulunamadı veya birden fazla "
            f"eşleşme var: {len(matching_tables)}"
        )

    t51 = matching_tables[0]
    outages = summary['missingness_highlights']['max_consecutive_pm25_missing_hours']
    met_missing = ", ".join(
        missing_detail(name)
        for name in ("WSPM", "RAIN", "PRES", "TEMP", "DEWP", "wd")
    )

    pollutant_missing = ", ".join(
        missing_detail(name)
        for name in ("PM10", "SO2", "NO2", "O3", "CO")
    )
    anomalies = summary['physical_and_sensor_anomalies']
    profile_values = {
        'Örnek sayısı': (
            f"Ham veri: {tr_int(summary['raw_shape'][0])} saatlik kayıt "
            f"({summary['station_count']} istasyon). "
            f"Günlük tablo: {tr_int(summary['station_days_total'])} "
            f"istasyon-günü. "
            f"18 saat koşulunu karşılamayan "
            f"{tr_int(summary['days_below_18_hours'])} gün. "
            f"Geçerli ertesi gün hedefi: "
            f"{tr_int(summary['usable_next_day_targets'])}. "
            "Nihai ortak modelleme örneklemi henüz bu aşamada "
            "doğrulanmamıştır."
        ),
        'Feature sayısı': (
            'Ham tabloda 18 kolon: satır kimliği (No), 4 takvim/saat alanı (year, month, day, hour), '
            'istasyon kimliği (station), hedef/ana seri (PM2.5), 6 meteoroloji alanı (TEMP, PRES, DEWP, RAIN, WSPM sayısal; '
            'wd 16 yönlü kategorik) ve 5 diğer kirletici (PM10, SO2, NO2, CO, O3). '
            'Pilot modellerde yalnızca geçmiş PM2.5, 6 meteoroloji değişkeninin 7/14/28 günlük özetleri, takvim ve istasyon '
            'kimliği kullanılır; diğer 5 kirletici pilotta kapsam dışı yardımcı EDA teşhisi olarak incelenmiştir.'
        ),
        'Target adı ve anlamı': (
            'target_pm25_next_day: her istasyon için d günü sonunda, yalnızca <=d günü bilinen ölçümlerle tahmin edilen '
            'd+1 gününün (>=18 geçerli saat şartını sağlayan) günlük ortalama PM2.5 konsantrasyonu (µg/m³, sürekli regresyon hedefi).'
        ),
        'Sınıf dağılımı / target dağılımı': (
            f"Sağa çarpık sürekli dağılım "
            f"(n={tr_int(summary['usable_next_day_targets'])}): "
            f"ortalama {tr_float(summary['target_distribution']['mean'])}, "
            f"std {tr_float(summary['target_distribution']['std'])}, "
            f"medyan {tr_float(summary['target_distribution']['median'])}, "
            f"IQR {tr_float(summary['target_distribution']['iqr'])}, "
            f"p05 {tr_float(summary['target_distribution']['p05'])}, "
            f"p95 {tr_float(summary['target_distribution']['p95'])}, "
            f"p99 {tr_float(summary['target_distribution']['p99'])}, "
            f"maksimum {tr_float(summary['target_distribution']['max'])} "
            "µg/m³. "
            f"Çarpıklık: "
            f"{tr_float(summary['target_distribution']['skewness'])}; "
            f"log1p sonrası: "
            f"{tr_float(summary['target_distribution']['log1p_skewness'])}. "
            f"Eğitim ortalaması: "
            f"{tr_float(summary['split_target_summary']['train']['mean'])}, "
            f"doğrulama ortalaması: "
            f"{tr_float(summary['split_target_summary']['validation']['mean'])}, "
            f"test ortalaması: "
            f"{tr_float(summary['split_target_summary']['test']['mean'])} "
            "µg/m³."
        ),
        'Eksik değer oranı': (
            f"Saatlik hücrelerde toplam "
            f"{tr_int(summary['missingness_highlights']['total_hourly_missing_cells'])} eksik: "
            f"PM2.5 %{tr_float(summary['missingness_highlights']['pm25_hourly_missing_pct'])} "
            f"({tr_int(summary['missingness_highlights']['pm25_hourly_missing'])} saat); "
            f"meteorolojide {met_missing}; "
            f"kapsam dışı kirleticilerde {pollutant_missing}. "
            f"6 kirleticinin tamamı "
            f"{tr_int(summary['missingness_highlights']['all_6_pollutants_simultaneously_missing_hours'])} "
            f"saatte, 5 sayısal meteoroloji alanı "
            f"{tr_int(summary['missingness_highlights']['all_5_numeric_met_simultaneously_missing_hours'])} "
            "saatte eşzamanlı eksiktir. "
            f"En uzun kesintisiz PM2.5 kopukluğu Aotizhongxin’de "
            f"{tr_int(outages['Aotizhongxin'])} saat, Huairou’da "
            f"{tr_int(outages['Huairou'])} saat, Shunyi’de "
            f"{tr_int(outages['Shunyi'])} saattir."

        ),
        'Tekrarlı kayıt': (
            f"{tr_int(summary['data_checks']['duplicate_station_hours'])} "
            "tekrarlı (station, timestamp) anahtarı ve "
            f"{tr_int(summary['data_checks']['missing_timestamps_total'])} "
            "eksik takvim saati. "
            f"{summary['station_count']} istasyonun tamamı "
            f"{tr_int(summary['raw_shape'][0] // summary['station_count'])} "
            "saatlik eksiksiz zaman ızgarasına sahiptir "
            "(reports/stage4/summary.json)."
        ),
        'Aykırı değer ihtimali': (
            f"Saatlik PM2.5 değeri "
            f"{tr_int(anomalies['hourly_pm25_ge_500'])} saatte "
            "500 µg/m³ veya üzerindedir. "
            f"PM2.5=999: {tr_int(anomalies['hourly_pm25_eq_999'])} saat; "
            f"PM10=999: {tr_int(anomalies['hourly_pm10_eq_999'])} saat; "
            f"CO=10.000: {tr_int(anomalies['hourly_co_eq_10000'])} saat. "
            f"PM2.5 > PM10 gözlemleri: "
            f"{tr_int(anomalies['hourly_pm25_gt_pm10_count'])} saat "
            f"(%{tr_float(anomalies['hourly_pm25_gt_pm10_pct'])}). "
            f"10 µg/m³ üzerindeki farklar: "
            f"{tr_int(anomalies['hourly_pm25_gt_pm10_by_10ug_count'])} saat. "
            f"DEWP > TEMP: "
            f"{tr_int(anomalies['hourly_dewp_gt_temp_count'])} saat. "
            f"RAIN sıfır oranı: "
            f"%{tr_float(anomalies['hourly_rain_zero_pct'])}. "
            f"Yağış çarpıklığı "
            f"{tr_float(float(rain_row['skewness']))}; "
            f"maksimum "
            f"{str(float(rain_row['max'])).replace('.', ',')} mm/saat."
        ),
        'Dengesizlik var mı?': (
            'Sınıflandırma dengesizliği yoktur; sürekli regresyon hedefinde sağ kuyruk ve mevsimsel rejim farkı bulunur. '
            f"Geliştirme dönemi ortalaması: {tr_float(summary['development_period_target_distribution']['mean'])} µg/m³; "
            f"Aralık 2015 ortalaması: {tr_float(december_mean)} µg/m³. "
            'İstasyon ortalama ve medyanları rapordaki istasyon tablosunda ayrı sunulmuştur.'
        ),
        'Potansiyel leakage alanları': (
            '1) d+1 gününün ölçülen meteorolojisi/kirleticilerinin d gününde kullanılmasının sızıntı oluşturması. '
            'Gün d eşzamanlı korelasyonları: '
            f"PM2.5–PM10 Pearson r={tr_corr(corr_value('pm10_mean (gun d)', 'pearson_same_day_d'))}, "
            f"PM2.5–CO r={tr_corr(corr_value('co_mean (gun d)', 'pearson_same_day_d'))}, "
            f"PM2.5–WSPM r={tr_corr(corr_value('wspm_mean (gun d)', 'pearson_same_day_d'))}. "
            'd gününde bilinen meteorolojiyi kullanmak tek başına veri sızıntısı değildir. '
            '2) Seçim sınırında target_date yerine date ile ayırmak. '
            '3) Tüm veri üzerinde öğrenilen doldurma/ölçekleme. '
            '4) 7/14/28 günlük pencereleri farklı eksik satırlarla kıyaslamak.'
        ),
        'Veri ön işleme ihtiyacı': (
            f"1) <18 saatlik günlük hedeflerin ({tr_int(summary['days_below_18_hours'])} gün) elenmesi ve doldurulmaması. "
            '2) 28 günlük pencere için ilk 27 özellik günü '
            '(01–27.03.2013) ısınma nedeniyle hariç tutulur; '
            'ilk değerlendirilen özellik günü 28.03.2013, '
            'ilk hedef günü 29.03.2013 olur. '
            '3) Girdi eksikleri için yalnızca geçmişe dayalı (nedensel) doldurma, pencere içi geçerli gün oranı/eksiklik bayrağı '
            've yalnız ilgili eğitim penceresinde öğrenilen medyan/ölçekleme (Ridge için StandardScaler). '
            '4) Takvim (ay döngüsü), rüzgâr yönü/hızı ve istasyon kimliği kodlaması.'
        ),
    }
    for row in t51.rows[1:]:
        key = row.cells[0].text.strip()
        if key in profile_values:
            set_cell_text(row.cells[1], profile_values[key])

        # 5.2 Zorunlu EDA Çıktıları
    matching_tables = []

    for table in doc.tables:
        if len(table.columns) != 3 or len(table.rows) != 6:
            continue

        headers = [cell.text.strip() for cell in table.rows[0].cells]

        if headers == [
            'Figür / tablo',
            'Ne gösteriyor?',
            'Modelleme kararına etkisi'
        ]:
            matching_tables.append(table)

    if len(matching_tables) != 1:
        raise ValueError(
            f"Aşama 5.2 EDA tablosu bulunamadı veya birden fazla "
            f"eşleşme var: {len(matching_tables)}"
        )

    t52 = matching_tables[0]
    fig_rows = [
        (
            'reports/stage5/fig1_target_distribution_and_splits.png; '
            'reports/stage5/feature_distributions.csv; '
            'reports/stage4/head.csv; reports/stage4/schema.csv',
            f"Ham şema ({tr_int(summary['raw_shape'][0])}×{summary['raw_shape'][1]}), ilk 10 satır; "
            f"ertesi gün PM2.5 hedefi (n={tr_int(summary['usable_next_day_targets'])}): "
            f"ortalama {tr_float(summary['target_distribution']['mean'])}, "
            f"std {tr_float(summary['target_distribution']['std'])}, "
            f"medyan {tr_float(summary['target_distribution']['median'])}, "
            f"IQR {tr_float(summary['target_distribution']['iqr'])}, "
            f"p95 {tr_float(summary['target_distribution']['p95'])}, "
            f"maks {tr_float(summary['target_distribution']['max'])} µg/m³; "
            f"çarpıklık {tr_float(summary['target_distribution']['skewness'])} "
            f"(log1p {tr_float(summary['target_distribution']['log1p_skewness'])}). "
            f"Doğrulama/test ort.: {tr_float(summary['split_target_summary']['validation']['mean'])} / "
            f"{tr_float(summary['split_target_summary']['test']['mean'])} µg/m³ (test: tanımlayıcı EDA).",
            'Sağ kuyruktaki gerçek kış kirlilik ataklarını silmemek için hedef kırpılmayacak; uç değerlere daha dayanıklı '
            'ana metrik MAE (µg/m³), kuyruk hatalarını izleyen yardımcı metrik RMSE olacak. Tek yaz doğrulaması kış rejimini '
            'temsil etmediğinden 15 aylık kayan seçim protokolü uygulanacak.',
        ),
        (
            'reports/stage5/fig2_missingness_and_window_coverage.png; '
            'reports/stage5/missingness_summary.csv; '
            'reports/stage5/station_missingness_and_regimes.csv',
            f"PM2.5 saatlik eksik %{tr_float(summary['missingness_highlights']['pm25_hourly_missing_pct'])}; "
            f"6 kirleticide eşzamanlı eksik {tr_int(summary['missingness_highlights']['all_6_pollutants_simultaneously_missing_hours'])} saat; "
            f"18 saat koşulunu karşılamayan {tr_int(summary['days_below_18_hours'])} istasyon-günü; "
            f"maks kesintiler Aotizhongxin {tr_int(outages['Aotizhongxin'])} saat, Huairou {tr_int(outages['Huairou'])} saat. "
            f"Eksiksiz 7/14/28 günlük pencereler: "
            f"{tr_int(summary['window_coverage_audit']['window_7d']['complete_observed_pm25_window_after_warmup'])}/"
            f"{tr_int(summary['window_coverage_audit']['window_14d']['complete_observed_pm25_window_after_warmup'])}/"
            f"{tr_int(summary['window_coverage_audit']['window_28d']['complete_observed_pm25_window_after_warmup'])} aday gün.",
            '<18 saat koşulunu karşılamayan hedefler doldurulmayacak. '
            '28 günlük pencere için ilk 27 özellik günü '
            '(01–27.03.2013) ısınma nedeniyle hariç tutulur. '
            f"Mevcut EDA teşhisinde "
            f"{tr_int(summary['window_coverage_audit']['unified_common_sample_after_28d_warmup'])} "
            'istasyon-gününde geçerli hedef ve geçmişten ileri '
            'taşınmış PM2.5 değeri bulunmaktadır. '
            'Ancak bu sayı bütün meteoroloji girdilerinin eksiksiz '
            'olduğunu veya nihai ortak modelleme örnekleminin '
            'kesinleştiğini göstermez. '
            'Modelleme örneklemi ayrıca doğrulanmalıdır.',
        ),
        (
            'reports/stage5/fig3_seasonality_and_station_regimes.png; '
            'reports/stage5/monthly_regime_summary.csv',
            f"Aylık PM2.5 rejimleri (2013-03–2017-02); geliştirme döneminde 2015-12 ort. "
            f"{tr_float(december_mean)} µg/m³. 12 istasyon arasında geliştirme dönemi "
            f"Pearson ort. r={tr_corr(summary['inter_station_pm25_correlation']['development_period']['pearson_mean'])}, "
            f"Spearman ort. rho={tr_corr(summary['inter_station_pm25_correlation']['development_period']['spearman_mean'])}. "
            'Nihai test döneminin hedef dağılımı EDA kapsamında incelenmiştir; model performansı ölçülmemiştir.',
            'İstasyonlar bağımsız tekrar (i.i.d.) sayılamaz; MAE önce istasyon içinde sonra istasyonlar arasında eşit ağırlıkla '
            'özetlenecek ve belirsizlik analizinde zaman blokları korunacak. Takvim (ay döngüsü) ve istasyon kimliği '
            'modele temel girdi olarak eklenecek.',
        ),
        (
            'reports/stage5/fig4_meteorology_lags_and_auxiliary_pollutants.png; '
            'reports/stage5/correlations_and_lags.csv',
            'Seçilmiş PM2.5 gecikmelerinin tüm dönem betimsel korelasyonları: '
            f"d–d+1 Pearson r={tr_corr(corr_value('pm25_mean (lag 0', 'pearson_target_d_plus_1'))}, "
            f"Spearman rho={tr_corr(corr_value('pm25_mean (lag 0', 'spearman_target_d_plus_1'))}; "
            f"d−1–d+1 Pearson r={tr_corr(corr_value('pm25_lag1 ', 'pearson_target_d_plus_1'))}. "
            f"Meteoroloji sinyali WSPM r={tr_corr(corr_value('wspm_mean (gun d)', 'pearson_target_d_plus_1'))}, "
            f"TEMP r={tr_corr(corr_value('temp_mean (gun d)', 'pearson_target_d_plus_1'))}, "
            f"PRES r={tr_corr(corr_value('pres_mean (gun d)', 'pearson_target_d_plus_1'))}. "
            'Bu değerler 12 istasyonu birleştiren betimsel ilişkileri gösterir, nedensellik kanıtı değildir.',
            'd günü PM2.5 sinyali, Persistence (yarın=bugün) B0 referansını gerekçelendirir. d+1 gününün gözlenen '
            'meteorolojisi ve kirleticileri sızıntı sayılır; pilotta yalnızca <=d günü bilinen PM2.5 ve 6 meteoroloji özeti '
            'kullanılacak, diğer 5 kirletici pilot model girdisi dışında bırakılacaktır.',
        ),
        (
            'reports/stage5/fig5_anomalies_and_physical_consistency.png; '
            'reports/stage5/anomalies_and_leakage_audit.csv; '
            'reports/stage5/summary.json',
            f"Saatlik PM2.5 > PM10: {tr_int(anomalies['hourly_pm25_gt_pm10_count'])} saat "
            f"(%{tr_float(anomalies['hourly_pm25_gt_pm10_pct'])}); "
            f">10 µg/m³ fark: {tr_int(anomalies['hourly_pm25_gt_pm10_by_10ug_count'])} saat; "
            f"PM2.5=999: {tr_int(anomalies['hourly_pm25_eq_999'])}, "
            f"PM10=999: {tr_int(anomalies['hourly_pm10_eq_999'])}, "
            f"CO=10.000: {tr_int(anomalies['hourly_co_eq_10000'])} saat; "
            f"DEWP > TEMP: {tr_int(anomalies['hourly_dewp_gt_temp_count'])} saat; "
            f"RAIN sıfır oranı %{tr_float(anomalies['hourly_rain_zero_pct'])}.",
            'PM10 ile çift cihaz ölçüm farkları diğer kirleticileri pilotta dışarıda tutma kararını destekler. '
            'RAIN için toplam yağışla birlikte yağışlı saat/gün göstergesi değerlendirilecek; tüm doldurma ve ölçekleme '
            'parametreleri yalnızca ilgili eğitim penceresinde öğrenilerek sızıntı engellenecektir.',
        ),
    ]
    for r_idx, (col0, col1, col2) in enumerate(fig_rows, start=1):
        set_cell_text(t52.rows[r_idx].cells[0], col0)
        set_cell_text(t52.rows[r_idx].cells[1], col1)
        set_cell_text(t52.rows[r_idx].cells[2], col2)

    # 5.3 EDA sonucunda alınan kararlar
    matching_tables = []

    for table in doc.tables:
        if len(table.rows) != 1 or len(table.columns) != 1:
            continue

        content = table.cell(0, 0).text.strip()

        if content.startswith('EDA sonucunda alınan kararlar'):
            matching_tables.append(table)

    if len(matching_tables) != 1:
        raise ValueError(
            f"Aşama 5.3 kararlar kutusu bulunamadı veya "
            f"birden fazla eşleşme var: {len(matching_tables)}"
        )

    t53 = matching_tables[0]
    p_box = t53.rows[0].cells[0].paragraphs[0]
    for child in list(p_box._p):
        if child.tag != qn('w:pPr'):
            p_box._p.remove(child)
    r_title = OxmlElement('w:r')
    rPr_title = OxmlElement('w:rPr')
    b_el = OxmlElement('w:b')
    sz_title = OxmlElement('w:sz')
    sz_title.set(qn('w:val'), '17')
    rPr_title.append(b_el)
    rPr_title.append(sz_title)
    r_title.append(rPr_title)
    t_title = OxmlElement('w:t')
    t_title.text = 'EDA sonucunda alınan kararlar'
    r_title.append(t_title)
    p_box._p.append(r_title)

    decisions = [
        (
            '• Ortak değerlendirme örneklemi ve 28 günlük pencere: '
            'Eksiksiz gözlenen PM2.5 pencereleri için 7, 14 ve 28 '
            'günlük kullanılabilir satır sayıları sırasıyla '
            f"{tr_int(summary['window_coverage_audit']['window_7d']['complete_observed_pm25_window_after_warmup'])}, "
            f"{tr_int(summary['window_coverage_audit']['window_14d']['complete_observed_pm25_window_after_warmup'])} ve "
            f"{tr_int(summary['window_coverage_audit']['window_28d']['complete_observed_pm25_window_after_warmup'])} "
            'olarak hesaplanmıştır. '
            'İlk 27 özellik günü ısınma nedeniyle dışlanır. '
            f"Mevcut EDA teşhisinde "
            f"{tr_int(summary['window_coverage_audit']['unified_common_sample_after_28d_warmup'])} "
            'istasyon-gününde geçerli hedef ve geçmişten ileri '
            'taşınmış PM2.5 değeri bulunmaktadır. '
            'Bu sayı nihai modelleme örneklemi değildir. '
            'Aşama 6 kapsamında ortak özellik matrisi ve '
            'gerçek modelleme örneklemi ayrıca doğrulanmalıdır.'
        ),
        (
            '• Nedensel (causal) eksik veri işleme: '
            'Eksikler bloklu sensör kesintilerinden '
            f"(Aotizhongxin {tr_int(outages['Aotizhongxin'])} saat, "
            f"Huairou {tr_int(outages['Huairou'])} saat, "
            f"Shunyi {tr_int(outages['Shunyi'])} saat) "
            'kaynaklandığından 18 saatlik koşulu karşılamayan '
            f"{tr_int(summary['days_below_18_hours'])} "
            'günlük hedef doldurulmayacaktır. '
            'Girdi özetlerinde ileri-geri interpolasyon '
            'yapılmayacak; yalnızca d gününe kadar bilinen '
            'geçmiş değerlerle ileri doldurma, eksiklik bayrağı '
            've yalnızca ilgili eğitim penceresinde öğrenilen '
            'medyan yedeklemesi kullanılacaktır.'
        ),
        (
            '• Uç değerlerin korunması ve metrik seçimi: '
            'Kış aylarında görülebilen yüksek PM2.5 değerleri '
            f"(günlük maks {tr_float(summary['development_period_target_distribution']['max'])} µg/m³) gerçek ağır "
            'sis/kirlilik ataklarıyla ilişkili olabileceği için (sensör hataları da mümkün) hedef '
            'kırpılmayacaktır. Sağ kuyruk etkisini dengelemek '
            'için ana seçim metriği MAE (µg/m³), uç hataları '
            'izleyen yardımcı metrik RMSE olacaktır.'
        ),
        (
            '• Mevsimsel rejim kayması ve mekânsal bağımlılık: '
            f"Yaz doğrulama (ort. {tr_float(summary['split_target_summary']['validation']['mean'])} µg/m³) ile sonbahar/kış "
            f"test (ort. {tr_float(summary['split_target_summary']['test']['mean'])} µg/m³) "
            f"arasındaki sert rejim farkı ve geliştirme dönemindeki "
            f"2015-12 ort. {tr_float(december_mean)} µg/m³ değeri nedeniyle tek statik "
            'doğrulama yerine önerilen 15 aylık kayan seçim protokolü '
            'uygulanacak; geliştirme döneminde istasyonlar arası '
            'yüksek korelasyon '
            f"(ortalama Pearson r={tr_corr(summary['inter_station_pm25_correlation']['development_period']['pearson_mean'])}) "
            'nedeniyle MAE önce '
            'istasyon içinde sonra istasyonlar arasında eşit '
            'ağırlıkla özetlenecek ve belirsizlik analizinde '
            'zaman blokları korunacaktır.'
        ),
        (
            '• Pilot girdi kapsamı ve sızıntı sınırı: '
            'Diğer 5 kirletici (PM10, SO2, NO2, CO, O3) '
            'Aşama 5 EDA’da pilot kapsam dışı yardımcı teşhis '
            'olarak incelenmiş olup pilot model girdilerine '
            'alınmayacaktır (pilotta yalnızca geçmiş PM2.5, '
            '6 meteoroloji değişkeni, takvim ve istasyon '
            'kimliği kullanılacaktır). Eğitim/doğrulama/test '
            'sınırları sızıntıyı önlemek için target_date '
            '(d+1) üzerinden kesilecektir.'
        ),
    ]
    r_body = OxmlElement('w:r')
    rPr_body = OxmlElement('w:rPr')
    sz_body = OxmlElement('w:sz')
    sz_body.set(qn('w:val'), '16')
    rPr_body.append(sz_body)
    r_body.append(rPr_body)
    for line in decisions:
        r_body.append(OxmlElement('w:br'))
        t_el = OxmlElement('w:t')
        t_el.text = line
        r_body.append(t_el)
    p_box._p.append(r_body)


    # Aşama 5 Kontrolü
    headings = [
        p for p in doc.paragraphs
        if p.text.strip() == 'Aşama 5 Kontrolü'
    ]

    if len(headings) != 1:
        raise ValueError(
            'Aşama 5 Kontrolü başlığı bulunamadı veya tekrar ediyor'
        )

    table_element = headings[0]._p.getnext()
    matches = [
        table for table in doc.tables
        if table._tbl is table_element
    ]

    if len(matches) != 1:
        raise ValueError('Aşama 5 Kontrol tablosu bulunamadı')

    t54 = matches[0]

    expected_labels = {
        'Durum',
        'Teslim tarihi',
        'Teslim edilen dosya/link',
        'En önemli kanıt',
        'Açık kalan karar',
        'Öğretim elemanı notu',
    }

    if len(t54.columns) != 2 or len(t54.rows) != 7:
        raise ValueError('Aşama 5 Kontrol tablosunun boyutu hatalı')

    headers = [c.text.strip() for c in t54.rows[0].cells]
    labels = [r.cells[0].text.strip() for r in t54.rows[1:]]

    if (
        headers != ['Alan', 'Doldurulacak bilgi']
        or set(labels) != expected_labels
        or len(labels) != len(expected_labels)
    ):
        raise ValueError('Aşama 5 Kontrol tablosunun alanları hatalı')

    coverage = summary['window_coverage_audit']
    split_stats = summary['split_target_summary']

    sample_7d = coverage['window_7d'][
        'complete_observed_pm25_window_after_warmup'
    ]
    sample_28d = coverage['window_28d'][
        'complete_observed_pm25_window_after_warmup'
    ]
    common_sample = coverage[
        'unified_common_sample_after_28d_warmup'
    ]
    corr_mean = summary['inter_station_pm25_correlation'][
        'development_period'
    ]['pearson_mean']

    control_values = {
        'Durum': (
            '[ ] Son teslim doğrulaması gerekli — Aşama 5 EDA çıktıları '
            'üretildi; Word raporu, grafikler ve teslim '
            'yerel ham veri üzerinden tekrar üretim doğrulaması gereklidir.'
        ),
        'Teslim tarihi': (
            'Resmî teslim tarihi doğrulanarak eklenecek.'
        ),
        'Teslim edilen dosya/link': (
            'Teslim öncesi hazırlanan çıktılar: '
            'src/stage5.py; reports/stage5/ '
            '(PNG figürler, CSV tablolar, summary.json); '
            'README.md; requirements.txt.'
        ),
        'En önemli kanıt': (
            f"{tr_int(summary['raw_shape'][0])} saatlik kayıt ve "
            f"{tr_int(summary['station_days_total'])} istasyon-günü; "
            f"Aotizhongxin'de "
            f"{tr_int(outages['Aotizhongxin'])} saatlik kesinti; "
            f"7/28 günlük eksiksiz geçmiş pencereleri için "
            f"{tr_int(sample_7d)} / {tr_int(sample_28d)} örnek; "
            f"doğrulama/test PM2.5 ortalamaları "
            f"{tr_float(split_stats['validation']['mean'])} / "
            f"{tr_float(split_stats['test']['mean'])} µg/m³; "
            f"geliştirme döneminde ortalama istasyonlar arası "
            f"Pearson r={tr_corr(corr_mean)}; "
            f"PM2.5 > PM10 anomalisi "
            f"%{tr_float(anomalies['hourly_pm25_gt_pm10_pct'])}."
        ),
        'Açık kalan karar': (
            f"Aşama 5 denetimindeki {tr_int(common_sample)} "
            'ortak kapsamlı aday satırın nihai modelleme '
            'örneklemi olduğu henüz doğrulanmadı. '
            'Aşama 6 kapsamında 7/14/28 günlük nedensel '
            'özellik matrisleri, eksik veri işlemleri, '
            'sızıntı kontrolleri ve model deneyleri '
            'ayrıca doğrulanmalıdır.'
        ),
        'Öğretim elemanı notu': (
            'Öğretim elemanı değerlendirmesine ayrılmıştır.'
        ),
    }
    for row in t54.rows[1:]:
        key = row.cells[0].text.strip()
        if key in control_values:
            set_cell_text(row.cells[1], control_values[key])

    buf = io.BytesIO()
    doc.save(buf)
    with zipfile.ZipFile(io.BytesIO( buf.getvalue())) as z_mod:
        new_doc_xml = z_mod.read('word/document.xml')

    out_buf = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(original_bytes), 'r') as z_in:
        with zipfile.ZipFile(out_buf, 'w') as z_out:
            for info in z_in.infolist():
                payload = new_doc_xml if info.filename == 'word/document.xml' else z_in.read(info.filename)
                z_out.writestr(info, payload)
    # Atomic replacement protects original on late I/O or serialization failures.
    with tempfile.NamedTemporaryFile(dir=docx_path.parent, suffix='.docx', delete=False) as temp:
        tmp_path = Path(temp.name)
        try:
            temp.write(out_buf.getvalue())
            temp.flush()
            os.fsync(temp.fileno())
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp_path, docx_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def verify_targets_match(stage4_df: pd.DataFrame, daily: pd.DataFrame) -> dict:
    """Aşama 4 daily_targets.csv ile Aşama 5 günlük tablosunu karşılaştırır.

    Yalnız satır sayısına bakılmaz; anahtar kümeleri (station, date, target_date),
    hedef değerleri, gün ortalamaları, geçerli saat sayıları ve split değerleri
    açık bir toleransla (TARGET_TOLERANCE) kontrol edilir. Uyuşmazlık hata sayılır.
    """
    valid_daily = daily[daily['target_pm25_next_day'].notna()].copy()
    result = {
        'stage4_rows': int(len(stage4_df)),
        'stage5_valid_rows': int(len(valid_daily)),
        'tolerance': TARGET_TOLERANCE,
    }
    if len(stage4_df) != len(valid_daily):
        raise ValueError(
            f'Aşama 4 ({len(stage4_df)}) ile Aşama 5 ({len(valid_daily)}) geçerli hedef '
            'satır sayıları uyuşmuyor; hedef kurallarını inceleyin.'
        )
    if stage4_df.duplicated(['station', 'date']).any() or stage4_df.duplicated(['station', 'target_date']).any():
        raise ValueError('Aşama 4 CSV dosyasında tekrarlı (station, date/target_date) anahtarı var')
    keys4 = set(zip(stage4_df['station'], stage4_df['date'], stage4_df['target_date']))
    keys5 = set(zip(valid_daily['station'], valid_daily['date'], valid_daily['target_date']))
    result['key_sets_equal'] = keys4 == keys5
    if keys4 != keys5:
        raise ValueError(
            f'Anahtar kümeleri uyuşmuyor; yalnız Aşama 4: {sorted(keys4 - keys5)[:5]}, '
            f'yalnız Aşama 5: {sorted(keys5 - keys4)[:5]}'
        )
    merged = stage4_df.merge(
        valid_daily[['station', 'date', 'pm25_mean', 'pm25_hours', 'target_date',
                     'target_pm25_next_day', 'split']],
        on=['station', 'date'], how='left', validate='one_to_one', suffixes=('_s4', '_s5'),
    )
    for col in ('target_date', 'split'):
        diff = int((merged[f'{col}_s4'] != merged[f'{col}_s5']).sum())
        result[f'{col}_equal'] = diff == 0
        if diff:
            raise ValueError(f'{col} uyuşmazlığı: {diff} satır')
    for col in ('pm25_mean', 'target_pm25_next_day'):
        a = merged[f'{col}_s4'].to_numpy(dtype=float)
        b = merged[f'{col}_s5'].to_numpy(dtype=float)
        # pm25_mean, <18 saatlik günlerde iki aşamada da NaN'dir; NaN == NaN kabul edilir.
        max_diff = float(np.nanmax(np.abs(a - b)))
        close = bool(np.isclose(
            a, b, rtol=TARGET_TOLERANCE['rtol'], atol=TARGET_TOLERANCE['atol'], equal_nan=True
        ).all())
        result[f'{col}_equal'] = close
        result[f'{col}_max_abs_diff'] = max_diff
        if not close:
            raise ValueError(f'{col} sayısal uyuşmazlık: maks |fark| = {max_diff}')
    result['pm25_hours_equal'] = bool((merged['pm25_hours_s4'] == merged['pm25_hours_s5']).all())
    if not result['pm25_hours_equal']:
        raise ValueError('pm25_hours uyuşmazlığı')
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--update-docx', action='store_true',
                       help='Analiz ve grafiklerden sonra Word Aşama 5 güncellemesi')
    modes.add_argument('--docx-only', action='store_true',
                       help='Mevcut reports/stage5 CSV/JSON ile yalnız Word güncellemesi; ham veri gerekmez')
    args = parser.parse_args()

    if args.docx_only:
        try:
            update_progress_docx(
                ROOT / 'reports/Proje_Ilerleme_Belgesi_Ilk_Dort_Asama.docx'
            )
        except Exception as exc:
            raise RuntimeError(f'Aşama 5 Word güncellemesi başarısız: {exc}') from exc
        print('Aşama 5 Word güncellemesi tamamlandı (yalnız mevcut CSV/JSON).')
        return

    ensure_output_dirs(ROOT)
    data, _, _, checks = load_hourly_data(ROOT, download=args.download)
    daily = build_daily_frame(data)

    if not DAILY_TARGETS.exists():
        raise FileNotFoundError(
            'data/processed/daily_targets.csv bulunamadı; önce repo kökünde '
            "'python src/stage4.py --download' çalıştırın (Aşama 5, hedef doğrulamasını "
            'bu dosya üzerinden yapar).'
        )
    stage4_targets = pd.read_csv(DAILY_TARGETS, parse_dates=['date', 'target_date'])
    verification = verify_targets_match(stage4_targets, daily)

    missing_df = compute_missingness_table(data, daily)
    station_df = compute_station_table(data, daily)
    dist_df = compute_distributions_table(data, daily)
    corr_df = compute_correlations_table(daily)
    monthly_df = compute_monthly_regime_table(daily)
    window_cov = compute_window_coverage(daily)
    anomalies_df = compute_anomalies_and_leakage_table(data, daily, window_cov)

    missing_df.to_csv(REPORT / 'missingness_summary.csv', index=False, lineterminator='\n')
    station_df.to_csv(REPORT / 'station_missingness_and_regimes.csv', index=False, lineterminator='\n')
    dist_df.to_csv(REPORT / 'feature_distributions.csv', index=False, lineterminator='\n')
    corr_df.to_csv(REPORT / 'correlations_and_lags.csv', index=False, lineterminator='\n')
    monthly_df.to_csv(REPORT / 'monthly_regime_summary.csv', index=False, lineterminator='\n')
    anomalies_df.to_csv(REPORT / 'anomalies_and_leakage_audit.csv', index=False, lineterminator='\n')

    figure_paths = generate_figures(
        data, daily, missing_df, station_df, corr_df, monthly_df, window_cov
    )

    piv = daily.pivot(index='date', columns='station', values='pm25_mean')
    p_corr = piv.corr(method='pearson').values
    s_corr = piv.corr(method='spearman').values
    tri = np.triu_indices_from(p_corr, k=1)

    both_pm = data[['PM2.5', 'PM10']].dropna()
    valid_targets = daily[daily['target_pm25_next_day'].notna()]['target_pm25_next_day']
    dev_daily = daily[daily['split'] != 'test']
    dev_valid_targets = dev_daily[dev_daily['target_pm25_next_day'].notna()]['target_pm25_next_day']
    piv_dev = dev_daily.pivot(index='date', columns='station', values='pm25_mean')
    p_corr_dev = piv_dev.corr(method='pearson').values
    s_corr_dev = piv_dev.corr(method='spearman').values
    tri_dev = np.triu_indices_from(p_corr_dev, k=1)

    summary = {
        'raw_shape': [int(len(data)), int(data.shape[1] - 2)],
        'station_count': int(data['station'].nunique()),
        'station_days_total': int(len(daily)),
        'days_below_18_hours': int((daily['pm25_hours'] < 18).sum()),
        'usable_next_day_targets': int(len(valid_targets)),
        'data_checks': {
            'archive_sha256_verified': checks['archive_sha256_verified'],
            'station_csv_count': checks['station_csv_count'],
            'expected_rows': checks['expected_rows'],
            'duplicate_station_hours': checks['duplicate_station_hours'],
            'missing_timestamps_total': int(sum(checks['missing_timestamps'].values())),
        },
        'target_verification': verification,
        'target_distribution': {
            'mean': round(float(valid_targets.mean()), 4),
            'std': round(float(valid_targets.std()), 4),
            'median': round(float(valid_targets.median()), 4),
            'iqr': round(float(valid_targets.quantile(0.75) - valid_targets.quantile(0.25)), 4),
            'p05': round(float(valid_targets.quantile(0.05)), 4),
            'p95': round(float(valid_targets.quantile(0.95)), 4),
            'p99': round(float(valid_targets.quantile(0.99)), 4),
            'max': round(float(valid_targets.max()), 4),
            'skewness': round(float(valid_targets.skew()), 4),
            'log1p_skewness': round(float(np.log1p(valid_targets).skew()), 4),
        },
        'development_period_target_distribution': {
            'period_scope': 'development_only_train_plus_validation_target_date_le_2016_08_31',
            'rows': int(len(dev_valid_targets)),
            'mean': round(float(dev_valid_targets.mean()), 4),
            'std': round(float(dev_valid_targets.std()), 4),
            'median': round(float(dev_valid_targets.median()), 4),
            'iqr': round(float(dev_valid_targets.quantile(0.75) - dev_valid_targets.quantile(0.25)), 4),
            'p05': round(float(dev_valid_targets.quantile(0.05)), 4),
            'p95': round(float(dev_valid_targets.quantile(0.95)), 4),
            'p99': round(float(dev_valid_targets.quantile(0.99)), 4),
            'max': round(float(dev_valid_targets.max()), 4),
            'skewness': round(float(dev_valid_targets.skew()), 4),
            'log1p_skewness': round(float(np.log1p(dev_valid_targets).skew()), 4),
        },
        'split_target_summary': {
            sp: {
                'rows': int(len(g)),
                'mean': round(float(g['target_pm25_next_day'].mean()), 4),
                'std': round(float(g['target_pm25_next_day'].std()), 4),
                'median': round(float(g['target_pm25_next_day'].median()), 4),
                'p95': round(float(g['target_pm25_next_day'].quantile(0.95)), 4),
                'max': round(float(g['target_pm25_next_day'].max()), 4),
            }
            for sp, g in daily[daily['target_pm25_next_day'].notna()].groupby('split')
        },
        'eda_period_and_test_audit_policy': {
            'test_target_distribution_previously_inspected': True,
            'test_model_performance_evaluated': False,
            'terminology_note': (
                'Test donemi (2016-09..2017-02) hedef dagilimi Asama 4 ve Asama 5 betimsel EDA '
                'tablolarinda incelenmistir; bu nedenle "hic gorulmemis test" ifadesi kullanilmaz, '
                '"model secimi ve hiperparametre kararlarinda kullanilmayan, model performansi '
                'henuz olculmemis nihai test donemi" ifadesi kullanilir.'
            ),
            'outputs_period_scope': {
                'missingness_summary.csv': 'full_period_2013_03_to_2017_02',
                'station_missingness_and_regimes.csv': 'full_period_2013_03_to_2017_02',
                'feature_distributions.csv': 'full_period_and_split_subsets_including_development_and_test',
                'correlations_and_lags.csv': 'both_full_period_and_development_period_reported_separately',
                'monthly_regime_summary.csv': 'all_48_months_labeled_by_development_vs_test_period_scope',
                'anomalies_and_leakage_audit.csv': 'full_period_and_development_period_explicitly_labeled',
            },
        },
        'missingness_highlights': {
            'total_hourly_missing_cells': int(data[POLLUTANT_COLS + MET_NUM_COLS + ['wd']].isna().sum().sum()),
            'pm25_hourly_missing': int(data['PM2.5'].isna().sum()),
            'pm25_hourly_missing_pct': round(float(data['PM2.5'].isna().mean() * 100.0), 4),
            'all_6_pollutants_simultaneously_missing_hours': int(data[POLLUTANT_COLS].isna().all(axis=1).sum()),
            'all_5_numeric_met_simultaneously_missing_hours': int(data[MET_NUM_COLS].isna().all(axis=1).sum()),
            'max_consecutive_pm25_missing_hours': {
                row['station']: int(row['max_pm25_gap_hours'])
                for _, row in station_df.iterrows()
            },
        },
        'window_coverage_audit': window_cov,
        'inter_station_pm25_correlation': {
            'period_scope': 'full_period_2013_03_to_2017_02',
            'pearson_mean': round(float(p_corr[tri].mean()), 4),
            'pearson_min': round(float(p_corr[tri].min()), 4),
            'pearson_max': round(float(p_corr[tri].max()), 4),
            'spearman_mean': round(float(s_corr[tri].mean()), 4),
            'spearman_min': round(float(s_corr[tri].min()), 4),
            'spearman_max': round(float(s_corr[tri].max()), 4),
            'development_period': {
                'period_scope': 'development_2013_03_to_2016_08',
                'pearson_mean': round(float(p_corr_dev[tri_dev].mean()), 4),
                'pearson_min': round(float(p_corr_dev[tri_dev].min()), 4),
                'pearson_max': round(float(p_corr_dev[tri_dev].max()), 4),
                'spearman_mean': round(float(s_corr_dev[tri_dev].mean()), 4),
                'spearman_min': round(float(s_corr_dev[tri_dev].min()), 4),
                'spearman_max': round(float(s_corr_dev[tri_dev].max()), 4),
            },
        },
        'physical_and_sensor_anomalies': {
            'hourly_pm25_gt_pm10_count': int((both_pm['PM2.5'] > both_pm['PM10']).sum()),
            'hourly_pm25_gt_pm10_pct': round(float((both_pm['PM2.5'] > both_pm['PM10']).mean() * 100.0), 4),
            'hourly_pm25_gt_pm10_by_10ug_count': int((both_pm['PM2.5'] - both_pm['PM10'] > 10.0).sum()),
            'hourly_dewp_gt_temp_count': int((data[['TEMP', 'DEWP']].dropna().eval('DEWP > TEMP')).sum()),
            'hourly_pm25_ge_500': int((data['PM2.5'] >= 500).sum()),
            'hourly_pm25_eq_999': int((data['PM2.5'] == 999).sum()),
            'hourly_pm10_eq_999': int((data['PM10'] == 999).sum()),
            'hourly_co_eq_10000': int((data['CO'] == 10000).sum()),
            'hourly_rain_zero_pct': round(float((data['RAIN'] == 0).sum() / data['RAIN'].notna().sum() * 100.0), 4),
        },
        'auxiliary_pollutants_policy': (
            'PM10, SO2, NO2, CO, and O3 are analyzed in Stage 5 EDA as out-of-pilot-scope auxiliary diagnostics '
            'and excluded from pilot model inputs (only PM2.5, meteorology, calendar, and station ID are used in pilot).'
        ),
        'figures': figure_paths,
        'tables': [
            'reports/stage5/missingness_summary.csv',
            'reports/stage5/station_missingness_and_regimes.csv',
            'reports/stage5/feature_distributions.csv',
            'reports/stage5/correlations_and_lags.csv',
            'reports/stage5/monthly_regime_summary.csv',
            'reports/stage5/anomalies_and_leakage_audit.csv',
        ],
        'scope': (
            'Stage 5 EDA and raw data diagnostics only. No causal feature imputation applied yet, '
            'no full modeling feature matrix (X/y) built, no model training, hyperparameter tuning, '
            'or test performance evaluation executed. Test target distributions were descriptively '
            'inspected in Stage 4-5 EDA; modeling decisions are justified using development-period summaries.'
        ),
    }
    (REPORT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')

    if args.update_docx:
        try:
            update_progress_docx(
                ROOT / 'reports/Proje_Ilerleme_Belgesi_Ilk_Dort_Asama.docx'
            )
        except Exception as exc:
            raise RuntimeError(
                'Aşama 5 CSV/JSON/PNG üretimi tamamlandı; isteğe bağlı '
                f'Word güncellemesi başarısız: {exc}'
            ) from exc

    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()


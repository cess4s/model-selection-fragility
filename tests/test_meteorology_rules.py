"""Meteoroloji özet kurallarının küçük yapay veriyle doğrulaması.

Kapsanan senaryolar:
  - Yağışın tamamen eksik olduğu gün: toplam sıfır değil, NaN olmalı;
  - Kısmen gözlenen yağış günü: toplam yalnız gözlenen saatleri içerir ve kapsama
    (geçerli saat / 24) yanında raporlanır;
  - Bütün saatleri mevcut gün: kapsama 1.0;
  - 18 saat kuralı diğer değişkenlere uygulanmaz (ör. 6 saat TEMP ortalama üretir);
  - Kesinti uzunlukları istasyon sınırında sıfırlanır (iki istasyonun art arda
    eksik blokları tek koşu sayılmaz).

Çalıştırma (repo kökünden):
  .venv/Scripts/python.exe tests/test_meteorology_rules.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import stage5  # noqa: E402

CHECKS = []


def check(name, fn):
    try:
        fn()
    except AssertionError as exc:
        CHECKS.append((name, False, str(exc)))
    except Exception as exc:
        CHECKS.append((name, False, f'{type(exc).__name__}: {exc}'))
    else:
        CHECKS.append((name, True, ''))


FULL_COLS = ['No', 'year', 'month', 'day', 'hour', 'PM2.5', 'PM10', 'SO2', 'NO2', 'CO', 'O3',
             'TEMP', 'PRES', 'DEWP', 'RAIN', 'wd', 'WSPM', 'station']


def make_day_frame(station, date_str, hour_values):
    """hour_values: {saat: {kolon: deger}}; verilmeyen kolonlar NaN olur."""
    ts0 = pd.Timestamp(date_str)
    rows = []
    for hour in sorted(hour_values):
        row = {'No': len(rows), 'year': ts0.year, 'month': ts0.month, 'day': ts0.day,
               'hour': hour, 'station': station}
        row.update(hour_values[hour])
        rows.append(row)
    df = pd.DataFrame(rows, columns=FULL_COLS)
    df['timestamp'] = ts0 + pd.to_timedelta(df['hour'], unit='h')
    df['date'] = df['timestamp'].dt.normalize()
    return df


def build_scenario_frame():
    parts = []
    # 1. gün (A, 2013-03-01): kısmen gözlenen yağış (12 saat x 1.0 mm -> 12.0 mm);
    # TEMP 24 saat (20.0), PRES 18 saat (1000..1017 -> ort 1008.5), DEWP 24 (5.0),
    # WSPM 24 (2.0), wd 24 ('NW'), PM2.5 24 saat (10.0).
    day1 = {}
    for h in range(24):
        day1[h] = {'PM2.5': 10.0, 'TEMP': 20.0, 'DEWP': 5.0, 'WSPM': 2.0, 'wd': 'NW'}
    for h in range(12):
        day1[h]['RAIN'] = 1.0
    for h in range(18):
        day1[h]['PRES'] = 1000.0 + h
    parts.append(make_day_frame('A', '2013-03-01', day1))
    # 2. gün (A, 2013-03-02): yağışın tamamı eksik; diğer meteoroloji tam.
    day2 = {h: {'PM2.5': 20.0, 'TEMP': 20.0, 'PRES': 1000.0, 'DEWP': 5.0, 'WSPM': 2.0, 'wd': 'NW'}
            for h in range(24)}
    parts.append(make_day_frame('A', '2013-03-02', day2))
    # 3. gün (A, 2013-03-03): TEMP yalnız 6 saat; yağış tamamen eksik.
    day3 = {h: {'PM2.5': 30.0, 'PRES': 1000.0, 'DEWP': 5.0, 'WSPM': 2.0, 'wd': 'NW'}
            for h in range(24)}
    for h in range(6):
        day3[h]['TEMP'] = 15.0
    parts.append(make_day_frame('A', '2013-03-03', day3))
    # İstasyon sınırı senaryosu: A(2013-03-04) son 5 saat PM2.5 eksik,
    # B(2013-03-04) ilk 5 saat PM2.5 eksik. Birleşik dizide bu iki blok art
    # arda gelir (naif koşu 10 saat); istasyon sınırında sıfırlanmalı (5 saat).
    day4a = {h: {'PM2.5': 10.0, 'TEMP': 20.0, 'PRES': 1000.0, 'DEWP': 5.0, 'WSPM': 2.0, 'wd': 'NW'}
             for h in range(24)}
    for h in range(19, 24):
        day4a[h].pop('PM2.5')
    parts.append(make_day_frame('A', '2013-03-04', day4a))
    day4b = {h: {'PM2.5': 10.0, 'TEMP': 20.0, 'PRES': 1000.0, 'DEWP': 5.0, 'WSPM': 2.0, 'wd': 'NW'}
             for h in range(24)}
    for h in range(0, 5):
        day4b[h].pop('PM2.5')
    parts.append(make_day_frame('B', '2013-03-04', day4b))
    return pd.concat(parts, ignore_index=True)


def get_day(daily, station, date_str):
    return daily[(daily['station'] == station) & (daily['date'] == pd.Timestamp(date_str))].iloc[0]


def test_fully_missing_rain_day_is_nan_not_zero():
    data = build_scenario_frame()
    daily = stage5.build_daily_frame(data)
    day2 = get_day(daily, 'A', '2013-03-02')
    assert day2['rain_hours'] == 0
    assert pd.isna(day2['rain_sum']), 'tamamen eksik yağış gününün toplamı 0 değil NaN olmalı'
    assert day2['rain_coverage_24h'] == 0.0


def test_partially_observed_rain_day_keeps_coverage():
    data = build_scenario_frame()
    daily = stage5.build_daily_frame(data)
    day1 = get_day(daily, 'A', '2013-03-01')
    assert day1['rain_hours'] == 12
    assert day1['rain_sum'] == 12.0, 'toplam yalnız gözlenen 12 saati içermeli'
    assert day1['rain_coverage_24h'] == 0.5, 'kapsama 12/24 = 0.5 olmalı'


def test_all_hours_present_day_has_full_coverage():
    data = build_scenario_frame()
    daily = stage5.build_daily_frame(data)
    day2 = get_day(daily, 'A', '2013-03-02')
    assert day2['temp_hours'] == 24
    assert day2['temp_coverage_24h'] == 1.0
    assert day2['pres_hours'] == 24
    assert day2['pres_coverage_24h'] == 1.0
    assert day2['wd_hours'] == 24
    assert day2['wd_coverage_24h'] == 1.0


def test_per_variable_hour_counts_reported_separately():
    data = build_scenario_frame()
    daily = stage5.build_daily_frame(data)
    day1 = get_day(daily, 'A', '2013-03-01')
    assert day1['temp_hours'] == 24
    assert day1['pres_hours'] == 18
    assert day1['dewp_hours'] == 24
    assert day1['rain_hours'] == 12
    assert day1['wspm_hours'] == 24
    assert day1['wd_hours'] == 24
    assert day1['pres_mean'] == 1008.5, 'PRES ortalaması yalnız 18 geçerli saatten hesaplanmalı'
    assert day1['temp_mean'] == 20.0


def test_18h_rule_not_applied_to_other_variables():
    data = build_scenario_frame()
    daily = stage5.build_daily_frame(data)
    day3 = get_day(daily, 'A', '2013-03-03')
    assert day3['temp_hours'] == 6
    assert day3['temp_mean'] == 15.0, '6 saat TEMP ortalama üretmeli (18 saat kuralı uygulanmaz)'
    assert day3['temp_coverage_24h'] == 0.25


def test_outage_runs_reset_at_station_boundary():
    data = build_scenario_frame()
    daily = stage5.build_daily_frame(data)
    # Senaryo kurulumu doğrulaması: birleşik dizide A'nın kuyruğu ile B'nin başı
    # art arda eksiktir, yani istasyon sınırı yok sayılırsa naif koşu 10 saat olur.
    naive = stage5.compute_run_stats(data['PM2.5'].isna())
    assert naive['max_run_hours'] == 10, 'senaryo: naif koşu 10 saat olmalı'
    table = stage5.compute_missingness_table(data, daily)
    pm25_row = table[table['column'] == 'PM2.5'].iloc[0]
    assert pm25_row['max_consecutive_missing_hours'] == 5, (
        'kesinti uzunlukları istasyon sınırında sıfırlanmalı (5, 10 değil)'
    )


def test_mean_daily_coverage_values_in_tables():
    data = build_scenario_frame()
    daily = stage5.build_daily_frame(data)
    table = stage5.compute_missingness_table(data, daily)
    # 5 istasyon-günü: A(4 gün) + B(1 gün).
    # TEMP: 1.0, 1.0, 0.25, 1.0, 1.0 -> ortalama 0.85.
    # RAIN: 0.5, 0.0, 0.0, 0.0, 0.0 -> ortalama 0.1.
    # PM2.5: 1.0, 1.0, 1.0, 19/24, 19/24 -> ortalama 0.9167.
    assert table[table['column'] == 'TEMP'].iloc[0]['mean_daily_coverage_24h'] == 0.85
    assert table[table['column'] == 'RAIN'].iloc[0]['mean_daily_coverage_24h'] == 0.1
    assert table[table['column'] == 'PM2.5'].iloc[0]['mean_daily_coverage_24h'] == 0.9167

    station_table = stage5.compute_station_table(data, daily)
    a = station_table[station_table['station'] == 'A'].iloc[0]
    assert a['rain_daily_coverage_mean'] == 0.125, 'A: (0.5+0+0+0)/4 = 0.125'
    assert a['pm25_daily_coverage_mean'] == 0.9479, 'A: (1+1+1+19/24)/4 = 0.9479'
    assert a['temp_daily_coverage_mean'] == 0.8125, 'A: (1+1+0.25+1)/4 = 0.8125'


def main():
    check('tamamen eksik yağış -> toplam NaN (0 değil)', test_fully_missing_rain_day_is_nan_not_zero)
    check('kısmen gözlenen yağış -> toplam + kapsama', test_partially_observed_rain_day_keeps_coverage)
    check('tüm saatler mevcut -> kapsama 1.0', test_all_hours_present_day_has_full_coverage)
    check('değişken başına geçerli saat sayıları ayrı raporlanır', test_per_variable_hour_counts_reported_separately)
    check('18 saat kuralı diğer değişkenlere uygulanmaz', test_18h_rule_not_applied_to_other_variables)
    check('kesinti uzunlukları istasyon sınırında sıfırlanır', test_outage_runs_reset_at_station_boundary)
    check('tablolarda ortalama günlük kapsama değerleri', test_mean_daily_coverage_values_in_tables)
    failed = [c for c in CHECKS if not c[1]]
    for name, ok, msg in CHECKS:
        print(f'{"PASS" if ok else "FAIL"}  {name}' + (f'  -> {msg}' if msg else ''))
    print(f'{len(CHECKS) - len(failed)}/{len(CHECKS)} kontrol geçti')
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()

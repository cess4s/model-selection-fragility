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
  .venv/Scripts/python.exe -m unittest tests/test_meteorology_rules.py -v
"""
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import stage5  # noqa: E402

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
    day1 = {}
    for h in range(24):
        day1[h] = {'PM2.5': 10.0, 'TEMP': 20.0, 'DEWP': 5.0, 'WSPM': 2.0, 'wd': 'NW'}
    for h in range(12):
        day1[h]['RAIN'] = 1.0
    for h in range(18):
        day1[h]['PRES'] = 1000.0 + h
    parts.append(make_day_frame('A', '2013-03-01', day1))

    day2 = {h: {'PM2.5': 20.0, 'TEMP': 20.0, 'PRES': 1000.0, 'DEWP': 5.0, 'WSPM': 2.0, 'wd': 'NW'}
            for h in range(24)}
    parts.append(make_day_frame('A', '2013-03-02', day2))

    day3 = {h: {'PM2.5': 30.0, 'PRES': 1000.0, 'DEWP': 5.0, 'WSPM': 2.0, 'wd': 'NW'}
            for h in range(24)}
    for h in range(6):
        day3[h]['TEMP'] = 15.0
    parts.append(make_day_frame('A', '2013-03-03', day3))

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


class MeteorologyRuleTests(unittest.TestCase):
    def test_fully_missing_rain_day_is_nan_not_zero(self):
        data = build_scenario_frame()
        daily = stage5.build_daily_frame(data)
        day2 = get_day(daily, 'A', '2013-03-02')
        self.assertEqual(day2['rain_hours'], 0)
        self.assertTrue(pd.isna(day2['rain_sum']), 'tamamen eksik yağış gününün toplamı 0 değil NaN olmalı')
        self.assertEqual(day2['rain_coverage_24h'], 0.0)

    def test_partially_observed_rain_day_keeps_coverage(self):
        data = build_scenario_frame()
        daily = stage5.build_daily_frame(data)
        day1 = get_day(daily, 'A', '2013-03-01')
        self.assertEqual(day1['rain_hours'], 12)
        self.assertEqual(day1['rain_sum'], 12.0)
        self.assertEqual(day1['rain_coverage_24h'], 0.5)

    def test_all_hours_present_day_has_full_coverage(self):
        data = build_scenario_frame()
        daily = stage5.build_daily_frame(data)
        day2 = get_day(daily, 'A', '2013-03-02')
        self.assertEqual(day2['temp_hours'], 24)
        self.assertEqual(day2['temp_coverage_24h'], 1.0)
        self.assertEqual(day2['pres_hours'], 24)
        self.assertEqual(day2['pres_coverage_24h'], 1.0)
        self.assertEqual(day2['wd_hours'], 24)
        self.assertEqual(day2['wd_coverage_24h'], 1.0)

    def test_per_variable_hour_counts_reported_separately(self):
        data = build_scenario_frame()
        daily = stage5.build_daily_frame(data)
        day1 = get_day(daily, 'A', '2013-03-01')
        self.assertEqual(day1['temp_hours'], 24)
        self.assertEqual(day1['pres_hours'], 18)
        self.assertEqual(day1['dewp_hours'], 24)
        self.assertEqual(day1['rain_hours'], 12)
        self.assertEqual(day1['wspm_hours'], 24)
        self.assertEqual(day1['wd_hours'], 24)
        self.assertEqual(day1['pres_mean'], 1008.5)
        self.assertEqual(day1['temp_mean'], 20.0)

    def test_18h_rule_not_applied_to_other_variables(self):
        data = build_scenario_frame()
        daily = stage5.build_daily_frame(data)
        day3 = get_day(daily, 'A', '2013-03-03')
        self.assertEqual(day3['temp_hours'], 6)
        self.assertEqual(day3['temp_mean'], 15.0)
        self.assertEqual(day3['temp_coverage_24h'], 0.25)

    def test_outage_runs_reset_at_station_boundary(self):
        data = build_scenario_frame()
        daily = stage5.build_daily_frame(data)
        naive = stage5.compute_run_stats(data['PM2.5'].isna())
        self.assertEqual(naive['max_run_hours'], 10)
        table = stage5.compute_missingness_table(data, daily)
        pm25_row = table[table['column'] == 'PM2.5'].iloc[0]
        self.assertEqual(pm25_row['max_consecutive_missing_hours'], 5)

    def test_mean_daily_coverage_values_in_tables(self):
        data = build_scenario_frame()
        daily = stage5.build_daily_frame(data)
        table = stage5.compute_missingness_table(data, daily)
        self.assertEqual(table[table['column'] == 'TEMP'].iloc[0]['mean_daily_coverage_24h'], 0.85)
        self.assertEqual(table[table['column'] == 'RAIN'].iloc[0]['mean_daily_coverage_24h'], 0.1)
        self.assertEqual(table[table['column'] == 'PM2.5'].iloc[0]['mean_daily_coverage_24h'], 0.9167)

        station_table = stage5.compute_station_table(data, daily)
        a = station_table[station_table['station'] == 'A'].iloc[0]
        self.assertEqual(a['rain_daily_coverage_mean'], 0.125)
        self.assertEqual(a['pm25_daily_coverage_mean'], 0.9479)
        self.assertEqual(a['temp_daily_coverage_mean'], 0.8125)


if __name__ == '__main__':
    unittest.main(verbosity=2)

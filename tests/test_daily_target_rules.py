"""Günlük hedef kurallarının küçük yapay veriyle doğrulaması.

Kapsanan kurallar (src/rawdata.py build_daily_targets):
  - 17 geçerli saat -> gün ortalaması geçersiz (NaN), hedef üretilmez;
  - 18 geçerli saat -> ortalama hesaplanır ve hedef tam ertesi günle eşleşir;
  - Eksik ertesi gün başka bir günle eşleştirilmez (hedef doldurulmaz);
  - İstasyonlar birbirine karışmaz.

Gerçek ham arşive dokunmaz. Çalıştırma (repo kökünden):
  .venv/Scripts/python.exe -m unittest tests/test_daily_target_rules.py -v
"""
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from rawdata import build_daily_targets  # noqa: E402


def make_day(station, date_str, pm25_by_hour):
    """pm25_by_hour: {saat: deger}. Yalnız listelenen saatler satır üretir."""
    rows = [
        {'station': station, 'date': pd.Timestamp(date_str), 'PM2.5': value}
        for hour, value in sorted(pm25_by_hour.items())
    ]
    return pd.DataFrame(rows)


class DailyTargetRuleTests(unittest.TestCase):
    def test_17_hours_invalid(self):
        daily = build_daily_targets(make_day('A', '2013-03-01', {h: 10.0 for h in range(17)}))
        row = daily.iloc[0]
        self.assertEqual(row['pm25_hours'], 17)
        self.assertTrue(pd.isna(row['pm25_mean']), '17 saatlik günün ortalaması NaN olmalı')
        self.assertTrue(pd.isna(row['target_pm25_next_day']), 'geçersiz gün hedef üretmemeli')

    def test_18_hours_valid_and_exact_next_day(self):
        day1 = make_day('A', '2013-03-01', {h: 10.0 for h in range(18)})
        day2 = make_day('A', '2013-03-02', {h: 20.0 for h in range(24)})
        daily = build_daily_targets(pd.concat([day1, day2], ignore_index=True))
        row = daily[(daily['station'] == 'A') & (daily['date'] == pd.Timestamp('2013-03-01'))].iloc[0]
        self.assertEqual(row['pm25_hours'], 18)
        self.assertEqual(row['pm25_mean'], 10.0)
        self.assertEqual(row['target_date'], pd.Timestamp('2013-03-02'), 'hedef takvimde tam ertesi gün olmalı')
        self.assertEqual(row['target_pm25_next_day'], 20.0, 'hedef ertesi günün ortalaması olmalı')

    def test_missing_next_day_not_matched_to_other_days(self):
        parts = [
            make_day('A', '2013-03-01', {h: 10.0 for h in range(18)}),
            make_day('A', '2013-03-02', {h: 20.0 for h in range(2)}),
            make_day('A', '2013-03-03', {h: 30.0 for h in range(18)}),
        ]
        daily = build_daily_targets(pd.concat(parts, ignore_index=True))
        self.assertEqual(len(daily), 3)
        row = daily[daily['date'] == pd.Timestamp('2013-03-01')].iloc[0]
        self.assertTrue(pd.isna(row['target_pm25_next_day']), 'd hedefi NaN kalmalı (d+2 ile eşleşmemeli)')
        row2 = daily[daily['date'] == pd.Timestamp('2013-03-02')].iloc[0]
        self.assertTrue(pd.isna(row2['pm25_mean']), '2 saatlik günün ortalaması geçersiz olmalı')
        self.assertEqual(row2['target_pm25_next_day'], 30.0, 'd+1 kendi ertesi günüyle eşleşmeli')
        self.assertEqual(int(daily['target_pm25_next_day'].notna().sum()), 1)

    def test_stations_do_not_mix(self):
        parts = [
            make_day('A', '2013-03-01', {h: 50.0 for h in range(18)}),
            make_day('A', '2013-03-02', {h: 50.0 for h in range(1)}),
            make_day('B', '2013-03-02', {h: 90.0 for h in range(18)}),
        ]
        daily = build_daily_targets(pd.concat(parts, ignore_index=True))
        a = daily[(daily['station'] == 'A') & (daily['date'] == pd.Timestamp('2013-03-01'))].iloc[0]
        self.assertTrue(pd.isna(a['target_pm25_next_day']), 'A(d) hedefi B istasyonunun değerini almamalı')
        b = daily[(daily['station'] == 'B') & (daily['date'] == pd.Timestamp('2013-03-02'))].iloc[0]
        self.assertEqual(b['pm25_mean'], 90.0)


if __name__ == '__main__':
    unittest.main(verbosity=2)

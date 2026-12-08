"""Pencere kapsaması, ısınma dönemi sınırı, ortak örneklem tanımı ve dönem ayrımı testleri.

Gerçek ham arşive dokunmaz. Çalıştırma (repo kökünden):
  .venv/Scripts/python.exe -m unittest tests/test_window_and_eda_rules.py -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import stage5  # noqa: E402


def make_daily_station(station: str, start_date: str, num_days: int, missing_day_indices=(), split='train') -> pd.DataFrame:
    """1-tabanlı gün indekslerine (1..num_days) göre günlük istasyon serisi kurar."""
    dates = pd.date_range(start_date, periods=num_days, freq='D')
    pm25 = [np.nan if (i + 1) in missing_day_indices else float(10 + i) for i in range(num_days)]
    hours = [10 if (i + 1) in missing_day_indices else 24 for i in range(num_days)]
    df = pd.DataFrame({
        'station': station,
        'date': dates,
        'pm25_mean': pm25,
        'pm25_hours': hours,
    })
    df['target_date'] = df['date'] + pd.Timedelta(days=1)
    target_map = df.set_index('date')['pm25_mean']
    df['target_pm25_next_day'] = df['target_date'].map(target_map)
    df['split'] = split
    for idx_col, col in enumerate(['temp_mean', 'pres_mean', 'dewp_mean', 'rain_sum', 'wspm_mean',
                                   'pm10_mean', 'so2_mean', 'no2_mean', 'co_mean', 'o3_mean']):
        df[col] = [float(20 + idx_col + (i * 0.5)) for i in range(num_days)]
    return df


class WindowAndEdaRuleTests(unittest.TestCase):
    def test_warmup_boundary_30d_march_example(self):
        daily = make_daily_station('S1', '2013-03-01', 30, missing_day_indices=())
        cov = stage5.compute_window_coverage(daily)

        self.assertEqual(cov['warmup_policy']['first_evaluated_feature_date'], '2013-03-28')
        self.assertEqual(cov['warmup_policy']['first_evaluated_target_date'], '2013-03-29')
        self.assertEqual(cov['window_28d']['complete_observed_pm25_window_all_dates'], 2)
        self.assertEqual(cov['window_28d']['complete_observed_pm25_window_after_warmup'], 2)
        self.assertEqual(cov['pm25_ffill_available_after_warmup'], 2)
        self.assertEqual(cov['pm25_ffill_available_if_first_28_feature_days_excluded_from_2013_03_29'], 1)

    def test_two_stations_initial_missing_and_long_gap_window_counts(self):
        st_a = make_daily_station('A', '2013-03-01', 35, missing_day_indices=range(1, 29))
        st_b = make_daily_station('B', '2013-03-01', 35, missing_day_indices=range(15, 23))
        combined = pd.concat([st_b, st_a], ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)

        cov = stage5.compute_window_coverage(combined)
        self.assertIs(cov['calendar_continuity_verified'], True)
        self.assertEqual(cov['pm25_ffill_available_after_warmup'], 13)
        self.assertEqual(cov['window_1d']['complete_observed_pm25_window_after_warmup'], 13)
        self.assertEqual(cov['window_7d']['complete_observed_pm25_window_after_warmup'], 6)
        self.assertEqual(cov['window_7d']['at_least_1_observed_pm25_in_window_after_warmup'], 13)
        self.assertEqual(cov['window_14d']['complete_observed_pm25_window_after_warmup'], 0)
        self.assertEqual(cov['window_14d']['at_least_1_observed_pm25_in_window_after_warmup'], 13)
        self.assertEqual(cov['window_28d']['complete_observed_pm25_window_after_warmup'], 0)
        self.assertEqual(cov['window_28d']['at_least_1_observed_pm25_in_window_after_warmup'], 13)

    def test_calendar_gap_and_duplicate_rejected(self):
        daily = make_daily_station('A', '2013-03-01', 30)
        gapped = daily.drop(index=9).reset_index(drop=True)
        with self.assertRaises(ValueError) as ctx:
            stage5.compute_window_coverage(gapped)
        self.assertIn('kesintisiz değil', str(ctx.exception))

        dup = pd.concat([daily, daily.iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError) as ctx2:
            stage5.compute_window_coverage(dup)
        self.assertIn('tekrarlı', str(ctx2.exception))

    def test_period_scope_and_pair_counts_in_eda_tables(self):
        st_dev = make_daily_station('A', '2016-08-01', 10, split='validation')
        st_test = make_daily_station('A', '2016-09-01', 10, split='test')
        daily = pd.concat([st_dev, st_test], ignore_index=True)

        corr_df = stage5.compute_correlations_table(daily)
        required_cols = {
            'period_scope', 'aggregation_scope',
            'n_pairs_same_day_d', 'n_pairs_next_day',
            'dev_n_pairs_same_day_d', 'dev_n_pairs_next_day',
            'dev_pearson_target_d_plus_1', 'dev_spearman_target_d_plus_1',
        }
        self.assertTrue(required_cols.issubset(set(corr_df.columns)))
        lag0 = corr_df[corr_df['feature'] == 'pm25_mean (lag 0, gun d)'].iloc[0]
        self.assertEqual(lag0['n_pairs_next_day'], 18)
        self.assertEqual(lag0['dev_n_pairs_next_day'], 9)

        monthly_df = stage5.compute_monthly_regime_table(daily)
        self.assertIn('period_scope', monthly_df.columns)
        aug = monthly_df[monthly_df['target_year_month'] == '2016-08'].iloc[0]
        sep = monthly_df[monthly_df['target_year_month'] == '2016-09'].iloc[0]
        self.assertEqual(aug['period_scope'], 'development_period')
        self.assertEqual(sep['period_scope'], 'test_period')
        self.assertEqual(sep['protocol_phase'], 'test_6m_target_inspected_no_model_eval')


if __name__ == '__main__':
    unittest.main(verbosity=2)

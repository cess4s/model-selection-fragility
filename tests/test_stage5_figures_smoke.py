"""Figure generation smoke test with synthetic inputs, no raw archive needed."""
from __future__ import annotations
from pathlib import Path
import sys
import tempfile
import unittest
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import stage5  # noqa: E402


class FigureSmokeTest(unittest.TestCase):
    def test_all_figures_are_generated(self):
        rng = np.random.default_rng(42)
        stations = list(pd.read_csv(ROOT / 'reports/stage5/station_missingness_and_regimes.csv')['station'])
        dates = pd.date_range('2016-04-01', periods=65)
        daily = pd.DataFrame([
            {'station': station, 'date': date, 'pm25_mean': 50.0 + 8 * rng.normal(),
             'wspm_mean': float(rng.uniform(.1, 5.0)),
             'target_pm25_next_day': 51.0 + 8 * rng.normal(),
             'split': ['train', 'validation', 'test'][idx // 22]}
            for station in stations for idx, date in enumerate(dates)
        ])
        # Synthetic hourly pair solely for scatter plotting and labels.
        raw = pd.DataFrame({'PM2.5': rng.uniform(2, 250, 700), 'PM10': rng.uniform(2, 260, 700)})
        report = ROOT / 'reports/stage5'
        missing = pd.read_csv(report/'missingness_summary.csv')
        station = pd.read_csv(report/'station_missingness_and_regimes.csv')
        corr = pd.read_csv(report/'correlations_and_lags.csv')
        monthly = pd.read_csv(report/'monthly_regime_summary.csv')
        window_cov = json.loads((report/'summary.json').read_text())['window_coverage_audit']
        old_report = stage5.REPORT
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            try:
                stage5.REPORT = Path(temp)
                paths = stage5.generate_figures(raw, daily, missing, station, corr, monthly, window_cov)
                self.assertEqual(len(paths), 5)
                for path in paths:
                    fp = ROOT/path
                    self.assertTrue(fp.exists(), path)
                    self.assertGreater(fp.stat().st_size, 8_000)
            finally:
                stage5.REPORT = old_report


if __name__ == '__main__':
    unittest.main(verbosity=2)

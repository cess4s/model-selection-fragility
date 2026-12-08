"""Protocol, causality, and output consistency tests for B1 locked 6-month final test."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import run_locked_test as lt  # noqa: E402


class LockedTestProtocolTests(unittest.TestCase):
    def test_plan_size_bounds_and_causality(self):
        locked_cfg, stage8_cfg, _ = lt.load_frozen_configs()
        plan = lt.make_locked_plan(stage8_cfg, locked_cfg['selection_months'], 42, locked_cfg['horizon_end_exclusive'])
        self.assertEqual(len(plan), 192)
        self.assertEqual(plan['phase'].value_counts().to_dict(), {'validation': 168, 'forward': 24})
        self.assertTrue(plan['eval_end_exclusive'].le(pd.Timestamp('2017-03-01')).all())
        self.assertTrue(plan['fit_end_exclusive'].le(plan['eval_start']).all())

        val = plan.loc[plan['phase'].eq('validation')]
        self.assertTrue(val['eval_end_exclusive'].eq(val['forward_start']).all())

        sep = plan.loc[plan['selection_month'].eq('2016-09') & plan['model'].eq('Ridge')].set_index('setup_id')
        self.assertEqual(sep.loc['base', 'fit_start'], pd.Timestamp('2015-06-01'))
        self.assertEqual(sep.loc['base', 'eval_start'], pd.Timestamp('2016-06-01'))
        self.assertEqual(sep.loc['base', 'eval_end_exclusive'], pd.Timestamp('2016-09-01'))
        self.assertEqual(sep.loc['forward_common', 'fit_start'], pd.Timestamp('2015-09-01'))
        self.assertEqual(sep.loc['forward_common', 'eval_start'], pd.Timestamp('2016-09-01'))

        feb = plan.loc[plan['selection_month'].eq('2017-02') & plan['model'].eq('Ridge')].set_index('setup_id')
        self.assertEqual(feb.loc['forward_common', 'eval_start'], pd.Timestamp('2017-02-01'))
        self.assertEqual(feb.loc['forward_common', 'eval_end_exclusive'], pd.Timestamp('2017-03-01'))

    def test_synthetic_one_month_locked_run(self):
        locked_cfg, stage8_cfg, _ = lt.load_frozen_configs()
        cfg = copy.deepcopy(stage8_cfg)
        cfg['models']['Random Forest']['n_estimators'] = 2
        cfg['models']['XGBoost']['n_estimators'] = 2

        dates = pd.date_range('2014-08-01', '2016-10-05')
        hourly = pd.MultiIndex.from_product(
            [['A', 'B'], dates, range(24)],
            names=['station', 'date', 'hour'],
        ).to_frame(index=False)
        days = (hourly['date'] - dates[0]).dt.days.to_numpy()
        signal = 45.0 + 10.0 * np.sin(days / 7.0) + 5.0 * hourly['station'].eq('B')
        hourly['PM2.5'] = signal
        for name in ('PM10', 'SO2', 'NO2', 'CO', 'O3', 'TEMP', 'PRES', 'DEWP', 'RAIN', 'WSPM'):
            hourly[name] = signal + 5.0
        hourly['wd'] = 'NNE'

        daily = lt.build_daily_inputs(hourly, cfg['features']['wind_direction_order'])
        matrices, _ = lt.build_locked_matrices(daily, cfg, 42, '2017-03-01')
        plan = lt.make_locked_plan(cfg, ['2016-09'], 42, '2017-03-01')
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            checks = lt.run_locked_experiments(plan, matrices, daily, cfg, out, '2017-03-01')
            self.assertEqual(checks['completed_model_runs'], 32)
            self.assertTrue(checks['horizon_end_respected'])
            self.assertTrue(checks['scores_recomputed_from_saved_predictions'])

    def test_saved_locked_test_outputs_if_present(self):
        analysis_dir = ROOT / 'reports' / 'locked_test' / 'analysis'
        if not (analysis_dir / 'summary.json').is_file():
            self.skipTest('Locked test outputs not generated yet.')
        summary = json.loads((analysis_dir / 'summary.json').read_text(encoding='utf-8'))
        self.assertEqual(summary['n_months'], 6)
        self.assertEqual(summary['total_forward_rows'], 2116)
        self.assertTrue(summary['verification']['locked_test_strictly_excluded'])
        self.assertTrue(summary['verification']['counterfactual_forward_perturbation_leaves_A_B_C_F_unchanged'])


if __name__ == '__main__':
    unittest.main()

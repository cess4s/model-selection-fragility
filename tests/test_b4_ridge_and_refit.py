"""Unit and consistency tests for Step B4 Ridge pathology and refit-window ablation."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import analyze_b4_ridge_and_refit as b4  # noqa: E402


class StepB4UnitTests(unittest.TestCase):
    def test_committed_ridge_clipping_and_negative_count(self):
        df = pd.DataFrame({
            'selection_month': ['2015-10'] * 4,
            'setup_id': ['forward_common'] * 4,
            'phase': ['forward'] * 4,
            'model': ['Ridge'] * 4,
            'station': ['S1', 'S1', 'S2', 'S2'],
            'y_true': [10.0, 20.0, 5.0, 30.0],
            'y_pred': [-20.0, 20.0, -5.0, 30.0],
        })
        setup_df, month_df = b4.compute_committed_ridge_pathology(df, 'toy')
        self.assertEqual(int(setup_df.iloc[0]['n_negative']), 2)
        self.assertAlmostEqual(float(setup_df.iloc[0]['pct_negative']), 50.0)
        # Raw errors: | -20-10 |=30, 0 -> S1 MAE 15; |-5-5|=10, 0 -> S2 MAE 5 -> macro 10.0
        # Clipped errors: |0-10|=10, 0 -> S1 MAE 5; |0-5|=5, 0 -> S2 MAE 2.5 -> macro 3.75
        self.assertAlmostEqual(float(month_df.iloc[0]['raw_macro_mae']), 10.0)
        self.assertAlmostEqual(float(month_df.iloc[0]['clip0_macro_mae']), 3.75)

    def test_synthetic_collinear_ridge_variant(self):
        rng = np.random.default_rng(7)
        n_train, n_eval = 80, 20
        dates_tr = pd.date_range('2015-01-01', periods=n_train, freq='D')
        dates_ev = pd.date_range('2015-04-01', periods=n_eval, freq='D')
        base = rng.uniform(5.0, 200.0, size=n_train + n_eval)
        cfg = json.loads((ROOT / 'configs' / 'stage8.json').read_text(encoding='utf-8'))

        # Minimal synthetic feature table matching stage6 columns
        rows = []
        for idx, dt in enumerate([*dates_tr, *dates_ev]):
            row = {'station': 'Aotizhongxin', 'month': dt.month, 'day_of_week': dt.dayofweek}
            for k in range(7):
                row[f'pm25_lag_{k}'] = base[idx] + rng.normal(0.0, 0.1)
            row['pm25_mean_mean_7d'] = base[idx]
            row['pm25_mean_std_7d'] = 1.0
            row['pm25_mean_missing_d'] = 0
            row['pm25_mean_coverage_7d'] = 1.0
            row['pm25_mean_days_since_observed'] = 0
            for src in ('temp_mean', 'pres_mean', 'dewp_mean', 'rain_sum', 'wspm_mean', 'wd_sin', 'wd_cos'):
                row[f'{src}_mean_7d'] = float(rng.normal(0, 1))
                row[f'{src}_missing_d'] = 0
                row[f'{src}_coverage_7d'] = 1.0
                row[f'{src}_days_since_observed'] = 0
            row['target_pm25_next_day'] = 0.8 * base[idx] + 5.0
            rows.append(row)

        df = pd.DataFrame(rows)
        cols = [c for c in df.columns if c != 'target_pm25_next_day']
        tr, ev = df.iloc[:n_train].copy(), df.iloc[n_train:].copy()

        _, preds_clip, diag_clip = b4.fit_predict_ridge_variant(
            tr, ev, cols, cfg, 7, 'clip', 10.0, True, False, False
        )
        _, preds_log, diag_log = b4.fit_predict_ridge_variant(
            tr, ev, cols, cfg, 7, 'log', 10.0, True, True, True
        )
        self.assertTrue(np.isfinite(preds_clip).all() and (preds_clip >= 0.0).all())
        self.assertTrue(np.isfinite(preds_log).all() and (preds_log >= 0.0).all())
        self.assertGreater(diag_log['smear_factor'], 0.5)
        self.assertGreater(diag_clip['cond_number'], 1.0)

    def test_saved_b4_outputs_if_present(self):
        out_dir = ROOT / 'reports' / 'b4_ridge_and_refit'
        if not (out_dir / 'summary.json').exists():
            self.skipTest('B4 outputs not generated yet.')
        summary = json.loads((out_dir / 'summary.json').read_text(encoding='utf-8'))
        self.assertLessEqual(summary['exact_reproduction_checks']['max_ridge_raw_forward_mae_diff'], 1e-11)
        self.assertLessEqual(summary['exact_reproduction_checks']['max_refit12_all_models_forward_mae_diff'], 1e-11)

        variants = pd.read_csv(out_dir / 'ridge_variant_comparison.csv')
        self.assertTrue((variants['period'].eq('combined_21m')).any())
        refit = pd.read_csv(out_dir / 'forward_refit_ablation_summary.csv')
        self.assertEqual(set(refit['refit_months'].unique()), {6, 12, 18, 24})


if __name__ == '__main__':
    unittest.main()

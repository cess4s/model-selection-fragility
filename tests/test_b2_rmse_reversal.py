"""Unit and consistency tests for Step B2 RMSE reversal and tail-error analysis."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import analyze_b2_rmse_reversal as b2  # noqa: E402


class StepB2UnitTests(unittest.TestCase):
    def test_metric_disagreement_and_dual_selection(self):
        protocol = json.loads((ROOT / 'configs' / 'stage8_kisi2_protocol.json').read_text(encoding='utf-8'))
        # Persistence has lower MAE only in base, Random Forest has lower MAE elsewhere/fwd,
        # while XGBoost has much lower RMSE across all 7 validation setups and forward.
        val_rows = []
        for setup in protocol['validation_setups']:
            val_rows.extend([
                {'selection_month': '2015-06', 'setup_id': setup, 'phase': 'validation', 'model': 'Persistence', 'mae': 20.0 if setup == 'base' else 25.0, 'rmse': 60.0},
                {'selection_month': '2015-06', 'setup_id': setup, 'phase': 'validation', 'model': 'Ridge', 'mae': 24.0, 'rmse': 45.0},
                {'selection_month': '2015-06', 'setup_id': setup, 'phase': 'validation', 'model': 'Random Forest', 'mae': 20.5, 'rmse': 38.0},
                {'selection_month': '2015-06', 'setup_id': setup, 'phase': 'validation', 'model': 'XGBoost', 'mae': 21.0, 'rmse': 34.0},
            ])
        fwd_rows = [
            {'selection_month': '2015-06', 'setup_id': 'forward_common', 'phase': 'forward', 'model': 'Persistence', 'mae': 30.0, 'rmse': 70.0},
            {'selection_month': '2015-06', 'setup_id': 'forward_common', 'phase': 'forward', 'model': 'Ridge', 'mae': 31.0, 'rmse': 48.0},
            {'selection_month': '2015-06', 'setup_id': 'forward_common', 'phase': 'forward', 'model': 'Random Forest', 'mae': 25.0, 'rmse': 40.0},
            {'selection_month': '2015-06', 'setup_id': 'forward_common', 'phase': 'forward', 'model': 'XGBoost', 'mae': 26.0, 'rmse': 36.0},
        ]
        val_df = pd.DataFrame(val_rows)
        fwd_df = pd.DataFrame(fwd_rows)

        disagree = b2.compute_metric_disagreement_table(val_df, fwd_df, protocol, 'toy')
        self.assertEqual(int(disagree['winner_differs'].sum()), 8)  # all 7 val + 1 fwd differ

        dual = b2.compute_dual_metric_selection_table(val_df, fwd_df, protocol, ['2015-06'], 'toy')
        row = dual.iloc[0]
        self.assertEqual(row['A_mae'], 'Persistence')
        self.assertEqual(row['B_mae'], 'Random Forest')
        self.assertAlmostEqual(row['F_mae'], 1.0)
        self.assertEqual(row['A_rmse'], 'XGBoost')
        self.assertAlmostEqual(row['F_rmse'], 0.0)
        self.assertAlmostEqual(row['fwd_rmse_A_mae'], 70.0)
        self.assertAlmostEqual(row['fwd_rmse_A_rmse'], 36.0)

    def test_tail_error_decomposition_math(self):
        # 20 rows: Persistence has 19 zero errors and 1 extreme jump (err=100 -> MAE=5, RMSE=22.36)
        # Model B has steady 6.0 error (MAE=6, RMSE=6) -> MAE prefers Persistence, RMSE prefers Model B.
        dates = pd.date_range('2015-12-01', periods=20, freq='D')
        preds = pd.DataFrame({
            'setup_id': 'forward_common',
            'model': ['Persistence'] * 20 + ['Ridge'] * 20,
            'target_date': list(dates) + list(dates),
            'y_true': [50.0] * 40,
            'y_pred': [50.0] * 19 + [150.0] + [56.0] * 20,
        })
        out = b2.compute_tail_error_decomposition(preds, ['Persistence', 'Ridge'], 'toy')
        all_pers = out[(out['regime'] == 'all_forward') & (out['model'] == 'Persistence')].iloc[0]
        all_ridge = out[(out['regime'] == 'all_forward') & (out['model'] == 'Ridge')].iloc[0]
        self.assertLess(all_pers['pooled_mae'], all_ridge['pooled_mae'])
        self.assertGreater(all_pers['pooled_rmse'], all_ridge['pooled_rmse'])
        self.assertAlmostEqual(all_pers['top5pct_share_of_sq_error'], 1.0)

    def test_saved_b2_outputs_if_present(self):
        out_dir = ROOT / 'reports' / 'b2_rmse_analysis'
        if not (out_dir / 'summary.json').is_file():
            self.skipTest('B2 outputs not generated yet.')
        summary = json.loads((out_dir / 'summary.json').read_text(encoding='utf-8'))
        self.assertEqual(summary['disagreement_counts']['dev_15m']['validation_total'], 105)
        self.assertEqual(summary['disagreement_counts']['locked_6m']['validation_total'], 42)
        self.assertEqual(summary['disagreement_counts']['combined_21m']['forward_total'], 21)


if __name__ == '__main__':
    unittest.main()

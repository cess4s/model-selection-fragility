"""Unit and consistency tests for Step B5 multi-seed RF variance analysis."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import analyze_b5_multiseed_rf as b5  # noqa: E402


class StepB5UnitTests(unittest.TestCase):
    def test_pairwise_seed_flip_rate(self):
        self.assertAlmostEqual(b5.pairwise_seed_flip_rate(['RF'] * 10), 0.0)
        # 5 'RF' and 5 'XGB': 25 disagreeing pairs out of C(10,2)=45 -> 5/9
        self.assertAlmostEqual(b5.pairwise_seed_flip_rate(['RF'] * 5 + ['XGB'] * 5), 25.0 / 45.0)
        # 9 'RF' and 1 'XGB': 9 disagreeing pairs out of 45 -> 0.2
        self.assertAlmostEqual(b5.pairwise_seed_flip_rate(['RF'] * 9 + ['XGB']), 0.2)

    def test_variance_decomposition_math(self):
        # Construct exact 2 months x 2 setups x 2 seeds validation rows:
        # Month1: setup1=[10, 12], setup2=[20, 22] -> cell vars = 1.0, setup diff=+/-5 (var 25)
        # Month2: setup1=[30, 32], setup2=[40, 42] -> month diff=+/-10 (var 100)
        rows = [
            {'period': 'dev_15m', 'selection_month': 'M1', 'setup_id': 'S1', 'phase': 'validation', 'seed': 1, 'mae': 10.0},
            {'period': 'dev_15m', 'selection_month': 'M1', 'setup_id': 'S1', 'phase': 'validation', 'seed': 2, 'mae': 12.0},
            {'period': 'dev_15m', 'selection_month': 'M1', 'setup_id': 'S2', 'phase': 'validation', 'seed': 1, 'mae': 20.0},
            {'period': 'dev_15m', 'selection_month': 'M1', 'setup_id': 'S2', 'phase': 'validation', 'seed': 2, 'mae': 22.0},
            {'period': 'dev_15m', 'selection_month': 'M2', 'setup_id': 'S1', 'phase': 'validation', 'seed': 1, 'mae': 30.0},
            {'period': 'dev_15m', 'selection_month': 'M2', 'setup_id': 'S1', 'phase': 'validation', 'seed': 2, 'mae': 32.0},
            {'period': 'dev_15m', 'selection_month': 'M2', 'setup_id': 'S2', 'phase': 'validation', 'seed': 1, 'mae': 40.0},
            {'period': 'dev_15m', 'selection_month': 'M2', 'setup_id': 'S2', 'phase': 'validation', 'seed': 2, 'mae': 42.0},
            {'period': 'dev_15m', 'selection_month': 'M1', 'setup_id': 'forward_common', 'phase': 'forward', 'seed': 1, 'mae': 15.0},
            {'period': 'dev_15m', 'selection_month': 'M1', 'setup_id': 'forward_common', 'phase': 'forward', 'seed': 2, 'mae': 17.0},
            {'period': 'dev_15m', 'selection_month': 'M2', 'setup_id': 'forward_common', 'phase': 'forward', 'seed': 1, 'mae': 25.0},
            {'period': 'dev_15m', 'selection_month': 'M2', 'setup_id': 'forward_common', 'phase': 'forward', 'seed': 2, 'mae': 27.0},
        ]
        decomp = b5.compute_mae_variance_decomposition(pd.DataFrame(rows))
        dev_val = decomp.loc[decomp['period'].eq('dev_15m') & decomp['scope'].eq('validation_7_setups')].iloc[0]
        self.assertAlmostEqual(float(dev_val['between_month_var']), 100.0)
        self.assertAlmostEqual(float(dev_val['within_month_between_setup_var']), 25.0)
        self.assertAlmostEqual(float(dev_val['within_month_setup_seed_var']), 1.0)
        self.assertAlmostEqual(float(dev_val['total_mae_var']), 126.0)

    def test_saved_b5_outputs_if_present(self):
        out_dir = ROOT / 'reports' / 'b5_multiseed_rf'
        if not (out_dir / 'summary.json').exists():
            self.skipTest('B5 outputs not generated yet.')
        rf_scores = pd.read_csv(out_dir / 'rf_multiseed_scores.csv')
        self.assertEqual(len(rf_scores), 10 * 21 * 8)  # 1,680 rows
        self.assertEqual(sorted(rf_scores['seed'].unique().tolist()), list(range(42, 52)))
        ens = pd.read_csv(out_dir / 'rf_10seed_ensemble_scores.csv')
        self.assertEqual(len(ens), 21 * 8)
        stab = pd.read_csv(out_dir / 'monthly_selection_stability.csv')
        self.assertEqual(len(stab), 21)
        summary = json.loads((out_dir / 'summary.json').read_text(encoding='utf-8'))
        self.assertEqual(summary['total_rf_macro_rows'], 1680)


if __name__ == '__main__':
    unittest.main()

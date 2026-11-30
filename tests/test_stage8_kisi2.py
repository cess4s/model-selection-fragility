"""Unit, synthetic, and end-to-end verification tests for Stage 8 · Person 2."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import analyze_stage8_kisi2 as k2  # noqa: E402


def load_protocol() -> dict:
    return json.loads((ROOT / 'configs' / 'stage8_kisi2_protocol.json').read_text(encoding='utf-8'))


class Stage8Kisi2RuleTests(unittest.TestCase):
    def test_within_setup_ranking_and_tie_tolerance_boundary(self):
        order = ['Persistence', 'Ridge', 'Random Forest', 'XGBoost']
        # Within 1e-9: simplicity order wins (Persistence before XGBoost)
        ordered, ranks, had_tie = k2.rank_candidates_within_setup(
            {'Persistence': 50.0 + 0.8e-9, 'Ridge': 52.0, 'Random Forest': 51.0, 'XGBoost': 50.0},
            order,
            1e-9,
        )
        self.assertTrue(had_tie)
        self.assertEqual(ordered, ['Persistence', 'XGBoost', 'Random Forest', 'Ridge'])
        self.assertEqual(ranks['Persistence'], 1)
        self.assertEqual(ranks['XGBoost'], 2)

        # Outside 1e-9 (2e-9): strictly lower MAE wins (XGBoost before Persistence)
        ordered2, ranks2, had_tie2 = k2.rank_candidates_within_setup(
            {'Persistence': 50.0 + 2.0e-9, 'Ridge': 52.0, 'Random Forest': 51.0, 'XGBoost': 50.0},
            order,
            1e-9,
        )
        self.assertFalse(had_tie2)
        self.assertEqual(ordered2[0], 'XGBoost')
        self.assertEqual(ranks2['XGBoost'], 1)
        self.assertEqual(ranks2['Persistence'], 2)

    def test_rule_b_and_c_tie_breaking_steps(self):
        protocol = load_protocol()
        setups = protocol['validation_setups']

        # Construct 7 setups where Ridge wins 3, XGBoost wins 3, Persistence wins 1 (in base).
        # Make XGBoost have better rank sum than Ridge -> B should pick XGBoost via mean_rank!
        setup_mae_mean_rank_tie = {
            'base': {'Persistence': 10.0, 'XGBoost': 11.0, 'Ridge': 14.0, 'Random Forest': 15.0},
            'train18': {'Ridge': 10.0, 'XGBoost': 11.0, 'Random Forest': 12.0, 'Persistence': 13.0},
            'train24': {'Ridge': 10.0, 'XGBoost': 11.0, 'Random Forest': 12.0, 'Persistence': 13.0},
            'val1': {'Ridge': 10.0, 'XGBoost': 11.0, 'Random Forest': 12.0, 'Persistence': 13.0},
            'val2': {'XGBoost': 10.0, 'Random Forest': 11.0, 'Persistence': 12.0, 'Ridge': 15.0},
            'hist14': {'XGBoost': 10.0, 'Random Forest': 11.0, 'Persistence': 12.0, 'Ridge': 15.0},
            'hist28': {'XGBoost': 10.0, 'Random Forest': 11.0, 'Persistence': 12.0, 'Ridge': 15.0},
        }
        summary, _ = k2.select_abc_for_month(setup_mae_mean_rank_tie, protocol)
        self.assertEqual(summary['A'], 'Persistence')
        self.assertEqual(summary['B'], 'XGBoost')
        self.assertEqual(summary['B_tiebreak_step'], 'mean_rank')
        self.assertEqual(summary['C'], 'XGBoost')
        self.assertEqual(summary['changed_neighbors'], 6)
        self.assertAlmostEqual(summary['F'], 1.0)

        # Construct exact tie in BOTH wins (3 vs 3) AND rank_sum between Ridge and XGBoost -> simplicity_order picks Ridge!
        setup_mae_simplicity_tie = {
            'base': {'Persistence': 10.0, 'Ridge': 11.0, 'XGBoost': 12.0, 'Random Forest': 20.0},
            'train18': {'Ridge': 10.0, 'XGBoost': 11.0, 'Persistence': 15.0, 'Random Forest': 20.0},
            'train24': {'Ridge': 10.0, 'XGBoost': 11.0, 'Persistence': 15.0, 'Random Forest': 20.0},
            'val1': {'Ridge': 10.0, 'XGBoost': 12.0, 'Persistence': 11.0, 'Random Forest': 20.0},
            'val2': {'XGBoost': 10.0, 'Ridge': 11.0, 'Persistence': 15.0, 'Random Forest': 20.0},
            'hist14': {'XGBoost': 10.0, 'Ridge': 11.0, 'Persistence': 15.0, 'Random Forest': 20.0},
            'hist28': {'XGBoost': 10.0, 'Ridge': 12.0, 'Persistence': 11.0, 'Random Forest': 20.0},
        }
        # Check rank sums:
        # Ridge ranks:   base=2, t18=1, t24=1, v1=1, v2=2, h14=2, h28=3 -> sum = 12, wins = 3
        # XGBoost ranks: base=3, t18=2, t24=2, v1=3, v2=1, h14=1, h28=1 -> sum = 13 -> adjust base so XGBoost=2, Ridge=3!
        setup_mae_simplicity_tie['base'] = {'Persistence': 10.0, 'XGBoost': 11.0, 'Ridge': 12.0, 'Random Forest': 20.0}
        # Now Ridge ranks:   3 + 1 + 1 + 1 + 2 + 2 + 3 = 13, wins = 3
        # Now XGBoost ranks: 2 + 2 + 2 + 3 + 1 + 1 + 1 = 12 -> swap h28 Ridge=2, Persistence=3:
        setup_mae_simplicity_tie['hist28'] = {'XGBoost': 10.0, 'Ridge': 11.0, 'Persistence': 12.0, 'Random Forest': 20.0}
        # Ridge ranks:   3 + 1 + 1 + 1 + 2 + 2 + 2 = 12, wins = 3
        # XGBoost ranks: 2 + 2 + 2 + 3 + 1 + 1 + 1 = 12, wins = 3
        summary2, _ = k2.select_abc_for_month(setup_mae_simplicity_tie, protocol)
        self.assertEqual(summary2['Ridge_wins_7'], 3)
        self.assertEqual(summary2['XGBoost_wins_7'], 3)
        self.assertEqual(summary2['Ridge_rank_sum_7'], 12)
        self.assertEqual(summary2['XGBoost_rank_sum_7'], 12)
        self.assertEqual(summary2['B'], 'Ridge')
        self.assertEqual(summary2['B_tiebreak_step'], 'simplicity_order')
        self.assertEqual(summary2['C'], 'Ridge')
        self.assertEqual(summary2['C_tiebreak_step'], 'simplicity_order')
        self.assertEqual(len(setups), 7)

    def test_moving_block_bootstrap_preserves_contiguous_triplets(self):
        idx = k2.moving_block_bootstrap_indices(n_obs=15, block_len=3, n_boot=200, seed=42)
        self.assertEqual(idx.shape, (200, 15))
        for row in idx:
            for block_start in (0, 3, 6, 9, 12):
                triplet = row[block_start:block_start + 3]
                self.assertTrue(np.array_equal(triplet, np.arange(triplet[0], triplet[0] + 3)))
        idx_repeat = k2.moving_block_bootstrap_indices(n_obs=15, block_len=3, n_boot=200, seed=42)
        np.testing.assert_array_equal(idx, idx_repeat)

    def test_vectorized_spearman_matches_scipy_and_handles_ties_and_constants(self):
        rng = np.random.default_rng(7)
        x = np.round(rng.uniform(0, 5, size=(25, 15)), 0)  # many ties
        y = rng.normal(size=(25, 15))
        x[3] = 2.0  # constant row -> NaN
        vec = k2.vectorized_spearman_rows(x, y)
        self.assertTrue(np.isnan(vec[3]))
        for i in range(25):
            if i == 3:
                continue
            expected = k2.safe_spearman(x[i], y[i])
            self.assertAlmostEqual(float(vec[i]), float(expected), places=12)

    def test_fail_closed_gate_rejects_incomplete_or_failed_package(self):
        protocol = load_protocol()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / 'status.json').write_text(
                json.dumps({'status': 'incomplete', 'planned_runs': 480, 'completed_runs': 479}),
                encoding='utf-8',
            )
            with self.assertRaises(ValueError):
                k2.validate_and_load_run_package(p, protocol, expected_seed=42)

            (p / 'status.json').write_text(
                json.dumps({'status': 'complete', 'planned_runs': 480, 'completed_runs': 480}),
                encoding='utf-8',
            )
            bad_log = pd.DataFrame({
                'run_id': [f'r{i}' for i in range(480)],
                'status': ['ok'] * 479 + ['failed'],
                'error': [''] * 479 + ['RuntimeError: boom'],
            })
            bad_log.to_csv(p / 'run_log.csv', index=False)
            with self.assertRaises(ValueError):
                k2.validate_and_load_run_package(p, protocol, expected_seed=42)

    def test_saved_outputs_consistency_and_blindness(self):
        out_dir = ROOT / 'reports' / 'stage8' / 'kisi2'
        if not (out_dir / 'summary.json').is_file():
            self.skipTest('reports/stage8/kisi2 outputs not yet generated.')
        sel = pd.read_csv(out_dir / 'monthly_selection_table.csv')
        fr = pd.read_csv(out_dir / 'fr_table.csv')
        abc = pd.read_csv(out_dir / 'abc_forward_mae_table.csv')
        paired = pd.read_csv(out_dir / 'paired_differences_table.csv')
        rec = pd.read_csv(out_dir / 'reconciliation_selection_seed42.csv')
        checks = json.loads((out_dir / 'verification_checks.json').read_text(encoding='utf-8'))

        self.assertEqual(len(sel), 15)
        self.assertEqual(len(fr), 15)
        self.assertEqual(len(abc), 15)
        self.assertEqual(len(paired), 15)
        self.assertEqual(list(rec.columns), ['selection_month', 'F', 'R', 'A', 'B', 'C'])
        self.assertTrue(abc['shared_forward_keys_verified'].all())
        self.assertTrue((fr['R'] >= -1e-12).all())
        self.assertTrue((fr['F'] >= 0.0).all() and (fr['F'] <= 1.0).all())
        np.testing.assert_allclose(
            paired['delta_mae_B_minus_A'],
            abc['B_forward_mae'] - abc['A_forward_mae'],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            paired['delta_mae_C_minus_A'],
            abc['C_forward_mae'] - abc['A_forward_mae'],
            atol=1e-12,
        )
        self.assertTrue(checks['counterfactual_forward_perturbation_leaves_A_B_C_F_unchanged'])
        self.assertTrue(checks['run_package_checks']['locked_test_strictly_excluded'])


if __name__ == '__main__':
    unittest.main()

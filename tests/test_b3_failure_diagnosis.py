"""Unit and consistency tests for Step B3 failure, station, and event diagnostics."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import analyze_b3_failure_diagnosis as b3  # noqa: E402


class StepB3UnitTests(unittest.TestCase):
    def test_quadrant_classification(self):
        self.assertEqual(b3.classify_fr_quadrant(0.0, 8.5), 'lowF_highR_unanimous_miss')
        self.assertEqual(b3.classify_fr_quadrant(0.667, 0.0), 'highF_lowR_benign_flip')
        self.assertEqual(b3.classify_fr_quadrant(0.667, 7.1), 'highF_highR')
        self.assertEqual(b3.classify_fr_quadrant(0.167, 0.0), 'lowF_lowR')

    def test_event_metrics_csi_and_conditional_mae(self):
        # 4 rows at threshold 75:
        # row0: y_true=100 (event), y_pred=80 (event) -> hit, |err|=20
        # row1: y_true=90 (event),  y_pred=60 (calm)  -> miss, |err|=30
        # row2: y_true=50 (calm),   y_pred=80 (event) -> false alarm, |err|=30
        # row3: y_true=40 (calm),   y_pred=30 (calm)  -> correct negative, |err|=10
        df = pd.DataFrame({
            'y_true': [100.0, 90.0, 50.0, 40.0],
            'y_pred': [80.0, 60.0, 80.0, 30.0],
        })
        ev = b3.compute_event_metrics_for_frame(df, 75.0)
        self.assertEqual(ev['hits'], 1)
        self.assertEqual(ev['misses'], 1)
        self.assertEqual(ev['false_alarms'], 1)
        self.assertEqual(ev['correct_negatives'], 1)
        self.assertAlmostEqual(ev['probability_of_detection'], 0.5)
        self.assertAlmostEqual(ev['false_alarm_ratio'], 0.5)
        self.assertAlmostEqual(ev['csi'], 1.0 / 3.0)
        self.assertAlmostEqual(ev['frequency_bias'], 1.0)
        self.assertAlmostEqual(ev['event_mae'], 25.0)
        self.assertAlmostEqual(ev['calm_mae'], 20.0)

    def test_saved_b3_outputs_if_present(self):
        out_dir = ROOT / 'reports' / 'b3_failure_diagnosis'
        if not (out_dir / 'summary.json').exists():
            self.skipTest('B3 outputs not generated yet.')
        diag = pd.read_csv(out_dir / 'h1_failure_monthly_diagnostics.csv')
        self.assertEqual(len(diag), 21)
        self.assertEqual(int(diag['period'].eq('dev_15m').sum()), 15)
        self.assertEqual(int(diag['period'].eq('locked_6m').sum()), 6)
        align = pd.read_csv(out_dir / 'setup_forward_alignment.csv')
        self.assertEqual(len(align), 14)  # 7 setups x 2 periods
        stations = pd.read_csv(out_dir / 'station_level_forward_breakdown.csv')
        self.assertEqual(len(stations), 36)  # 12 stations x 3 periods
        summary = json.loads((out_dir / 'summary.json').read_text(encoding='utf-8'))
        self.assertEqual(sum(summary['quadrant_counts']['combined_21m'].values()), 21)


if __name__ == '__main__':
    unittest.main()

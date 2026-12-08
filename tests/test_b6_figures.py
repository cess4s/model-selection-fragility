"""Unit tests for Step B6 publication figures."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from PIL import Image  # noqa: E402
from plot_b6_figures import DEFAULT_OUTPUT, generate_b6_figures, load_b1_to_b5_inputs  # noqa: E402


EXPECTED_FIGURES = [
    'fig01_selection_fragility_timeline.png',
    'fig02_mae_vs_rmse_reversal.png',
    'fig03_h1_failure_and_extremes.png',
    'fig04_ridge_pathology_and_refit.png',
    'fig05_multiseed_rf_variance.png',
    'fig06_cross_stage_synthesis.png',
]


class StepB6FigureTests(unittest.TestCase):
    def test_required_input_tables_load_non_empty(self):
        data = load_b1_to_b5_inputs(ROOT)
        self.assertEqual(len(data['dev_sel']), 15)
        self.assertEqual(len(data['locked_sel']), 6)
        self.assertEqual(len(data['b5_stab']), 21)

    def test_generate_all_figures_in_temp_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / 'b6_test'
            res = generate_b6_figures(output_dir=out_dir, root=ROOT)
            self.assertEqual([f['file'] for f in res['figures']], EXPECTED_FIGURES)
            manifest = json.loads((out_dir / 'figure_manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(len(manifest['figures']), 6)
            self.assertTrue((out_dir / 'README.md').exists())
            for item in manifest['figures']:
                p = out_dir / item['file']
                self.assertTrue(p.exists())
                self.assertGreater(item['bytes'], 50_000)
                with Image.open(p) as im:
                    self.assertGreater(im.size[0], 2000)
                    self.assertGreater(im.size[1], 1500)

    def test_saved_b6_figures_if_present(self):
        manifest_path = DEFAULT_OUTPUT / 'figure_manifest.json'
        if not manifest_path.exists():
            self.skipTest('reports/b6_figures not generated yet')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        self.assertEqual([f['file'] for f in manifest['figures']], EXPECTED_FIGURES)
        for fname in EXPECTED_FIGURES:
            self.assertTrue((DEFAULT_OUTPUT / fname).exists())


if __name__ == '__main__':
    unittest.main()

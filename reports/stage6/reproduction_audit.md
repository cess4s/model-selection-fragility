# Reproduction audit for Stages 4–6

This audit was run on Windows at `cc4ce39` from branch `yunD-19/stage6-pilot-analysis`. It checks the existing local inputs, synthetic tests, and a subsequent local rerun of the pilot.

## Inputs and recorded run

| File | Local SHA-256 | Check |
|---|---|---|
| `data/raw/beijing.zip` | `b04da438b2f331ac0ffd45aebdfec0d20d2367feb5f6948c4b1f7ce1191e33c4` | Matches `reports/stage6/environment.json` |
| `data/processed/daily_targets.csv` | `98183e73d1d82331759891a812078bc9f2650ea09beb36a224d1c1f1cc669962` | Matches the recorded run |
| `configs/stage6.json` in Git | `c0de39a603363da66db9f90b8d73deccda3b9ff1ef0c42c0d0e1b7502bb849cd` | Matches the recorded run |
| `reports/stage6/predictions.csv` | `53bb764b8262c5c884784e63b8104f001656a8abd276715c986a7241cb4fbd75` | Local artifact fingerprint |
| `reports/stage6/metrics.csv` | `bbcfdb7fdcc67b70c2dea468d0675d2f4f281d8e486d25de97f12549f9bcf52d` | Local artifact fingerprint |
| `reports/stage6/splits.csv` | `b4a124536b999b63e0b863372aaccb158c668128c3c2bfc850383421d1e8c371` | Local artifact fingerprint |

The recorded pilot ran on macOS with Python 3.13.13 and recorded `git_head` `ab9c236`, the pre-pilot source revision. All six recorded source and requirements hashes and the config hash match the current *Git blob* contents. On this Windows checkout, Git text files have CRLF line endings, so hashing their local bytes gives different hashes. For example, the local config hashes to `4a5bd1c6e329d06805d9a155a576a2ea336c2a9e41dc858c484a1ca9e8b38f18`. A byte-level reproduction check must compare normalized Git contents or account for checkout line endings. The raw archive and generated daily CSV match their recorded byte hashes directly.

## Checks actually run

Using `python -B tests/test_daily_target_rules.py`, `python -B tests/test_data_checks.py`, `python -B tests/test_meteorology_rules.py`, and `python -B tests/test_window_and_eda_rules.py`, all 22 checks passed. The tests use the machine's global Python 3.13 installation. They check target boundaries, raw archive failures, meteorology coverage, calendar continuity, and window/EDA calculations. They do not exercise the four model fits.

At the initial inspection, the local `.venv` lacked several packages from `requirements.txt`. They were subsequently installed. The Windows rerun used Python 3.13.5, NumPy 2.5.4, pandas 3.1.0, SciPy 1.18.1, scikit-learn 1.9.1, and XGBoost 3.4.1. The user ran the Stage 6 command twice and compared `predictions.csv`, `metrics.csv`, and `splits.csv` at `rtol=atol=1e-9`. All 17,272 prediction rows, 312 metric rows, and 12 split rows matched between the two Windows runs.

The Windows predictions and the recorded macOS predictions have identical station/date keys and observed targets. They differ in 446 Random Forest predictions, with maximum absolute prediction difference 1.393375 µg/m³. Persistence, Ridge, and XGBoost predictions match at the stated tolerance. The maximum absolute station MAE difference is 0.071481 µg/m³. This establishes local Windows repeatability, while cross-platform equality at `1e-9` is unverified. The source of the Random Forest difference has not been isolated. The generated tracked pilot outputs were restored to the recorded Git versions after the comparison, so the additional analysis tables still reference the recorded predictions.

The documented clean-environment sequence is:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/stage4.py --download
.\.venv\Scripts\python.exe src/stage5.py
.\.venv\Scripts\python.exe src/stage6.py --config configs/stage6.json
.\.venv\Scripts\python.exe src/analyze_stage6.py
```

These generation commands write the repository's data or report outputs. The full clean-environment sequence above has not been run in an isolated clone. The Stage 6 command was run twice in the existing Windows checkout after installing pinned packages. The current Stage 6 `environment.json` records the original macOS run and is evidence of that run, not a log of the Windows reruns.

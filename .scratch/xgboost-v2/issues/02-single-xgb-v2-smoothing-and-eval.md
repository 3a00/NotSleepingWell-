# 02: Single Regularized XGBoost, Temporal Smoothing & v1-vs-v2 Evaluation Runner

**What to build:** Implement `src/modeling/xgb_v2.py` for single-model regularized XGBoost random search (with optional per-Recording balanced sample weights and train-only feature pruning), Wake-gap-safe temporal probability smoothing + F1 threshold calibration on `val`, and implement `scripts/train_xgb_v2.py` to run the full XGBoost-only v2 pipeline on `data/processed/` and emit a v1 vs. v2 comparison report and updated diagnostic plots.

**Blocked by:** 01

**Type:** task

**Status:** resolved

## Acceptance Criteria

- [x] `src/modeling/xgb_v2.py` implemented with type hints and Google-style docstrings:
  - `compute_recording_balanced_weights(recording_ids)` returning per-Window sample weights so every `train` Recording carries equal total weight.
  - `smooth_recording_probabilities(probs, recording_ids, window_idxs, kernel)` applying symmetric centered probability smoothing strictly within each Recording's contiguous `window_idx` runs (never smoothing across Recording boundaries or Wake gaps).
  - `calibrate_smoothing_and_threshold(val_data, val_probs, config)` jointly selecting `(best_kernel, best_threshold)` strictly on `val` to maximize Window F1.
  - `tune_xgboost_v2(train_data, val_data, config)` running seeded `ParameterSampler` random search for a **single** `XGBClassifier` with early stopping on `val` PR-AUC, optional train-only feature pruning (e.g., preliminary fit on `train` to drop zero/low-gain features before final tuning if enabled), optional recording-balanced weights, and `val`-only smoothing + threshold calibration; zero access to `test_data`.
  - Model & metadata persistence helpers saving `outputs/models/xgb_v2_best.json`, `outputs/models/xgb_v2_best.metadata.json` (including `feature_names`, `smoothing_kernel`, `calibrated_threshold`, `best_params`), and `outputs/xgb_v2_trials.json`.
- [x] `scripts/train_xgb_v2.py` implemented with CLI `--config` flag (default `config.yaml`), seeding `random` and `numpy` from config, running `load_modeling_splits` → `build_v2_feature_splits` → `tune_xgboost_v2` → untouched `test` evaluation (reusing `src/modeling/evaluate.py` for Window metrics, `train`-calibrated AHI, feature importance, and saving XGBoost v2 plots in `outputs/figures_v2/`).
- [x] Writes `outputs/eval_report_v2.json` containing v2 `val`/`test` Window metrics (both raw and temporally smoothed probabilities), per-Recording `test` F1/PR-AUC/AHI breakdown, top-20 gain + permutation features, and a `v1_vs_v2_comparison` delta block (loading `outputs/eval_report.json` if present).
- [x] Unit and integration tests in `tests/test_xgb_v2.py` pass (`pytest` and `mypy` clean), verifying equal per-Recording weight totals, gap-safe probability smoothing, `val`-only calibration, and an end-to-end `scripts/train_xgb_v2.py` smoke run in `tmp_path`.
- [x] Full test suite (`pytest tests/`), static type check (`mypy src/ scripts/`), and real dataset run (`.venv/bin/python scripts/train_xgb_v2.py --config config.yaml`) complete cleanly with exit code 0.

## Comments

Implemented via TDD and refined after two-axis code review; verified with `.venv/bin/pytest tests/` (54 passed), `.venv/bin/mypy --explicit-package-bases src/ scripts/` (no issues in 17 source files) / `src scripts tests` (no issues in 29 source files), and `.venv/bin/python scripts/train_xgb_v2.py --config config.yaml` (val F1 0.7031, test F1 0.6600 smoothed / 0.6611 raw, AHI MAE 5.09 smoothed).

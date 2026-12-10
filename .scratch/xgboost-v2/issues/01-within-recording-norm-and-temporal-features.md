# 01: Within-Recording Normalization & Multi-Window Temporal Context Features

**What to build:** Add the `modeling_v2:` section to `config.yaml` and implement `src/modeling/temporal_features.py` to enrich `SplitData` (`train`, `val`, `test`) with leak-free within-Recording robust normalization, Wake-gap-safe multi-Window temporal context features (`t-2..t+2` lags/leads, deltas, and 3–5 Window rolling stats), optional `sleep_stage` features, and train-only feature pruning.

**Blocked by:** None (can start immediately)

**Type:** task

**Status:** resolved

## Acceptance Criteria

- [x] `config.yaml` extended with a `modeling_v2:` section (leaving `modeling:` untouched) defining:
  - `paths`: `model_dir`, `figures_dir: "outputs/figures_v2"`, `report_path: "outputs/eval_report_v2.json"`, `trials_path: "outputs/xgb_v2_trials.json"`, `xgb_model_filename: "xgb_v2_best.json"`, `v1_report_path: "outputs/eval_report.json"`.
  - `features`: lists of feature columns/prefixes for within-Recording normalization, temporal context base features (respiratory, SpO₂, HRV), `lag_offsets: [-2, -1, 1, 2]`, `rolling_windows: [3, 5]`, `robust_z_clip`, `iqr_epsilon`, `include_sleep_stage`, and `pruning` settings (`enabled`, `min_gain_fraction` / `top_k`).
  - `xgboost`: regularization-focused search distributions (`max_depth: [3, 4, 5]`, higher `min_child_weight`, `reg_alpha`, `reg_lambda`, lower `colsample_bytree`, `scale_pos_weight`), `n_trials`, `early_stopping_rounds`, `n_estimators_max`, and `recording_balanced_weights`.
  - `postprocessing`: `smoothing_kernels` list and `threshold_grid_steps`.
- [x] `src/modeling/temporal_features.py` implemented with type hints and Google-style docstrings:
  - `add_within_recording_normalization(split_data, config)` computing per-Recording robust z-score `(x - median) / max(IQR, eps)` (clipped) and within-Recording percentile rank `[0, 1]` strictly inside each `recording_id`.
  - `add_temporal_context_features(split_data, config)` sorting within each `recording_id` by `window_idx` and adding lag/lead values, first differences (`x[t] - x[t-1]`, `x[t+1] - x[t]`), and centered rolling `mean`/`std`/`min`/`max` strictly inside contiguous `window_idx` runs (never bridging across Wake gaps), returning a new `SplitData` with zero `NaN`/`Inf` and restored row order.
  - `build_v2_feature_splits(splits, config)` orchestrating normalization, temporal context, and optional `sleep_stage` encoding across `train`/`val`/`test` with identical ordered `feature_names`.
  - `select_features_on_train(train_data, val_data, test_data, feature_mask_or_names)` helper applying train-only feature selection consistently across all splits.
- [x] Unit tests in `tests/test_temporal_features.py` pass (`pytest` and `mypy` clean), verifying:
  - Zero cross-Recording leakage (modifying Recording B does not change any feature of Recording A).
  - Global affine invariance of within-Recording robust z-score & percentile rank.
  - Exact Wake-gap handling when `window_idx` jumps (no bleed across gaps).
  - Exact `feature_names` alignment across `train`/`val`/`test` and zero `NaN`/`Inf`.

## Comments

Implemented via TDD and verified with `.venv/bin/pytest tests/` (47 passed) and `.venv/bin/mypy src tests` / `.venv/bin/mypy --explicit-package-bases src scripts tests` (no issues).

# XGBoost v2 — Within-Recording Normalization, Temporal Context & Sequence Smoothing

**Status:** ready-for-agent

## Problem Statement

The v1 XGBoost baseline (`src/modeling/xgb_trainer.py`, commit `e94bd82`) achieved strong ranking on the untouched `test` split (`ROC-AUC = 0.923`, `PR-AUC = 0.660`, `AHI Pearson r = 0.927`, `AHI MAE = 4.87`) but plateaued at **`0.658` test F1** (`0.691` val F1), short of our stretch goal of pushing Window-level F1 toward `0.80+`. Error analysis of v1 revealed three structural bottlenecks that hyperparameter tuning alone cannot overcome (the oracle test F1 of v1 probabilities is only `0.670`):
1. **Inter-subject sensor gain drift & patient overfitting:** `train` PR-AUC (`0.945`) far exceeds `val` (`0.710`) / `test` (`0.660`). Global `StandardScaler` leaves large per-Recording offsets in top amplitude features (e.g., `sum_iqr` mean `-0.70` on `ucddb009` vs. `+0.70` on `ucddb019`), causing 44% of all test false positives to come from a single Recording (`ucddb017`, Precision `0.391`).
2. **Zero temporal context across consecutive Windows:** Adjacent 30-second Windows share the same Apnea label **`84.5%` (`val`) / `87.6%` (`test`)** of the time, yet v1 classifies each Window in isolation—missing cyclic pre-apnea → apnea → arousal/desaturation recovery dynamics.
3. **Lack of probability sequence smoothing:** Independent per-Window thresholding produces isolated single-Window false positives and split runs within continuous apnea clusters.

## Solution

Iterate strictly on a **single XGBoost model** (no Logistic Regression re-work, no multi-fold ensemble) via a two-part upgrade driven by a new `modeling_v2:` block in `config.yaml`:
1. **Within-Recording Normalization & Multi-Window Temporal Features (`src/modeling/temporal_features.py`)**:
   - Transform existing `SplitData` (`train`, `val`, `test`) strictly per `recording_id` sorted by `window_idx` (zero cross-Recording leakage; valid at inference for full-night Recordings):
     - **Within-Recording normalization** (affine/monotone-invariant on scaled features): per-Recording robust z-score `(x - median) / max(IQR, eps)` and within-Recording percentile rank `[0, 1]` on sensor-scale-sensitive respiratory, oximetry, cardiac, and sound features.
     - **Multi-Window temporal context**: lag/lead values (`t-2, t-1, t+1, t+2`), first differences (`x[t] - x[t-1]`, `x[t+1] - x[t]`), and local 3- and 5-Window rolling `mean`/`std`/`min`/`max` on high-signal respiratory, SpO₂, and HRV features, strictly respecting `window_idx` discontinuities where Wake Windows were removed (no bridging across Wake gaps).
     - **Optional sleep-stage encoding & train-only feature pruning**: config-driven one-hot/ordinal `sleep_stage` toggle and optional train-only low-gain feature pruning to curb 17-patient overfitting.
2. **Single Regularized XGBoost, Temporal Probability Smoothing & v1-vs-v2 Evaluation (`src/modeling/xgb_v2.py`, `scripts/train_xgb_v2.py`)**:
   - Train a **single XGBoost model** on `train` using seeded bounded random search (`ParameterSampler`) with early stopping on `val` PR-AUC, using a regularization-focused search space (`max_depth` 3–5, stronger `min_child_weight`, `reg_alpha`, `reg_lambda`, lower `colsample_bytree`) and optional per-Recording balanced sample weights (so high-count Recordings cannot dominate `train`).
   - Apply **centered temporal probability smoothing** over adjacent Windows (kernel width / weights tuned strictly on `val` respecting `window_idx` gaps) paired with **F1 threshold calibration** on `val`.
   - Evaluate once untouched on `test` (Window F1/PR-AUC/ROC-AUC, per-Recording breakdown, `train`-calibrated AHI, feature importance, plots) and output a structured v1 vs. v2 comparison report in `outputs/eval_report_v2.json`.

## User Stories

1. As an ML engineer, I want per-Recording robust normalization and `t-2..t+2` temporal context features computed strictly inside each `recording_id` while respecting Wake `window_idx` gaps, so that inter-subject sensor gain drift is removed with zero data leakage.
2. As an ML engineer, I want all v2 feature lists, lag/rolling horizons, regularization search bounds, smoothing kernel candidates, and output paths configured under `modeling_v2:` in `config.yaml`, so that v1 (`modeling:`) remains untouched and reproducible.
3. As an ML researcher, I want a single regularized XGBoost model plus `val`-tuned temporal probability smoothing evaluated once on untouched `test` with a direct v1 vs. v2 delta summary, so I can measure exact F1 and AHI gains without ensemble complexity.

## Implementation Decisions

- **Preserve v1 Artifacts & Code**:
  - Do not overwrite v1 modules (`src/modeling/baseline.py`, `src/modeling/xgb_trainer.py`) or v1 outputs (`outputs/eval_report.json`, `outputs/models/xgb_best.json`).
  - Write v2 artifacts to distinct config-defined paths: `outputs/models/xgb_v2_best.json`, `outputs/xgb_v2_trials.json`, `outputs/eval_report_v2.json`, and `outputs/figures_v2/`.
- **Affine-Invariant Within-Recording Normalization (`src/modeling/temporal_features.py`)**:
  - Because `train.parquet`/`val.parquet`/`test.parquet` are already globally `StandardScaler`-transformed, compute **within-Recording robust z-score** `(x - median_r) / max(IQR_r, eps)` (clipped to a config bound, e.g. `[-10, 10]`) and **within-Recording percentile rank** `[0, 1]` per Recording. Both are invariant to global linear scaling and safe when a Recording's median is near zero.
- **Wake-Gap-Safe Temporal Windows**:
  - Group by `recording_id` and sort by `window_idx`. A neighbor at offset `k` (`k in {-2, -1, +1, +2}`) is valid only when `window_idx[i + k] - window_idx[i] == k`; across Wake gaps or Recording edges, fall back cleanly to the current Window value (or nearest valid neighbor inside the contiguous run) so zero `NaN`/`Inf` values are introduced and distant post-Wake epochs never bleed across gaps.
- **Single-Model Training & Temporal Probability Smoothing (`src/modeling/xgb_v2.py`)**:
  - Single `xgboost.XGBClassifier` selected via seeded `ParameterSampler` on `train` with early stopping against `val` PR-AUC (`eval_metric="aucpr"`).
  - Optional `recording_balanced_weights: true|false` in `config.yaml`: when enabled, weight each `train` Window by `N_train / (n_train_recordings * n_windows_in_recording)` so all 17 train subjects contribute equally to gradient updates.
  - Temporal probability smoothing: for each Recording's contiguous runs (broken at `window_idx` gaps), evaluate a small config-defined set of symmetric smoothing kernels (e.g., identity `[1.0]`, `[0.2, 0.6, 0.2]`, `[0.25, 0.5, 0.25]`, `[0.1, 0.2, 0.4, 0.2, 0.1]`) and choose the `(kernel, threshold)` pair maximizing `val` F1 (only on `val`).
- **Strict Leakage Guardrails**:
  - `test` (`ucddb017`, `ucddb018`, `ucddb019`, `ucddb023`) is never used for feature pruning, hyperparameter selection, smoothing kernel selection, threshold calibration, or AHI factor `k` fitting.
  - Reuse `compute_window_metrics`, `fit_ahi_calibration_factor`, `evaluate_recording_ahi`, and `compute_feature_importance` from `src/modeling/evaluate.py`.

## Testing Decisions

- All new modules verified with deterministic unit and integration tests under `tests/`:
  1. `tests/test_temporal_features.py`: Verifies per-Recording robust z-score/rank invariance to global affine shifts, zero cross-Recording leakage (perturbing Recording B never changes Recording A), exact Wake-gap boundary behavior (`window_idx` jump does not bleed across gap), zero `NaN`/`Inf`, and deterministic train-only feature pruning.
  2. `tests/test_xgb_v2.py`: Verifies per-Recording sample weighting sums/equality, gap-aware temporal probability smoothing math, joint `(kernel, threshold)` selection on `val` only, zero `test` access during tuning, and end-to-end `scripts/train_xgb_v2.py` smoke run in `tmp_path` checking `eval_report_v2.json` and v1-vs-v2 comparison fields.

## Out of Scope

- Multi-fold ensembling (`StratifiedGroupKFold` model averaging) or 2nd-stage meta-stacking.
- Modifying Phase 1 raw EDF signal processing (`src/pipeline/`) or regenerating `data/processed/*.parquet`.
- Tuning hyperparameters, kernels, or thresholds on `test` to chase the `+0.80` F1 stretch target.

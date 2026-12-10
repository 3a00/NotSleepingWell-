# 03: Clinical Evaluation, Train-Calibrated AHI & Diagnostic Plots

**What to build:** Implement `src/modeling/evaluate.py` to compute Window-level classification metrics, fit the Recording-level AHI boundary-straddling conversion factor `k` strictly on `train` Recordings, evaluate Recording-level predicted vs. true AHI and 3-tier clinical severity accuracy, extract XGBoost gain + permutation feature importance, and generate matplotlib diagnostic plots in `outputs/figures/`.

**Blocked by:** 01, 02

**Type:** task

**Status:** resolved

## Acceptance Criteria

- [x] `src/modeling/evaluate.py` implemented with type hints and Google-style docstrings:
  - `compute_window_metrics(y_true, y_prob, threshold)` returning `pr_auc`, `roc_auc`, `f1`, `precision`, `recall` (sensitivity), `specificity`, `balanced_accuracy`, and confusion matrix counts (`tn`, `fp`, `fn`, `tp`).
  - `fit_ahi_calibration_factor(splits_manifest, window_sec)` computing `k = mean(true_ahi / (apnea_windows / sleep_hours))` strictly over `train` Recordings only.
  - `evaluate_recording_ahi(split_data, y_pred, splits_manifest, ahi_factor, config)` aggregating Window predictions per Recording into `pred_ahi = (pred_pos_windows / sleep_hours) * k`, classifying 3-tier severity (`Normal/Mild < 15`, `Moderate 15–30`, `Severe >= 30`, reusing `assign_ahi_severity_tier` from `src.pipeline.data_split`), and returning per-Recording rows plus `ahi_mae`, `ahi_rmse`, `ahi_pearson_r`, and `severity_accuracy`.
  - `compute_feature_importance(xgb_model, eval_data, config)` extracting built-in XGBoost `gain` importance and `sklearn.inspection.permutation_importance` (scored with `average_precision`).
  - `generate_evaluation_plots(...)` saving 4 matplotlib PNG figures to `outputs/figures/`:
    1. `pr_roc_curves.png` (Logistic Regression vs. XGBoost PR & ROC curves on `test`)
    2. `confusion_matrices.png` (`test` Window-level confusion matrices for both models)
    3. `ahi_predicted_vs_true.png` (Recording-level predicted vs. true AHI across `val` & `test` with clinical severity zones)
    4. `feature_importance.png` (Top-N XGBoost gain and permutation feature importances)
- [x] Unit tests in `tests/test_evaluate.py` pass (`pytest` and `mypy` clean), verifying Window metric math, `train`-only `k` fitting invariance to `val`/`test`, Recording AHI aggregation + severity accuracy, feature importance shapes, and creation of all 4 non-empty PNG files in `tmp_path`.

## Comments

Implemented via TDD, reviewed with two-axis code review (Standards & Spec), and verified with `uv run pytest tests/` (39 passed) and `uv run mypy src/ tests/` (no issues in 21 files).

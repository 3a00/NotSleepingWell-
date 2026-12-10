# XGBoost Baseline — Apnea Window Classification & Clinical AHI Evaluation

**Status:** ready-for-agent

## Problem Statement

Phase 1 (`src/pipeline/`) transformed all 25 UCDDB overnight polysomnography Recordings into scaled, leak-free tabular Feature vectors saved in `data/processed/` (`train.parquet`: 17 Recordings / 10,899 Windows / 24.8% positive; `val.parquet`: 4 Recordings / 2,643 Windows / 23.0% positive; `test.parquet`: 4 Recordings / 2,540 Windows / 15.7% positive; 88 features per Window). We now need a config-driven, reproducible machine learning training and evaluation pipeline under `src/modeling/` and `scripts/train_eval.py` that:
1. Establishes an interpretable linear baseline (`LogisticRegression`) on the 88 scaled features.
2. Trains and tunes an `XGBoost` classifier on `train` using bounded random search with early stopping against `val` PR-AUC, while handling class imbalance (`scale_pos_weight`) and calibrating the binary decision threshold on `val` for optimal F1.
3. Translates Window-level binary predictions into Recording-level **AHI** estimates via a train-calibrated conversion factor `k` (accounting for Apnea events straddling 30-second Window boundaries) and evaluates clinical severity classification (`Normal/Mild < 15`, `Moderate 15–30`, `Severe >= 30`).
4. Produces feature importance diagnostics and publication-ready plots without leaking `test` data or hardcoding magic numbers.

## Solution

Build a modular, single-responsibility modeling package under `src/modeling/` driven entirely by `config.yaml` and orchestrated by `scripts/train_eval.py`:
1. **Dataset Loader & Linear Baseline (`src/modeling/dataset.py`, `src/modeling/baseline.py`)**:
   - Extend `config.yaml` with a `modeling:` section (artifact output paths, Logistic Regression settings, XGBoost fixed params & random search space, tuning trial budget, early stopping rounds, and evaluation settings).
   - Set up `xgboost` in the project `uv` virtual environment (`pyproject.toml` / `.venv`, pending user confirmation for package installation).
   - Load `train.parquet`, `val.parquet`, `test.parquet`, and `splits.json` cleanly, separating the 88 feature columns from metadata (`recording_id`, `window_idx`, `start_sec`, `end_sec`, `sleep_stage`, `is_wake`, `overlap_sec`, `label`) and verifying zero `NaN`/`Inf` values and disjoint Recording IDs.
   - Train a `LogisticRegression` baseline on `train`, calibrate its decision threshold on `val` to maximize F1, and persist the baseline model and metrics.
2. **XGBoost Random Search & Threshold Calibration (`src/modeling/xgb_trainer.py`)**:
   - Run a seeded bounded random search (`sklearn.model_selection.ParameterSampler`) over XGBoost hyperparameters (including `scale_pos_weight`) defined in `config.yaml`.
   - Train each candidate on `train` with early stopping on `val` (`eval_metric="aucpr"`), score by `val` **PR-AUC** (`average_precision_score`), and select the best model.
   - Sweep probability thresholds on `val` to select the binary threshold maximizing **F1**, and save the best XGBoost model, search trial history, and calibrated threshold to `outputs/`.
3. **Clinical Evaluation, AHI Calibration & Diagnostic Plots (`src/modeling/evaluate.py`)**:
   - Compute Window-level metrics (PR-AUC, ROC-AUC, F1, Precision, Recall/Sensitivity, Specificity, Balanced Accuracy, confusion matrix) across `train`, `val`, and untouched `test` splits for both Logistic Regression and XGBoost.
   - Fit the Recording-level AHI boundary-straddling factor `k = mean(true_ahi / (apnea_windows / sleep_hours))` strictly on `train` Recordings, then compute `pred_ahi = (pred_pos_windows / sleep_hours) * k` per Recording and evaluate MAE, RMSE, Pearson `r`, and 3-tier clinical severity accuracy.
   - Extract built-in XGBoost `gain` feature importance and `sklearn.inspection.permutation_importance` on `val`/`test`, and generate matplotlib diagnostic figures in `outputs/figures/`.
4. **End-to-End Training & Evaluation CLI Runner (`scripts/train_eval.py`)**:
   - Seed `random` and `numpy` from `config.yaml`, run Baseline → XGBoost tuning → Threshold calibration → Clinical AHI evaluation → Plotting, and write `outputs/eval_report.json` alongside model artifacts and figures.

## User Stories

1. As an ML engineer, I want all modeling paths, baseline hyperparameters, XGBoost search distributions, trial counts, early stopping rounds, and evaluation settings stored in `config.yaml`, so that experiments are reproducible and `src/modeling/` contains zero magic numbers.
2. As an ML researcher, I want a `LogisticRegression` baseline evaluated with the exact same split, PR-AUC metric, and `val`-calibrated F1 threshold as XGBoost, so that non-linear gains from gradient-boosted trees are rigorously quantified.
3. As an ML engineer, I want XGBoost tuned with bounded random search (`ParameterSampler`) and early stopping on the fixed 4-Recording `val` split optimizing `val` PR-AUC, followed by `val` F1 threshold calibration, so that `test` remains strictly untouched until final evaluation.
4. As a clinical researcher, I want Window predictions aggregated into Recording-level AHI via a `train`-only calibrated rate factor `k`, reported with MAE, Pearson `r`, and 3-tier severity classification accuracy (`Normal/Mild < 15`, `Moderate 15–30`, `Severe >= 30`), so that performance is interpretable in clinical polysomnography terms.
5. As a researcher, I want built-in XGBoost gain importance, permutation importance, and matplotlib diagnostic plots (ROC/PR curves, confusion matrix, predicted vs. true AHI, top features) saved to `outputs/figures/`, so that model errors and physiological feature drivers can be inspected visually.

## Implementation Decisions

- **Package & Environment Management**:
  - Maintain dependencies in a `uv`-managed project environment (`pyproject.toml` + `.venv`) per `AGENTS.md`. Installing `xgboost` requires explicit user confirmation at execution time.
- **Configuration Schema (`config.yaml` under `modeling:`)**:
  - `paths`: `model_dir: "outputs/models"`, `figures_dir: "outputs/figures"`, `report_path: "outputs/eval_report.json"`, `trials_path: "outputs/xgb_trials.json"`.
  - `logistic_regression`: `C`, `max_iter`, `class_weight: "balanced"`, `solver: "lbfgs"`.
  - `xgboost`:
    - `n_trials` (e.g., `40`), `early_stopping_rounds` (e.g., `50`), `n_estimators_max` (e.g., `1000`), `eval_metric: "aucpr"`, `tree_method: "hist"`, `n_jobs: -1`.
    - `param_distributions`: `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `min_child_weight`, `reg_alpha`, `reg_lambda`, `gamma`, `scale_pos_weight` (including `1.0` through `~3.5`).
  - `calibration`: `threshold_grid_steps: 999` (uniform `[0.001, 0.999]`), objective `"f1"`.
  - `evaluation`: `top_n_features: 20`, `permutation_repeats: 10`, `figure_dpi: 150`.
- **Leakage Prevention Rules**:
  - `StandardScaler` is already fit on `train` only (`data/processed/scaler.joblib`).
  - Hyperparameter selection, early stopping, and binary threshold calibration use `val` only.
  - AHI conversion factor `k` is fit on `train` Recordings only (using `splits.json` `ahi`, `n_windows_kept`, `n_apnea_windows_kept`, and `window_sec: 30` from `config.yaml`).
  - `test` (`ucddb017`, `ucddb018`, `ucddb019`, `ucddb023`) is evaluated exactly once for final metrics and plots—never used for model selection, threshold tuning, or `k` fitting.
- **AHI Estimation Formula**:
  - For each Recording $i$ in `train` with kept sleep hours $H_i = (N^{\text{kept}}_i \cdot \text{window\_sec}) / 3600$ and ground-truth positive Window count $W^{\text{pos}}_i$:
    $$k = \frac{1}{|I_{\text{train}}|} \sum_{i \in I_{\text{train}}} \frac{\text{AHI}^{\text{true}}_i}{W^{\text{pos}}_i / H_i}$$
    (guarding against $W^{\text{pos}}_i = 0$ by skipping zero-event Recordings in the mean ratio, or falling back to `1.0`).
  - Predicted AHI for any Recording $j$: $\widehat{\text{AHI}}_j = (\hat{W}^{\text{pos}}_j / H_j) \cdot k$.
  - Severity tier mapping reuses `assign_ahi_severity_tier` / thresholds from `config.yaml` (`< 15.0` → `0` Normal/Mild, `15.0–30.0` → `1` Moderate, `>= 30.0` → `2` Severe).
- **Artifacts & Plots (`outputs/`, gitignored)**:
  - Models: `outputs/models/logreg_baseline.joblib`, `outputs/models/xgb_best.json` (or `.joblib` wrapper with metadata).
  - Reports: `outputs/xgb_trials.json`, `outputs/eval_report.json` (Window metrics for `val`/`test` for both models, Recording-level AHI table, severity confusion, `k`, calibrated thresholds, top gain & permutation features).
  - Figures (`outputs/figures/`):
    1. `pr_roc_curves.png` — Precision-Recall and ROC curves comparing Logistic Regression vs. XGBoost on `test` (and `val`).
    2. `confusion_matrices.png` — Window-level confusion matrices on `test` at calibrated thresholds.
    3. `ahi_predicted_vs_true.png` — Recording-level predicted vs. true AHI scatter plot across `val`/`test` (with identity line and clinical severity tier bands).
    4. `feature_importance.png` — Side-by-side top-20 XGBoost gain importance and `test` (or `val`) permutation importance.

## Testing Decisions

- All modules under `src/modeling/` and `scripts/train_eval.py` verified with deterministic unit and integration tests under `tests/`:
  1. `tests/test_dataset_and_baseline.py`: Verifies feature/metadata column separation, disjoint Recording sets across splits, zero `NaN`/`Inf`, and deterministic `LogisticRegression` training + `val` F1 threshold calibration on synthetic/real small slices.
  2. `tests/test_xgb_trainer.py`: Verifies seeded `ParameterSampler` reproducibility, early stopping integration, PR-AUC trial selection, `val` F1 threshold optimization, and model save/load round-trip on synthetic tabular data.
  3. `tests/test_evaluate.py`: Verifies Window metrics computation, `train`-only AHI factor `k` calculation (confirming `test` Recordings do not alter `k`), Recording-level AHI MAE/Pearson `r`/severity tier accuracy, feature importance extraction, and non-empty PNG figure generation in `tmp_path`.
  4. `tests/test_train_eval.py`: End-to-end smoke test of `scripts/train_eval.py` on synthetic parquet splits in `tmp_path` verifying `eval_report.json`, saved models, and all 4 PNG plots.

## Out of Scope

- Deep learning raw-waveform models (1D-CNN, LSTM, Transformer).
- Leave-one-recording-out (LORO) cross-validation or Optuna Bayesian optimization (bounded random search on fixed `val` is specified here).
- Modifying Phase 1 signal processing or feature extraction (`src/pipeline/`).
- Tracking model binaries or `outputs/` in git (remains gitignored per `AGENTS.md`).

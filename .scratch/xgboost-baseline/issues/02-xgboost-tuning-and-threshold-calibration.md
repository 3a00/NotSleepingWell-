# 02: XGBoost Random Search Tuning & F1 Threshold Calibration

**What to build:** Implement `src/modeling/xgb_trainer.py` to run a seeded bounded random search (`sklearn.model_selection.ParameterSampler`) over the XGBoost hyperparameter space in `config.yaml` (including `scale_pos_weight`), train each trial on `train` with early stopping against `val` PR-AUC (`eval_metric="aucpr"`), select the best model by `val` PR-AUC, calibrate the binary decision threshold on `val` for maximum F1, and persist the best model and trial history.

**Blocked by:** 01

**Type:** task

**Status:** resolved

## Acceptance Criteria

- [x] `src/modeling/xgb_trainer.py` implemented with type hints and Google-style docstrings:
  - `sample_xgb_param_grid(config)` sampling `n_trials` hyperparameter configs deterministically using `seed` from `config.yaml`.
  - `tune_xgboost(train_data, val_data, config)` training candidate `xgboost.XGBClassifier` models with `early_stopping_rounds` evaluated on `val_data`, ranking trials strictly by `val` PR-AUC (`average_precision_score`), and calibrating the best model's binary threshold on `val_data` using `calibrate_f1_threshold` from `baseline.py` (or a shared calibration helper).
  - Structured result dataclass (`XGBTrainingResult`) containing `best_model`, `best_params`, `best_iteration`, `best_val_pr_auc`, `calibrated_threshold`, and `trials` list (each trial's params, `best_iteration`, `train_pr_auc`, `val_pr_auc`, `val_roc_auc`).
  - Save/load helpers saving the best XGBoost model (`outputs/models/xgb_best.json` + metadata or joblib bundle) and `outputs/xgb_trials.json`.
- [x] Zero access to `test_data` anywhere in `xgb_trainer.py`.
- [x] Unit tests in `tests/test_xgb_trainer.py` pass (`pytest` and `mypy` clean), verifying deterministic trial sampling under fixed seed, early stopping execution, selection of highest `val` PR-AUC trial, threshold calibration in `(0, 1)`, and model persistence round-trip on synthetic tabular data.

## Comments

Implemented via TDD and verified with `uv run pytest tests/` and `uv run mypy src/ tests/`.

# 04: End-to-End Training & Evaluation CLI Runner

**What to build:** Implement `scripts/train_eval.py` to orchestrate the complete modeling workflow from `config.yaml`: set `random` and `numpy` seeds, load scaled splits via `dataset.py`, train & calibrate the `LogisticRegression` baseline, run XGBoost random search & threshold calibration via `xgb_trainer.py`, evaluate both models on `val` and untouched `test` (Window + Recording AHI + feature importance + diagnostic plots) via `evaluate.py`, and write `outputs/eval_report.json`. Run the full pipeline on `data/processed/` and verify all tests.

**Blocked by:** 01, 02, 03

**Type:** task

**Status:** resolved

## Acceptance Criteria

- [x] `scripts/train_eval.py` implemented with CLI `--config` flag (default `config.yaml`), seeding `random` and `numpy` from config, and printing a concise summary of `val` and `test` metrics for both Logistic Regression and XGBoost.
- [x] Saves all artifacts to config-defined paths under `outputs/`:
  - `outputs/models/logreg_baseline.joblib`
  - `outputs/models/xgb_best.json` (plus metadata JSON/joblib)
  - `outputs/xgb_trials.json`
  - `outputs/eval_report.json` (containing `seed`, calibrated thresholds, `train` AHI factor `k`, `val` and `test` Window metrics for both models, `test` Recording-level AHI predictions & aggregate metrics, and top-20 gain + permutation features)
  - `outputs/figures/{pr_roc_curves,confusion_matrices,ahi_predicted_vs_true,feature_importance}.png`
- [x] Integration test `tests/test_train_eval.py` runs `scripts/train_eval.py` end-to-end on synthetic Parquet splits in `tmp_path` with exit code 0 and verifies all output JSON, model, and PNG artifacts.
- [x] Full test suite (`pytest tests/`), static type check (`mypy src/ scripts/`), and real dataset run (`python scripts/train_eval.py --config config.yaml`) complete cleanly with zero errors.

## Comments

Implemented via TDD, reviewed with two-axis code review (Standards & Spec), and verified with `uv run pytest tests/`, `uv run mypy src/ scripts/`, and `uv run python scripts/train_eval.py --config config.yaml`.

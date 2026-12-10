# 01: Modeling Config, Dataset Loader & Logistic Regression Baseline

**What to build:** Add the `modeling:` configuration block to `config.yaml`, initialize the `uv` project environment with `xgboost` (after user confirmation), implement `src/modeling/dataset.py` to load and validate the scaled Parquet splits (`train.parquet`, `val.parquet`, `test.parquet`) and `splits.json`, and implement `src/modeling/baseline.py` to train a `LogisticRegression` baseline on `train` with `val` F1 threshold calibration.

**Blocked by:** None (can start immediately; package installation requires user confirmation)

**Type:** task

**Status:** resolved

## Acceptance Criteria

- [x] `config.yaml` extended with a `modeling:` section specifying `paths` (`model_dir`, `figures_dir`, `report_path`, `trials_path`), `logistic_regression` hyperparameters, `xgboost` search distributions / `n_trials` / `early_stopping_rounds`, `calibration` settings, and `evaluation` settings (zero magic numbers in `src/modeling/`).
- [x] `pyproject.toml` / `uv` virtual environment configured with `xgboost` (and existing runtime/dev dependencies) verified working after explicit user confirmation.
- [x] `src/modeling/__init__.py` and `src/modeling/dataset.py` implemented with type hints and Google-style docstrings:
  - `SplitData` dataclass holding `X: np.ndarray`, `y: np.ndarray`, `recording_ids: np.ndarray`, `metadata: pd.DataFrame`, and `feature_names: list[str]`.
  - `load_modeling_splits(config)` loading `train`, `val`, `test` Parquets and `splits.json`, asserting exact feature column alignment (`88` features), zero `NaN`/`Inf` values, and strictly disjoint Recording IDs across splits.
- [x] `src/modeling/baseline.py` implemented with type hints and Google-style docstrings:
  - `train_logistic_baseline(train_data, config)` fitting `sklearn.linear_model.LogisticRegression` strictly on `train`.
  - `calibrate_f1_threshold(y_true, y_prob, grid_steps)` selecting the decision threshold maximizing F1 on `val` probabilities (reusable by Ticket 02).
  - Save/load helpers persisting the fitted baseline model and threshold metadata via `joblib`.
- [x] Unit tests in `tests/test_dataset_and_baseline.py` pass (`pytest` and `mypy` clean), verifying leakage guards (overlapping Recording ID check raises `ValueError`), threshold calibration correctness, and deterministic training.

## Comments

Implemented via TDD and verified with `uv run pytest tests/` (29 passed) and `uv run mypy src/ tests/` (no issues).

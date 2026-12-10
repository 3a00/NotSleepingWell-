"""Tests for XGBoost random search tuning, threshold calibration, and persistence."""

from copy import deepcopy
import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest
from sklearn.metrics import average_precision_score, f1_score  # type: ignore[import-untyped]
from xgboost import XGBClassifier

from src.modeling.dataset import SplitData
from src.modeling.xgb_trainer import (
    XGBModelArtifact,
    XGBTrainingResult,
    XGBTrialResult,
    load_xgb_model,
    load_xgb_trials,
    resolve_xgb_model_path,
    resolve_xgb_trials_path,
    sample_xgb_param_grid,
    save_xgb_model,
    save_xgb_trials,
    tune_xgboost,
)
from src.pipeline.loader import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.yaml"


def test_sample_xgb_param_grid_is_deterministic_and_bounded_by_config() -> None:
    """sample_xgb_param_grid draws n_trials reproducible configs within config bounds."""
    config = deepcopy(load_config(CONFIG_PATH))
    xgb_cfg = config["modeling"]["xgboost"]
    expected_n_trials = int(xgb_cfg["n_trials"])
    param_dists = xgb_cfg["param_distributions"]

    trials_a = sample_xgb_param_grid(config)
    trials_b = sample_xgb_param_grid(config)

    assert len(trials_a) == expected_n_trials
    assert trials_a == trials_b

    for trial_params in trials_a:
        assert set(trial_params.keys()) == set(param_dists.keys())
        for key, allowed_values in param_dists.items():
            assert trial_params[key] in allowed_values

    other_seed_cfg = deepcopy(config)
    other_seed_cfg["seed"] = int(config["seed"]) + 1
    trials_other_seed = sample_xgb_param_grid(other_seed_cfg)
    assert trials_other_seed != trials_a

    bad_trials_cfg = deepcopy(config)
    bad_trials_cfg["modeling"]["xgboost"]["n_trials"] = 0
    with pytest.raises(ValueError, match="n_trials"):
        sample_xgb_param_grid(bad_trials_cfg)


def _make_synthetic_split(
    seed: int,
    n_rows: int,
    pos_fraction: float,
    recording_ids_pool: tuple[str, ...],
    n_features: int = 6,
) -> SplitData:
    """Create a synthetic noisy tabular SplitData with signal in the first two features."""
    rng = np.random.default_rng(seed)
    n_pos = max(2, int(round(n_rows * pos_fraction)))
    n_neg = n_rows - n_pos
    X_neg = rng.normal(loc=0.0, scale=1.0, size=(n_neg, n_features)).astype(np.float32)
    X_pos = rng.normal(loc=0.0, scale=1.0, size=(n_pos, n_features)).astype(np.float32)
    X_pos[:, 0] += 1.4
    X_pos[:, 1] -= 1.0
    X = np.vstack([X_neg, X_pos])
    y = np.array([0] * n_neg + [1] * n_pos, dtype=np.int64)
    perm = rng.permutation(n_rows)
    X = X[perm]
    y = y[perm]

    rec_ids = np.array(
        [recording_ids_pool[idx % len(recording_ids_pool)] for idx in range(n_rows)],
        dtype=object,
    )
    feature_names = [f"feat_{i}" for i in range(n_features)]
    metadata = pd.DataFrame(
        {
            "recording_id": rec_ids,
            "window_idx": np.arange(n_rows, dtype=np.int64),
            "start_sec": np.arange(n_rows, dtype=np.float64) * 30.0,
            "end_sec": np.arange(1, n_rows + 1, dtype=np.float64) * 30.0,
            "sleep_stage": np.full(n_rows, 2, dtype=np.int8),
            "is_wake": np.zeros(n_rows, dtype=np.bool_),
            "overlap_sec": np.where(y == 1, 10.0, 0.0),
            "label": y,
        }
    )
    return SplitData(
        X=X,
        y=y,
        recording_ids=rec_ids,
        metadata=metadata,
        feature_names=feature_names,
    )


def _tuning_config(base_config: dict[str, Any], *, n_trials: int = 4) -> dict[str, Any]:
    """Return a fast config subset suitable for unit tests without altering schema."""
    cfg = deepcopy(base_config)
    xgb_cfg = cfg["modeling"]["xgboost"]
    xgb_cfg["n_trials"] = n_trials
    xgb_cfg["early_stopping_rounds"] = 5
    xgb_cfg["n_estimators_max"] = 120
    xgb_cfg["n_jobs"] = 1
    xgb_cfg["param_distributions"] = {
        "max_depth": [2, 5],
        "learning_rate": [0.15, 0.3],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "min_child_weight": [1, 5],
        "reg_alpha": [0.0, 1.0],
        "reg_lambda": [1.0, 10.0],
        "gamma": [0.0, 0.5],
        "scale_pos_weight": [1.0, 2.5],
    }
    return cfg


def test_tune_xgboost_early_stops_selects_best_val_pr_auc_and_calibrates_threshold() -> None:
    """tune_xgboost trains trials with early stopping, selects by val PR-AUC, and calibrates F1."""
    cfg = _tuning_config(load_config(CONFIG_PATH), n_trials=5)
    cfg["seed"] = 99
    train_data = _make_synthetic_split(
        seed=10,
        n_rows=200,
        pos_fraction=0.25,
        recording_ids_pool=("ucddb002", "ucddb003"),
    )
    val_data = _make_synthetic_split(
        seed=20,
        n_rows=100,
        pos_fraction=0.25,
        recording_ids_pool=("ucddb006", "ucddb009"),
    )

    result = tune_xgboost(train_data, val_data, cfg)
    result_repeat = tune_xgboost(train_data, val_data, cfg)

    assert isinstance(result, XGBTrainingResult)
    assert isinstance(result.best_model, XGBClassifier)
    assert len(result.trials) == 5
    assert all(isinstance(trial, XGBTrialResult) for trial in result.trials)

    # Early stopping executes before n_estimators_max on noisy validation data
    n_max = int(cfg["modeling"]["xgboost"]["n_estimators_max"])
    assert any(trial.best_iteration < n_max - 1 for trial in result.trials)
    assert 0 <= result.best_iteration < n_max

    # Trials are ranked strictly descending by val PR-AUC and winner is neither first nor last
    ranked_val_pr_aucs = [trial.val_pr_auc for trial in result.trials]
    assert ranked_val_pr_aucs == sorted(ranked_val_pr_aucs, reverse=True)
    best_trial = result.trials[0]
    assert 0 < best_trial.trial_idx < len(result.trials) - 1
    assert result.best_val_pr_auc == pytest.approx(best_trial.val_pr_auc)
    assert result.best_params == best_trial.params
    assert result.best_iteration == best_trial.best_iteration

    # Best model probabilities on val match best_val_pr_auc and threshold improves/matches F1 in (0, 1)
    val_probs = result.best_model.predict_proba(val_data.X)[:, 1]
    assert average_precision_score(val_data.y, val_probs) == pytest.approx(result.best_val_pr_auc)
    assert 0.0 < result.calibrated_threshold < 1.0
    calibrated_f1 = f1_score(val_data.y, (val_probs >= result.calibrated_threshold).astype(int))
    default_f1 = f1_score(val_data.y, (val_probs >= 0.5).astype(int))
    assert calibrated_f1 >= default_f1 - 1e-12

    # Deterministic under fixed seed
    assert result.best_params == result_repeat.best_params
    assert result.best_iteration == result_repeat.best_iteration
    assert result.best_val_pr_auc == pytest.approx(result_repeat.best_val_pr_auc)
    assert result.calibrated_threshold == pytest.approx(result_repeat.calibrated_threshold)


def test_tune_xgboost_validates_inputs_and_never_accepts_test_data() -> None:
    """tune_xgboost exposes only (train_data, val_data, config) and rejects invalid splits."""
    params = list(inspect.signature(tune_xgboost).parameters.keys())
    assert params == ["train_data", "val_data", "config"]

    cfg = _tuning_config(load_config(CONFIG_PATH), n_trials=2)
    train_data = _make_synthetic_split(
        seed=1,
        n_rows=40,
        pos_fraction=0.25,
        recording_ids_pool=("ucddb002",),
    )
    val_data = _make_synthetic_split(
        seed=2,
        n_rows=20,
        pos_fraction=0.25,
        recording_ids_pool=("ucddb006",),
    )
    mismatched_val = SplitData(
        X=val_data.X,
        y=val_data.y,
        recording_ids=val_data.recording_ids,
        metadata=val_data.metadata,
        feature_names=[f"wrong_{i}" for i in range(val_data.X.shape[1])],
    )
    with pytest.raises(ValueError, match="(?i)feature"):
        tune_xgboost(train_data, mismatched_val, cfg)

    single_class_val = SplitData(
        X=val_data.X,
        y=np.zeros_like(val_data.y),
        recording_ids=val_data.recording_ids,
        metadata=val_data.metadata,
        feature_names=val_data.feature_names,
    )
    with pytest.raises(ValueError, match="class"):
        tune_xgboost(train_data, single_class_val, cfg)


def test_save_and_load_xgb_model_and_trials_round_trip(tmp_path: Path) -> None:
    """save/load helpers persist native XGBoost JSON + metadata and trials JSON without drift."""
    cfg = _tuning_config(load_config(CONFIG_PATH), n_trials=3)
    cfg["modeling"]["paths"]["model_dir"] = str(tmp_path / "models")
    cfg["modeling"]["paths"]["trials_path"] = str(tmp_path / "xgb_trials.json")

    train_data = _make_synthetic_split(
        seed=31,
        n_rows=120,
        pos_fraction=0.25,
        recording_ids_pool=("ucddb002", "ucddb003"),
    )
    val_data = _make_synthetic_split(
        seed=41,
        n_rows=60,
        pos_fraction=0.25,
        recording_ids_pool=("ucddb006", "ucddb009"),
    )

    result = tune_xgboost(train_data, val_data, cfg)
    artifact = result.to_artifact(
        feature_names=train_data.feature_names,
        seed=int(cfg["seed"]),
    )

    model_target = resolve_xgb_model_path(cfg)
    trials_target = resolve_xgb_trials_path(cfg)
    assert model_target == tmp_path / "models" / "xgb_best.json"
    assert trials_target == tmp_path / "xgb_trials.json"

    saved_model_path = save_xgb_model(artifact, model_target)
    saved_trials_path = save_xgb_trials(result, trials_target)
    assert saved_model_path == model_target
    assert saved_model_path.is_file()
    assert saved_model_path.with_name("xgb_best.metadata.json").is_file()
    assert saved_trials_path == trials_target
    assert saved_trials_path.is_file()

    loaded_artifact = load_xgb_model(saved_model_path)
    assert isinstance(loaded_artifact, XGBModelArtifact)
    assert loaded_artifact.calibrated_threshold == pytest.approx(result.calibrated_threshold)
    assert loaded_artifact.best_val_pr_auc == pytest.approx(result.best_val_pr_auc)
    assert loaded_artifact.best_iteration == result.best_iteration
    assert loaded_artifact.best_params == result.best_params
    assert loaded_artifact.feature_names == train_data.feature_names
    assert loaded_artifact.seed == int(cfg["seed"])

    orig_probs = result.best_model.predict_proba(val_data.X)[:, 1]
    loaded_probs = loaded_artifact.model.predict_proba(val_data.X)[:, 1]
    np.testing.assert_allclose(loaded_probs, orig_probs, rtol=1e-6, atol=1e-6)

    loaded_trials = load_xgb_trials(saved_trials_path)
    assert loaded_trials["n_trials"] == 3
    assert loaded_trials["best_val_pr_auc"] == pytest.approx(result.best_val_pr_auc)
    assert loaded_trials["best_iteration"] == result.best_iteration
    assert loaded_trials["calibrated_threshold"] == pytest.approx(result.calibrated_threshold)
    assert loaded_trials["best_params"] == result.best_params
    assert len(loaded_trials["trials"]) == 3
    for idx, trial_entry in enumerate(loaded_trials["trials"]):
        expected_trial = result.trials[idx]
        assert trial_entry["trial_idx"] == expected_trial.trial_idx
        assert trial_entry["params"] == expected_trial.params
        assert trial_entry["best_iteration"] == expected_trial.best_iteration
        assert trial_entry["train_pr_auc"] == pytest.approx(expected_trial.train_pr_auc)
        assert trial_entry["val_pr_auc"] == pytest.approx(expected_trial.val_pr_auc)
        assert trial_entry["val_roc_auc"] == pytest.approx(expected_trial.val_roc_auc)

    with pytest.raises(FileNotFoundError):
        load_xgb_model(tmp_path / "missing_model.json")
    with pytest.raises(FileNotFoundError):
        load_xgb_trials(tmp_path / "missing_trials.json")

    bad_meta_path = saved_model_path.with_name("xgb_best.metadata.json")
    bad_meta_path.write_text('{"calibrated_threshold": 0.5}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Missing keys"):
        load_xgb_model(saved_model_path)

    bad_params_payload = {
        "calibrated_threshold": 0.5,
        "best_val_pr_auc": 0.7,
        "best_iteration": 3,
        "best_params": ["not-a-mapping"],
        "feature_names": ["f0"],
        "seed": 42,
    }
    bad_meta_path.write_text(json.dumps(bad_params_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="best_params"):
        load_xgb_model(saved_model_path)

    bad_features_payload = {
        "calibrated_threshold": 0.5,
        "best_val_pr_auc": 0.7,
        "best_iteration": 3,
        "best_params": {"max_depth": 3},
        "feature_names": "not-a-list",
        "seed": 42,
    }
    bad_meta_path.write_text(json.dumps(bad_features_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="feature_names"):
        load_xgb_model(saved_model_path)

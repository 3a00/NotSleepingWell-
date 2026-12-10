"""Unit and integration tests for XGBoost v2 tuning, smoothing, and evaluation."""

from copy import deepcopy
import inspect
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest
from sklearn.metrics import average_precision_score, f1_score  # type: ignore[import-untyped]
from xgboost import XGBClassifier

from src.modeling.dataset import SplitData
from src.modeling.xgb_v2 import (
    SmoothingCalibrationResult,
    XGBV2ModelArtifact,
    XGBV2TrainingResult,
    calibrate_smoothing_and_threshold,
    compute_recording_balanced_weights,
    load_xgb_v2_model,
    load_xgb_v2_trials,
    resolve_xgb_v2_model_path,
    resolve_xgb_v2_trials_path,
    save_xgb_v2_model,
    save_xgb_v2_trials,
    smooth_recording_probabilities,
    tune_xgboost_v2,
)
from src.pipeline.loader import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.yaml"


def _make_v2_split(
    rows: list[tuple[str, int, int, list[float]]],
    feature_names: list[str] | None = None,
) -> SplitData:
    """Create a minimal SplitData from ``(recording_id, window_idx, label, features)``."""
    rec_ids = np.array([r[0] for r in rows], dtype=object)
    window_idxs = np.array([r[1] for r in rows], dtype=np.int64)
    labels = np.array([r[2] for r in rows], dtype=np.int64)
    X = np.array([r[3] for r in rows], dtype=np.float32)
    names = feature_names if feature_names is not None else [f"f{i}" for i in range(X.shape[1])]
    metadata = pd.DataFrame(
        {
            "recording_id": rec_ids,
            "window_idx": window_idxs,
            "start_sec": window_idxs.astype(np.float64) * 30.0,
            "end_sec": (window_idxs.astype(np.float64) + 1.0) * 30.0,
            "sleep_stage": np.full(len(rows), 2, dtype=np.int8),
            "is_wake": np.zeros(len(rows), dtype=np.bool_),
            "overlap_sec": np.where(labels == 1, 10.0, 0.0),
            "label": labels,
        }
    )
    return SplitData(
        X=X,
        y=labels,
        recording_ids=rec_ids,
        metadata=metadata,
        feature_names=names,
    )


def test_compute_recording_balanced_weights_equalizes_recording_totals() -> None:
    """Every Recording carries equal total sample weight summing to n_windows."""
    recording_ids = np.array(
        ["recA", "recB", "recA", "recC", "recA", "recA", "recB"],
        dtype=object,
    )
    weights = compute_recording_balanced_weights(recording_ids)

    assert weights.dtype == np.float64
    assert weights.shape == recording_ids.shape
    assert np.all(weights > 0.0)
    assert float(np.sum(weights)) == pytest.approx(float(len(recording_ids)))

    # 3 Recordings, 7 Windows -> each Recording sums to 7 / 3
    expected_per_rec = 7.0 / 3.0
    for rec_id, expected_count in (("recA", 4), ("recB", 2), ("recC", 1)):
        mask = recording_ids == rec_id
        assert float(np.sum(weights[mask])) == pytest.approx(expected_per_rec)
        np.testing.assert_allclose(
            weights[mask],
            np.full(expected_count, expected_per_rec / expected_count),
        )

    with pytest.raises(ValueError, match="non-empty"):
        compute_recording_balanced_weights(np.array([], dtype=object))


def test_smooth_recording_probabilities_respects_boundaries_wake_gaps_and_row_order() -> None:
    """Smoothing stays within contiguous window_idx runs per Recording and restores row order."""
    # Interleaved rows, unsorted window_idx in recA, and Wake gap between idx 2 and idx 10:
    # recA sorted run 1 (idx 0,1,2): probs [0.1, 0.9, 0.2]
    # recA sorted run 2 (idx 10,11): probs [0.8, 0.4]
    # recB single run (idx 0,1): probs [0.95, 0.05]
    rows = [
        ("recA", 2, 0.2),
        ("recB", 1, 0.05),
        ("recA", 10, 0.8),
        ("recA", 0, 0.1),
        ("recB", 0, 0.95),
        ("recA", 11, 0.4),
        ("recA", 1, 0.9),
    ]
    recording_ids = np.array([r[0] for r in rows], dtype=object)
    window_idxs = np.array([r[1] for r in rows], dtype=np.int64)
    probs = np.array([r[2] for r in rows], dtype=np.float64)

    # Identity kernel [1.0] preserves probabilities exactly
    np.testing.assert_allclose(
        smooth_recording_probabilities(probs, recording_ids, window_idxs, [1.0]),
        probs,
    )

    kernel = [0.2, 0.6, 0.2]
    smoothed = smooth_recording_probabilities(probs, recording_ids, window_idxs, kernel)
    expected = np.array(
        [
            0.2 * 0.9 + 0.6 * 0.2 + 0.2 * 0.2,   # recA idx 2 (edge clamped; no bleed to idx 10)
            0.2 * 0.95 + 0.6 * 0.05 + 0.2 * 0.05, # recB idx 1
            0.2 * 0.8 + 0.6 * 0.8 + 0.2 * 0.4,   # recA idx 10 (edge clamped; no bleed from idx 2)
            0.2 * 0.1 + 0.6 * 0.1 + 0.2 * 0.9,   # recA idx 0
            0.2 * 0.95 + 0.6 * 0.95 + 0.2 * 0.05, # recB idx 0
            0.2 * 0.8 + 0.6 * 0.4 + 0.2 * 0.4,   # recA idx 11
            0.2 * 0.1 + 0.6 * 0.9 + 0.2 * 0.2,   # recA idx 1
        ],
        dtype=np.float64,
    )
    assert smoothed.dtype == np.float64
    np.testing.assert_allclose(smoothed, expected, atol=1e-12)

    # Perturbing recB never changes recA outputs
    probs_perturbed = probs.copy()
    probs_perturbed[recording_ids == "recB"] = 0.0
    smoothed_perturbed = smooth_recording_probabilities(
        probs_perturbed, recording_ids, window_idxs, kernel
    )
    np.testing.assert_allclose(
        smoothed[recording_ids == "recA"],
        smoothed_perturbed[recording_ids == "recA"],
    )

    # Validation guards
    with pytest.raises(ValueError, match="odd"):
        smooth_recording_probabilities(probs, recording_ids, window_idxs, [0.5, 0.5])
    with pytest.raises(ValueError, match="(?i)symmetric"):
        smooth_recording_probabilities(probs, recording_ids, window_idxs, [0.5, 0.4, 0.1])
    for test_kernel in (kernel, [1.0]):
        with pytest.raises(ValueError, match="(?i)duplicate"):
            smooth_recording_probabilities(
                np.array([0.2, 0.8]),
                np.array(["recA", "recA"], dtype=object),
                np.array([3, 3], dtype=np.int64),
                test_kernel,
            )


def test_calibrate_smoothing_and_threshold_selects_joint_val_f1_optimum() -> None:
    """calibrate_smoothing_and_threshold picks the (kernel, threshold) maximizing val F1."""
    cfg = deepcopy(load_config(CONFIG_PATH))
    cfg["modeling_v2"]["postprocessing"] = {
        "smoothing_kernels": [[1.0], [0.25, 0.5, 0.25]],
        "threshold_grid_steps": 199,
        "objective": "f1",
    }

    # Negative run with one isolated spike (0.85) and positive run with one dip (0.15):
    # - Raw [1.0]: spike=0.85 and dip=0.15 cannot both be fixed by any threshold (max F1 < 1.0)
    # - Smoothed [0.25, 0.5, 0.25]:
    #     idx 0..4 (true 0): [0.05, 0.25, 0.45, 0.25, 0.05] -> max <= 0.45
    #     idx 5..9 (true 1): [0.7125, 0.725, 0.525, 0.725, 0.90] -> min >= 0.525
    #   Separable at threshold ~0.49 -> perfect F1 = 1.0!
    val_rows = [
        ("ucddb006", 0, 0, [0.0]),
        ("ucddb006", 1, 0, [0.0]),
        ("ucddb006", 2, 0, [0.0]),
        ("ucddb006", 3, 0, [0.0]),
        ("ucddb006", 4, 0, [0.0]),
        ("ucddb006", 5, 1, [1.0]),
        ("ucddb006", 6, 1, [1.0]),
        ("ucddb006", 7, 1, [1.0]),
        ("ucddb006", 8, 1, [1.0]),
        ("ucddb006", 9, 1, [1.0]),
    ]
    val_data = _make_v2_split(val_rows)
    val_probs = np.array([0.05, 0.05, 0.85, 0.05, 0.05, 0.90, 0.90, 0.15, 0.90, 0.90], dtype=np.float64)

    cal = calibrate_smoothing_and_threshold(val_data, val_probs, cfg)
    assert isinstance(cal, SmoothingCalibrationResult)
    assert cal.kernel == [0.25, 0.5, 0.25]
    assert 0.45 < cal.threshold <= 0.525
    assert cal.val_f1 == pytest.approx(1.0)

    # Wake gap between idx 2 and idx 10 must prevent negative idx 2 from bleeding into positive idx 10
    gap_rows = [
        ("ucddb006", 0, 0, [0.0]),
        ("ucddb006", 1, 0, [0.0]),
        ("ucddb006", 2, 0, [0.0]),
        ("ucddb006", 10, 1, [1.0]),
        ("ucddb006", 11, 1, [1.0]),
        ("ucddb006", 12, 1, [1.0]),
    ]
    gap_data = _make_v2_split(gap_rows)
    gap_probs = np.array([0.05, 0.85, 0.05, 0.55, 0.90, 0.90], dtype=np.float64)
    cal_gap = calibrate_smoothing_and_threshold(gap_data, gap_probs, cfg)
    assert cal_gap.kernel == [0.25, 0.5, 0.25]
    assert cal_gap.val_f1 == pytest.approx(1.0)

    # When probabilities are already clean and smoothing blurs boundaries, [1.0] wins
    clean_probs = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9, 0.9], dtype=np.float64)
    cal_clean = calibrate_smoothing_and_threshold(val_data, clean_probs, cfg)
    assert cal_clean.kernel == [1.0]
    assert cal_clean.val_f1 == pytest.approx(1.0)


def _make_temporal_synthetic_split(
    seed: int,
    rec_specs: list[tuple[str, int, float]],
    n_noise_features: int = 4,
) -> SplitData:
    """Create contiguous Recording runs with strong signal in features 0..1 and zero-signal noise."""
    rng = np.random.default_rng(seed)
    rows: list[tuple[str, int, int, list[float]]] = []
    for rec_id, n_windows, pos_rate in rec_specs:
        labels = np.zeros(n_windows, dtype=np.int64)
        # Create contiguous apnea bursts rather than independent noise
        n_pos = max(4, int(round(n_windows * pos_rate)))
        start = n_windows // 3
        labels[start : min(n_windows, start + n_pos)] = 1

        X_sig0 = rng.normal(0.0, 0.4, size=n_windows) + 2.2 * labels
        X_sig1 = rng.normal(0.0, 0.4, size=n_windows) - 1.8 * labels
        X_noise = rng.normal(0.0, 1.0, size=(n_windows, n_noise_features))
        for win_idx in range(n_windows):
            feats = [float(X_sig0[win_idx]), float(X_sig1[win_idx]), *X_noise[win_idx].tolist()]
            rows.append((rec_id, win_idx, int(labels[win_idx]), feats))

    feature_names = ["sig_flow", "sig_spo2", *[f"noise_{i}" for i in range(n_noise_features)]]
    return _make_v2_split(rows, feature_names=feature_names)


def _v2_tuning_config(base_config: dict[str, Any], *, n_trials: int = 4) -> dict[str, Any]:
    """Build a fast deterministic modeling_v2 config for unit tests."""
    cfg = deepcopy(base_config)
    v2_xgb = cfg["modeling_v2"]["xgboost"]
    v2_xgb["n_trials"] = n_trials
    v2_xgb["early_stopping_rounds"] = 5
    v2_xgb["n_estimators_max"] = 60
    v2_xgb["n_jobs"] = 1
    v2_xgb["recording_balanced_weights"] = True
    v2_xgb["param_distributions"] = {
        "max_depth": [2, 3],
        "learning_rate": [0.1, 0.2],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.7, 1.0],
        "min_child_weight": [1, 3],
        "reg_alpha": [0.0, 0.5],
        "reg_lambda": [1.0, 2.0],
        "gamma": [0.0, 0.1],
        "scale_pos_weight": [1.0, 2.0],
    }
    cfg["modeling_v2"]["features"]["pruning"] = {
        "enabled": True,
        "min_gain_fraction": 0.05,
        "top_k": None,
    }
    cfg["modeling_v2"]["postprocessing"] = {
        "smoothing_kernels": [[1.0], [0.25, 0.5, 0.25]],
        "threshold_grid_steps": 199,
        "objective": "f1",
    }
    return cfg


def test_tune_xgboost_v2_prunes_train_only_balances_weights_and_calibrates_on_val() -> None:
    """tune_xgboost_v2 has zero test access, prunes strictly on train, and calibrates on val."""
    assert list(inspect.signature(tune_xgboost_v2).parameters.keys()) == [
        "train_data",
        "val_data",
        "config",
    ]

    cfg = _v2_tuning_config(load_config(CONFIG_PATH), n_trials=4)
    train_data = _make_temporal_synthetic_split(
        seed=11,
        rec_specs=[("ucddb002", 80, 0.25), ("ucddb003", 160, 0.25)],
        n_noise_features=4,
    )
    val_data = _make_temporal_synthetic_split(
        seed=22,
        rec_specs=[("ucddb006", 60, 0.25), ("ucddb009", 60, 0.25)],
        n_noise_features=4,
    )

    result = tune_xgboost_v2(train_data, val_data, cfg)
    repeat = tune_xgboost_v2(train_data, val_data, cfg)

    assert isinstance(result, XGBV2TrainingResult)
    assert isinstance(result.best_model, XGBClassifier)
    assert len(result.trials) == 4
    assert result.n_input_features == 6
    assert result.pruning_enabled is True
    assert result.recording_balanced_weights is True
    assert len(result.selected_feature_names) < result.n_input_features
    assert "sig_flow" in result.selected_feature_names
    assert result.best_model.n_features_in_ == len(result.selected_feature_names)

    # Trials ranked descending by val PR-AUC
    val_pr_aucs = [trial.val_pr_auc for trial in result.trials]
    assert val_pr_aucs == sorted(val_pr_aucs, reverse=True)
    assert result.best_val_pr_auc == pytest.approx(result.trials[0].val_pr_auc)

    # Joint smoothing + threshold matches val predictions
    selected_indices = [train_data.feature_names.index(name) for name in result.selected_feature_names]
    val_raw_probs = result.best_model.predict_proba(val_data.X[:, selected_indices])[:, 1]
    assert average_precision_score(val_data.y, val_raw_probs) == pytest.approx(result.best_val_pr_auc)
    val_smoothed = smooth_recording_probabilities(
        val_raw_probs,
        val_data.recording_ids,
        val_data.metadata["window_idx"].to_numpy(),
        result.smoothing_kernel,
    )
    smoothed_f1 = f1_score(val_data.y, (val_smoothed >= result.calibrated_threshold).astype(int))
    assert smoothed_f1 == pytest.approx(result.smoothed_val_f1)
    assert 0.0 < result.calibrated_threshold < 1.0
    assert 0.0 < result.raw_calibrated_threshold < 1.0

    # Deterministic repeatability
    assert result.best_params == repeat.best_params
    assert result.selected_feature_names == repeat.selected_feature_names
    assert result.smoothing_kernel == repeat.smoothing_kernel
    assert result.calibrated_threshold == pytest.approx(repeat.calibrated_threshold)

    # Disabling pruning retains all input features; top_k bounds count without keeping zero-gain noise
    cfg_no_prune = deepcopy(cfg)
    cfg_no_prune["modeling_v2"]["features"]["pruning"]["enabled"] = False
    res_no_prune = tune_xgboost_v2(train_data, val_data, cfg_no_prune)
    assert res_no_prune.pruning_enabled is False
    assert res_no_prune.selected_feature_names == train_data.feature_names
    assert res_no_prune.best_model.n_features_in_ == 6

    cfg_top_k = deepcopy(cfg)
    cfg_top_k["modeling_v2"]["features"]["pruning"]["min_gain_fraction"] = 0.001
    cfg_top_k["modeling_v2"]["features"]["pruning"]["top_k"] = 5
    res_top_k = tune_xgboost_v2(train_data, val_data, cfg_top_k)
    assert 1 <= len(res_top_k.selected_feature_names) <= 5
    assert set(res_top_k.selected_feature_names).issubset({"sig_flow", "sig_spo2"})

    # Rejects feature-misaligned val_data
    bad_val = SplitData(
        X=val_data.X,
        y=val_data.y,
        recording_ids=val_data.recording_ids,
        metadata=val_data.metadata,
        feature_names=[f"bad_{i}" for i in range(val_data.X.shape[1])],
    )
    with pytest.raises(ValueError, match="(?i)feature"):
        tune_xgboost_v2(train_data, bad_val, cfg)


def test_tune_xgboost_v2_recording_balanced_weights_prevents_large_recording_dominance() -> None:
    """When one train Recording has 10x more Windows, balanced weights shifts predictions toward minority Recording."""
    cfg_weighted = _v2_tuning_config(load_config(CONFIG_PATH), n_trials=2)
    cfg_weighted["modeling_v2"]["features"]["pruning"]["enabled"] = False
    cfg_weighted["modeling_v2"]["xgboost"]["n_estimators_max"] = 10
    cfg_weighted["modeling_v2"]["xgboost"]["early_stopping_rounds"] = 5

    # Small Recording A (20 windows, 50% pos) vs huge Recording B (200 windows, 10% pos)
    # on an overlapping ambiguous region x in [0, 1]
    rows_train: list[tuple[str, int, int, list[float]]] = []
    for idx in range(20):
        rows_train.append(("rec_small", idx, 1 if idx < 10 else 0, [0.5 if idx < 10 else -0.5]))
    for idx in range(200):
        rows_train.append(("rec_large", idx, 1 if idx < 20 else 0, [0.5 if idx < 20 else 0.5]))
    train_data = _make_v2_split(rows_train, feature_names=["x"])

    val_data = _make_v2_split(
        [("rec_val", i, 1 if i < 10 else 0, [0.5 if i < 10 else -0.5]) for i in range(20)],
        feature_names=["x"],
    )

    res_weighted = tune_xgboost_v2(train_data, val_data, cfg_weighted)
    cfg_unweighted = deepcopy(cfg_weighted)
    cfg_unweighted["modeling_v2"]["xgboost"]["recording_balanced_weights"] = False
    res_unweighted = tune_xgboost_v2(train_data, val_data, cfg_unweighted)

    probe = np.array([[0.5]], dtype=np.float32)
    p_weighted = float(res_weighted.best_model.predict_proba(probe)[0, 1])
    p_unweighted = float(res_unweighted.best_model.predict_proba(probe)[0, 1])
    assert p_weighted > p_unweighted + 0.05


def test_save_and_load_xgb_v2_model_and_trials_round_trip(tmp_path: Path) -> None:
    """v2 persistence helpers round-trip model JSON, metadata JSON, and trials JSON."""
    import json

    cfg = _v2_tuning_config(load_config(CONFIG_PATH), n_trials=3)
    cfg["modeling_v2"]["paths"]["model_dir"] = str(tmp_path / "models")
    cfg["modeling_v2"]["paths"]["trials_path"] = str(tmp_path / "xgb_v2_trials.json")

    train_data = _make_temporal_synthetic_split(
        seed=31,
        rec_specs=[("ucddb002", 60, 0.25), ("ucddb003", 80, 0.25)],
    )
    val_data = _make_temporal_synthetic_split(
        seed=41,
        rec_specs=[("ucddb006", 50, 0.25), ("ucddb009", 50, 0.25)],
    )

    result = tune_xgboost_v2(train_data, val_data, cfg)
    artifact = result.to_artifact(seed=int(cfg["seed"]))

    model_target = resolve_xgb_v2_model_path(cfg)
    trials_target = resolve_xgb_v2_trials_path(cfg)
    assert model_target == tmp_path / "models" / "xgb_v2_best.json"
    assert trials_target == tmp_path / "xgb_v2_trials.json"

    saved_model = save_xgb_v2_model(artifact, model_target)
    saved_trials = save_xgb_v2_trials(result, trials_target)
    meta_path = saved_model.with_name("xgb_v2_best.metadata.json")
    assert saved_model.is_file()
    assert meta_path.is_file()
    assert saved_trials.is_file()

    loaded = load_xgb_v2_model(saved_model)
    assert isinstance(loaded, XGBV2ModelArtifact)
    assert loaded.feature_names == result.selected_feature_names
    assert loaded.smoothing_kernel == pytest.approx(result.smoothing_kernel)
    assert loaded.calibrated_threshold == pytest.approx(result.calibrated_threshold)
    assert loaded.raw_calibrated_threshold == pytest.approx(result.raw_calibrated_threshold)
    assert loaded.best_params == result.best_params
    assert loaded.best_iteration == result.best_iteration
    assert loaded.best_val_pr_auc == pytest.approx(result.best_val_pr_auc)
    assert loaded.seed == int(cfg["seed"])

    selected_idx = [val_data.feature_names.index(name) for name in loaded.feature_names]
    X_val_sel = val_data.X[:, selected_idx]
    np.testing.assert_allclose(
        loaded.model.predict_proba(X_val_sel)[:, 1],
        result.best_model.predict_proba(X_val_sel)[:, 1],
        rtol=1e-6,
        atol=1e-6,
    )

    loaded_trials = load_xgb_v2_trials(saved_trials)
    assert loaded_trials["n_trials"] == 3
    assert loaded_trials["smoothing_kernel"] == pytest.approx(result.smoothing_kernel)
    assert loaded_trials["calibrated_threshold"] == pytest.approx(result.calibrated_threshold)
    assert loaded_trials["best_params"] == result.best_params
    assert loaded_trials["selected_feature_names"] == result.selected_feature_names

    meta_path.write_text(json.dumps({"calibrated_threshold": 0.5}), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing keys"):
        load_xgb_v2_model(saved_model)


_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_WINDOW_METRIC_KEYS = frozenset(
    {
        "threshold",
        "pr_auc",
        "roc_auc",
        "f1",
        "precision",
        "recall",
        "specificity",
        "balanced_accuracy",
        "tn",
        "fp",
        "fn",
        "tp",
    }
)


def _write_synthetic_v2_workspace(
    tmp_path: Path,
    *,
    write_v1_report: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Create synthetic Parquet splits, splits.json, optional v1 report, and v2 config."""
    from src.pipeline.data_split import assign_ahi_severity_tier
    import yaml  # type: ignore[import-untyped]

    base_cfg = deepcopy(load_config(CONFIG_PATH))
    window_sec = float(base_cfg["windowing"]["window_sec"])
    feature_names = ["flow_iqr", "sum_iqr", "spo2_min", "spo2_ods_3pct", "hr_mean", "ecg_rms"]
    n_features = len(feature_names)
    rng = np.random.default_rng(777)

    rec_specs = [
        ("train", "ucddb002", 60, 12, 18.0),
        ("train", "ucddb003", 90, 24, 28.0),
        ("train", "ucddb005", 60, 6, 10.0),
        ("val", "ucddb006", 60, 18, 32.0),
        ("val", "ucddb009", 60, 6, 10.0),
        ("test", "ucddb017", 60, 10, 15.0),
        ("test", "ucddb018", 60, 20, 34.0),
    ]

    processed_dir = tmp_path / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir = tmp_path / "outputs"

    splits_map: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    recordings_manifest: dict[str, dict[str, Any]] = {}
    frames_by_split: dict[str, list[pd.DataFrame]] = {"train": [], "val": [], "test": []}

    for split_name, rec_id, n_windows, n_apnea, true_ahi in rec_specs:
        splits_map[split_name].append(rec_id)
        labels = np.zeros(n_windows, dtype=np.int8)
        start = n_windows // 3
        labels[start : start + n_apnea] = 1
        pos_mask = labels == 1

        # Add per-Recording baseline offset to exercise within-Recording normalization
        rec_offset = float(rng.uniform(-2.0, 2.0))
        X = rng.normal(loc=rec_offset, scale=0.5, size=(n_windows, n_features)).astype(np.float32)
        X[pos_mask, 0] += 2.0
        X[pos_mask, 2] -= 2.0
        X[pos_mask, 3] += 1.5

        # Introduce a Wake gap in window_idx at position 20 to exercise gap safety
        win_idxs = np.arange(n_windows, dtype=np.int64)
        win_idxs[20:] += 3

        frame_data: dict[str, Any] = {
            "recording_id": [rec_id] * n_windows,
            "window_idx": win_idxs,
            "start_sec": win_idxs.astype(np.float64) * window_sec,
            "end_sec": (win_idxs.astype(np.float64) + 1.0) * window_sec,
            "sleep_stage": np.full(n_windows, 2, dtype=np.int8),
            "is_wake": np.zeros(n_windows, dtype=np.bool_),
            "overlap_sec": np.where(pos_mask, 12.0, 0.0),
            "label": labels,
        }
        for idx, col_name in enumerate(feature_names):
            frame_data[col_name] = X[:, idx]
        frames_by_split[split_name].append(pd.DataFrame(frame_data))

        recordings_manifest[rec_id] = {
            "split": split_name,
            "ahi": float(true_ahi),
            "severity_tier": assign_ahi_severity_tier(true_ahi, base_cfg),
            "n_windows_total": n_windows,
            "n_windows_kept": n_windows,
            "n_apnea_windows_total": n_apnea,
            "n_apnea_windows_kept": n_apnea,
        }

    for split_name, frames in frames_by_split.items():
        pd.concat(frames, axis=0, ignore_index=True).to_parquet(
            processed_dir / f"{split_name}.parquet",
            index=False,
        )

    splits_path = processed_dir / "splits.json"
    splits_manifest = {
        "seed": int(base_cfg["seed"]),
        "exclude_wake": True,
        "feature_columns": feature_names,
        "splits": splits_map,
        "recordings": recordings_manifest,
    }
    splits_path.write_text(json.dumps(splits_manifest, indent=2) + "\n", encoding="utf-8")

    v1_report_path = outputs_dir / "eval_report.json"
    if write_v1_report:
        outputs_dir.mkdir(parents=True, exist_ok=True)
        v1_stub = {
            "window_metrics": {
                "xgboost": {
                    "val": {"pr_auc": 0.70, "roc_auc": 0.88, "f1": 0.68, "precision": 0.62, "recall": 0.75},
                    "test": {"pr_auc": 0.65, "roc_auc": 0.90, "f1": 0.64, "precision": 0.58, "recall": 0.72},
                }
            },
            "recording_ahi": {
                "xgboost": {
                    "val": {"ahi_mae": 9.0, "ahi_rmse": 10.0, "ahi_pearson_r": 0.80, "severity_accuracy": 0.5},
                    "test": {"ahi_mae": 5.0, "ahi_rmse": 6.0, "ahi_pearson_r": 0.90, "severity_accuracy": 0.5},
                }
            },
        }
        v1_report_path.write_text(json.dumps(v1_stub, indent=2) + "\n", encoding="utf-8")

    cfg = deepcopy(base_cfg)
    cfg["paths"]["processed_dir"] = str(processed_dir)
    cfg["paths"]["splits_path"] = str(splits_path)
    cfg["modeling"]["dataset"]["expected_feature_count"] = n_features
    cfg["modeling"]["evaluation"] = {
        "top_n_features": 5,
        "permutation_repeats": 2,
        "figure_dpi": 100,
    }
    cfg["modeling_v2"]["paths"] = {
        "model_dir": str(outputs_dir / "models"),
        "figures_dir": str(outputs_dir / "figures_v2"),
        "report_path": str(outputs_dir / "eval_report_v2.json"),
        "trials_path": str(outputs_dir / "xgb_v2_trials.json"),
        "xgb_model_filename": "xgb_v2_best.json",
        "v1_report_path": str(v1_report_path),
    }
    cfg["modeling_v2"]["features"]["norm_feature_prefixes"] = ["flow_", "sum_", "spo2_", "hr_", "ecg_"]
    cfg["modeling_v2"]["features"]["norm_exclude_features"] = ["spo2_ods_3pct"]
    cfg["modeling_v2"]["features"]["temporal_features"] = ["flow_iqr__rec_z", "spo2_min__rec_z", "spo2_ods_3pct"]
    cfg["modeling_v2"]["features"]["pruning"] = {"enabled": True, "min_gain_fraction": 0.01, "top_k": None}
    cfg["modeling_v2"]["xgboost"]["n_trials"] = 3
    cfg["modeling_v2"]["xgboost"]["early_stopping_rounds"] = 5
    cfg["modeling_v2"]["xgboost"]["n_estimators_max"] = 30
    cfg["modeling_v2"]["xgboost"]["n_jobs"] = 1
    cfg["modeling_v2"]["xgboost"]["param_distributions"] = {
        "max_depth": [2, 3],
        "learning_rate": [0.1, 0.2],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.6, 0.8],
        "min_child_weight": [1, 3],
        "reg_alpha": [0.1, 1.0],
        "reg_lambda": [1.0, 5.0],
        "gamma": [0.0, 0.1],
        "scale_pos_weight": [1.0, 2.0],
    }

    cfg_path = tmp_path / "v2_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path, cfg


def test_train_xgb_v2_cli_runs_end_to_end_and_writes_v2_report_and_plots(tmp_path: Path) -> None:
    """scripts/train_xgb_v2.py exits 0, saves v2 artifacts/plots, and writes eval_report_v2.json."""
    from scripts.train_xgb_v2 import parse_args, run_train_xgb_v2

    default_args = parse_args([])
    assert Path(default_args.config) == Path("config.yaml")

    cfg_path, cfg = _write_synthetic_v2_workspace(tmp_path, write_v1_report=True)
    script_path = REPO_ROOT / "scripts" / "train_xgb_v2.py"

    proc = subprocess.run(
        [sys.executable, str(script_path), "--config", str(cfg_path)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "val" in proc.stdout.lower()
    assert "test" in proc.stdout.lower()

    model_path = resolve_xgb_v2_model_path(cfg)
    trials_path = resolve_xgb_v2_trials_path(cfg)
    report_path = Path(cfg["modeling_v2"]["paths"]["report_path"])
    assert model_path.is_file()
    assert model_path.with_name("xgb_v2_best.metadata.json").is_file()
    assert trials_path.is_file()
    assert report_path.is_file()

    artifact = load_xgb_v2_model(model_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["seed"] == int(cfg["seed"])
    assert report["smoothing_kernel"] == pytest.approx(artifact.smoothing_kernel)
    assert report["calibrated_thresholds"]["raw"] == pytest.approx(artifact.raw_calibrated_threshold)
    assert report["calibrated_thresholds"]["smoothed"] == pytest.approx(artifact.calibrated_threshold)

    for prob_kind in ("raw", "smoothed"):
        for split_name in ("val", "test"):
            win = report["window_metrics"][prob_kind][split_name]
            assert _WINDOW_METRIC_KEYS.issubset(win.keys())
            assert 0.0 <= win["f1"] <= 1.0 + 1e-12
            assert 0.0 <= win["pr_auc"] <= 1.0 + 1e-12

            ahi = report["recording_ahi"][prob_kind][split_name]
            assert ahi["ahi_mae"] >= 0.0
            assert ahi["ahi_rmse"] >= 0.0
            assert 0.0 <= ahi["severity_accuracy"] <= 1.0
            assert ahi["n_recordings"] == 2

    # Per-Recording test F1 / PR-AUC / AHI breakdown
    per_rec = report["per_recording_test"]
    assert [row["recording_id"] for row in per_rec] == ["ucddb017", "ucddb018"]
    for row in per_rec:
        assert 0.0 <= row["f1"] <= 1.0 + 1e-12
        assert 0.0 <= row["pr_auc"] <= 1.0 + 1e-12
        assert row["true_ahi"] >= 0.0
        assert row["pred_ahi"] >= 0.0
        assert "raw" in row and "smoothed" in row

    top_n = int(cfg["modeling"]["evaluation"]["top_n_features"])
    expected_top_n = min(top_n, len(artifact.feature_names))
    assert len(report["feature_importance"]["top_gain"]) == expected_top_n
    assert len(report["feature_importance"]["top_permutation"]) == expected_top_n

    comp = report["v1_vs_v2_comparison"]
    assert comp["v1_report_found"] is True
    assert "test" in comp and "val" in comp
    assert comp["test"]["window_metrics"]["delta_v2_smoothed_vs_v1"]["f1"] == pytest.approx(
        report["window_metrics"]["smoothed"]["test"]["f1"] - 0.64
    )

    figures_dir = Path(cfg["modeling_v2"]["paths"]["figures_dir"])
    for fig_name in (
        "pr_roc_curves.png",
        "confusion_matrices.png",
        "ahi_predicted_vs_true.png",
        "feature_importance.png",
    ):
        fig_path = figures_dir / fig_name
        assert fig_path.is_file()
        content = fig_path.read_bytes()
        assert len(content) > 1000
        assert content.startswith(_PNG_SIGNATURE)

    # Graceful handling when v1 eval_report.json is absent
    cfg_no_v1_path, cfg_no_v1 = _write_synthetic_v2_workspace(
        tmp_path / "no_v1",
        write_v1_report=False,
    )
    report_no_v1 = run_train_xgb_v2(cfg_no_v1_path)
    assert report_no_v1["v1_vs_v2_comparison"]["v1_report_found"] is False
    assert Path(cfg_no_v1["modeling_v2"]["paths"]["report_path"]).is_file()

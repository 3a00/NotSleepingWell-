"""Tests for modeling dataset loading and Logistic Regression baseline."""

from copy import deepcopy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest

from src.modeling.baseline import (
    LogisticBaselineArtifact,
    calibrate_f1_threshold,
    load_logistic_baseline,
    resolve_baseline_model_path,
    save_logistic_baseline,
    train_logistic_baseline,
)
from src.modeling.dataset import SplitData, load_modeling_splits
from src.pipeline.loader import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.yaml"


def _write_synthetic_splits(
    base_dir: Path,
    base_config: dict[str, Any],
    feature_names: list[str] | None = None,
    split_records: dict[str, list[tuple[str, int, list[float]]]] | None = None,
    manifest_splits_override: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Write synthetic train/val/test Parquets and splits.json to ``base_dir``."""
    feat_cols = feature_names or ["feat_a", "feat_b"]
    records_by_split = split_records or {
        "train": [
            ("ucddb002", 0, [0.1, -0.2]),
            ("ucddb002", 1, [1.2, 0.8]),
            ("ucddb003", 0, [-0.5, 0.3]),
        ],
        "val": [
            ("ucddb006", 0, [0.4, -0.1]),
            ("ucddb006", 1, [1.5, 1.1]),
        ],
        "test": [
            ("ucddb017", 0, [-0.3, 0.2]),
        ],
    }

    splits_map: dict[str, list[str]] = {}
    for split_name, rows in records_by_split.items():
        rec_ids = [r[0] for r in rows]
        splits_map[split_name] = sorted(set(rec_ids))
        data: dict[str, Any] = {
            "recording_id": rec_ids,
            "window_idx": np.arange(len(rows), dtype=np.int64),
            "start_sec": np.arange(len(rows), dtype=np.float64) * 30.0,
            "end_sec": np.arange(1, len(rows) + 1, dtype=np.float64) * 30.0,
            "sleep_stage": np.full(len(rows), 2, dtype=np.int8),
            "is_wake": np.zeros(len(rows), dtype=np.bool_),
            "overlap_sec": np.where(np.array([r[1] for r in rows]) == 1, 10.0, 0.0),
            "label": np.array([r[1] for r in rows], dtype=np.int8),
        }
        for col_idx, col_name in enumerate(feat_cols):
            data[col_name] = np.array([r[2][col_idx] for r in rows], dtype=np.float32)
        df = pd.DataFrame(data)
        df.to_parquet(base_dir / f"{split_name}.parquet", index=False)

    manifest = {
        "seed": int(base_config["seed"]),
        "exclude_wake": True,
        "feature_columns": feat_cols,
        "splits": manifest_splits_override if manifest_splits_override is not None else splits_map,
    }
    splits_path = base_dir / "splits.json"
    splits_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    cfg = deepcopy(base_config)
    cfg["paths"]["processed_dir"] = str(base_dir)
    cfg["paths"]["splits_path"] = str(splits_path)
    cfg["modeling"]["dataset"]["expected_feature_count"] = len(feat_cols)
    return cfg


def test_load_modeling_splits_returns_aligned_split_data(tmp_path: Path) -> None:
    """load_modeling_splits loads Parquets and splits.json into SplitData with exact feature alignment."""
    base_config = load_config(CONFIG_PATH)
    cfg = _write_synthetic_splits(tmp_path, base_config)

    splits = load_modeling_splits(cfg)

    assert set(splits.keys()) == {"train", "val", "test"}
    train_split = splits["train"]
    assert isinstance(train_split, SplitData)
    assert train_split.feature_names == ["feat_a", "feat_b"]
    assert train_split.X.shape == (3, 2)
    assert train_split.X.dtype == np.float32
    np.testing.assert_allclose(
        train_split.X,
        np.array([[0.1, -0.2], [1.2, 0.8], [-0.5, 0.3]], dtype=np.float32),
    )
    np.testing.assert_array_equal(train_split.y, np.array([0, 1, 0]))
    assert list(train_split.recording_ids) == ["ucddb002", "ucddb002", "ucddb003"]
    assert list(train_split.metadata.columns) == [
        "recording_id",
        "window_idx",
        "start_sec",
        "end_sec",
        "sleep_stage",
        "is_wake",
        "overlap_sec",
        "label",
    ]
    assert splits["val"].X.shape == (2, 2)
    assert splits["test"].X.shape == (1, 2)


def test_load_modeling_splits_raises_on_overlapping_recording_ids(tmp_path: Path) -> None:
    """Overlapping Recording IDs across splits (in Parquet rows or splits.json) raise ValueError."""
    base_config = load_config(CONFIG_PATH)

    # Case 1: Overlap in actual Parquet recording_id rows between train and val
    parquet_overlap_dir = tmp_path / "parquet_overlap"
    parquet_overlap_dir.mkdir()
    cfg_parquet_overlap = _write_synthetic_splits(
        parquet_overlap_dir,
        base_config,
        split_records={
            "train": [("ucddb002", 0, [0.1, 0.2])],
            "val": [("ucddb002", 1, [0.3, 0.4])],
            "test": [("ucddb017", 0, [0.5, 0.6])],
        },
        manifest_splits_override={
            "train": ["ucddb002"],
            "val": ["ucddb006"],
            "test": ["ucddb017"],
        },
    )
    with pytest.raises(ValueError, match="overlap|mismatch|disjoint"):
        load_modeling_splits(cfg_parquet_overlap)

    # Case 2: Overlap declared in splits.json manifest
    manifest_overlap_dir = tmp_path / "manifest_overlap"
    manifest_overlap_dir.mkdir()
    cfg_manifest_overlap = _write_synthetic_splits(
        manifest_overlap_dir,
        base_config,
        manifest_splits_override={
            "train": ["ucddb002", "ucddb003"],
            "val": ["ucddb003", "ucddb006"],
            "test": ["ucddb017"],
        },
    )
    with pytest.raises(ValueError, match="overlap|disjoint"):
        load_modeling_splits(cfg_manifest_overlap)


def test_load_modeling_splits_validates_feature_alignment_count_and_finiteness(
    tmp_path: Path,
) -> None:
    """Feature count mismatch, column misalignment, and NaN/Inf values raise ValueError."""
    base_config = load_config(CONFIG_PATH)

    # Case 1: Feature count mismatch against config expected_feature_count (e.g. 2 vs 88)
    count_dir = tmp_path / "bad_count"
    count_dir.mkdir()
    cfg_bad_count = _write_synthetic_splits(count_dir, base_config)
    cfg_bad_count["modeling"]["dataset"]["expected_feature_count"] = 88
    with pytest.raises(ValueError, match="feature"):
        load_modeling_splits(cfg_bad_count)

    # Case 2: Column misalignment (val Parquet has reordered/extra feature column)
    align_dir = tmp_path / "bad_align"
    align_dir.mkdir()
    cfg_bad_align = _write_synthetic_splits(align_dir, base_config)
    val_path = align_dir / "val.parquet"
    val_df = pd.read_parquet(val_path)
    cols = list(val_df.columns)
    cols[-2], cols[-1] = cols[-1], cols[-2]
    val_df[cols].to_parquet(val_path, index=False)
    with pytest.raises(ValueError, match="align|column"):
        load_modeling_splits(cfg_bad_align)

    # Case 3: NaN / Inf in feature matrix or numeric metadata
    nan_dir = tmp_path / "bad_nan"
    nan_dir.mkdir()
    cfg_nan = _write_synthetic_splits(
        nan_dir,
        base_config,
        split_records={
            "train": [("ucddb002", 0, [float("nan"), 0.2])],
            "val": [("ucddb006", 1, [0.3, 0.4])],
            "test": [("ucddb017", 0, [0.5, 0.6])],
        },
    )
    with pytest.raises(ValueError, match="NaN|Inf|finite"):
        load_modeling_splits(cfg_nan)

    inf_dir = tmp_path / "bad_inf"
    inf_dir.mkdir()
    cfg_inf = _write_synthetic_splits(
        inf_dir,
        base_config,
        split_records={
            "train": [("ucddb002", 0, [0.1, 0.2])],
            "val": [("ucddb006", 1, [float("inf"), 0.4])],
            "test": [("ucddb017", 0, [0.5, 0.6])],
        },
    )
    with pytest.raises(ValueError, match="NaN|Inf|finite"):
        load_modeling_splits(cfg_inf)

    bad_meta_dir = tmp_path / "bad_meta_nan"
    bad_meta_dir.mkdir()
    cfg_bad_meta = _write_synthetic_splits(bad_meta_dir, base_config)
    test_pq = bad_meta_dir / "test.parquet"
    test_df = pd.read_parquet(test_pq)
    test_df["overlap_sec"] = np.array([float("nan")], dtype=np.float64)
    test_df.to_parquet(test_pq, index=False)
    with pytest.raises(ValueError, match="NaN|Inf|finite"):
        load_modeling_splits(cfg_bad_meta)


@pytest.mark.skipif(
    not (REPO_ROOT / "data" / "processed" / "splits.json").is_file(),
    reason="Processed splits not generated in workspace",
)
def test_load_modeling_splits_loads_real_processed_88_features() -> None:
    """Real data/processed splits load with 88 aligned features and 17/4/4 disjoint Recordings."""
    config = load_config(CONFIG_PATH)
    splits = load_modeling_splits(config)

    assert len(splits["train"].feature_names) == 88
    assert splits["train"].X.shape == (10899, 88)
    assert splits["val"].X.shape == (2643, 88)
    assert splits["test"].X.shape == (2540, 88)

    train_recs = set(splits["train"].recording_ids)
    val_recs = set(splits["val"].recording_ids)
    test_recs = set(splits["test"].recording_ids)
    assert (len(train_recs), len(val_recs), len(test_recs)) == (17, 4, 4)
    assert train_recs.isdisjoint(val_recs)
    assert train_recs.isdisjoint(test_recs)
    assert val_recs.isdisjoint(test_recs)


def test_train_logistic_baseline_is_deterministic_and_uses_config_hyperparameters() -> None:
    """train_logistic_baseline fits deterministic LogisticRegression from config settings."""
    config = load_config(CONFIG_PATH)
    rng = np.random.default_rng(7)
    n_train = 80
    X_neg = rng.normal(loc=-1.5, scale=0.6, size=(n_train // 2, 3)).astype(np.float32)
    X_pos = rng.normal(loc=1.5, scale=0.6, size=(n_train // 2, 3)).astype(np.float32)
    X = np.vstack([X_neg, X_pos])
    y = np.array([0] * (n_train // 2) + [1] * (n_train // 2), dtype=np.int64)
    rec_ids = np.array(["ucddb002"] * n_train)
    meta = pd.DataFrame({"recording_id": rec_ids, "label": y})
    train_data = SplitData(
        X=X,
        y=y,
        recording_ids=rec_ids,
        metadata=meta,
        feature_names=["f0", "f1", "f2"],
    )

    model_a = train_logistic_baseline(train_data, config)
    model_b = train_logistic_baseline(train_data, config)

    lr_cfg = config["modeling"]["logistic_regression"]
    assert model_a.C == lr_cfg["C"]
    assert model_a.max_iter == lr_cfg["max_iter"]
    assert model_a.class_weight == lr_cfg["class_weight"]
    assert model_a.solver == lr_cfg["solver"]
    assert model_a.random_state == config["seed"]

    np.testing.assert_allclose(model_a.coef_, model_b.coef_)
    np.testing.assert_allclose(model_a.intercept_, model_b.intercept_)
    probs = model_a.predict_proba(X)[:, 1]
    assert float(probs[y == 1].mean()) > float(probs[y == 0].mean())


def test_calibrate_f1_threshold_maximizes_f1_over_uniform_grid() -> None:
    """calibrate_f1_threshold finds the F1-maximizing threshold from a worked example."""
    # Cutpoint F1s: (0.20, 0.40] gives TP=3, FP=1, FN=0 => F1 = 6/7 (~0.8571), beating 0.5 (F1 = 2/3)
    y_true = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    y_prob = np.array([0.10, 0.20, 0.75, 0.40, 0.80, 0.90], dtype=np.float64)

    best_threshold, best_f1 = calibrate_f1_threshold(y_true, y_prob, grid_steps=999)

    assert 0.20 < best_threshold <= 0.40
    assert best_f1 == pytest.approx(6.0 / 7.0, abs=1e-9)

    with pytest.raises(ValueError, match="grid_steps"):
        calibrate_f1_threshold(y_true, y_prob, grid_steps=0)
    with pytest.raises(ValueError, match="finite"):
        calibrate_f1_threshold(y_true, np.array([0.1, np.nan, 0.2, 0.3, 0.4, 0.5]), grid_steps=99)


def test_save_and_load_logistic_baseline_round_trips_model_and_threshold(
    tmp_path: Path,
) -> None:
    """save_logistic_baseline and load_logistic_baseline persist model and val-calibrated threshold via joblib."""
    config = deepcopy(load_config(CONFIG_PATH))
    config["modeling"]["paths"]["model_dir"] = str(tmp_path / "models")

    X_train = np.array([[-2.0, -1.0], [-1.0, -2.0], [1.0, 2.0], [2.0, 1.0]], dtype=np.float32)
    y_train = np.array([0, 0, 1, 1], dtype=np.int64)
    train_rec_ids = np.array(["ucddb002", "ucddb002", "ucddb003", "ucddb003"])
    train_data = SplitData(
        X=X_train,
        y=y_train,
        recording_ids=train_rec_ids,
        metadata=pd.DataFrame({"recording_id": train_rec_ids, "label": y_train}),
        feature_names=["f0", "f1"],
    )

    X_val = np.array([[-1.5, -1.0], [-0.8, -0.9], [0.9, 1.2], [1.8, 1.4]], dtype=np.float32)
    y_val = np.array([0, 0, 1, 1], dtype=np.int64)
    val_rec_ids = np.array(["ucddb006", "ucddb006", "ucddb009", "ucddb009"])
    val_data = SplitData(
        X=X_val,
        y=y_val,
        recording_ids=val_rec_ids,
        metadata=pd.DataFrame({"recording_id": val_rec_ids, "label": y_val}),
        feature_names=["f0", "f1"],
    )

    model = train_logistic_baseline(train_data, config)
    val_probs = model.predict_proba(val_data.X)[:, 1]
    cal_cfg = config["modeling"]["calibration"]
    threshold, val_f1 = calibrate_f1_threshold(
        val_data.y,
        val_probs,
        grid_steps=int(cal_cfg["threshold_grid_steps"]),
    )

    artifact = LogisticBaselineArtifact(
        model=model,
        calibrated_threshold=threshold,
        val_f1=val_f1,
        feature_names=train_data.feature_names,
        seed=int(config["seed"]),
        hyperparameters=dict(config["modeling"]["logistic_regression"]),
    )
    target_path = resolve_baseline_model_path(config)
    saved_path = save_logistic_baseline(artifact, target_path)

    assert saved_path == tmp_path / "models" / "logreg_baseline.joblib"
    assert saved_path.is_file()

    loaded = load_logistic_baseline(saved_path)
    assert isinstance(loaded, LogisticBaselineArtifact)
    assert loaded.calibrated_threshold == pytest.approx(threshold)
    assert loaded.val_f1 == pytest.approx(val_f1)
    assert loaded.feature_names == ["f0", "f1"]
    assert loaded.seed == int(config["seed"])
    np.testing.assert_allclose(loaded.model.coef_, model.coef_)
    np.testing.assert_allclose(
        loaded.model.predict_proba(val_data.X)[:, 1],
        val_probs,
    )







"""Unit tests for v2 within-Recording normalization and temporal context features."""

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest

from src.modeling.dataset import SplitData, load_modeling_splits
from src.modeling.temporal_features import (
    add_temporal_context_features,
    add_within_recording_normalization,
    build_v2_feature_splits,
    select_features_on_train,
)
from src.pipeline.loader import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.yaml"


def _make_split(
    rows: list[tuple[str, int, int, int, list[float]]],
    feature_names: list[str],
) -> SplitData:
    """Construct a synthetic SplitData from ``(recording_id, window_idx, sleep_stage, label, feats)``."""
    rec_ids = np.array([r[0] for r in rows], dtype=object)
    window_idxs = np.array([r[1] for r in rows], dtype=np.int64)
    sleep_stages = np.array([r[2] for r in rows], dtype=np.int8)
    labels = np.array([r[3] for r in rows], dtype=np.int64)
    X = np.array([r[4] for r in rows], dtype=np.float32)
    metadata = pd.DataFrame(
        {
            "recording_id": rec_ids,
            "window_idx": window_idxs,
            "start_sec": window_idxs.astype(np.float64) * 30.0,
            "end_sec": (window_idxs.astype(np.float64) + 1.0) * 30.0,
            "sleep_stage": sleep_stages,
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
        feature_names=list(feature_names),
    )


def test_within_recording_normalization_exact_values_and_isolation() -> None:
    """Robust z-score and percentile rank match worked values with zero cross-Recording leakage."""
    cfg = deepcopy(load_config(CONFIG_PATH))
    cfg["modeling_v2"]["features"]["norm_feature_prefixes"] = []
    cfg["modeling_v2"]["features"]["norm_features"] = ["sum_iqr"]
    cfg["modeling_v2"]["features"]["norm_exclude_features"] = []
    cfg["modeling_v2"]["features"]["robust_z_clip"] = 3.0
    cfg["modeling_v2"]["features"]["iqr_epsilon"] = 1e-6

    # Interleaved rows across three Recordings:
    # - recA has 5 values [1.0, 2.0, 3.0, 4.0, 100.0]: median=3.0, Q25=2.0, Q75=4.0 -> IQR=2.0
    #   raw z = [-1.0, -0.5, 0.0, 0.5, 48.5] -> clipped at 3.0 => [-1.0, -0.5, 0.0, 0.5, 3.0]
    #   percentile ranks = [0.0, 0.25, 0.5, 0.75, 1.0]
    # - recB has constant [5.0, 5.0]: IQR=0 -> fallback eps, z=[0.0, 0.0], pct=[0.5, 0.5]
    # - recC has 1 window [7.0]: z=[0.0], pct=[0.5]
    rows_base: list[tuple[str, int, int, int, list[float]]] = [
        ("recA", 0, 2, 0, [1.0, 10.0]),
        ("recB", 0, 2, 0, [5.0, 20.0]),
        ("recA", 1, 2, 0, [2.0, 11.0]),
        ("recC", 0, 1, 1, [7.0, 30.0]),
        ("recA", 2, 2, 1, [3.0, 12.0]),
        ("recB", 1, 2, 0, [5.0, 21.0]),
        ("recA", 3, 2, 1, [4.0, 13.0]),
        ("recA", 4, 2, 1, [100.0, 14.0]),
    ]
    split_base = _make_split(rows_base, ["sum_iqr", "bodypos_mode"])
    out_base = add_within_recording_normalization(split_base, cfg)

    assert out_base.feature_names == [
        "sum_iqr",
        "bodypos_mode",
        "sum_iqr__rec_z",
        "sum_iqr__rec_pct",
    ]
    assert out_base.X.dtype == np.float32
    assert np.all(np.isfinite(out_base.X))
    np.testing.assert_allclose(out_base.X[:, :2], split_base.X)

    # Row order preserved: indices [0, 2, 4, 6, 7] belong to recA
    rec_a_indices = [0, 2, 4, 6, 7]
    np.testing.assert_allclose(
        out_base.X[rec_a_indices, 2],
        np.array([-1.0, -0.5, 0.0, 0.5, 3.0], dtype=np.float32),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        out_base.X[rec_a_indices, 3],
        np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32),
        atol=1e-6,
    )
    # recB (constant) at rows [1, 5] and recC (single window) at row [3]
    np.testing.assert_allclose(out_base.X[[1, 5, 3], 2], np.array([0.0, 0.0, 0.0], dtype=np.float32))
    np.testing.assert_allclose(out_base.X[[1, 5, 3], 3], np.array([0.5, 0.5, 0.5], dtype=np.float32))

    # Zero cross-Recording leakage: drastically alter recB & recC; recA normalized columns are identical
    rows_perturbed: list[tuple[str, int, int, int, list[float]]] = [
        (r[0], r[1], r[2], r[3], [r[4][0] * 1000.0 - 5000.0, r[4][1]] if r[0] != "recA" else r[4])
        for r in rows_base
    ]
    out_perturbed = add_within_recording_normalization(
        _make_split(rows_perturbed, ["sum_iqr", "bodypos_mode"]),
        cfg,
    )
    np.testing.assert_array_equal(out_base.X[rec_a_indices, 2:], out_perturbed.X[rec_a_indices, 2:])


def test_within_recording_normalization_is_invariant_to_global_affine_transform() -> None:
    """Global positive affine transform a*x + b leaves robust z-scores and percentile ranks unchanged."""
    cfg = deepcopy(load_config(CONFIG_PATH))
    cfg["modeling_v2"]["features"]["norm_feature_prefixes"] = []
    cfg["modeling_v2"]["features"]["norm_features"] = ["sum_iqr"]
    cfg["modeling_v2"]["features"]["norm_exclude_features"] = []

    rows: list[tuple[str, int, int, int, list[float]]] = [
        ("rec1", 0, 2, 0, [-1.2]),
        ("rec1", 1, 2, 0, [0.3]),
        ("rec1", 2, 2, 1, [2.1]),
        ("rec1", 3, 2, 1, [4.5]),
        ("rec2", 0, 2, 0, [0.5]),
        ("rec2", 1, 2, 0, [0.5]),
        ("rec2", 2, 2, 1, [3.5]),
    ]
    scale, shift = 3.75, -12.4
    rows_affine: list[tuple[str, int, int, int, list[float]]] = [
        (r[0], r[1], r[2], r[3], [r[4][0] * scale + shift]) for r in rows
    ]

    out_orig = add_within_recording_normalization(_make_split(rows, ["sum_iqr"]), cfg)
    out_affine = add_within_recording_normalization(_make_split(rows_affine, ["sum_iqr"]), cfg)

    np.testing.assert_allclose(out_orig.X[:, 1:], out_affine.X[:, 1:], atol=1e-5)


def test_temporal_context_respects_wake_gaps_and_restores_row_order() -> None:
    """Temporal lags, diffs, and centered rolling stats never cross Wake gaps or Recordings."""
    cfg = deepcopy(load_config(CONFIG_PATH))
    cfg["modeling_v2"]["features"]["temporal_feature_prefixes"] = []
    cfg["modeling_v2"]["features"]["temporal_features"] = ["sig"]
    cfg["modeling_v2"]["features"]["lag_offsets"] = [-2, -1, 1, 2]
    cfg["modeling_v2"]["features"]["rolling_windows"] = [3, 5]

    # Intentionally shuffled / interleaved row order across recA (with Wake gaps) and recB
    rows: list[tuple[str, int, int, int, list[float]]] = [
        ("recA", 2, 2, 1, [40.0]),
        ("recB", 1, 2, 0, [500.0]),
        ("recA", 10, 1, 0, [999.0]),  # isolated between gaps (2->10 and 10->20)
        ("recA", 0, 2, 0, [10.0]),
        ("recA", 21, 2, 1, [200.0]),
        ("recB", 0, 2, 0, [-500.0]),
        ("recA", 1, 2, 0, [20.0]),
        ("recA", 20, 2, 0, [100.0]),
    ]
    split = _make_split(rows, ["sig"])
    out = add_temporal_context_features(split, cfg)

    expected_names = [
        "sig",
        "sig__lag_2",
        "sig__lag_1",
        "sig__lead_1",
        "sig__lead_2",
        "sig__diff_prev",
        "sig__diff_next",
        "sig__roll3_mean",
        "sig__roll3_std",
        "sig__roll3_min",
        "sig__roll3_max",
        "sig__roll5_mean",
        "sig__roll5_std",
        "sig__roll5_min",
        "sig__roll5_max",
    ]
    assert out.feature_names == expected_names
    assert out.X.dtype == np.float32
    assert np.all(np.isfinite(out.X))

    # Row order preserved exactly as input
    assert list(out.recording_ids) == [r[0] for r in rows]
    np.testing.assert_array_equal(out.metadata["window_idx"].to_numpy(), [r[1] for r in rows])

    col_idx = {name: i for i, name in enumerate(out.feature_names)}

    # Row 0 is recA window_idx=2 (end of Run 1 [10, 20, 40]): never sees 999.0 after Wake gap
    row_w2 = out.X[0]
    assert row_w2[col_idx["sig__lag_2"]] == pytest.approx(10.0)
    assert row_w2[col_idx["sig__lag_1"]] == pytest.approx(20.0)
    assert row_w2[col_idx["sig__lead_1"]] == pytest.approx(40.0)
    assert row_w2[col_idx["sig__lead_2"]] == pytest.approx(40.0)
    assert row_w2[col_idx["sig__diff_prev"]] == pytest.approx(20.0)
    assert row_w2[col_idx["sig__diff_next"]] == pytest.approx(0.0)
    assert row_w2[col_idx["sig__roll3_mean"]] == pytest.approx(30.0)
    assert row_w2[col_idx["sig__roll3_std"]] == pytest.approx(10.0)
    assert row_w2[col_idx["sig__roll3_min"]] == pytest.approx(20.0)
    assert row_w2[col_idx["sig__roll3_max"]] == pytest.approx(40.0)
    assert row_w2[col_idx["sig__roll5_mean"]] == pytest.approx(70.0 / 3.0, rel=1e-5)
    assert row_w2[col_idx["sig__roll5_max"]] == pytest.approx(40.0)

    # Row 3 is recA window_idx=0 (start of Run 1): never sees recB (-500, 500)
    row_w0 = out.X[3]
    assert row_w0[col_idx["sig__lag_2"]] == pytest.approx(10.0)
    assert row_w0[col_idx["sig__lag_1"]] == pytest.approx(10.0)
    assert row_w0[col_idx["sig__lead_1"]] == pytest.approx(20.0)
    assert row_w0[col_idx["sig__lead_2"]] == pytest.approx(40.0)
    assert row_w0[col_idx["sig__diff_prev"]] == pytest.approx(0.0)
    assert row_w0[col_idx["sig__diff_next"]] == pytest.approx(10.0)
    assert row_w0[col_idx["sig__roll3_mean"]] == pytest.approx(15.0)
    assert row_w0[col_idx["sig__roll3_std"]] == pytest.approx(5.0)

    # Row 2 is recA window_idx=10 (isolated single Window between Wake gaps)
    row_w10 = out.X[2]
    for suffix in ("lag_2", "lag_1", "lead_1", "lead_2", "roll3_mean", "roll3_min", "roll3_max", "roll5_mean", "roll5_min", "roll5_max"):
        assert row_w10[col_idx[f"sig__{suffix}"]] == pytest.approx(999.0)
    for suffix in ("diff_prev", "diff_next", "roll3_std", "roll5_std"):
        assert row_w10[col_idx[f"sig__{suffix}"]] == pytest.approx(0.0)

    # Row 7 is recA window_idx=20 (start of Run 3 [100, 200]): never sees 999.0
    row_w20 = out.X[7]
    assert row_w20[col_idx["sig__lag_2"]] == pytest.approx(100.0)
    assert row_w20[col_idx["sig__lag_1"]] == pytest.approx(100.0)
    assert row_w20[col_idx["sig__lead_1"]] == pytest.approx(200.0)
    assert row_w20[col_idx["sig__lead_2"]] == pytest.approx(200.0)
    assert row_w20[col_idx["sig__diff_prev"]] == pytest.approx(0.0)
    assert row_w20[col_idx["sig__diff_next"]] == pytest.approx(100.0)
    assert row_w20[col_idx["sig__roll5_mean"]] == pytest.approx(150.0)
    assert row_w20[col_idx["sig__roll5_std"]] == pytest.approx(50.0)
    assert row_w20[col_idx["sig__roll5_min"]] == pytest.approx(100.0)
    assert row_w20[col_idx["sig__roll5_max"]] == pytest.approx(200.0)

    # Duplicate (recording_id, window_idx) raises ValueError
    dup_split = _make_split([("recA", 5, 2, 0, [1.0]), ("recA", 5, 2, 1, [2.0])], ["sig"])
    with pytest.raises(ValueError, match="Duplicate window_idx"):
        add_temporal_context_features(dup_split, cfg)


def test_build_v2_feature_splits_aligns_columns_and_handles_sleep_stage_toggle() -> None:
    """build_v2_feature_splits yields identical feature_names even when train has stage 8 only."""
    cfg = deepcopy(load_config(CONFIG_PATH))
    cfg["modeling_v2"]["features"]["norm_feature_prefixes"] = []
    cfg["modeling_v2"]["features"]["norm_features"] = ["sum_iqr"]
    cfg["modeling_v2"]["features"]["norm_exclude_features"] = []
    cfg["modeling_v2"]["features"]["temporal_feature_prefixes"] = []
    cfg["modeling_v2"]["features"]["temporal_features"] = ["sum_iqr__rec_z"]

    # train includes sleep_stage=8 (Indeterminate), while val/test only have 1 and 2
    splits = {
        "train": _make_split(
            [
                ("ucddb002", 0, 8, 0, [1.0, 0.0]),
                ("ucddb002", 1, 2, 1, [2.0, 1.0]),
                ("ucddb002", 2, 1, 0, [4.0, 0.0]),
            ],
            ["sum_iqr", "spo2_ods_3pct"],
        ),
        "val": _make_split(
            [
                ("ucddb006", 0, 2, 0, [10.0, 0.0]),
                ("ucddb006", 1, 1, 1, [20.0, 2.0]),
            ],
            ["sum_iqr", "spo2_ods_3pct"],
        ),
        "test": _make_split(
            [
                ("ucddb017", 0, 2, 0, [-5.0, 0.0]),
                ("ucddb017", 2, 2, 1, [5.0, 1.0]),  # Wake gap between 0 and 2
            ],
            ["sum_iqr", "spo2_ods_3pct"],
        ),
    }

    with_stage = build_v2_feature_splits(splits, cfg)
    assert set(with_stage.keys()) == {"train", "val", "test"}
    expected_stage_cols = [
        "sleep_stage_1",
        "sleep_stage_2",
        "sleep_stage_3",
        "sleep_stage_4",
        "sleep_stage_5",
        "sleep_stage_8",
    ]
    assert with_stage["train"].feature_names == with_stage["val"].feature_names
    assert with_stage["train"].feature_names == with_stage["test"].feature_names
    assert with_stage["train"].feature_names[-6:] == expected_stage_cols
    for split_out in with_stage.values():
        assert split_out.X.dtype == np.float32
        assert np.all(np.isfinite(split_out.X))

    # Verify one-hot values for train row 0 (stage 8) and val row 1 (stage 1)
    stage8_idx = with_stage["train"].feature_names.index("sleep_stage_8")
    stage1_idx = with_stage["train"].feature_names.index("sleep_stage_1")
    assert with_stage["train"].X[0, stage8_idx] == pytest.approx(1.0)
    assert with_stage["val"].X[1, stage8_idx] == pytest.approx(0.0)
    assert with_stage["val"].X[1, stage1_idx] == pytest.approx(1.0)

    # Toggle include_sleep_stage = False omits stage columns cleanly
    cfg_no_stage = deepcopy(cfg)
    cfg_no_stage["modeling_v2"]["features"]["include_sleep_stage"] = False
    without_stage = build_v2_feature_splits(splits, cfg_no_stage)
    assert without_stage["train"].feature_names == without_stage["test"].feature_names
    assert all(not name.startswith("sleep_stage_") for name in without_stage["train"].feature_names)
    assert without_stage["train"].X.shape[1] == with_stage["train"].X.shape[1] - 6


def test_select_features_on_train_supports_boolean_mask_and_name_list() -> None:
    """select_features_on_train slices train/val/test identically by mask or ordered feature names."""
    feat_names = ["f0", "f1", "f2"]
    train = _make_split([("r1", 0, 2, 0, [1.0, 2.0, 3.0]), ("r1", 1, 2, 1, [4.0, 5.0, 6.0])], feat_names)
    val = _make_split([("r2", 0, 2, 0, [7.0, 8.0, 9.0])], feat_names)
    test = _make_split([("r3", 0, 2, 1, [10.0, 11.0, 12.0])], feat_names)

    tr_m, va_m, te_m = select_features_on_train(
        train,
        val,
        test,
        np.array([True, False, True], dtype=np.bool_),
    )
    assert tr_m.feature_names == ["f0", "f2"]
    assert va_m.feature_names == ["f0", "f2"]
    assert te_m.feature_names == ["f0", "f2"]
    np.testing.assert_allclose(tr_m.X, np.array([[1.0, 3.0], [4.0, 6.0]], dtype=np.float32))
    np.testing.assert_allclose(va_m.X, np.array([[7.0, 9.0]], dtype=np.float32))
    np.testing.assert_allclose(te_m.X, np.array([[10.0, 12.0]], dtype=np.float32))

    tr_n, va_n, te_n = select_features_on_train(train, val, test, ["f2", "f0"])
    assert tr_n.feature_names == ["f2", "f0"]
    assert va_n.feature_names == ["f2", "f0"]
    assert te_n.feature_names == ["f2", "f0"]
    np.testing.assert_allclose(tr_n.X, np.array([[3.0, 1.0], [6.0, 4.0]], dtype=np.float32))
    np.testing.assert_allclose(te_n.X, np.array([[12.0, 10.0]], dtype=np.float32))

    with pytest.raises(ValueError, match="At least one feature"):
        select_features_on_train(train, val, test, [False, False, False])
    with pytest.raises(ValueError, match="At least one feature"):
        select_features_on_train(train, val, test, [])
    with pytest.raises(ValueError, match="length"):
        select_features_on_train(train, val, test, [True, False])
    with pytest.raises(ValueError, match="Unknown"):
        select_features_on_train(train, val, test, ["f0", "missing_col"])
    with pytest.raises(ValueError, match="Duplicate"):
        select_features_on_train(train, val, test, ["f0", "f0"])


@pytest.mark.skipif(
    not (REPO_ROOT / "data" / "processed" / "splits.json").is_file(),
    reason="Processed splits not generated in workspace",
)
def test_build_v2_feature_splits_runs_cleanly_on_real_config_and_splits() -> None:
    """Real config.yaml modeling_v2 feature rules match processed 88 features with zero NaN/Inf."""
    cfg = load_config(CONFIG_PATH)
    splits = load_modeling_splits(cfg)
    v2_splits = build_v2_feature_splits(splits, cfg)

    assert set(v2_splits.keys()) == {"train", "val", "test"}
    train_names = v2_splits["train"].feature_names
    assert train_names == v2_splits["val"].feature_names
    assert train_names == v2_splits["test"].feature_names

    # Verify every explicit temporal_features entry in config.yaml materialized as lag_1
    for base_name in cfg["modeling_v2"]["features"]["temporal_features"]:
        assert f"{base_name}__lag_1" in train_names
    for split_data in v2_splits.values():
        assert split_data.X.dtype == np.float32
        assert np.all(np.isfinite(split_data.X))

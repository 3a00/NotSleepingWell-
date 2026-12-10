"""Tests for clinical evaluation metrics, train-calibrated AHI, feature importance, and plots."""

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest
from scipy.stats import pearsonr  # type: ignore[import-untyped]
from sklearn.metrics import average_precision_score, roc_auc_score  # type: ignore[import-untyped]
from xgboost import XGBClassifier

from src.modeling.dataset import SplitData
from src.modeling.evaluate import (
    FeatureImportanceResult,
    ModelPlotData,
    RecordingAHIEvaluation,
    RecordingAHIRow,
    WindowMetrics,
    compute_feature_importance,
    compute_window_metrics,
    evaluate_recording_ahi,
    fit_ahi_calibration_factor,
    generate_evaluation_plots,
    resolve_figures_dir,
)
from src.pipeline.loader import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.yaml"


def test_compute_window_metrics_matches_worked_confusion_matrix_and_aucs() -> None:
    """compute_window_metrics computes exact confusion counts, thresholded metrics, and AUCs."""
    # Worked example at threshold = 0.50:
    # y_true = [0, 0, 0, 0, 1, 1, 1, 1]
    # y_prob = [0.10, 0.25, 0.40, 0.65, 0.35, 0.50, 0.80, 0.90]
    # preds  = [0,    0,    0,    1,    0,    1,    1,    1]
    # -> TN=3, FP=1, FN=1, TP=3
    # -> precision=3/4=0.75, recall=3/4=0.75, specificity=3/4=0.75, f1=0.75, bal_acc=0.75
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    y_prob = np.array([0.10, 0.25, 0.40, 0.65, 0.35, 0.50, 0.80, 0.90], dtype=np.float64)

    metrics = compute_window_metrics(y_true, y_prob, threshold=0.50)

    assert isinstance(metrics, WindowMetrics)
    assert metrics.threshold == pytest.approx(0.50)
    assert (metrics.tn, metrics.fp, metrics.fn, metrics.tp) == (3, 1, 1, 3)
    assert metrics.precision == pytest.approx(0.75)
    assert metrics.recall == pytest.approx(0.75)
    assert metrics.specificity == pytest.approx(0.75)
    assert metrics.f1 == pytest.approx(0.75)
    assert metrics.balanced_accuracy == pytest.approx(0.75)
    assert metrics.pr_auc == pytest.approx(float(average_precision_score(y_true, y_prob)))
    assert metrics.roc_auc == pytest.approx(float(roc_auc_score(y_true, y_prob)))

    as_dict = metrics.to_dict()
    assert as_dict["tp"] == 3
    assert as_dict["tn"] == 3
    assert as_dict["fp"] == 1
    assert as_dict["fn"] == 1
    assert as_dict["f1"] == pytest.approx(0.75)

    # Zero-predicted-positive edge case: precision=0.0, recall=0.0, specificity=1.0, bal_acc=0.5
    zero_pred_metrics = compute_window_metrics(y_true, y_prob, threshold=0.95)
    assert (zero_pred_metrics.tn, zero_pred_metrics.fp, zero_pred_metrics.fn, zero_pred_metrics.tp) == (
        4,
        0,
        4,
        0,
    )
    assert zero_pred_metrics.precision == pytest.approx(0.0)
    assert zero_pred_metrics.recall == pytest.approx(0.0)
    assert zero_pred_metrics.specificity == pytest.approx(1.0)
    assert zero_pred_metrics.f1 == pytest.approx(0.0)
    assert zero_pred_metrics.balanced_accuracy == pytest.approx(0.5)

    # Input validation guards
    with pytest.raises(ValueError, match="threshold"):
        compute_window_metrics(y_true, y_prob, threshold=1.2)
    with pytest.raises(ValueError, match="class"):
        compute_window_metrics(np.zeros(4, dtype=np.int64), np.array([0.1, 0.2, 0.3, 0.4]), threshold=0.5)
    with pytest.raises(ValueError, match="binary"):
        compute_window_metrics(
            np.array([0.0, 0.9, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0], dtype=np.float64),
            y_prob,
            threshold=0.5,
        )
    with pytest.raises(ValueError, match="finite"):
        compute_window_metrics(y_true, np.array([0.1, np.nan, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]), threshold=0.5)



def test_fit_ahi_calibration_factor_uses_train_recordings_only_and_skips_zero_apnea() -> None:
    """fit_ahi_calibration_factor computes mean k over positive train Recordings and ignores val/test."""
    manifest: dict[str, Any] = {
        "splits": {
            "train": ["ucddb002", "ucddb003", "ucddb005"],
            "val": ["ucddb006"],
            "test": ["ucddb017"],
        },
        "recordings": {
            # sleep_hours = 120 * 30 / 3600 = 1.0 -> rate = 25/1.0 = 25 -> k = 20/25 = 0.8
            "ucddb002": {
                "split": "train",
                "ahi": 20.0,
                "n_windows_kept": 120,
                "n_apnea_windows_kept": 25,
            },
            # sleep_hours = 240 * 30 / 3600 = 2.0 -> rate = 50/2.0 = 25 -> k = 25/25 = 1.0
            "ucddb003": {
                "split": "train",
                "ahi": 25.0,
                "n_windows_kept": 240,
                "n_apnea_windows_kept": 50,
            },
            # Zero apnea windows -> skipped in mean ratio
            "ucddb005": {
                "split": "train",
                "ahi": 0.0,
                "n_windows_kept": 120,
                "n_apnea_windows_kept": 0,
            },
            # Val/Test entries must never influence k
            "ucddb006": {
                "split": "val",
                "ahi": 95.0,
                "n_windows_kept": 120,
                "n_apnea_windows_kept": 1,
            },
            "ucddb017": {
                "split": "test",
                "ahi": 0.5,
                "n_windows_kept": 120,
                "n_apnea_windows_kept": 100,
            },
        },
    }

    k_baseline = fit_ahi_calibration_factor(manifest, window_sec=30.0)
    assert k_baseline == pytest.approx(0.9)

    # Perturbing val and test Recordings wildly must produce the exact same k
    perturbed_manifest = deepcopy(manifest)
    perturbed_manifest["recordings"]["ucddb006"]["ahi"] = 500.0
    perturbed_manifest["recordings"]["ucddb006"]["n_apnea_windows_kept"] = 999
    perturbed_manifest["recordings"]["ucddb017"]["ahi"] = 1.0
    perturbed_manifest["recordings"]["ucddb017"]["n_windows_kept"] = 1
    assert fit_ahi_calibration_factor(perturbed_manifest, window_sec=30.0) == pytest.approx(k_baseline)

    # Fallback to 1.0 when all train Recordings have 0 positive windows
    zero_train_manifest = {
        "splits": {"train": ["ucddb005"], "val": ["ucddb006"], "test": ["ucddb017"]},
        "recordings": {
            "ucddb005": {"split": "train", "ahi": 0.0, "n_windows_kept": 120, "n_apnea_windows_kept": 0},
            "ucddb006": {"split": "val", "ahi": 40.0, "n_windows_kept": 120, "n_apnea_windows_kept": 20},
            "ucddb017": {"split": "test", "ahi": 30.0, "n_windows_kept": 120, "n_apnea_windows_kept": 15},
        },
    }
    assert fit_ahi_calibration_factor(zero_train_manifest, window_sec=30.0) == pytest.approx(1.0)

    with pytest.raises(ValueError, match="window_sec"):
        fit_ahi_calibration_factor(manifest, window_sec=0.0)


def test_evaluate_recording_ahi_aggregates_predictions_and_classifies_severity_tiers() -> None:
    """evaluate_recording_ahi aggregates predicted Windows per Recording into AHI, MAE/RMSE/r, and tier accuracy."""
    config = load_config(CONFIG_PATH)

    # 3 Recordings matching split_data row counts (120, 240, 120 -> 480 rows total):
    rec_ids = np.array(
        (["ucddb006"] * 120) + (["ucddb009"] * 240) + (["ucddb014"] * 120),
        dtype=object,
    )
    y_true = np.zeros(480, dtype=np.int64)
    y_true[:12] = 1
    y_true[120:165] = 1
    y_true[360:395] = 1

    y_pred = np.zeros(480, dtype=np.int64)
    y_pred[:10] = 1  # ucddb006: 10 pos in 1.0h -> pred_ahi = 10 * 0.9 = 9.0 (tier 0)
    y_pred[120:160] = 1  # ucddb009: 40 pos in 2.0h -> pred_ahi = 20 * 0.9 = 18.0 (tier 1)
    y_pred[360:400] = 1  # ucddb014: 40 pos in 1.0h -> pred_ahi = 40 * 0.9 = 36.0 (tier 2)

    split_data = SplitData(
        X=np.zeros((480, 2), dtype=np.float32),
        y=y_true,
        recording_ids=rec_ids,
        metadata=pd.DataFrame({"recording_id": rec_ids, "label": y_true}),
        feature_names=["f0", "f1"],
    )
    manifest = {
        "splits": {"train": ["ucddb002"], "val": ["ucddb006", "ucddb009", "ucddb014"], "test": []},
        "recordings": {
            "ucddb002": {"split": "train", "ahi": 20.0, "n_windows_kept": 120, "n_apnea_windows_kept": 25},
            "ucddb006": {"split": "val", "ahi": 10.0, "n_windows_kept": 120, "n_apnea_windows_kept": 12},
            "ucddb009": {"split": "val", "ahi": 20.0, "n_windows_kept": 240, "n_apnea_windows_kept": 45},
            "ucddb014": {"split": "val", "ahi": 29.0, "n_windows_kept": 120, "n_apnea_windows_kept": 35},
        },
    }

    evaluation = evaluate_recording_ahi(
        split_data=split_data,
        y_pred=y_pred,
        splits_manifest=manifest,
        ahi_factor=0.9,
        config=config,
    )

    assert isinstance(evaluation, RecordingAHIEvaluation)
    assert evaluation.ahi_factor == pytest.approx(0.9)
    assert len(evaluation.rows) == 3
    assert all(isinstance(row, RecordingAHIRow) for row in evaluation.rows)

    rows_by_id = {row.recording_id: row for row in evaluation.rows}
    assert rows_by_id["ucddb006"].pred_ahi == pytest.approx(9.0)
    assert rows_by_id["ucddb006"].true_severity_tier == 0
    assert rows_by_id["ucddb006"].pred_severity_tier == 0

    assert rows_by_id["ucddb009"].pred_ahi == pytest.approx(18.0)
    assert rows_by_id["ucddb009"].true_severity_tier == 1
    assert rows_by_id["ucddb009"].pred_severity_tier == 1

    assert rows_by_id["ucddb014"].pred_ahi == pytest.approx(36.0)
    assert rows_by_id["ucddb014"].true_severity_tier == 1
    assert rows_by_id["ucddb014"].pred_severity_tier == 2

    # Errors: |9-10|=1, |18-20|=2, |36-29|=7 -> MAE=10/3, RMSE=sqrt((1+4+49)/3)=sqrt(18)
    assert evaluation.ahi_mae == pytest.approx(10.0 / 3.0)
    assert evaluation.ahi_rmse == pytest.approx(np.sqrt(18.0))
    expected_r = float(pearsonr([10.0, 20.0, 29.0], [9.0, 18.0, 36.0]).statistic)
    assert evaluation.ahi_pearson_r == pytest.approx(expected_r)
    assert evaluation.severity_accuracy == pytest.approx(2.0 / 3.0)

    with pytest.raises(ValueError, match="ahi_factor"):
        evaluate_recording_ahi(split_data, y_pred, manifest, ahi_factor=0.0, config=config)
    with pytest.raises(ValueError, match="binary"):
        evaluate_recording_ahi(split_data, np.full(480, 2, dtype=np.int64), manifest, ahi_factor=0.9, config=config)
    with pytest.raises(ValueError, match="binary"):
        evaluate_recording_ahi(split_data, np.full(480, 0.9, dtype=np.float64), manifest, ahi_factor=0.9, config=config)



def test_compute_feature_importance_returns_aligned_gain_and_permutation_scores() -> None:
    """compute_feature_importance extracts aligned gain and average_precision permutation importances."""
    config = deepcopy(load_config(CONFIG_PATH))
    config["modeling"]["evaluation"]["permutation_repeats"] = 5

    rng = np.random.default_rng(123)
    n_train, n_eval = 160, 100
    feature_names = ["sig_spo2", "sig_flow", "noise_a", "noise_b"]

    def _make_xy(n_rows: int) -> tuple[np.ndarray, np.ndarray]:
        X = rng.normal(size=(n_rows, 4)).astype(np.float32)
        logits = 3.0 * X[:, 0] + 0.8 * X[:, 1]
        y = (logits > 0.5).astype(np.int64)
        return X, y

    X_train, y_train = _make_xy(n_train)
    X_eval, y_eval = _make_xy(n_eval)
    eval_rec_ids = np.array(["ucddb017"] * n_eval, dtype=object)
    eval_data = SplitData(
        X=X_eval,
        y=y_eval,
        recording_ids=eval_rec_ids,
        metadata=pd.DataFrame({"recording_id": eval_rec_ids, "label": y_eval}),
        feature_names=feature_names,
    )

    model = XGBClassifier(
        n_estimators=25,
        max_depth=3,
        learning_rate=0.15,
        n_jobs=1,
        random_state=int(config["seed"]),
    )
    model.fit(X_train, y_train)

    imp_a = compute_feature_importance(model, eval_data, config)
    imp_b = compute_feature_importance(model, eval_data, config)

    assert isinstance(imp_a, FeatureImportanceResult)
    assert imp_a.feature_names == feature_names
    assert imp_a.gain.shape == (4,)
    assert imp_a.permutation_mean.shape == (4,)
    assert imp_a.permutation_std.shape == (4,)

    # Deterministic under fixed seed
    np.testing.assert_allclose(imp_a.gain, imp_b.gain)
    np.testing.assert_allclose(imp_a.permutation_mean, imp_b.permutation_mean)
    np.testing.assert_allclose(imp_a.permutation_std, imp_b.permutation_std)

    # Strong signal feature (index 0: sig_spo2) dominates noise features
    assert imp_a.gain[0] > imp_a.gain[2]
    assert imp_a.gain[0] > imp_a.gain[3]
    assert imp_a.permutation_mean[0] > 0.0
    assert imp_a.permutation_mean[0] > imp_a.permutation_mean[2]
    assert imp_a.permutation_mean[0] > imp_a.permutation_mean[3]

    top_gain = imp_a.top_gain_features(top_n=2)
    top_perm = imp_a.top_permutation_features(top_n=2)
    assert len(top_gain) == 2
    assert len(top_perm) == 2
    assert top_gain[0]["feature"] == "sig_spo2"
    assert top_perm[0]["feature"] == "sig_spo2"
    assert top_gain[0]["gain"] >= top_gain[1]["gain"]
    assert top_perm[0]["importance_mean"] >= top_perm[1]["importance_mean"]

    # Feature count mismatch guard
    wrong_eval = SplitData(
        X=X_eval[:, :3],
        y=y_eval,
        recording_ids=eval_rec_ids,
        metadata=eval_data.metadata,
        feature_names=feature_names[:3],
    )
    with pytest.raises(ValueError, match="feature"):
        compute_feature_importance(model, wrong_eval, config)


def test_compute_feature_importance_slices_early_stopping_trees_and_avoids_key_collision() -> None:
    """compute_feature_importance uses only [:best_iteration+1] trees and ignores misleading 'f*' names."""
    config = deepcopy(load_config(CONFIG_PATH))
    config["modeling"]["evaluation"]["permutation_repeats"] = 3

    rng = np.random.default_rng(0)
    X_tr = rng.normal(size=(120, 4)).astype(np.float32)
    y_tr = (X_tr[:, 0] > 0.0).astype(np.int64)
    X_val = rng.normal(size=(60, 4)).astype(np.float32)
    y_val = (X_val[:, 0] > 0.0).astype(np.int64)

    early_model = XGBClassifier(
        n_estimators=40,
        early_stopping_rounds=3,
        eval_metric="aucpr",
        max_depth=2,
        n_jobs=1,
        random_state=0,
    )
    early_model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    assert early_model.get_booster().num_boosted_rounds() > early_model.best_iteration + 1

    # Deliberately name index 0 "f2" to ensure ndarray-trained booster uses positional f0, not string "f2"
    colliding_names = ["f2", "f0", "f3", "f1"]
    eval_data = SplitData(
        X=X_val,
        y=y_val,
        recording_ids=np.array(["ucddb006"] * len(y_val), dtype=object),
        metadata=pd.DataFrame({"recording_id": ["ucddb006"] * len(y_val), "label": y_val}),
        feature_names=colliding_names,
    )

    imp = compute_feature_importance(early_model, eval_data, config)
    expected_sliced_gain = early_model.get_booster()[: early_model.best_iteration + 1].get_score(
        importance_type="gain"
    )
    f0_gain = expected_sliced_gain.get("f0", 0.0)
    f1_gain = expected_sliced_gain.get("f1", 0.0)
    assert isinstance(f0_gain, float)
    assert isinstance(f1_gain, float)
    assert imp.gain[0] == pytest.approx(f0_gain)
    assert imp.gain[1] == pytest.approx(f1_gain)
    assert imp.gain[0] > imp.gain[1]



def test_generate_evaluation_plots_creates_all_four_nonempty_pngs_in_tmp_path(
    tmp_path: Path,
) -> None:
    """generate_evaluation_plots writes all 4 non-empty PNG figures to the configured figures_dir."""
    config = deepcopy(load_config(CONFIG_PATH))
    figures_dir = tmp_path / "figures"
    config["modeling"]["paths"]["figures_dir"] = str(figures_dir)
    config["modeling"]["evaluation"]["top_n_features"] = 3
    config["modeling"]["evaluation"]["figure_dpi"] = 100

    assert resolve_figures_dir(config) == figures_dir

    y_test = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int64)
    logreg_probs = np.array([0.1, 0.2, 0.3, 0.55, 0.4, 0.45, 0.7, 0.8, 0.85, 0.9], dtype=np.float64)
    xgb_probs = np.array([0.05, 0.1, 0.15, 0.3, 0.25, 0.65, 0.8, 0.88, 0.92, 0.97], dtype=np.float64)

    logreg_metrics = compute_window_metrics(y_test, logreg_probs, threshold=0.5)
    xgb_metrics = compute_window_metrics(y_test, xgb_probs, threshold=0.5)

    val_ahi = RecordingAHIEvaluation(
        ahi_factor=0.9,
        rows=[
            RecordingAHIRow("ucddb006", 700, 5.8, 180, 175, 31.3, 27.1, 2, 1),
            RecordingAHIRow("ucddb009", 720, 6.0, 75, 80, 12.4, 12.0, 0, 0),
        ],
        ahi_mae=2.3,
        ahi_rmse=2.98,
        ahi_pearson_r=1.0,
        severity_accuracy=0.5,
    )
    test_ahi = RecordingAHIEvaluation(
        ahi_factor=0.9,
        rows=[
            RecordingAHIRow("ucddb017", 686, 5.7, 73, 70, 11.9, 11.0, 0, 0),
            RecordingAHIRow("ucddb023", 579, 4.8, 205, 195, 39.6, 36.4, 2, 2),
        ],
        ahi_mae=2.05,
        ahi_rmse=2.35,
        ahi_pearson_r=1.0,
        severity_accuracy=1.0,
    )

    importance = FeatureImportanceResult(
        feature_names=["spo2_drop", "flow_rms", "hr_mean", "noise_feat"],
        gain=np.array([15.2, 8.4, 3.1, 0.5], dtype=np.float64),
        permutation_mean=np.array([0.22, 0.11, 0.04, 0.0], dtype=np.float64),
        permutation_std=np.array([0.03, 0.02, 0.01, 0.005], dtype=np.float64),
    )

    output_paths = generate_evaluation_plots(
        y_test=y_test,
        logreg_plot_data=ModelPlotData(name="Logistic Regression", y_prob=logreg_probs, metrics=logreg_metrics),
        xgb_plot_data=ModelPlotData(name="XGBoost", y_prob=xgb_probs, metrics=xgb_metrics),
        ahi_eval_by_split={"val": val_ahi, "test": test_ahi},
        feature_importance=importance,
        config=config,
    )

    expected_filenames = {
        "pr_roc_curves": "pr_roc_curves.png",
        "confusion_matrices": "confusion_matrices.png",
        "ahi_predicted_vs_true": "ahi_predicted_vs_true.png",
        "feature_importance": "feature_importance.png",
    }
    assert set(output_paths.keys()) == set(expected_filenames.keys())
    png_signature = b"\x89PNG\r\n\x1a\n"
    for key, filename in expected_filenames.items():
        fig_path = output_paths[key]
        assert fig_path == figures_dir / filename
        assert fig_path.is_file()
        content = fig_path.read_bytes()
        assert len(content) > 1000
        assert content.startswith(png_signature)

"""Integration tests for the end-to-end training & evaluation runner (`scripts/train_eval.py`)."""

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest
import yaml  # type: ignore[import-untyped]

from scripts.train_eval import parse_args, run_train_eval
from src.modeling.baseline import load_logistic_baseline, resolve_baseline_model_path
from src.modeling.xgb_trainer import (
    load_xgb_model,
    load_xgb_trials,
    resolve_xgb_model_path,
    resolve_xgb_trials_path,
)
from src.pipeline.data_split import assign_ahi_severity_tier
from src.pipeline.loader import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.yaml"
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


@dataclass(frozen=True)
class _SyntheticRecordingSpec:
    """Specification for generating one synthetic Recording split frame."""

    split_name: str
    recording_id: str
    n_windows: int
    n_apnea_windows: int
    true_ahi: float


def _write_synthetic_modeling_workspace(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    """Create synthetic train/val/test Parquets, splits.json, and config YAML in ``tmp_path``."""
    base_cfg = deepcopy(load_config(CONFIG_PATH))
    window_sec = float(base_cfg["windowing"]["window_sec"])
    n_features = 8
    feature_names = [f"feat_{idx}" for idx in range(n_features)]
    rng = np.random.default_rng(1234)

    # Train ratios:
    # - ucddb002: 60 win (0.5h), 10 pos (rate 20/h), ahi=16.0 -> k_i = 0.8
    # - ucddb003: 60 win (0.5h), 20 pos (rate 40/h), ahi=36.0 -> k_i = 0.9
    # - ucddb005: 60 win (0.5h), 5 pos  (rate 10/h), ahi=10.0 -> k_i = 1.0
    # -> exact train AHI factor k = mean(0.8, 0.9, 1.0) = 0.9
    rec_specs: list[_SyntheticRecordingSpec] = [
        _SyntheticRecordingSpec("train", "ucddb002", 60, 10, 16.0),
        _SyntheticRecordingSpec("train", "ucddb003", 60, 20, 36.0),
        _SyntheticRecordingSpec("train", "ucddb005", 60, 5, 10.0),
        _SyntheticRecordingSpec("val", "ucddb006", 60, 18, 32.0),
        _SyntheticRecordingSpec("val", "ucddb009", 60, 6, 10.0),
        _SyntheticRecordingSpec("test", "ucddb017", 60, 8, 12.0),
        _SyntheticRecordingSpec("test", "ucddb018", 60, 22, 38.0),
    ]

    processed_dir = tmp_path / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir = tmp_path / "outputs"

    splits_map: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    recordings_manifest: dict[str, dict[str, Any]] = {}
    frames_by_split: dict[str, list[pd.DataFrame]] = {"train": [], "val": [], "test": []}

    for spec in rec_specs:
        splits_map[spec.split_name].append(spec.recording_id)
        labels = np.array(
            [1] * spec.n_apnea_windows + [0] * (spec.n_windows - spec.n_apnea_windows),
            dtype=np.int8,
        )
        rng.shuffle(labels)

        X = rng.normal(loc=0.0, scale=1.0, size=(spec.n_windows, n_features)).astype(np.float32)
        pos_mask = labels == 1
        X[pos_mask, 0] += 1.6
        X[pos_mask, 1] -= 1.2

        data: dict[str, Any] = {
            "recording_id": [spec.recording_id] * spec.n_windows,
            "window_idx": np.arange(spec.n_windows, dtype=np.int64),
            "start_sec": np.arange(spec.n_windows, dtype=np.float64) * window_sec,
            "end_sec": np.arange(1, spec.n_windows + 1, dtype=np.float64) * window_sec,
            "sleep_stage": np.full(spec.n_windows, 2, dtype=np.int8),
            "is_wake": np.zeros(spec.n_windows, dtype=np.bool_),
            "overlap_sec": np.where(pos_mask, 12.0, 0.0),
            "label": labels,
        }
        for col_idx, col_name in enumerate(feature_names):
            data[col_name] = X[:, col_idx]
        frames_by_split[spec.split_name].append(pd.DataFrame(data))

        recordings_manifest[spec.recording_id] = {
            "split": spec.split_name,
            "ahi": float(spec.true_ahi),
            "severity_tier": assign_ahi_severity_tier(spec.true_ahi, base_cfg),
            "n_windows_total": spec.n_windows,
            "n_windows_kept": spec.n_windows,
            "n_apnea_windows_total": spec.n_apnea_windows,
            "n_apnea_windows_kept": spec.n_apnea_windows,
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

    cfg = deepcopy(base_cfg)
    cfg["paths"]["processed_dir"] = str(processed_dir)
    cfg["paths"]["splits_path"] = str(splits_path)
    cfg["modeling"]["paths"] = {
        "model_dir": str(outputs_dir / "models"),
        "figures_dir": str(outputs_dir / "figures"),
        "report_path": str(outputs_dir / "eval_report.json"),
        "trials_path": str(outputs_dir / "xgb_trials.json"),
        "logreg_model_filename": "logreg_baseline.joblib",
        "xgb_model_filename": "xgb_best.json",
    }
    cfg["modeling"]["dataset"]["expected_feature_count"] = n_features
    cfg["modeling"]["xgboost"]["n_trials"] = 3
    cfg["modeling"]["xgboost"]["early_stopping_rounds"] = 5
    cfg["modeling"]["xgboost"]["n_estimators_max"] = 30
    cfg["modeling"]["xgboost"]["n_jobs"] = 1
    cfg["modeling"]["xgboost"]["param_distributions"] = {
        "max_depth": [2, 3],
        "learning_rate": [0.1, 0.2],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "min_child_weight": [1, 3],
        "reg_alpha": [0.0, 0.5],
        "reg_lambda": [1.0, 2.0],
        "gamma": [0.0, 0.1],
        "scale_pos_weight": [1.0, 2.0],
    }
    cfg["modeling"]["evaluation"] = {
        "top_n_features": 5,
        "permutation_repeats": 2,
        "figure_dpi": 100,
    }

    cfg_path = tmp_path / "train_eval_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path, cfg


def test_parse_args_defaults_and_config_override() -> None:
    """CLI parser defaults --config to config.yaml and accepts custom paths."""
    default_args = parse_args([])
    assert Path(default_args.config) == Path("config.yaml")

    custom_args = parse_args(["--config", "custom/experiment.yaml"])
    assert Path(custom_args.config) == Path("custom/experiment.yaml")


def test_train_eval_cli_runs_end_to_end_and_writes_all_artifacts(tmp_path: Path) -> None:
    """Running scripts/train_eval.py via CLI exits 0, prints summary, and creates all outputs."""
    cfg_path, cfg = _write_synthetic_modeling_workspace(tmp_path)
    script_path = REPO_ROOT / "scripts" / "train_eval.py"

    proc = subprocess.run(
        [sys.executable, str(script_path), "--config", str(cfg_path)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"

    # Verify concise stdout summary includes both models and both val/test splits
    stdout_lower = proc.stdout.lower()
    assert "logistic" in stdout_lower
    assert "xgboost" in stdout_lower
    assert "val" in stdout_lower
    assert "test" in stdout_lower

    # 1. Verify persisted model artifacts load cleanly
    logreg_path = resolve_baseline_model_path(cfg)
    xgb_path = resolve_xgb_model_path(cfg)
    xgb_meta_path = xgb_path.with_name(f"{xgb_path.stem}.metadata.json")
    assert logreg_path.is_file()
    assert xgb_path.is_file()
    assert xgb_meta_path.is_file()

    logreg_artifact = load_logistic_baseline(logreg_path)
    xgb_artifact = load_xgb_model(xgb_path)
    assert 0.0 < logreg_artifact.calibrated_threshold < 1.0
    assert 0.0 < xgb_artifact.calibrated_threshold < 1.0

    # 2. Verify XGBoost trials JSON
    trials_path = resolve_xgb_trials_path(cfg)
    assert trials_path.is_file()
    trials_payload = load_xgb_trials(trials_path)
    assert trials_payload["n_trials"] == 3
    assert len(trials_payload["trials"]) == 3

    # 3. Verify eval_report.json contents
    report_path = Path(cfg["modeling"]["paths"]["report_path"])
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["seed"] == int(cfg["seed"])
    assert report["ahi_factor"] == pytest.approx(0.9)
    assert report["calibrated_thresholds"]["logistic_regression"] == pytest.approx(
        logreg_artifact.calibrated_threshold
    )
    assert report["calibrated_thresholds"]["xgboost"] == pytest.approx(
        xgb_artifact.calibrated_threshold
    )

    for model_key in ("logistic_regression", "xgboost"):
        for split_name in ("val", "test"):
            metrics_dict = report["window_metrics"][model_key][split_name]
            assert _WINDOW_METRIC_KEYS.issubset(metrics_dict.keys())
            assert 0.0 <= metrics_dict["pr_auc"] <= 1.0
            assert 0.0 <= metrics_dict["roc_auc"] <= 1.0

    test_ahi = report["recording_ahi"]["xgboost"]["test"]
    assert test_ahi["ahi_factor"] == pytest.approx(0.9)
    assert test_ahi["n_recordings"] == 2
    assert [row["recording_id"] for row in test_ahi["recordings"]] == ["ucddb017", "ucddb018"]
    assert test_ahi["ahi_mae"] >= 0.0
    assert test_ahi["ahi_rmse"] >= 0.0
    assert 0.0 <= test_ahi["severity_accuracy"] <= 1.0

    top_n = int(cfg["modeling"]["evaluation"]["top_n_features"])
    assert len(report["feature_importance"]["top_gain"]) == top_n
    assert len(report["feature_importance"]["top_permutation"]) == top_n

    # 4. Verify all 4 non-empty PNG figures exist
    figures_dir = Path(cfg["modeling"]["paths"]["figures_dir"])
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

    # 5. Verify deterministic re-run produces identical report
    repeat_report = run_train_eval(cfg_path)
    assert repeat_report == report

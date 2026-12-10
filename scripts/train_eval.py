"""End-to-end training and clinical evaluation CLI runner for UCDDB sleep apnea detection."""

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import random
import sys
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.modeling.baseline import (  # noqa: E402
    LogisticBaselineArtifact,
    calibrate_f1_threshold,
    resolve_baseline_model_path,
    save_logistic_baseline,
    train_logistic_baseline,
)
from src.modeling.dataset import (  # noqa: E402
    SplitData,
    load_modeling_splits,
    load_splits_manifest,
)
from src.modeling.evaluate import (  # noqa: E402
    ModelPlotData,
    RecordingAHIEvaluation,
    WindowMetrics,
    compute_feature_importance,
    compute_window_metrics,
    evaluate_recording_ahi,
    fit_ahi_calibration_factor,
    generate_evaluation_plots,
)
from src.modeling.xgb_trainer import (  # noqa: E402
    XGBTrainingResult,
    resolve_xgb_model_path,
    resolve_xgb_trials_path,
    save_xgb_model,
    save_xgb_trials,
    tune_xgboost,
)
from src.pipeline.loader import load_config  # noqa: E402


class _BinaryProbClassifier(Protocol):
    """Minimal protocol for classifiers exposing binary ``predict_proba``."""

    def predict_proba(self, X: npt.NDArray[np.float32]) -> npt.NDArray[Any]:
        """Return class probability matrix of shape ``(n_windows, 2)``."""


@dataclass(frozen=True)
class _ModelSplitEvaluation:
    """Bundled Window metrics, Recording AHI evaluations, and probabilities across splits."""

    window_metrics: dict[str, WindowMetrics]
    recording_ahi: dict[str, RecordingAHIEvaluation]
    probs_by_split: dict[str, npt.NDArray[np.float64]]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the UCDDB training and evaluation runner.

    Args:
        argv: Optional list of CLI argument strings. Defaults to ``sys.argv[1:]``
            when ``None``.

    Returns:
        Parsed ``argparse.Namespace`` with ``config`` (str).
    """
    parser = argparse.ArgumentParser(
        description="Train and evaluate Logistic Regression and XGBoost sleep apnea models."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to the YAML pipeline configuration file (default: config.yaml).",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def _set_random_seeds(seed: int) -> None:
    """Set deterministic random seeds for ``random`` and ``numpy``."""
    random.seed(seed)
    np.random.seed(seed)


def _resolve_report_path(config: Mapping[str, Any]) -> Path:
    """Resolve the output path for ``eval_report.json`` from ``config``."""
    paths_cfg: Mapping[str, Any] = config["modeling"]["paths"]
    return Path(str(paths_cfg["report_path"]))


def _calibration_grid_steps(config: Mapping[str, Any]) -> int:
    """Validate calibration settings from ``config`` and return grid steps."""
    cal_cfg: Mapping[str, Any] = config["modeling"]["calibration"]
    objective = str(cal_cfg["objective"])
    if objective != "f1":
        raise ValueError(f"Unsupported calibration objective {objective!r}; expected 'f1'.")
    return int(cal_cfg["threshold_grid_steps"])


def _predict_positive_probs(
    model: _BinaryProbClassifier,
    features: npt.NDArray[np.float32],
) -> npt.NDArray[np.float64]:
    """Extract positive-class probability predictions as a 1D ``float64`` array."""
    return np.asarray(model.predict_proba(features)[:, 1], dtype=np.float64)


def _train_and_save_baseline(
    train_data: SplitData,
    val_data: SplitData,
    config: Mapping[str, Any],
) -> LogisticBaselineArtifact:
    """Train Logistic Regression on ``train``, calibrate F1 threshold on ``val``, and persist."""
    model = train_logistic_baseline(train_data, config)
    val_probs = _predict_positive_probs(model, val_data.X)
    threshold, val_f1 = calibrate_f1_threshold(
        val_data.y,
        val_probs,
        grid_steps=_calibration_grid_steps(config),
    )
    artifact = LogisticBaselineArtifact(
        model=model,
        calibrated_threshold=threshold,
        val_f1=val_f1,
        feature_names=list(train_data.feature_names),
        seed=int(config["seed"]),
        hyperparameters=dict(config["modeling"]["logistic_regression"]),
    )
    save_logistic_baseline(artifact, resolve_baseline_model_path(config))
    return artifact


def _tune_and_save_xgboost(
    train_data: SplitData,
    val_data: SplitData,
    config: Mapping[str, Any],
) -> XGBTrainingResult:
    """Run XGBoost tuning on ``train``/``val`` and persist best model and trial history."""
    result = tune_xgboost(train_data, val_data, config)
    artifact = result.to_artifact(
        feature_names=train_data.feature_names,
        seed=int(config["seed"]),
    )
    save_xgb_model(artifact, resolve_xgb_model_path(config))
    save_xgb_trials(result, resolve_xgb_trials_path(config))
    return result


def _evaluate_model_splits(
    model: _BinaryProbClassifier,
    threshold: float,
    eval_splits: Mapping[str, SplitData],
    splits_manifest: Mapping[str, Any],
    ahi_factor: float,
    config: Mapping[str, Any],
) -> _ModelSplitEvaluation:
    """Compute Window metrics, Recording AHI evaluations, and probabilities per split."""
    window_metrics: dict[str, WindowMetrics] = {}
    recording_ahi: dict[str, RecordingAHIEvaluation] = {}
    probs_by_split: dict[str, npt.NDArray[np.float64]] = {}

    for split_name, split_data in eval_splits.items():
        probs = _predict_positive_probs(model, split_data.X)
        preds = (probs >= threshold).astype(np.int64)
        probs_by_split[split_name] = probs
        window_metrics[split_name] = compute_window_metrics(
            split_data.y,
            probs,
            threshold=threshold,
        )
        recording_ahi[split_name] = evaluate_recording_ahi(
            split_data=split_data,
            y_pred=preds,
            splits_manifest=splits_manifest,
            ahi_factor=ahi_factor,
            config=config,
        )

    return _ModelSplitEvaluation(
        window_metrics=window_metrics,
        recording_ahi=recording_ahi,
        probs_by_split=probs_by_split,
    )


def run_train_eval(config_path: str | Path) -> dict[str, Any]:
    """Execute the end-to-end modeling workflow and write all artifacts and plots.

    Loads ``config_path``, seeds ``random`` and ``numpy``, loads scaled Parquet splits
    and ``splits.json``, trains and calibrates the ``LogisticRegression`` baseline on
    ``train``/``val``, runs seeded XGBoost random search and threshold calibration on
    ``train``/``val``, fits the AHI boundary conversion factor ``k`` strictly on ``train``
    Recordings, evaluates both models on ``val`` and untouched ``test``, extracts XGBoost
    gain + permutation feature importance, generates 4 diagnostic PNG plots, and writes
    ``eval_report.json``.

    Args:
        config_path: Path to the YAML pipeline configuration file.

    Returns:
        Evaluation report dictionary persisted to ``modeling.paths.report_path``.
    """
    config = load_config(config_path)
    seed = int(config["seed"])
    _set_random_seeds(seed)

    splits = load_modeling_splits(config)
    splits_manifest = load_splits_manifest(config)
    train_data = splits["train"]
    val_data = splits["val"]
    test_data = splits["test"]

    logreg_artifact = _train_and_save_baseline(train_data, val_data, config)
    xgb_result = _tune_and_save_xgboost(train_data, val_data, config)

    window_sec = float(config["windowing"]["window_sec"])
    ahi_factor = fit_ahi_calibration_factor(splits_manifest, window_sec=window_sec)

    eval_splits: dict[str, SplitData] = {"val": val_data, "test": test_data}
    eval_models: tuple[tuple[str, _BinaryProbClassifier, float], ...] = (
        ("logistic_regression", logreg_artifact.model, logreg_artifact.calibrated_threshold),
        ("xgboost", xgb_result.best_model, xgb_result.calibrated_threshold),
    )
    evals_by_model: dict[str, _ModelSplitEvaluation] = {
        model_key: _evaluate_model_splits(
            model=model,
            threshold=threshold,
            eval_splits=eval_splits,
            splits_manifest=splits_manifest,
            ahi_factor=ahi_factor,
            config=config,
        )
        for model_key, model, threshold in eval_models
    }

    feature_importance = compute_feature_importance(xgb_result.best_model, test_data, config)
    logreg_eval = evals_by_model["logistic_regression"]
    xgb_eval = evals_by_model["xgboost"]
    generate_evaluation_plots(
        y_test=test_data.y,
        logreg_plot_data=ModelPlotData(
            name="Logistic Regression",
            y_prob=logreg_eval.probs_by_split["test"],
            metrics=logreg_eval.window_metrics["test"],
        ),
        xgb_plot_data=ModelPlotData(
            name="XGBoost",
            y_prob=xgb_eval.probs_by_split["test"],
            metrics=xgb_eval.window_metrics["test"],
        ),
        ahi_eval_by_split={
            "val": xgb_eval.recording_ahi["val"],
            "test": xgb_eval.recording_ahi["test"],
        },
        feature_importance=feature_importance,
        config=config,
    )

    top_n_features = int(config["modeling"]["evaluation"]["top_n_features"])
    report: dict[str, Any] = {
        "seed": seed,
        "ahi_factor": float(ahi_factor),
        "calibrated_thresholds": {
            "logistic_regression": float(logreg_artifact.calibrated_threshold),
            "xgboost": float(xgb_result.calibrated_threshold),
        },
        "xgb_best": {
            "best_iteration": int(xgb_result.best_iteration),
            "best_val_pr_auc": float(xgb_result.best_val_pr_auc),
            "best_params": dict(xgb_result.best_params),
        },
        "window_metrics": {
            model_key: {
                split_name: metrics.to_dict()
                for split_name, metrics in model_eval.window_metrics.items()
            }
            for model_key, model_eval in evals_by_model.items()
        },
        "recording_ahi": {
            model_key: {
                split_name: ev.to_dict()
                for split_name, ev in model_eval.recording_ahi.items()
            }
            for model_key, model_eval in evals_by_model.items()
        },
        "feature_importance": {
            "eval_split": "test",
            **feature_importance.to_dict(top_n=top_n_features),
        },
    }

    report_path = _resolve_report_path(config)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def format_metrics_summary(report: Mapping[str, Any]) -> str:
    """Format a concise console summary of ``val`` and ``test`` metrics for both models.

    Args:
        report: Completed evaluation report dictionary returned by ``run_train_eval``.

    Returns:
        Multi-line human-readable metrics summary string.
    """
    lines = [
        f"Seed: {report['seed']} | Train AHI factor k: {float(report['ahi_factor']):.4f}",
    ]
    model_labels = (
        ("logistic_regression", "Logistic Regression"),
        ("xgboost", "XGBoost"),
    )
    for model_key, model_label in model_labels:
        thresh = float(report["calibrated_thresholds"][model_key])
        lines.append(f"[{model_label}] calibrated_threshold={thresh:.3f}")
        for split_name in ("val", "test"):
            win = report["window_metrics"][model_key][split_name]
            ahi = report["recording_ahi"][model_key][split_name]
            lines.append(
                f"  {split_name:<4} | PR-AUC={float(win['pr_auc']):.4f} "
                f"ROC-AUC={float(win['roc_auc']):.4f} F1={float(win['f1']):.4f} "
                f"Prec={float(win['precision']):.4f} Rec={float(win['recall']):.4f} | "
                f"AHI MAE={float(ahi['ahi_mae']):.2f} r={float(ahi['ahi_pearson_r']):.3f} "
                f"SevAcc={float(ahi['severity_accuracy']):.1%}"
            )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``scripts/train_eval.py``.

    Args:
        argv: Optional list of CLI argument strings.

    Returns:
        Process exit code (``0`` on success).
    """
    args = parse_args(argv)
    report = run_train_eval(config_path=args.config)
    print(format_metrics_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

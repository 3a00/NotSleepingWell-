"""End-to-end XGBoost v2 training, smoothing calibration, and v1-vs-v2 evaluation CLI."""

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import numpy.typing as npt

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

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
    compute_per_recording_breakdown,
    compute_window_metrics,
    evaluate_recording_ahi,
    fit_ahi_calibration_factor,
    generate_evaluation_plots,
)
from src.modeling.temporal_features import (  # noqa: E402
    build_v2_feature_splits,
    select_features_on_train,
)
from src.modeling.xgb_v2 import (  # noqa: E402
    XGBV2TrainingResult,
    resolve_xgb_v2_model_path,
    resolve_xgb_v2_trials_path,
    save_xgb_v2_model,
    save_xgb_v2_trials,
    smooth_recording_probabilities,
    tune_xgboost_v2,
)
from src.pipeline.loader import load_config  # noqa: E402

_WINDOW_COMPARE_KEYS: tuple[str, ...] = ("pr_auc", "roc_auc", "f1", "precision", "recall")
_AHI_COMPARE_KEYS: tuple[str, ...] = ("ahi_mae", "ahi_rmse", "ahi_pearson_r", "severity_accuracy")


@dataclass(frozen=True)
class _V2ModeSplitEvaluation:
    """Window metrics, Recording AHI evaluations, and probabilities for raw/smoothed modes."""

    window_metrics: dict[str, WindowMetrics]
    recording_ahi: dict[str, RecordingAHIEvaluation]
    probs_by_split: dict[str, npt.NDArray[np.float64]]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the XGBoost v2 training and evaluation runner.

    Args:
        argv: Optional sequence of CLI arguments. Defaults to ``sys.argv[1:]`` when ``None``.

    Returns:
        Parsed ``argparse.Namespace`` containing ``config`` (str).
    """
    parser = argparse.ArgumentParser(
        description="Train and evaluate single-model regularized XGBoost v2 with smoothing."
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


def _resolve_v2_report_path(config: Mapping[str, Any]) -> Path:
    """Resolve the v2 evaluation report JSON output path from config."""
    return Path(str(config["modeling_v2"]["paths"]["report_path"]))


def _resolve_v2_figures_dir(config: Mapping[str, Any]) -> Path:
    """Resolve the v2 evaluation plots output directory from config."""
    return Path(str(config["modeling_v2"]["paths"]["figures_dir"]))


def _resolve_v1_report_path(config: Mapping[str, Any]) -> Path:
    """Resolve the baseline v1 evaluation report path from config."""
    return Path(str(config["modeling_v2"]["paths"]["v1_report_path"]))


def _evaluate_v2_splits(
    result: XGBV2TrainingResult,
    eval_splits: Mapping[str, SplitData],
    splits_manifest: Mapping[str, Any],
    ahi_factor: float,
    config: Mapping[str, Any],
) -> dict[str, _V2ModeSplitEvaluation]:
    """Evaluate both raw and smoothed v2 probabilities across ``val`` and ``test``."""
    raw_probs_by_split: dict[str, npt.NDArray[np.float64]] = {}
    smoothed_probs_by_split: dict[str, npt.NDArray[np.float64]] = {}

    for split_name, split_data in eval_splits.items():
        raw_probs = np.asarray(result.best_model.predict_proba(split_data.X)[:, 1], dtype=np.float64)
        smoothed_probs = smooth_recording_probabilities(
            probs=raw_probs,
            recording_ids=split_data.recording_ids,
            window_idxs=split_data.metadata["window_idx"].to_numpy(),
            kernel=result.smoothing_kernel,
        )
        raw_probs_by_split[split_name] = raw_probs
        smoothed_probs_by_split[split_name] = smoothed_probs

    mode_specs = (
        ("raw", raw_probs_by_split, result.raw_calibrated_threshold),
        ("smoothed", smoothed_probs_by_split, result.calibrated_threshold),
    )
    evaluations: dict[str, _V2ModeSplitEvaluation] = {}
    for mode_name, split_probs_map, threshold in mode_specs:
        win_metrics: dict[str, WindowMetrics] = {}
        rec_ahi: dict[str, RecordingAHIEvaluation] = {}
        for split_name, split_data in eval_splits.items():
            probs = split_probs_map[split_name]
            preds = (probs >= threshold).astype(np.int64)
            win_metrics[split_name] = compute_window_metrics(
                split_data.y,
                probs,
                threshold=threshold,
            )
            rec_ahi[split_name] = evaluate_recording_ahi(
                split_data=split_data,
                y_pred=preds,
                splits_manifest=splits_manifest,
                ahi_factor=ahi_factor,
                config=config,
            )
        evaluations[mode_name] = _V2ModeSplitEvaluation(
            window_metrics=win_metrics,
            recording_ahi=rec_ahi,
            probs_by_split=split_probs_map,
        )
    return evaluations


def _metric_subset(source: Mapping[str, Any], keys: Sequence[str]) -> dict[str, float]:
    """Extract a float subset of metrics from a report dictionary."""
    return {key: float(source[key]) for key in keys if key in source}


def _metric_deltas(
    v2_metrics: Mapping[str, float],
    v1_metrics: Mapping[str, float],
) -> dict[str, float]:
    """Compute ``v2 - v1`` metric deltas over shared keys."""
    return {
        key: float(v2_metrics[key] - v1_metrics[key])
        for key in v2_metrics
        if key in v1_metrics
    }


def _compare_metric_section(
    v1_source: Mapping[str, Any],
    v2_raw_source: Mapping[str, Any],
    v2_smooth_source: Mapping[str, Any],
    keys: Sequence[str],
) -> dict[str, dict[str, float]]:
    """Build v1 vs. v2 raw/smoothed values and delta dictionaries for one metric section."""
    v1_vals = _metric_subset(v1_source, keys)
    v2_raw_vals = _metric_subset(v2_raw_source, keys)
    v2_smooth_vals = _metric_subset(v2_smooth_source, keys)
    return {
        "v1_xgboost": v1_vals,
        "v2_raw": v2_raw_vals,
        "v2_smoothed": v2_smooth_vals,
        "delta_v2_raw_vs_v1": _metric_deltas(v2_raw_vals, v1_vals),
        "delta_v2_smoothed_vs_v1": _metric_deltas(v2_smooth_vals, v1_vals),
    }


def _build_v1_vs_v2_comparison(
    v1_report_path: Path,
    evals_by_mode: Mapping[str, _V2ModeSplitEvaluation],
) -> dict[str, Any]:
    """Compare v2 raw/smoothed results against v1 ``eval_report.json`` if available."""
    if not v1_report_path.is_file():
        return {
            "v1_report_found": False,
            "v1_report_path": str(v1_report_path),
        }

    loaded = json.loads(v1_report_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        return {
            "v1_report_found": False,
            "v1_report_path": str(v1_report_path),
        }

    v1_win_xgb = loaded.get("window_metrics", {}).get("xgboost", {})
    v1_ahi_xgb = loaded.get("recording_ahi", {}).get("xgboost", {})
    if not v1_win_xgb or not v1_ahi_xgb:
        return {
            "v1_report_found": False,
            "v1_report_path": str(v1_report_path),
        }

    comparison: dict[str, Any] = {
        "v1_report_found": True,
        "v1_report_path": str(v1_report_path),
    }
    for split_name in ("val", "test"):
        comparison[split_name] = {
            "window_metrics": _compare_metric_section(
                v1_source=v1_win_xgb.get(split_name, {}),
                v2_raw_source=evals_by_mode["raw"].window_metrics[split_name].to_dict(),
                v2_smooth_source=evals_by_mode["smoothed"].window_metrics[split_name].to_dict(),
                keys=_WINDOW_COMPARE_KEYS,
            ),
            "recording_ahi": _compare_metric_section(
                v1_source=v1_ahi_xgb.get(split_name, {}),
                v2_raw_source=evals_by_mode["raw"].recording_ahi[split_name].to_dict(),
                v2_smooth_source=evals_by_mode["smoothed"].recording_ahi[split_name].to_dict(),
                keys=_AHI_COMPARE_KEYS,
            ),
        }
    return comparison


def run_train_xgb_v2(config_path: str | Path) -> dict[str, Any]:
    """Execute the end-to-end XGBoost v2 modeling, smoothing, and evaluation pipeline.

    Loads ``config_path``, seeds ``random`` and ``numpy``, loads Modeling splits and
    builds v2 within-Recording normalized + temporal context features, tunes a single
    regularized ``XGBClassifier`` strictly on ``train``/``val`` with optional Recording-balanced
    weights and train-only pruning, jointly calibrates ``(smoothing_kernel, threshold)`` on
    ``val``, fits the AHI factor ``k`` strictly on ``train``, evaluates raw and smoothed
    predictions on ``val`` and untouched ``test``, generates 4 diagnostic PNG plots in
    ``modeling_v2.paths.figures_dir``, and persists ``eval_report_v2.json``.

    Args:
        config_path: Path to the YAML pipeline configuration file.

    Returns:
        Completed evaluation report dictionary persisted to ``modeling_v2.paths.report_path``.
    """
    config = load_config(config_path)
    seed = int(config["seed"])
    _set_random_seeds(seed)

    raw_splits = load_modeling_splits(config)
    splits_manifest = load_splits_manifest(config)
    v2_splits = build_v2_feature_splits(raw_splits, config)

    result = tune_xgboost_v2(v2_splits["train"], v2_splits["val"], config)
    artifact = result.to_artifact(seed=seed)
    save_xgb_v2_model(artifact, resolve_xgb_v2_model_path(config))
    save_xgb_v2_trials(result, resolve_xgb_v2_trials_path(config))

    _, selected_val, selected_test = select_features_on_train(
        v2_splits["train"],
        v2_splits["val"],
        v2_splits["test"],
        result.selected_feature_names,
    )

    window_sec = float(config["windowing"]["window_sec"])
    ahi_factor = fit_ahi_calibration_factor(splits_manifest, window_sec=window_sec)

    evals_by_mode = _evaluate_v2_splits(
        result=result,
        eval_splits={"val": selected_val, "test": selected_test},
        splits_manifest=splits_manifest,
        ahi_factor=ahi_factor,
        config=config,
    )
    raw_eval = evals_by_mode["raw"]
    smoothed_eval = evals_by_mode["smoothed"]

    per_recording_test = compute_per_recording_breakdown(
        split_data=selected_test,
        probs_by_mode={
            "raw": raw_eval.probs_by_split["test"],
            "smoothed": smoothed_eval.probs_by_split["test"],
        },
        thresholds_by_mode={
            "raw": result.raw_calibrated_threshold,
            "smoothed": result.calibrated_threshold,
        },
        ahi_by_mode={
            "raw": raw_eval.recording_ahi["test"],
            "smoothed": smoothed_eval.recording_ahi["test"],
        },
        primary_mode="smoothed",
    )

    feature_importance = compute_feature_importance(result.best_model, selected_test, config)
    generate_evaluation_plots(
        y_test=selected_test.y,
        logreg_plot_data=ModelPlotData(
            name="XGBoost v2 (Raw)",
            y_prob=raw_eval.probs_by_split["test"],
            metrics=raw_eval.window_metrics["test"],
        ),
        xgb_plot_data=ModelPlotData(
            name="XGBoost v2 (Smoothed)",
            y_prob=smoothed_eval.probs_by_split["test"],
            metrics=smoothed_eval.window_metrics["test"],
        ),
        ahi_eval_by_split={
            "val": smoothed_eval.recording_ahi["val"],
            "test": smoothed_eval.recording_ahi["test"],
        },
        feature_importance=feature_importance,
        config=config,
        figures_dir=_resolve_v2_figures_dir(config),
    )

    top_n_features = int(config["modeling"]["evaluation"]["top_n_features"])
    v1_comparison = _build_v1_vs_v2_comparison(
        _resolve_v1_report_path(config),
        evals_by_mode,
    )

    report: dict[str, Any] = {
        "seed": seed,
        "ahi_factor": float(ahi_factor),
        "n_input_features": int(result.n_input_features),
        "n_selected_features": len(result.selected_feature_names),
        "selected_feature_names": list(result.selected_feature_names),
        "recording_balanced_weights": bool(result.recording_balanced_weights),
        "pruning_enabled": bool(result.pruning_enabled),
        "smoothing_kernel": [float(w) for w in result.smoothing_kernel],
        "calibrated_thresholds": {
            "raw": float(result.raw_calibrated_threshold),
            "smoothed": float(result.calibrated_threshold),
        },
        "xgb_best": {
            "best_iteration": int(result.best_iteration),
            "best_val_pr_auc": float(result.best_val_pr_auc),
            "smoothed_val_f1": float(result.smoothed_val_f1),
            "best_params": dict(result.best_params),
        },
        "window_metrics": {
            mode_name: {
                split_name: metrics.to_dict()
                for split_name, metrics in mode_eval.window_metrics.items()
            }
            for mode_name, mode_eval in evals_by_mode.items()
        },
        "recording_ahi": {
            mode_name: {
                split_name: ev.to_dict()
                for split_name, ev in mode_eval.recording_ahi.items()
            }
            for mode_name, mode_eval in evals_by_mode.items()
        },
        "per_recording_test": per_recording_test,
        "feature_importance": {
            "eval_split": "test",
            **feature_importance.to_dict(top_n=top_n_features),
        },
        "v1_vs_v2_comparison": v1_comparison,
    }

    report_path = _resolve_v2_report_path(config)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def format_v2_metrics_summary(report: Mapping[str, Any]) -> str:
    """Format a concise console summary of v2 raw/smoothed metrics and v1 deltas.

    Args:
        report: Completed v2 evaluation report dictionary from ``run_train_xgb_v2``.

    Returns:
        Multi-line human-readable metrics summary string.
    """
    lines = [
        f"Seed: {report['seed']} | Train AHI factor k: {float(report['ahi_factor']):.4f} | "
        f"Features: {report['n_selected_features']}/{report['n_input_features']}",
        f"Smoothing kernel: {report['smoothing_kernel']} | "
        f"Thresholds raw={float(report['calibrated_thresholds']['raw']):.3f}, "
        f"smoothed={float(report['calibrated_thresholds']['smoothed']):.3f}",
    ]
    for mode_name, label in (("raw", "XGBoost v2 (Raw)"), ("smoothed", "XGBoost v2 (Smoothed)")):
        lines.append(f"[{label}]")
        for split_name in ("val", "test"):
            win = report["window_metrics"][mode_name][split_name]
            ahi = report["recording_ahi"][mode_name][split_name]
            lines.append(
                f"  {split_name:<4} | PR-AUC={float(win['pr_auc']):.4f} "
                f"ROC-AUC={float(win['roc_auc']):.4f} F1={float(win['f1']):.4f} "
                f"Prec={float(win['precision']):.4f} Rec={float(win['recall']):.4f} | "
                f"AHI MAE={float(ahi['ahi_mae']):.2f} r={float(ahi['ahi_pearson_r']):.3f} "
                f"SevAcc={float(ahi['severity_accuracy']):.1%}"
            )
    comp = report.get("v1_vs_v2_comparison", {})
    if comp.get("v1_report_found"):
        test_delta = comp["test"]["window_metrics"]["delta_v2_smoothed_vs_v1"]
        test_ahi_delta = comp["test"]["recording_ahi"]["delta_v2_smoothed_vs_v1"]
        lines.append(
            f"[v1 -> v2 Smoothed Test Delta] "
            f"F1={float(test_delta['f1']):+.4f} "
            f"PR-AUC={float(test_delta['pr_auc']):+.4f} "
            f"ROC-AUC={float(test_delta['roc_auc']):+.4f} | "
            f"AHI MAE={float(test_ahi_delta['ahi_mae']):+.2f}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``scripts/train_xgb_v2.py``.

    Args:
        argv: Optional list of CLI argument strings.

    Returns:
        Process exit code (``0`` on success).
    """
    args = parse_args(argv)
    report = run_train_xgb_v2(config_path=args.config)
    print(format_v2_metrics_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

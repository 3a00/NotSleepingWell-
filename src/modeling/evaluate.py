"""Clinical Window-level metrics, train-calibrated AHI evaluation, feature importance, and plots."""

from collections.abc import Mapping
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import numpy.typing as npt
from scipy.stats import pearsonr  # type: ignore[import-untyped]
from sklearn.inspection import permutation_importance  # type: ignore[import-untyped]
from sklearn.metrics import (  # type: ignore[import-untyped]
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from xgboost import XGBClassifier

from src.modeling.dataset import SplitData
from src.pipeline.data_split import assign_ahi_severity_tier

_REQUIRED_CLASSES = 2
_SECONDS_PER_HOUR = 3600.0
_DEFAULT_AHI_FACTOR = 1.0
_MIN_CORR_RECORDINGS = 2
_SEVERITY_LABELS: dict[int, str] = {
    0: "Normal/Mild",
    1: "Moderate",
    2: "Severe",
}


def _as_binary_array(values: npt.ArrayLike, name: str) -> npt.NDArray[np.int64]:
    """Validate and convert a 1D binary array without silently truncating non-integer floats."""
    raw = np.asarray(values)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be a 1D array.")
    if raw.size == 0:
        raise ValueError(f"{name} must be non-empty.")

    if np.issubdtype(raw.dtype, np.bool_):
        return raw.astype(np.int64)
    if np.issubdtype(raw.dtype, np.integer):
        arr = raw.astype(np.int64)
    elif np.issubdtype(raw.dtype, np.floating):
        if not np.all(np.isfinite(raw)):
            raise ValueError(f"{name} contains non-finite (NaN/Inf) values.")
        if not np.all((raw == 0.0) | (raw == 1.0)):
            raise ValueError(f"{name} must contain only binary values {{0, 1}}.")
        return raw.astype(np.int64)
    else:
        raise ValueError(f"{name} must have numeric or boolean dtype, got {raw.dtype}.")

    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError(f"{name} must contain only binary values {{0, 1}}.")
    return arr


def _compute_sleep_hours(n_windows_kept: int, window_sec: float, context_label: str) -> float:
    """Validate kept Window count and convert to positive sleep duration in hours."""
    if n_windows_kept <= 0:
        raise ValueError(f"{context_label} has invalid n_windows_kept={n_windows_kept} <= 0.")
    return (float(n_windows_kept) * window_sec) / _SECONDS_PER_HOUR


@dataclass(frozen=True)
class WindowMetrics:
    """Window-level binary classification metrics at a calibrated probability threshold.

    Attributes:
        threshold: Probability threshold applied via ``y_prob >= threshold``.
        pr_auc: Precision-Recall AUC (average precision score).
        roc_auc: Receiver Operating Characteristic AUC.
        f1: Binary F1 score at ``threshold``.
        precision: Positive predictive value ``tp / (tp + fp)``.
        recall: Sensitivity / true positive rate ``tp / (tp + fn)``.
        specificity: True negative rate ``tn / (tn + fp)``.
        balanced_accuracy: Mean of ``recall`` and ``specificity``.
        tn: True negative Window count.
        fp: False positive Window count.
        fn: False negative Window count.
        tp: True positive Window count.
    """

    threshold: float
    pr_auc: float
    roc_auc: float
    f1: float
    precision: float
    recall: float
    specificity: float
    balanced_accuracy: float
    tn: int
    fp: int
    fn: int
    tp: int

    def to_dict(self) -> dict[str, float | int]:
        """Convert metrics into a JSON-serializable dictionary.

        Returns:
            Dictionary mapping metric names and confusion matrix counts to Python primitives.
        """
        return {
            "threshold": float(self.threshold),
            "pr_auc": float(self.pr_auc),
            "roc_auc": float(self.roc_auc),
            "f1": float(self.f1),
            "precision": float(self.precision),
            "recall": float(self.recall),
            "specificity": float(self.specificity),
            "balanced_accuracy": float(self.balanced_accuracy),
            "tn": int(self.tn),
            "fp": int(self.fp),
            "fn": int(self.fn),
            "tp": int(self.tp),
        }


def _safe_ratio(numerator: float, denominator: float) -> float:
    """Return ``numerator / denominator`` as a float, or ``0.0`` when denominator is non-positive."""
    return float(numerator / denominator) if denominator > 0.0 else 0.0


def _compute_threshold_counts_and_rates(
    y_true_arr: npt.NDArray[np.int64],
    y_prob_arr: npt.NDArray[np.float64],
    threshold_f: float,
) -> dict[str, float | int]:
    """Compute confusion-matrix counts and thresholded classification rates."""
    y_pred = (y_prob_arr >= threshold_f).astype(np.int64)
    tn_raw, fp_raw, fn_raw, tp_raw = confusion_matrix(
        y_true_arr,
        y_pred,
        labels=[0, 1],
    ).ravel()
    tn, fp, fn, tp = int(tn_raw), int(fp_raw), int(fn_raw), int(tp_raw)

    precision = _safe_ratio(float(tp), float(tp + fp))
    recall = _safe_ratio(float(tp), float(tp + fn))
    specificity = _safe_ratio(float(tn), float(tn + fp))
    f1 = _safe_ratio(float(2 * tp), float(2 * tp + fp + fn))
    balanced_accuracy = 0.5 * (recall + specificity)
    return {
        "threshold": threshold_f,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "balanced_accuracy": balanced_accuracy,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def _compute_single_recording_window_stats(
    y_true: npt.NDArray[np.int64],
    y_prob: npt.NDArray[np.float64],
    threshold: float,
) -> dict[str, Any]:
    """Compute Window metrics for one Recording, handling single-class edge cases."""
    if np.unique(y_true).size >= _REQUIRED_CLASSES:
        return dict(compute_window_metrics(y_true, y_prob, threshold=threshold).to_dict())
    stats = _compute_threshold_counts_and_rates(y_true, y_prob, float(threshold))
    return {"pr_auc": None, "roc_auc": None, **stats}


def compute_window_metrics(
    y_true: npt.ArrayLike,
    y_prob: npt.ArrayLike,
    threshold: float,
) -> WindowMetrics:
    """Compute thresholded and threshold-free Window-level classification metrics.

    Args:
        y_true: Ground-truth binary Apnea labels of shape ``(n_windows,)``.
        y_prob: Predicted positive-class probabilities of shape ``(n_windows,)``.
        threshold: Decision probability threshold in ``[0.0, 1.0]`` applied via
            ``y_prob >= threshold``.

    Returns:
        ``WindowMetrics`` containing PR-AUC, ROC-AUC, F1, precision, recall
        (sensitivity), specificity, balanced accuracy, and ``(tn, fp, fn, tp)``.

    Raises:
        ValueError: If ``threshold`` is outside ``[0.0, 1.0]`` or non-finite,
            arrays are empty/non-1D/mismatched, ``y_prob`` contains non-finite values,
            or ``y_true`` is not binary with both classes present.
    """
    threshold_f = float(threshold)
    if not math.isfinite(threshold_f) or threshold_f < 0.0 or threshold_f > 1.0:
        raise ValueError(f"threshold must be finite and in [0.0, 1.0], got {threshold}.")

    y_true_arr = _as_binary_array(y_true, "y_true")
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)

    if y_prob_arr.ndim != 1:
        raise ValueError("y_prob must be a 1D array.")
    if y_true_arr.shape != y_prob_arr.shape:
        raise ValueError(
            f"Shape mismatch: y_true has {y_true_arr.shape}, y_prob has {y_prob_arr.shape}."
        )
    if not np.all(np.isfinite(y_prob_arr)):
        raise ValueError("y_prob contains non-finite (NaN/Inf) values.")

    if np.unique(y_true_arr).size < _REQUIRED_CLASSES:
        raise ValueError("y_true must contain both negative (0) and positive (1) classes.")

    rates = _compute_threshold_counts_and_rates(y_true_arr, y_prob_arr, threshold_f)
    pr_auc = float(average_precision_score(y_true_arr, y_prob_arr))
    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr))

    return WindowMetrics(
        threshold=float(rates["threshold"]),
        pr_auc=pr_auc,
        roc_auc=roc_auc,
        f1=float(rates["f1"]),
        precision=float(rates["precision"]),
        recall=float(rates["recall"]),
        specificity=float(rates["specificity"]),
        balanced_accuracy=float(rates["balanced_accuracy"]),
        tn=int(rates["tn"]),
        fp=int(rates["fp"]),
        fn=int(rates["fn"]),
        tp=int(rates["tp"]),
    )


@dataclass(frozen=True)
class RecordingAHIRow:
    """Recording-level ground-truth vs. predicted AHI and clinical severity tier.

    Attributes:
        recording_id: Canonical Recording identifier (e.g., ``'ucddb017'``).
        n_windows: Number of evaluated non-Wake Windows in this Recording.
        sleep_hours: Kept sleep duration in hours used for AHI normalization.
        true_pos_windows: Ground-truth positive Apnea Window count.
        pred_pos_windows: Predicted positive Apnea Window count.
        true_ahi: Ground-truth clinical AHI (events per hour of sleep).
        pred_ahi: Predicted AHI computed as ``(pred_pos_windows / sleep_hours) * ahi_factor``.
        true_severity_tier: Ground-truth severity tier (``0`` Normal/Mild, ``1`` Moderate,
            ``2`` Severe).
        pred_severity_tier: Predicted severity tier from ``pred_ahi``.
    """

    recording_id: str
    n_windows: int
    sleep_hours: float
    true_pos_windows: int
    pred_pos_windows: int
    true_ahi: float
    pred_ahi: float
    true_severity_tier: int
    pred_severity_tier: int

    def to_dict(self) -> dict[str, Any]:
        """Convert row fields into a JSON-serializable dictionary.

        Returns:
            Dictionary containing Recording AHI counts, predictions, and severity labels.
        """
        return {
            "recording_id": self.recording_id,
            "n_windows": int(self.n_windows),
            "sleep_hours": float(self.sleep_hours),
            "true_pos_windows": int(self.true_pos_windows),
            "pred_pos_windows": int(self.pred_pos_windows),
            "true_ahi": float(self.true_ahi),
            "pred_ahi": float(self.pred_ahi),
            "true_severity_tier": int(self.true_severity_tier),
            "true_severity_label": _SEVERITY_LABELS.get(self.true_severity_tier, "Unknown"),
            "pred_severity_tier": int(self.pred_severity_tier),
            "pred_severity_label": _SEVERITY_LABELS.get(self.pred_severity_tier, "Unknown"),
        }


@dataclass(frozen=True)
class RecordingAHIEvaluation:
    """Aggregate Recording-level AHI regression and 3-tier severity evaluation.

    Attributes:
        ahi_factor: Train-calibrated boundary-straddling conversion factor ``k``.
        rows: Ordered per-Recording AHI comparison rows.
        ahi_mae: Mean Absolute Error between ``pred_ahi`` and ``true_ahi``.
        ahi_rmse: Root Mean Squared Error between ``pred_ahi`` and ``true_ahi``.
        ahi_pearson_r: Pearson correlation coefficient between ``true_ahi`` and ``pred_ahi``
            (``0.0`` when fewer than 2 Recordings or zero variance).
        severity_accuracy: Fraction of Recordings with matching 3-tier clinical severity.
    """

    ahi_factor: float
    rows: list[RecordingAHIRow]
    ahi_mae: float
    ahi_rmse: float
    ahi_pearson_r: float
    severity_accuracy: float

    def to_dict(self) -> dict[str, Any]:
        """Convert evaluation summary and per-Recording rows into a JSON-serializable dict.

        Returns:
            Dictionary containing aggregate AHI metrics and per-Recording rows.
        """
        return {
            "ahi_factor": float(self.ahi_factor),
            "ahi_mae": float(self.ahi_mae),
            "ahi_rmse": float(self.ahi_rmse),
            "ahi_pearson_r": float(self.ahi_pearson_r),
            "severity_accuracy": float(self.severity_accuracy),
            "n_recordings": len(self.rows),
            "recordings": [row.to_dict() for row in self.rows],
        }


def _extract_recordings_mapping(splits_manifest: Mapping[str, Any]) -> Mapping[str, Any]:
    """Extract and validate the ``recordings`` mapping from a split manifest."""
    recordings = splits_manifest.get("recordings")
    if not isinstance(recordings, Mapping) or not recordings:
        raise ValueError("splits_manifest must contain a non-empty 'recordings' mapping.")
    return recordings


def _resolve_train_recording_ids(
    splits_manifest: Mapping[str, Any],
    recordings: Mapping[str, Any],
) -> list[str]:
    """Resolve strictly ``train`` Recording IDs from ``splits_manifest`` without touching val/test."""
    splits_section = splits_manifest.get("splits")
    if not isinstance(splits_section, Mapping):
        raise ValueError("splits_manifest must contain a 'splits' mapping.")
    raw_train_ids = splits_section.get("train")
    if not isinstance(raw_train_ids, list) or not raw_train_ids:
        raise ValueError("splits_manifest['splits']['train'] must be a non-empty list.")

    train_ids = [str(rid) for rid in raw_train_ids]
    for rid in train_ids:
        if rid not in recordings:
            raise ValueError(f"Train Recording {rid!r} missing from splits_manifest['recordings'].")
        rec_info = recordings[rid]
        if isinstance(rec_info, Mapping) and rec_info.get("split") not in (None, "train"):
            raise ValueError(
                f"Recording {rid!r} listed under train has split={rec_info.get('split')!r}."
            )
    return train_ids


def fit_ahi_calibration_factor(
    splits_manifest: Mapping[str, Any],
    window_sec: float,
) -> float:
    """Fit the Recording-level AHI boundary-straddling factor ``k`` strictly on ``train`` Recordings.

    Computes ``k = mean(true_ahi / (apnea_windows / sleep_hours))`` across ``train``
    Recordings with at least one positive Apnea Window, where
    ``sleep_hours = (n_windows_kept * window_sec) / 3600``. Falls back to ``1.0``
    if all ``train`` Recordings have zero positive Apnea Windows. Never reads ``val``
    or ``test`` Recordings.

    Args:
        splits_manifest: Parsed ``splits.json`` manifest dictionary.
        window_sec: Window length in seconds (e.g., ``30`` from ``config.yaml``).

    Returns:
        Positive conversion factor ``k`` as a Python ``float``.

    Raises:
        ValueError: If ``window_sec <= 0``, ``splits_manifest`` is missing required
            ``train``/``recordings`` fields, or a ``train`` Recording has invalid stats.
    """
    window_sec_f = float(window_sec)
    if not math.isfinite(window_sec_f) or window_sec_f <= 0.0:
        raise ValueError(f"window_sec must be finite and > 0, got {window_sec}.")

    recordings = _extract_recordings_mapping(splits_manifest)
    train_ids = _resolve_train_recording_ids(splits_manifest, recordings)

    ratios: list[float] = []
    for rid in train_ids:
        rec_info = recordings[rid]
        if not isinstance(rec_info, Mapping):
            raise ValueError(f"Expected mapping metadata for train Recording {rid!r}.")

        true_ahi_raw = rec_info.get("ahi")
        if true_ahi_raw is None:
            raise ValueError(f"Train Recording {rid!r} is missing 'ahi' in splits_manifest.")
        true_ahi = float(true_ahi_raw)
        if not math.isfinite(true_ahi) or true_ahi < 0.0:
            raise ValueError(f"Invalid AHI {true_ahi_raw!r} for train Recording {rid!r}.")

        n_windows_kept = int(rec_info["n_windows_kept"])
        n_apnea_windows = int(rec_info["n_apnea_windows_kept"])
        if n_apnea_windows < 0:
            raise ValueError(f"Train Recording {rid!r} has negative n_apnea_windows_kept={n_apnea_windows}.")
        sleep_hours = _compute_sleep_hours(n_windows_kept, window_sec_f, f"Train Recording {rid!r}")
        if n_apnea_windows == 0:
            continue

        window_apnea_rate = float(n_apnea_windows) / sleep_hours
        ratios.append(true_ahi / window_apnea_rate)

    if not ratios:
        return _DEFAULT_AHI_FACTOR
    return float(np.mean(ratios, dtype=np.float64))


def evaluate_recording_ahi(
    split_data: SplitData,
    y_pred: npt.ArrayLike,
    splits_manifest: Mapping[str, Any],
    ahi_factor: float,
    config: Mapping[str, Any],
) -> RecordingAHIEvaluation:
    """Aggregate Window predictions into Recording-level AHI and 3-tier clinical severity metrics.

    Computes ``pred_ahi = (pred_pos_windows / sleep_hours) * ahi_factor`` per
    Recording in ``split_data``, assigns clinical severity tiers via
    ``assign_ahi_severity_tier``, and summarizes ``ahi_mae``, ``ahi_rmse``,
    ``ahi_pearson_r``, and ``severity_accuracy``.

    Args:
        split_data: Evaluated ``SplitData`` containing per-Window labels and ``recording_ids``.
        y_pred: Binary predicted labels of shape ``(n_windows,)`` in ``{0, 1}``.
        splits_manifest: Parsed ``splits.json`` manifest containing true Recording ``ahi``
            and ``n_windows_kept``.
        ahi_factor: Train-calibrated conversion factor ``k`` (> 0).
        config: Pipeline configuration dictionary loaded from ``config.yaml``.

    Returns:
        ``RecordingAHIEvaluation`` containing per-Recording rows and aggregate metrics.

    Raises:
        ValueError: If ``ahi_factor <= 0``, ``window_sec <= 0``, ``split_data`` is empty,
            ``y_pred`` is not a matching binary 1D array, or Recording metadata is missing.
    """
    ahi_factor_f = float(ahi_factor)
    if not math.isfinite(ahi_factor_f) or ahi_factor_f <= 0.0:
        raise ValueError(f"ahi_factor must be finite and > 0, got {ahi_factor}.")

    window_sec = float(config["windowing"]["window_sec"])
    if not math.isfinite(window_sec) or window_sec <= 0.0:
        raise ValueError(f"config['windowing']['window_sec'] must be > 0, got {window_sec}.")

    if split_data.X.shape[0] == 0:
        raise ValueError("Cannot evaluate Recording AHI on an empty SplitData.")

    y_pred_arr = _as_binary_array(y_pred, "y_pred")
    if y_pred_arr.shape != split_data.y.shape:
        raise ValueError(
            f"y_pred must have shape {split_data.y.shape}, got {y_pred_arr.shape}."
        )

    recordings = _extract_recordings_mapping(splits_manifest)
    rec_ids_str = np.asarray([str(rid) for rid in split_data.recording_ids], dtype=object)
    unique_rec_ids = sorted({str(rid) for rid in rec_ids_str})

    rows: list[RecordingAHIRow] = []
    for rec_id in unique_rec_ids:
        if rec_id not in recordings or not isinstance(recordings[rec_id], Mapping):
            raise ValueError(f"Recording {rec_id!r} missing from splits_manifest['recordings'].")
        rec_info = recordings[rec_id]
        true_ahi_raw = rec_info.get("ahi")
        if true_ahi_raw is None:
            raise ValueError(f"Recording {rec_id!r} missing 'ahi' in splits_manifest.")
        true_ahi = float(true_ahi_raw)

        mask = rec_ids_str == rec_id
        n_windows = int(np.sum(mask))
        n_windows_kept = int(rec_info.get("n_windows_kept", n_windows))
        sleep_hours = _compute_sleep_hours(n_windows_kept, window_sec, f"Recording {rec_id!r}")
        true_pos_windows = int(np.sum(split_data.y[mask] == 1))
        pred_pos_windows = int(np.sum(y_pred_arr[mask] == 1))
        pred_ahi = float((float(pred_pos_windows) / sleep_hours) * ahi_factor_f)

        true_tier = assign_ahi_severity_tier(true_ahi, config)
        pred_tier = assign_ahi_severity_tier(pred_ahi, config)
        rows.append(
            RecordingAHIRow(
                recording_id=rec_id,
                n_windows=n_windows,
                sleep_hours=sleep_hours,
                true_pos_windows=true_pos_windows,
                pred_pos_windows=pred_pos_windows,
                true_ahi=true_ahi,
                pred_ahi=pred_ahi,
                true_severity_tier=true_tier,
                pred_severity_tier=pred_tier,
            )
        )

    true_ahis = np.asarray([row.true_ahi for row in rows], dtype=np.float64)
    pred_ahis = np.asarray([row.pred_ahi for row in rows], dtype=np.float64)
    true_tiers = np.asarray([row.true_severity_tier for row in rows], dtype=np.int64)
    pred_tiers = np.asarray([row.pred_severity_tier for row in rows], dtype=np.int64)

    ahi_mae = float(np.mean(np.abs(pred_ahis - true_ahis)))
    ahi_rmse = float(np.sqrt(np.mean(np.square(pred_ahis - true_ahis))))
    if (
        len(rows) >= _MIN_CORR_RECORDINGS
        and float(np.std(true_ahis)) > 0.0
        and float(np.std(pred_ahis)) > 0.0
    ):
        corr_val = float(pearsonr(true_ahis, pred_ahis).statistic)
        ahi_pearson_r = corr_val if math.isfinite(corr_val) else 0.0
    else:
        ahi_pearson_r = 0.0
    severity_accuracy = float(np.mean(pred_tiers == true_tiers))

    return RecordingAHIEvaluation(
        ahi_factor=ahi_factor_f,
        rows=rows,
        ahi_mae=ahi_mae,
        ahi_rmse=ahi_rmse,
        ahi_pearson_r=ahi_pearson_r,
        severity_accuracy=severity_accuracy,
    )


def compute_per_recording_breakdown(
    split_data: SplitData,
    probs_by_mode: Mapping[str, npt.NDArray[np.float64]],
    thresholds_by_mode: Mapping[str, float],
    ahi_by_mode: Mapping[str, RecordingAHIEvaluation],
    primary_mode: str = "smoothed",
) -> list[dict[str, Any]]:
    """Build per-Recording F1, PR-AUC, and AHI breakdowns across probability modes.

    Args:
        split_data: Evaluated ``SplitData`` containing ground-truth labels and ``recording_ids``.
        probs_by_mode: Mapping from mode name (e.g., ``'raw'``, ``'smoothed'``) to 1D probabilities.
        thresholds_by_mode: Mapping from mode name to decision threshold.
        ahi_by_mode: Mapping from mode name to ``RecordingAHIEvaluation``.
        primary_mode: Mode whose metrics populate top-level convenience fields per Recording.

    Returns:
        List of JSON-serializable per-Recording breakdown dictionaries sorted by Recording ID.
    """
    if primary_mode not in ahi_by_mode:
        raise ValueError(f"primary_mode {primary_mode!r} missing from ahi_by_mode.")

    rec_ids = np.asarray([str(rid) for rid in split_data.recording_ids], dtype=object)
    rows_by_mode: dict[str, dict[str, RecordingAHIRow]] = {
        mode: {row.recording_id: row for row in eval_obj.rows}
        for mode, eval_obj in ahi_by_mode.items()
    }

    breakdown: list[dict[str, Any]] = []
    for primary_row in ahi_by_mode[primary_mode].rows:
        rec_id = primary_row.recording_id
        mask = rec_ids == rec_id
        rec_y = split_data.y[mask]

        mode_payloads: dict[str, dict[str, Any]] = {}
        for mode_name in ahi_by_mode:
            mode_row = rows_by_mode[mode_name][rec_id]
            mode_row_dict = mode_row.to_dict()
            win_stats = _compute_single_recording_window_stats(
                rec_y,
                probs_by_mode[mode_name][mask],
                thresholds_by_mode[mode_name],
            )
            mode_payloads[mode_name] = {
                **win_stats,
                "pred_pos_windows": int(mode_row.pred_pos_windows),
                "pred_ahi": float(mode_row.pred_ahi),
                "pred_severity_tier": int(mode_row.pred_severity_tier),
                "pred_severity_label": mode_row_dict["pred_severity_label"],
            }

        primary_payload = mode_payloads[primary_mode]
        primary_row_dict = primary_row.to_dict()
        breakdown.append(
            {
                "recording_id": rec_id,
                "n_windows": int(primary_row.n_windows),
                "sleep_hours": float(primary_row.sleep_hours),
                "true_pos_windows": int(primary_row.true_pos_windows),
                "true_ahi": float(primary_row.true_ahi),
                "true_severity_tier": int(primary_row.true_severity_tier),
                "true_severity_label": primary_row_dict["true_severity_label"],
                "pred_pos_windows": primary_payload["pred_pos_windows"],
                "pred_ahi": primary_payload["pred_ahi"],
                "pred_severity_tier": primary_payload["pred_severity_tier"],
                "pred_severity_label": primary_payload["pred_severity_label"],
                "f1": primary_payload["f1"],
                "pr_auc": primary_payload["pr_auc"],
                "roc_auc": primary_payload["roc_auc"],
                "precision": primary_payload["precision"],
                "recall": primary_payload["recall"],
                **mode_payloads,
            }
        )
    return breakdown


def _top_ranked_indices(
    scores: npt.NDArray[np.float64],
    top_n: int,
) -> npt.NDArray[np.intp]:
    """Validate ``top_n`` and return indices sorted descending by ``scores``."""
    if top_n < 1:
        raise ValueError(f"top_n must be >= 1, got {top_n}.")
    limit = min(int(top_n), int(scores.shape[0]))
    return np.argsort(-scores, kind="mergesort")[:limit]


@dataclass(frozen=True)
class FeatureImportanceResult:
    """Aligned XGBoost gain and permutation importance scores over evaluated features.

    Attributes:
        feature_names: Ordered feature names aligned with array indices.
        gain: Built-in XGBoost average gain importance of shape ``(n_features,)``.
        permutation_mean: Mean PR-AUC drop from ``permutation_importance`` of shape ``(n_features,)``.
        permutation_std: Standard deviation across repeats of shape ``(n_features,)``.
    """

    feature_names: list[str]
    gain: npt.NDArray[np.float64]
    permutation_mean: npt.NDArray[np.float64]
    permutation_std: npt.NDArray[np.float64]

    def top_gain_features(self, top_n: int) -> list[dict[str, Any]]:
        """Return top ``top_n`` features ranked descending by XGBoost gain importance.

        Args:
            top_n: Maximum number of top features to return (must be ``>= 1``).

        Returns:
            List of ``{'feature': str, 'gain': float}`` dicts sorted descending by gain.

        Raises:
            ValueError: If ``top_n < 1``.
        """
        order = _top_ranked_indices(self.gain, top_n)
        return [
            {
                "feature": self.feature_names[int(idx)],
                "gain": float(self.gain[int(idx)]),
            }
            for idx in order
        ]

    def top_permutation_features(self, top_n: int) -> list[dict[str, Any]]:
        """Return top ``top_n`` features ranked descending by mean permutation importance.

        Args:
            top_n: Maximum number of top features to return (must be ``>= 1``).

        Returns:
            List of ``{'feature': str, 'importance_mean': float, 'importance_std': float}``
            dicts sorted descending by mean permutation importance.

        Raises:
            ValueError: If ``top_n < 1``.
        """
        order = _top_ranked_indices(self.permutation_mean, top_n)
        return [
            {
                "feature": self.feature_names[int(idx)],
                "importance_mean": float(self.permutation_mean[int(idx)]),
                "importance_std": float(self.permutation_std[int(idx)]),
            }
            for idx in order
        ]

    def to_dict(self, top_n: int | None = None) -> dict[str, Any]:
        """Serialize top-N (or all) gain and permutation feature rankings to JSON-safe dicts.

        Args:
            top_n: Optional maximum feature count per ranking. Defaults to all features.

        Returns:
            Dictionary with ``'top_gain'`` and ``'top_permutation'`` feature lists.

        Raises:
            ValueError: If ``top_n`` is provided and ``< 1``.
        """
        limit = len(self.feature_names) if top_n is None else int(top_n)
        return {
            "top_gain": self.top_gain_features(limit),
            "top_permutation": self.top_permutation_features(limit),
        }


def compute_feature_importance(
    xgb_model: XGBClassifier,
    eval_data: SplitData,
    config: Mapping[str, Any],
) -> FeatureImportanceResult:
    """Extract XGBoost gain and PR-AUC permutation feature importances.

    Args:
        xgb_model: Fitted ``xgboost.XGBClassifier`` estimator.
        eval_data: Evaluation ``SplitData`` (typically ``val`` or ``test``) used
            for permutation importance scoring with ``average_precision``.
        config: Pipeline configuration dictionary loaded from ``config.yaml``.

    Returns:
        ``FeatureImportanceResult`` containing aligned ``gain``, ``permutation_mean``,
        and ``permutation_std`` arrays.

    Raises:
        ValueError: If ``eval_data`` is empty, lacks both classes, has feature dimension
            mismatches with ``xgb_model``/``feature_names``, or ``permutation_repeats < 1``.
    """
    if eval_data.X.shape[0] == 0:
        raise ValueError("Cannot compute feature importance on an empty SplitData.")
    n_features = len(eval_data.feature_names)
    if eval_data.X.shape[1] != n_features:
        raise ValueError(
            f"Feature matrix columns ({eval_data.X.shape[1]}) do not match "
            f"feature_names length ({n_features})."
        )
    expected_in = getattr(xgb_model, "n_features_in_", None)
    if expected_in is not None and int(expected_in) != n_features:
        raise ValueError(
            f"Model expects {int(expected_in)} features, got {n_features} in eval_data."
        )
    if len(np.unique(eval_data.y)) < _REQUIRED_CLASSES:
        raise ValueError("eval_data.y must contain both negative (0) and positive (1) classes.")

    eval_cfg: Mapping[str, Any] = config["modeling"]["evaluation"]
    permutation_repeats = int(eval_cfg["permutation_repeats"])
    if permutation_repeats < 1:
        raise ValueError(f"permutation_repeats must be >= 1, got {permutation_repeats}.")
    seed = int(config["seed"])

    booster = xgb_model.get_booster()
    # Match predict_proba by excluding patience trees trained past best_iteration when early stopping was used.
    best_iter = getattr(xgb_model, "best_iteration", None)
    if best_iter is not None:
        booster = booster[: int(best_iter) + 1]

    raw_gain = booster.get_score(importance_type="gain")
    booster_feature_names = booster.feature_names
    if booster_feature_names is not None and list(booster_feature_names) != list(eval_data.feature_names):
        raise ValueError("Booster feature_names do not match eval_data.feature_names.")

    def _to_scalar_gain(val: float | list[float]) -> float:
        return float(np.mean(val)) if isinstance(val, list) else float(val)

    gain_arr = np.asarray(
        [
            _to_scalar_gain(
                raw_gain.get(feat_name if booster_feature_names is not None else f"f{idx}", 0.0)
            )
            for idx, feat_name in enumerate(eval_data.feature_names)
        ],
        dtype=np.float64,
    )

    # Single-process permutation loop avoids nested joblib/OpenMP contention with XGBoost threads.
    perm_result = permutation_importance(
        xgb_model,
        eval_data.X,
        eval_data.y,
        scoring="average_precision",
        n_repeats=permutation_repeats,
        random_state=seed,
        n_jobs=1,
    )

    return FeatureImportanceResult(
        feature_names=list(eval_data.feature_names),
        gain=gain_arr,
        permutation_mean=np.asarray(perm_result.importances_mean, dtype=np.float64),
        permutation_std=np.asarray(perm_result.importances_std, dtype=np.float64),
    )



_PR_ROC_FIGSIZE = (12.0, 5.0)
_CONFUSION_FIGSIZE = (11.0, 4.8)
_AHI_FIGSIZE = (7.5, 7.0)
_IMPORTANCE_WIDTH = 13.0
_IMPORTANCE_MIN_HEIGHT = 5.5
_IMPORTANCE_ROW_HEIGHT = 0.36
_AHI_AXIS_PAD_FACTOR = 1.12
_AHI_MIN_UPPER_FACTOR = 1.25
_SPLIT_PLOT_STYLES: dict[str, tuple[str, str]] = {
    "val": ("o", "#1f77b4"),
    "test": ("s", "#d62728"),
}
_FALLBACK_SPLIT_STYLE = ("^", "#2ca02c")


@dataclass(frozen=True)
class ModelPlotData:
    """Test-split probability predictions and metrics for plotting a single model.

    Attributes:
        name: Human-readable model label for plot legends and panel titles.
        y_prob: Predicted positive-class probabilities on ``test``.
        metrics: Evaluated ``WindowMetrics`` on ``test`` at the calibrated threshold.
    """

    name: str
    y_prob: npt.NDArray[np.float64]
    metrics: WindowMetrics


def resolve_figures_dir(config: Mapping[str, Any]) -> Path:
    """Resolve the output directory for evaluation PNG figures from config.

    Args:
        config: Pipeline configuration dictionary loaded from ``config.yaml``.

    Returns:
        Resolved ``Path`` configured at ``modeling.paths.figures_dir``.
    """
    paths_cfg: Mapping[str, Any] = config["modeling"]["paths"]
    return Path(str(paths_cfg["figures_dir"]))


def _save_figure(fig: Figure, output_path: Path, dpi: int) -> Path:
    """Attach an Agg canvas, render ``fig`` to ``output_path``, and clear figure state."""
    FigureCanvasAgg(fig)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    fig.clear()
    return output_path


def _plot_pr_roc_curves(
    y_test: npt.NDArray[np.int64],
    models: tuple[ModelPlotData, ModelPlotData],
    output_path: Path,
    dpi: int,
) -> Path:
    """Render side-by-side Precision-Recall and ROC curves comparing two models on ``test``."""
    fig = Figure(figsize=_PR_ROC_FIGSIZE)
    ax_pr, ax_roc = fig.subplots(1, 2)

    prevalence = float(np.mean(y_test))
    colors = ("#1f77b4", "#ff7f0e")

    for model_data, color in zip(models, colors, strict=True):
        precision_vals, recall_vals, _ = precision_recall_curve(y_test, model_data.y_prob)
        fpr_vals, tpr_vals, _ = roc_curve(y_test, model_data.y_prob)
        ax_pr.plot(
            recall_vals,
            precision_vals,
            color=color,
            linewidth=2.0,
            label=f"{model_data.name} (PR-AUC = {model_data.metrics.pr_auc:.3f})",
        )
        ax_roc.plot(
            fpr_vals,
            tpr_vals,
            color=color,
            linewidth=2.0,
            label=f"{model_data.name} (ROC-AUC = {model_data.metrics.roc_auc:.3f})",
        )

    ax_pr.axhline(
        prevalence,
        color="gray",
        linestyle="--",
        linewidth=1.2,
        label=f"No-skill (prevalence = {prevalence:.3f})",
    )
    ax_pr.set_xlim(0.0, 1.0)
    ax_pr.set_ylim(0.0, 1.05)
    ax_pr.set_xlabel("Recall (Sensitivity)")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Test Precision-Recall Curve")
    ax_pr.grid(alpha=0.25)
    ax_pr.legend(loc="lower left", frameon=True)

    ax_roc.plot([0.0, 1.0], [0.0, 1.0], color="gray", linestyle="--", linewidth=1.2, label="Random (0.500)")
    ax_roc.set_xlim(0.0, 1.0)
    ax_roc.set_ylim(0.0, 1.05)
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)")
    ax_roc.set_ylabel("True Positive Rate (Sensitivity)")
    ax_roc.set_title("Test ROC Curve")
    ax_roc.grid(alpha=0.25)
    ax_roc.legend(loc="lower right", frameon=True)

    return _save_figure(fig, output_path, dpi)


def _plot_confusion_matrices(
    models: tuple[ModelPlotData, ModelPlotData],
    output_path: Path,
    dpi: int,
) -> Path:
    """Render side-by-side Window-level confusion matrices for ``test`` predictions."""
    fig = Figure(figsize=_CONFUSION_FIGSIZE)
    axes = fig.subplots(1, 2)
    tick_labels = ["Normal (0)", "Apnea (1)"]

    for ax, model_data in zip(axes, models, strict=True):
        m = model_data.metrics
        matrix = np.array([[m.tn, m.fp], [m.fn, m.tp]], dtype=np.int64)
        row_sums = np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        row_pcts = (matrix / row_sums) * 100.0

        ax.imshow(row_pcts, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)
        for row_idx in range(2):
            for col_idx in range(2):
                pct = float(row_pcts[row_idx, col_idx])
                text_color = "white" if pct >= 55.0 else "black"
                ax.text(
                    col_idx,
                    row_idx,
                    f"{matrix[row_idx, col_idx]}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=10,
                    fontweight="bold",
                )

        ax.set_xticks([0, 1], labels=tick_labels)
        ax.set_yticks([0, 1], labels=tick_labels)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(f"{model_data.name}\n(threshold={m.threshold:.3f}, F1={m.f1:.3f})")

    return _save_figure(fig, output_path, dpi)


def _plot_ahi_predicted_vs_true(
    ahi_eval_by_split: Mapping[str, RecordingAHIEvaluation],
    moderate_thresh: float,
    severe_thresh: float,
    output_path: Path,
    dpi: int,
) -> Path:
    """Render Recording-level predicted vs. true AHI scatter plot with clinical severity zones."""
    fig = Figure(figsize=_AHI_FIGSIZE)
    ax = fig.subplots(1, 1)

    all_ahis = [
        val
        for evaluation in ahi_eval_by_split.values()
        for row in evaluation.rows
        for val in (row.true_ahi, row.pred_ahi)
    ]
    axis_max = max(max(all_ahis), severe_thresh * _AHI_MIN_UPPER_FACTOR) * _AHI_AXIS_PAD_FACTOR

    # Shade ground-truth clinical severity bands along the horizontal axis
    ax.axvspan(
        0.0,
        moderate_thresh,
        color="#2ca02c",
        alpha=0.08,
        label=f"Normal/Mild (<{moderate_thresh:g})",
    )
    ax.axvspan(
        moderate_thresh,
        severe_thresh,
        color="#ff7f0e",
        alpha=0.08,
        label=f"Moderate ({moderate_thresh:g}-{severe_thresh:g})",
    )
    ax.axvspan(
        severe_thresh,
        axis_max,
        color="#d62728",
        alpha=0.08,
        label=f"Severe (>={severe_thresh:g})",
    )

    for thresh in (moderate_thresh, severe_thresh):
        ax.axvline(thresh, color="gray", linestyle=":", linewidth=1.0)
        ax.axhline(thresh, color="gray", linestyle=":", linewidth=1.0)

    ax.plot([0.0, axis_max], [0.0, axis_max], color="black", linestyle="--", linewidth=1.3, label="Identity (y = x)")

    for split_name, evaluation in ahi_eval_by_split.items():
        if not evaluation.rows:
            continue
        marker, color = _SPLIT_PLOT_STYLES.get(split_name, _FALLBACK_SPLIT_STYLE)
        true_vals = [row.true_ahi for row in evaluation.rows]
        pred_vals = [row.pred_ahi for row in evaluation.rows]
        ax.scatter(
            true_vals,
            pred_vals,
            marker=marker,
            color=color,
            s=70,
            edgecolor="black",
            linewidth=0.7,
            zorder=4,
            label=(
                f"{split_name} (MAE={evaluation.ahi_mae:.2f}, "
                f"r={evaluation.ahi_pearson_r:.2f}, sev={evaluation.severity_accuracy:.0%})"
            ),
        )
        for row in evaluation.rows:
            ax.annotate(
                row.recording_id,
                (row.true_ahi, row.pred_ahi),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=8,
            )

    ax.set_xlim(0.0, axis_max)
    ax.set_ylim(0.0, axis_max)
    ax.set_xlabel("True Recording AHI (events/hour)")
    ax.set_ylabel("Predicted Recording AHI (events/hour)")
    ax.set_title("Recording-Level Predicted vs. True AHI")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    return _save_figure(fig, output_path, dpi)


def _plot_importance_barh(
    ax: Any,
    feature_names: list[str],
    values: list[float],
    xlabel: str,
    title: str,
    color: str,
    xerr: list[float] | None = None,
) -> None:
    """Render a horizontal feature importance bar chart ordered highest at the top."""
    y_pos = np.arange(len(feature_names))
    ax.barh(y_pos, values, xerr=xerr, color=color, capsize=3 if xerr is not None else 0)
    ax.set_yticks(y_pos, labels=feature_names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)


def _plot_feature_importance(
    feature_importance: FeatureImportanceResult,
    top_n: int,
    output_path: Path,
    dpi: int,
) -> Path:
    """Render side-by-side Top-N XGBoost gain and permutation feature importance bar charts."""
    top_gain = feature_importance.top_gain_features(top_n)
    top_perm = feature_importance.top_permutation_features(top_n)
    n_display = max(len(top_gain), len(top_perm), 1)
    fig_height = max(_IMPORTANCE_MIN_HEIGHT, _IMPORTANCE_ROW_HEIGHT * n_display)

    fig = Figure(figsize=(_IMPORTANCE_WIDTH, fig_height))
    ax_gain, ax_perm = fig.subplots(1, 2)

    _plot_importance_barh(
        ax=ax_gain,
        feature_names=[str(entry["feature"]) for entry in top_gain],
        values=[float(entry["gain"]) for entry in top_gain],
        xlabel="Mean Split Gain",
        title=f"Top {len(top_gain)} Features (XGBoost Gain)",
        color="#1f77b4",
    )
    _plot_importance_barh(
        ax=ax_perm,
        feature_names=[str(entry["feature"]) for entry in top_perm],
        values=[float(entry["importance_mean"]) for entry in top_perm],
        xerr=[float(entry["importance_std"]) for entry in top_perm],
        xlabel="Mean PR-AUC Drop",
        title=f"Top {len(top_perm)} Features (Permutation Importance)",
        color="#ff7f0e",
    )

    return _save_figure(fig, output_path, dpi)


def generate_evaluation_plots(
    y_test: npt.ArrayLike,
    logreg_plot_data: ModelPlotData,
    xgb_plot_data: ModelPlotData,
    ahi_eval_by_split: Mapping[str, RecordingAHIEvaluation],
    feature_importance: FeatureImportanceResult,
    config: Mapping[str, Any],
    figures_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Generate and save all 4 clinical evaluation PNG figures to ``figures_dir`` (default ``outputs/figures/``).

    Produces:
        1. ``pr_roc_curves.png``: Side-by-side PR & ROC curves on ``test``.
        2. ``confusion_matrices.png``: ``test`` Window-level confusion matrices for both models.
        3. ``ahi_predicted_vs_true.png``: Recording-level predicted vs. true AHI across
           ``val`` and ``test`` with clinical severity zones.
        4. ``feature_importance.png``: Top-N XGBoost gain and permutation feature importances.

    Args:
        y_test: Ground-truth binary Window labels for ``test``.
        logreg_plot_data: ``ModelPlotData`` for the first/comparison model on ``test``.
        xgb_plot_data: ``ModelPlotData`` for the primary XGBoost model on ``test``.
        ahi_eval_by_split: Mapping from split name (e.g., ``'val'``, ``'test'``) to
            ``RecordingAHIEvaluation``.
        feature_importance: ``FeatureImportanceResult`` from ``compute_feature_importance``.
        config: Pipeline configuration dictionary loaded from ``config.yaml``.
        figures_dir: Optional output directory override. Defaults to
            ``resolve_figures_dir(config)`` when ``None``.

    Returns:
        Dictionary mapping plot keys (``'pr_roc_curves'``, ``'confusion_matrices'``,
        ``'ahi_predicted_vs_true'``, ``'feature_importance'``) to saved PNG ``Path``s.

    Raises:
        ValueError: If ``y_test`` or probability arrays are invalid, ``ahi_eval_by_split``
            has no Recording rows, or config plot parameters are invalid.
    """
    y_test_arr = _as_binary_array(y_test, "y_test")
    if y_test_arr.shape[0] == 0:
        raise ValueError("y_test must be a non-empty 1D array.")
    if len(np.unique(y_test_arr)) < _REQUIRED_CLASSES:
        raise ValueError("y_test must contain both negative (0) and positive (1) classes.")

    validated_models: list[ModelPlotData] = []
    for model_data in (logreg_plot_data, xgb_plot_data):
        prob_arr = np.asarray(model_data.y_prob, dtype=np.float64)
        if prob_arr.shape != y_test_arr.shape or not np.all(np.isfinite(prob_arr)):
            raise ValueError(
                f"Invalid y_prob for model {model_data.name!r}: expected finite array of shape {y_test_arr.shape}."
            )
        validated_models.append(
            ModelPlotData(name=model_data.name, y_prob=prob_arr, metrics=model_data.metrics)
        )
    models_pair = (validated_models[0], validated_models[1])

    if not ahi_eval_by_split or not any(eval_obj.rows for eval_obj in ahi_eval_by_split.values()):
        raise ValueError("ahi_eval_by_split must contain at least one Recording row.")

    eval_cfg: Mapping[str, Any] = config["modeling"]["evaluation"]
    dpi = int(eval_cfg["figure_dpi"])
    top_n = int(eval_cfg["top_n_features"])
    if dpi < 1:
        raise ValueError(f"figure_dpi must be >= 1, got {dpi}.")
    if top_n < 1:
        raise ValueError(f"top_n_features must be >= 1, got {top_n}.")

    split_cfg: Mapping[str, Any] = config["splitting"]
    moderate_thresh = float(split_cfg["ahi_moderate_threshold"])
    severe_thresh = float(split_cfg["ahi_severe_threshold"])

    resolved_figures_dir = Path(figures_dir) if figures_dir is not None else resolve_figures_dir(config)
    resolved_figures_dir.mkdir(parents=True, exist_ok=True)

    return {
        "pr_roc_curves": _plot_pr_roc_curves(
            y_test=y_test_arr,
            models=models_pair,
            output_path=resolved_figures_dir / "pr_roc_curves.png",
            dpi=dpi,
        ),
        "confusion_matrices": _plot_confusion_matrices(
            models=models_pair,
            output_path=resolved_figures_dir / "confusion_matrices.png",
            dpi=dpi,
        ),
        "ahi_predicted_vs_true": _plot_ahi_predicted_vs_true(
            ahi_eval_by_split=ahi_eval_by_split,
            moderate_thresh=moderate_thresh,
            severe_thresh=severe_thresh,
            output_path=resolved_figures_dir / "ahi_predicted_vs_true.png",
            dpi=dpi,
        ),
        "feature_importance": _plot_feature_importance(
            feature_importance=feature_importance,
            top_n=top_n,
            output_path=resolved_figures_dir / "feature_importance.png",
            dpi=dpi,
        ),
    }

"""Single-model regularized XGBoost v2 tuning, temporal probability smoothing, and persistence."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.metrics import average_precision_score, roc_auc_score  # type: ignore[import-untyped]
from sklearn.model_selection import ParameterSampler  # type: ignore[import-untyped]
from xgboost import XGBClassifier

from src.modeling.baseline import calibrate_f1_threshold
from src.modeling.dataset import SplitData
from src.modeling.xgb_trainer import XGBTrialResult

_REQUIRED_CLASSES = 2
_CALIBRATION_TIE_TOLERANCE = 1e-12
_REQUIRED_V2_METADATA_KEYS: tuple[str, ...] = (
    "feature_names",
    "smoothing_kernel",
    "calibrated_threshold",
    "raw_calibrated_threshold",
    "best_val_pr_auc",
    "smoothed_val_f1",
    "best_iteration",
    "best_params",
    "seed",
    "recording_balanced_weights",
    "pruning_enabled",
)


@dataclass(frozen=True)
class XGBV2ModelArtifact:
    """Persisted XGBoost v2 model, smoothing kernel, and threshold metadata bundle.

    Attributes:
        model: Fitted ``xgboost.XGBClassifier`` estimator.
        calibrated_threshold: Smoothed Window decision threshold calibrated on ``val``.
        raw_calibrated_threshold: Raw probability threshold calibrated on ``val``.
        smoothing_kernel: Selected symmetric temporal probability smoothing kernel.
        best_val_pr_auc: Raw validation PR-AUC achieved by ``model``.
        smoothed_val_f1: Smoothed validation Window F1 achieved on ``val``.
        best_iteration: Early-stopped ``best_iteration`` of ``model``.
        best_params: Winning trial hyperparameter dictionary.
        feature_names: Ordered feature names expected by ``model``.
        seed: Random seed recorded from ``config.yaml``.
        recording_balanced_weights: Whether Recording-balanced weights were used.
        pruning_enabled: Whether train-only feature pruning was enabled.
    """

    model: XGBClassifier
    calibrated_threshold: float
    raw_calibrated_threshold: float
    smoothing_kernel: list[float]
    best_val_pr_auc: float
    smoothed_val_f1: float
    best_iteration: int
    best_params: dict[str, Any]
    feature_names: list[str]
    seed: int
    recording_balanced_weights: bool
    pruning_enabled: bool


@dataclass(frozen=True)
class SmoothingCalibrationResult:
    """Optimal smoothing kernel and threshold selected strictly on validation data.

    Attributes:
        kernel: Normalized symmetric smoothing kernel weights.
        threshold: Binary decision threshold maximizing validation Window F1.
        val_f1: Validation Window F1 score achieved with ``kernel`` and ``threshold``.
    """

    kernel: list[float]
    threshold: float
    val_f1: float


@dataclass(frozen=True)
class XGBV2TrainingResult:
    """Complete result from regularized v2 XGBoost tuning and smoothing calibration.

    Attributes:
        best_model: Fitted ``xgboost.XGBClassifier`` achieving the highest raw ``val`` PR-AUC.
        best_params: Hyperparameter dictionary of the winning trial.
        best_iteration: Early-stopped ``best_iteration`` of the winning trial.
        best_val_pr_auc: Highest raw ``val`` PR-AUC achieved across all trials.
        raw_calibrated_threshold: Validation F1 threshold calibrated on raw probabilities.
        smoothing_kernel: Selected symmetric temporal probability smoothing kernel.
        calibrated_threshold: Validation F1 threshold calibrated jointly with ``smoothing_kernel``.
        smoothed_val_f1: Validation Window F1 achieved using ``smoothing_kernel`` and
            ``calibrated_threshold``.
        selected_feature_names: Ordered feature names retained after train-only pruning.
        n_input_features: Total v2 feature count prior to optional train-only pruning.
        recording_balanced_weights: Whether per-Recording equal weights were applied during training.
        pruning_enabled: Whether train-only preliminary gain pruning was enabled.
        trials: List of ``XGBTrialResult`` records ranked descending by ``val_pr_auc``.
    """

    best_model: XGBClassifier
    best_params: dict[str, Any]
    best_iteration: int
    best_val_pr_auc: float
    raw_calibrated_threshold: float
    smoothing_kernel: list[float]
    calibrated_threshold: float
    smoothed_val_f1: float
    selected_feature_names: list[str]
    n_input_features: int
    recording_balanced_weights: bool
    pruning_enabled: bool
    trials: list[XGBTrialResult]

    def to_artifact(self, seed: int) -> XGBV2ModelArtifact:
        """Build an ``XGBV2ModelArtifact`` persistence bundle from this training result.

        Args:
            seed: Random seed recorded from ``config.yaml``.

        Returns:
            Populated ``XGBV2ModelArtifact`` ready for ``save_xgb_v2_model``.
        """
        return XGBV2ModelArtifact(
            model=self.best_model,
            calibrated_threshold=self.calibrated_threshold,
            raw_calibrated_threshold=self.raw_calibrated_threshold,
            smoothing_kernel=list(self.smoothing_kernel),
            best_val_pr_auc=self.best_val_pr_auc,
            smoothed_val_f1=self.smoothed_val_f1,
            best_iteration=self.best_iteration,
            best_params=dict(self.best_params),
            feature_names=list(self.selected_feature_names),
            seed=int(seed),
            recording_balanced_weights=self.recording_balanced_weights,
            pruning_enabled=self.pruning_enabled,
        )


def _validate_and_normalize_kernel(kernel: Sequence[float] | npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Validate a 1D odd-length non-negative symmetric smoothing kernel and normalize its sum."""
    kernel_arr = np.asarray(kernel, dtype=np.float64)
    if kernel_arr.ndim != 1 or kernel_arr.size == 0:
        raise ValueError("kernel must be a non-empty 1D sequence.")
    if kernel_arr.size % 2 == 0:
        raise ValueError(f"kernel length must be odd, got {kernel_arr.size}.")
    if not np.all(np.isfinite(kernel_arr)) or np.any(kernel_arr < 0.0):
        raise ValueError("kernel weights must be finite and non-negative.")
    total = float(np.sum(kernel_arr))
    if total <= 0.0:
        raise ValueError("kernel weights must sum to a positive value.")
    if not np.allclose(kernel_arr, kernel_arr[::-1], rtol=1e-9, atol=1e-12):
        raise ValueError("kernel weights must be symmetric.")
    return kernel_arr / total


def compute_recording_balanced_weights(
    recording_ids: npt.NDArray[Any] | Sequence[str],
) -> npt.NDArray[np.float64]:
    """Compute per-Window sample weights so every Recording carries equal total weight.

    Assigns ``N_total / (n_recordings * n_windows_in_recording)`` to each Window,
    so every Recording sums to ``N_total / n_recordings`` and total weight equals
    ``N_total``.

    Args:
        recording_ids: 1D array or sequence of per-Window Recording identifiers.

    Returns:
        1D ``float64`` sample weight array aligned with ``recording_ids``.

    Raises:
        ValueError: If ``recording_ids`` is not 1D or is empty.
    """
    rec_arr = np.asarray([str(rid) for rid in np.asarray(recording_ids).tolist()], dtype=object)
    if rec_arr.ndim != 1 or rec_arr.size == 0:
        raise ValueError("recording_ids must be a non-empty 1D sequence.")

    unique_ids, inverse, counts = np.unique(rec_arr, return_inverse=True, return_counts=True)
    n_total = float(rec_arr.size)
    n_recordings = float(unique_ids.size)
    return n_total / (n_recordings * counts[inverse].astype(np.float64))


def smooth_recording_probabilities(
    probs: npt.ArrayLike,
    recording_ids: npt.NDArray[Any] | Sequence[str],
    window_idxs: npt.ArrayLike,
    kernel: Sequence[float] | npt.ArrayLike,
) -> npt.NDArray[np.float64]:
    """Apply centered symmetric probability smoothing within contiguous Recording runs.

    Groups Windows by ``recording_id``, sorts each Recording by ``window_idxs``,
    splits at any Wake gap where ``diff(window_idx) != 1``, and applies ``kernel``
    with run-edge clamping so probabilities never bleed across Recording boundaries
    or Wake gaps. Restores the original row order on return.

    Args:
        probs: 1D predicted positive-class probability array in ``[0.0, 1.0]``.
        recording_ids: 1D per-Window Recording identifiers aligned with ``probs``.
        window_idxs: 1D integer Window indices aligned with ``probs``.
        kernel: Odd-length symmetric non-negative smoothing kernel weights.

    Returns:
        1D ``float64`` smoothed probability array matching ``probs`` shape and row order.

    Raises:
        ValueError: If arrays have mismatched/empty shapes, ``probs`` or ``window_idxs``
            contain invalid values, duplicate ``window_idx`` entries occur within a
            Recording, or ``kernel`` is invalid.
    """
    prob_arr = np.asarray(probs, dtype=np.float64)
    if prob_arr.ndim != 1 or prob_arr.size == 0:
        raise ValueError("probs must be a non-empty 1D array.")
    if not np.all(np.isfinite(prob_arr)) or np.any((prob_arr < 0.0) | (prob_arr > 1.0)):
        raise ValueError("probs must contain finite values in [0.0, 1.0].")

    rec_arr = np.asarray([str(rid) for rid in np.asarray(recording_ids).tolist()], dtype=object)
    win_raw = np.asarray(window_idxs)
    if rec_arr.ndim != 1 or win_raw.ndim != 1:
        raise ValueError("recording_ids and window_idxs must be 1D.")
    if rec_arr.size != prob_arr.size or win_raw.size != prob_arr.size:
        raise ValueError("probs, recording_ids, and window_idxs must have identical length.")
    if not np.issubdtype(win_raw.dtype, np.integer):
        if not np.all(np.isfinite(win_raw)) or not np.all(np.floor(win_raw) == win_raw):
            raise ValueError("window_idxs must contain finite integer values.")
    win_arr = win_raw.astype(np.int64, copy=False)

    norm_kernel = _validate_and_normalize_kernel(kernel)
    radius = norm_kernel.size // 2
    offsets = np.arange(-radius, radius + 1, dtype=np.int64)
    smoothed = np.empty_like(prob_arr, dtype=np.float64)

    rec_to_indices: dict[str, list[int]] = {}
    for idx, rid in enumerate(rec_arr.tolist()):
        rec_to_indices.setdefault(rid, []).append(idx)

    for rec_id, raw_indices in rec_to_indices.items():
        row_indices = np.asarray(raw_indices, dtype=np.intp)
        rec_windows = win_arr[row_indices]
        order = np.argsort(rec_windows, kind="mergesort")
        sorted_rows = row_indices[order]
        sorted_wins = rec_windows[order]

        if sorted_wins.size > 1:
            diffs = np.diff(sorted_wins)
            if np.any(diffs == 0):
                raise ValueError(f"Duplicate window_idx values found in Recording {rec_id!r}.")
            gap_positions = np.flatnonzero(diffs != 1) + 1
            boundaries = [0, *gap_positions.tolist(), int(sorted_wins.size)]
        else:
            boundaries = [0, 1]

        if norm_kernel.size == 1:
            smoothed[sorted_rows] = prob_arr[sorted_rows]
            continue

        for start, end in zip(boundaries[:-1], boundaries[1:]):
            run_rows = sorted_rows[start:end]
            run_probs = prob_arr[run_rows]
            run_len = run_probs.size
            positions = np.arange(run_len, dtype=np.int64)[:, None] + offsets[None, :]
            clamped = np.clip(positions, 0, run_len - 1)
            smoothed[run_rows] = run_probs[clamped] @ norm_kernel

    return smoothed



def calibrate_smoothing_and_threshold(
    val_data: SplitData,
    val_probs: npt.ArrayLike,
    config: Mapping[str, Any],
) -> SmoothingCalibrationResult:
    """Jointly select ``(kernel, threshold)`` strictly on ``val_data`` to maximize Window F1.

    Evaluates each candidate symmetric kernel in ``modeling_v2.postprocessing.smoothing_kernels``
    via ``smooth_recording_probabilities`` (respecting Recording boundaries and Wake gaps) and
    calibrates the F1-maximizing threshold via ``calibrate_f1_threshold``. Ties prefer earlier
    configured kernels (e.g., identity ``[1.0]`` when listed first).

    Args:
        val_data: Validation ``SplitData`` containing labels, ``recording_ids``, and
            ``metadata['window_idx']``.
        val_probs: 1D predicted positive-class probabilities aligned with ``val_data``.
        config: Pipeline configuration dictionary containing ``modeling_v2.postprocessing``.

    Returns:
        ``SmoothingCalibrationResult`` holding the selected kernel, threshold, and F1 score.

    Raises:
        ValueError: If ``val_data`` lacks ``window_idx``, ``val_probs`` is invalid/misaligned,
            or ``modeling_v2.postprocessing`` settings are invalid.
    """
    if "window_idx" not in val_data.metadata.columns:
        raise ValueError("val_data.metadata must contain 'window_idx'.")

    post_cfg: Mapping[str, Any] = config["modeling_v2"]["postprocessing"]
    objective = str(post_cfg.get("objective", "f1"))
    if objective != "f1":
        raise ValueError(f"Unsupported postprocessing objective {objective!r}; expected 'f1'.")

    grid_steps = int(post_cfg["threshold_grid_steps"])
    raw_kernels = post_cfg.get("smoothing_kernels")
    if not isinstance(raw_kernels, Sequence) or isinstance(raw_kernels, (str, bytes)) or not raw_kernels:
        raise ValueError("modeling_v2.postprocessing.smoothing_kernels must be a non-empty sequence.")

    val_probs_arr = np.asarray(val_probs, dtype=np.float64)
    if val_probs_arr.shape != val_data.y.shape:
        raise ValueError(
            f"val_probs shape {val_probs_arr.shape} does not match val_data.y {val_data.y.shape}."
        )
    window_idxs = val_data.metadata["window_idx"].to_numpy()

    best_kernel: list[float] | None = None
    best_threshold = 0.5
    best_f1 = -1.0

    for candidate in raw_kernels:
        norm_kernel = _validate_and_normalize_kernel(candidate)
        smoothed = smooth_recording_probabilities(
            probs=val_probs_arr,
            recording_ids=val_data.recording_ids,
            window_idxs=window_idxs,
            kernel=norm_kernel,
        )
        threshold, f1 = calibrate_f1_threshold(val_data.y, smoothed, grid_steps=grid_steps)
        if best_kernel is None or f1 > best_f1 + _CALIBRATION_TIE_TOLERANCE:
            best_kernel = [float(w) for w in norm_kernel]
            best_threshold = float(threshold)
            best_f1 = float(f1)

    if best_kernel is None:
        raise RuntimeError("Smoothing calibration evaluated zero kernels.")

    return SmoothingCalibrationResult(
        kernel=best_kernel,
        threshold=best_threshold,
        val_f1=best_f1,
    )



def _to_python_scalar(value: Any) -> Any:
    """Convert NumPy scalar values to native Python primitives for JSON safety."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def _normalize_params(params: Mapping[str, Any]) -> dict[str, Any]:
    """Return a plain dict copy of hyperparameter values with native Python scalars."""
    return {str(key): _to_python_scalar(val) for key, val in params.items()}


def _validate_train_val_v2_splits(train_data: SplitData, val_data: SplitData) -> None:
    """Validate non-empty, two-class, feature-aligned ``train`` and ``val`` splits."""
    for split_name, split_data in (("train", train_data), ("val", val_data)):
        if split_data.X.shape[0] == 0:
            raise ValueError(f"Cannot tune XGBoost v2 on an empty {split_name} split.")
        if len(np.unique(split_data.y)) < _REQUIRED_CLASSES:
            raise ValueError(
                f"{split_name}_data.y must contain both negative (0) and positive (1) classes."
            )
    if train_data.X.shape[1] != val_data.X.shape[1]:
        raise ValueError(
            f"Feature count mismatch between train ({train_data.X.shape[1]}) "
            f"and val ({val_data.X.shape[1]})."
        )
    if train_data.feature_names != val_data.feature_names:
        raise ValueError("Feature name alignment mismatch between train_data and val_data.")
    if "window_idx" not in val_data.metadata.columns:
        raise ValueError("val_data.metadata must contain 'window_idx'.")


def _slice_split_features(
    split_data: SplitData,
    selected_indices: Sequence[int],
) -> SplitData:
    """Return a copy of ``split_data`` sliced to ``selected_indices``."""
    indices = list(selected_indices)
    return SplitData(
        X=np.ascontiguousarray(split_data.X[:, indices], dtype=np.float32),
        y=split_data.y.copy(),
        recording_ids=split_data.recording_ids.copy(),
        metadata=split_data.metadata.copy(deep=True),
        feature_names=[str(split_data.feature_names[idx]) for idx in indices],
    )


def _resolve_preliminary_pruning_params(
    pruning_cfg: Mapping[str, Any],
    xgb_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve preliminary pruning XGBoost hyperparameters from config without magic numbers."""
    param_dists: Mapping[str, Any] = xgb_cfg["param_distributions"]

    def _dist_midpoint(key: str) -> Any:
        candidates = param_dists[key]
        return _to_python_scalar(candidates[len(candidates) // 2])

    n_est_max = int(xgb_cfg["n_estimators_max"])
    n_est_cfg = pruning_cfg.get("prelim_n_estimators")
    n_estimators = (
        min(int(n_est_cfg), n_est_max)
        if n_est_cfg is not None
        else min(int(xgb_cfg["early_stopping_rounds"]) * 2, n_est_max)
    )
    return {
        "n_estimators": max(1, n_estimators),
        "max_depth": int(pruning_cfg.get("prelim_max_depth") or _dist_midpoint("max_depth")),
        "learning_rate": float(
            pruning_cfg.get("prelim_learning_rate") or _dist_midpoint("learning_rate")
        ),
        "subsample": float(pruning_cfg.get("prelim_subsample") or _dist_midpoint("subsample")),
        "colsample_bytree": float(
            pruning_cfg.get("prelim_colsample_bytree") or _dist_midpoint("colsample_bytree")
        ),
    }


def _select_pruned_feature_indices(
    train_data: SplitData,
    sample_weight: npt.NDArray[np.float64] | None,
    config: Mapping[str, Any],
) -> list[int]:
    """Run preliminary train-only XGBoost fit to prune zero/low-gain features."""
    n_features = len(train_data.feature_names)
    feat_cfg: Mapping[str, Any] = config["modeling_v2"]["features"]
    pruning_cfg: Mapping[str, Any] = feat_cfg.get("pruning", {})
    if not bool(pruning_cfg.get("enabled", False)):
        return list(range(n_features))

    min_gain_raw = pruning_cfg.get("min_gain_fraction")
    min_gain_fraction = float(min_gain_raw) if min_gain_raw is not None else 0.0
    if min_gain_fraction < 0.0 or min_gain_fraction >= 1.0 or not np.isfinite(min_gain_fraction):
        raise ValueError(
            f"modeling_v2.features.pruning.min_gain_fraction must be in [0, 1), got {min_gain_raw}."
        )

    top_k_raw = pruning_cfg.get("top_k")
    top_k = int(top_k_raw) if top_k_raw is not None else None
    if top_k is not None and top_k < 1:
        raise ValueError(f"modeling_v2.features.pruning.top_k must be >= 1, got {top_k}.")

    xgb_cfg: Mapping[str, Any] = config["modeling_v2"]["xgboost"]
    prelim_params = _resolve_preliminary_pruning_params(pruning_cfg, xgb_cfg)
    prelim = XGBClassifier(
        **prelim_params,
        tree_method=str(xgb_cfg["tree_method"]),
        n_jobs=int(xgb_cfg["n_jobs"]),
        random_state=int(config["seed"]),
    )
    prelim.fit(train_data.X, train_data.y, sample_weight=sample_weight, verbose=False)

    gains = np.asarray(prelim.feature_importances_, dtype=np.float64)
    if gains.size != n_features or float(np.sum(gains)) <= 0.0:
        return list(range(n_features))

    positive_mask = gains > 0.0
    keep_mask = (gains >= min_gain_fraction) if min_gain_fraction > 0.0 else positive_mask.copy()
    if not np.any(keep_mask):
        keep_mask = positive_mask.copy()

    if top_k is not None:
        positive_ranked = [
            int(idx) for idx in np.argsort(-gains, kind="mergesort") if positive_mask[idx]
        ]
        top_positive = positive_ranked[: min(top_k, len(positive_ranked))]
        top_mask = np.zeros(n_features, dtype=np.bool_)
        top_mask[top_positive] = True
        combined_mask = keep_mask & top_mask
        keep_mask = combined_mask if np.any(combined_mask) else top_mask

    selected = np.flatnonzero(keep_mask).tolist()
    if not selected:
        selected = [int(np.argmax(gains))]
    return selected


def _sample_v2_param_grid(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Sample deterministic hyperparameter trials from ``modeling_v2.xgboost``."""
    seed = int(config["seed"])
    xgb_cfg: Mapping[str, Any] = config["modeling_v2"]["xgboost"]
    n_trials = int(xgb_cfg["n_trials"])
    if n_trials < 1:
        raise ValueError(f"modeling_v2.xgboost.n_trials must be >= 1, got {n_trials}.")

    raw_distributions: Mapping[str, Any] = xgb_cfg["param_distributions"]
    if not raw_distributions:
        raise ValueError("modeling_v2.xgboost.param_distributions must be non-empty.")

    param_distributions: dict[str, list[Any]] = {}
    for param_name, candidates in raw_distributions.items():
        if not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes)):
            raise ValueError(
                f"Expected sequence of candidates for {param_name!r}, got {type(candidates).__name__}."
            )
        candidate_list = [_to_python_scalar(item) for item in candidates]
        if not candidate_list:
            raise ValueError(f"Candidate list for hyperparameter {param_name!r} is empty.")
        param_distributions[str(param_name)] = candidate_list

    sampler = ParameterSampler(param_distributions, n_iter=n_trials, random_state=seed)
    return [_normalize_params(sampled) for sampled in sampler]


def tune_xgboost_v2(
    train_data: SplitData,
    val_data: SplitData,
    config: Mapping[str, Any],
) -> XGBV2TrainingResult:
    """Tune a single regularized v2 ``XGBClassifier`` with train-only pruning and val smoothing.

    Optionally prunes low-gain features strictly via a preliminary ``train_data`` fit,
    optionally weights ``train_data`` Windows so every Recording contributes equally,
    runs seeded ``ParameterSampler`` random search with early stopping on ``val_data``
    PR-AUC, and jointly calibrates ``(smoothing_kernel, threshold)`` strictly on
    ``val_data``. Never accesses ``test`` data.

    Args:
        train_data: Training ``SplitData`` with v2 features and binary labels.
        val_data: Validation ``SplitData`` aligned with ``train_data``.
        config: Pipeline configuration dictionary containing ``modeling_v2``.

    Returns:
        ``XGBV2TrainingResult`` holding the best model, hyperparameters, selected
        features, calibrated smoothing kernel and threshold, and per-trial metrics.

    Raises:
        ValueError: If splits are invalid/misaligned or ``modeling_v2`` settings are invalid.
    """
    _validate_train_val_v2_splits(train_data, val_data)

    seed = int(config["seed"])
    xgb_cfg: Mapping[str, Any] = config["modeling_v2"]["xgboost"]
    early_stopping_rounds = int(xgb_cfg["early_stopping_rounds"])
    n_estimators_max = int(xgb_cfg["n_estimators_max"])
    if early_stopping_rounds < 1:
        raise ValueError(f"early_stopping_rounds must be >= 1, got {early_stopping_rounds}.")
    if n_estimators_max < 1:
        raise ValueError(f"n_estimators_max must be >= 1, got {n_estimators_max}.")

    use_balanced_weights = bool(xgb_cfg.get("recording_balanced_weights", False))
    sample_weight = (
        compute_recording_balanced_weights(train_data.recording_ids)
        if use_balanced_weights
        else None
    )

    pruning_cfg: Mapping[str, Any] = config["modeling_v2"]["features"].get("pruning", {})
    pruning_enabled = bool(pruning_cfg.get("enabled", False))
    n_input_features = len(train_data.feature_names)
    selected_indices = _select_pruned_feature_indices(train_data, sample_weight, config)

    train_fit = _slice_split_features(train_data, selected_indices)
    val_fit = _slice_split_features(val_data, selected_indices)

    fixed_xgb_params: dict[str, Any] = {
        "n_estimators": n_estimators_max,
        "early_stopping_rounds": early_stopping_rounds,
        "eval_metric": str(xgb_cfg["eval_metric"]),
        "tree_method": str(xgb_cfg["tree_method"]),
        "n_jobs": int(xgb_cfg["n_jobs"]),
        "random_state": seed,
    }

    param_candidates = _sample_v2_param_grid(config)
    trials: list[XGBTrialResult] = []
    best_model: XGBClassifier | None = None
    best_trial: XGBTrialResult | None = None
    best_val_probs: npt.NDArray[np.float64] | None = None

    for trial_idx, params in enumerate(param_candidates):
        model = XGBClassifier(**{**fixed_xgb_params, **params})
        model.fit(
            train_fit.X,
            train_fit.y,
            sample_weight=sample_weight,
            eval_set=[(val_fit.X, val_fit.y)],
            verbose=False,
        )
        train_probs = np.asarray(model.predict_proba(train_fit.X)[:, 1], dtype=np.float64)
        val_probs = np.asarray(model.predict_proba(val_fit.X)[:, 1], dtype=np.float64)

        trial_result = XGBTrialResult(
            trial_idx=trial_idx,
            params=_normalize_params(params),
            best_iteration=int(model.best_iteration),
            train_pr_auc=float(average_precision_score(train_fit.y, train_probs)),
            val_pr_auc=float(average_precision_score(val_fit.y, val_probs)),
            val_roc_auc=float(roc_auc_score(val_fit.y, val_probs)),
        )
        trials.append(trial_result)

        if best_trial is None or trial_result.val_pr_auc > best_trial.val_pr_auc:
            best_model = model
            best_trial = trial_result
            best_val_probs = val_probs

    if best_model is None or best_trial is None or best_val_probs is None:
        raise RuntimeError("XGBoost v2 tuning completed zero trials.")

    grid_steps = int(config["modeling_v2"]["postprocessing"]["threshold_grid_steps"])
    raw_threshold, _ = calibrate_f1_threshold(val_fit.y, best_val_probs, grid_steps=grid_steps)
    smoothing_cal = calibrate_smoothing_and_threshold(val_fit, best_val_probs, config)

    ranked_trials = sorted(
        trials,
        key=lambda trial: (-trial.val_pr_auc, trial.trial_idx),
    )

    return XGBV2TrainingResult(
        best_model=best_model,
        best_params=dict(best_trial.params),
        best_iteration=best_trial.best_iteration,
        best_val_pr_auc=best_trial.val_pr_auc,
        raw_calibrated_threshold=raw_threshold,
        smoothing_kernel=list(smoothing_cal.kernel),
        calibrated_threshold=smoothing_cal.threshold,
        smoothed_val_f1=smoothing_cal.val_f1,
        selected_feature_names=list(train_fit.feature_names),
        n_input_features=n_input_features,
        recording_balanced_weights=use_balanced_weights,
        pruning_enabled=pruning_enabled,
        trials=ranked_trials,
    )



def resolve_xgb_v2_model_path(config: Mapping[str, Any]) -> Path:
    """Resolve the output path for the best XGBoost v2 model JSON from config.

    Args:
        config: Pipeline configuration dictionary loaded from ``config.yaml``.

    Returns:
        Resolved ``Path`` combining ``modeling_v2.paths.model_dir`` and
        ``modeling_v2.paths.xgb_model_filename``.
    """
    paths_cfg: Mapping[str, Any] = config["modeling_v2"]["paths"]
    return Path(str(paths_cfg["model_dir"])) / str(paths_cfg["xgb_model_filename"])


def resolve_xgb_v2_trials_path(config: Mapping[str, Any]) -> Path:
    """Resolve the output path for the XGBoost v2 trials JSON from config.

    Args:
        config: Pipeline configuration dictionary loaded from ``config.yaml``.

    Returns:
        Resolved ``Path`` configured at ``modeling_v2.paths.trials_path``.
    """
    paths_cfg: Mapping[str, Any] = config["modeling_v2"]["paths"]
    return Path(str(paths_cfg["trials_path"]))


def _v2_metadata_path(model_path: Path) -> Path:
    """Return the companion ``.metadata.json`` path for ``model_path``."""
    return model_path.with_name(f"{model_path.stem}.metadata.json")


def _write_json_file(json_path: Path, payload: Mapping[str, Any]) -> Path:
    """Write ``payload`` as indented UTF-8 JSON, creating parent directories if needed."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return json_path


def _read_json_file(json_path: Path, label: str) -> dict[str, Any]:
    """Read a JSON file and validate that it parses to a JSON object."""
    if not json_path.is_file():
        raise FileNotFoundError(f"{label} not found: {json_path}")
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected JSON object in {json_path}, got {type(loaded).__name__}.")
    return loaded


def save_xgb_v2_model(artifact: XGBV2ModelArtifact, output_path: str | Path) -> Path:
    """Persist an ``XGBV2ModelArtifact`` as native XGBoost JSON plus metadata JSON.

    Args:
        artifact: Fitted v2 model, smoothing kernel, and threshold metadata bundle.
        output_path: Destination path for the XGBoost JSON model file.

    Returns:
        Resolved ``Path`` where the XGBoost JSON model was written.
    """
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    artifact.model.save_model(dest)

    metadata_payload = {
        "feature_names": [str(name) for name in artifact.feature_names],
        "smoothing_kernel": [float(w) for w in artifact.smoothing_kernel],
        "calibrated_threshold": float(artifact.calibrated_threshold),
        "raw_calibrated_threshold": float(artifact.raw_calibrated_threshold),
        "best_val_pr_auc": float(artifact.best_val_pr_auc),
        "smoothed_val_f1": float(artifact.smoothed_val_f1),
        "best_iteration": int(artifact.best_iteration),
        "best_params": _normalize_params(artifact.best_params),
        "seed": int(artifact.seed),
        "recording_balanced_weights": bool(artifact.recording_balanced_weights),
        "pruning_enabled": bool(artifact.pruning_enabled),
    }
    _write_json_file(_v2_metadata_path(dest), metadata_payload)
    return dest


def load_xgb_v2_model(model_path: str | Path) -> XGBV2ModelArtifact:
    """Load an ``XGBV2ModelArtifact`` from native XGBoost JSON and companion metadata JSON.

    Args:
        model_path: Path to the saved XGBoost v2 JSON model file.

    Returns:
        Loaded ``XGBV2ModelArtifact`` instance.

    Raises:
        FileNotFoundError: If ``model_path`` or its companion metadata JSON does not exist.
        ValueError: If metadata JSON is malformed or missing required keys.
    """
    src = Path(model_path)
    if not src.is_file():
        raise FileNotFoundError(f"XGBoost v2 model artifact not found: {src}")
    meta_path = _v2_metadata_path(src)
    metadata = _read_json_file(meta_path, "XGBoost v2 model metadata")

    missing_keys = [key for key in _REQUIRED_V2_METADATA_KEYS if key not in metadata]
    if missing_keys:
        raise ValueError(f"Missing keys in {meta_path}: {missing_keys}.")

    raw_params = metadata["best_params"]
    if not isinstance(raw_params, Mapping):
        raise ValueError(f"Expected JSON object for 'best_params' in {meta_path}.")
    raw_features = metadata["feature_names"]
    if not isinstance(raw_features, list) or not raw_features:
        raise ValueError(f"Expected non-empty JSON list for 'feature_names' in {meta_path}.")
    raw_kernel = metadata["smoothing_kernel"]
    if not isinstance(raw_kernel, list):
        raise ValueError(f"Expected JSON list for 'smoothing_kernel' in {meta_path}.")
    norm_kernel = [float(w) for w in _validate_and_normalize_kernel(raw_kernel)]

    model = XGBClassifier()
    model.load_model(src)

    return XGBV2ModelArtifact(
        model=model,
        calibrated_threshold=float(metadata["calibrated_threshold"]),
        raw_calibrated_threshold=float(metadata["raw_calibrated_threshold"]),
        smoothing_kernel=norm_kernel,
        best_val_pr_auc=float(metadata["best_val_pr_auc"]),
        smoothed_val_f1=float(metadata["smoothed_val_f1"]),
        best_iteration=int(metadata["best_iteration"]),
        best_params=_normalize_params(raw_params),
        feature_names=[str(name) for name in raw_features],
        seed=int(metadata["seed"]),
        recording_balanced_weights=bool(metadata["recording_balanced_weights"]),
        pruning_enabled=bool(metadata["pruning_enabled"]),
    )


def save_xgb_v2_trials(result: XGBV2TrainingResult, output_path: str | Path) -> Path:
    """Persist XGBoost v2 random search summary, smoothing selection, and trial history.

    Args:
        result: Completed ``XGBV2TrainingResult`` from ``tune_xgboost_v2``.
        output_path: Destination JSON file path (e.g., ``outputs/xgb_v2_trials.json``).

    Returns:
        Resolved ``Path`` where the trials JSON was written.
    """
    payload = {
        "best_val_pr_auc": float(result.best_val_pr_auc),
        "best_iteration": int(result.best_iteration),
        "raw_calibrated_threshold": float(result.raw_calibrated_threshold),
        "smoothing_kernel": [float(w) for w in result.smoothing_kernel],
        "calibrated_threshold": float(result.calibrated_threshold),
        "smoothed_val_f1": float(result.smoothed_val_f1),
        "best_params": _normalize_params(result.best_params),
        "n_input_features": int(result.n_input_features),
        "n_selected_features": len(result.selected_feature_names),
        "selected_feature_names": list(result.selected_feature_names),
        "recording_balanced_weights": bool(result.recording_balanced_weights),
        "pruning_enabled": bool(result.pruning_enabled),
        "n_trials": len(result.trials),
        "trials": [
            {
                "trial_idx": int(trial.trial_idx),
                "params": _normalize_params(trial.params),
                "best_iteration": int(trial.best_iteration),
                "train_pr_auc": float(trial.train_pr_auc),
                "val_pr_auc": float(trial.val_pr_auc),
                "val_roc_auc": float(trial.val_roc_auc),
            }
            for trial in result.trials
        ],
    }
    return _write_json_file(Path(output_path), payload)


def load_xgb_v2_trials(trials_path: str | Path) -> dict[str, Any]:
    """Load persisted XGBoost v2 trials JSON from disk.

    Args:
        trials_path: Path to the saved v2 trials JSON file.

    Returns:
        Parsed trials dictionary.

    Raises:
        FileNotFoundError: If ``trials_path`` does not exist.
        ValueError: If the file does not contain a valid trials JSON object.
    """
    src = Path(trials_path)
    loaded = _read_json_file(src, "XGBoost v2 trials JSON")
    if not isinstance(loaded.get("trials"), list):
        raise ValueError(f"Expected 'trials' list in {src}.")
    return loaded

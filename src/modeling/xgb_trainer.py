"""XGBoost bounded random search tuning, F1 threshold calibration, and persistence."""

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

_REQUIRED_CLASSES = 2
_REQUIRED_MODEL_METADATA_KEYS: tuple[str, ...] = (
    "calibrated_threshold",
    "best_val_pr_auc",
    "best_iteration",
    "best_params",
    "feature_names",
    "seed",
)


@dataclass(frozen=True)
class XGBTrialResult:
    """Metrics and hyperparameters recorded for a single XGBoost search trial.

    Attributes:
        trial_idx: Zero-based trial index within the random search.
        params: Hyperparameter dictionary evaluated in this trial.
        best_iteration: Zero-based boosting iteration selected by early stopping.
        train_pr_auc: Precision-Recall AUC evaluated on the ``train`` split.
        val_pr_auc: Precision-Recall AUC evaluated on the ``val`` split.
        val_roc_auc: ROC AUC evaluated on the ``val`` split.
    """

    trial_idx: int
    params: dict[str, Any]
    best_iteration: int
    train_pr_auc: float
    val_pr_auc: float
    val_roc_auc: float


@dataclass(frozen=True)
class XGBModelArtifact:
    """Persisted XGBoost model and calibrated threshold metadata bundle.

    Attributes:
        model: Fitted ``xgboost.XGBClassifier`` estimator.
        calibrated_threshold: Binary probability threshold calibrated on ``val`` for max F1.
        best_val_pr_auc: Validation PR-AUC achieved by ``model``.
        best_iteration: Early-stopped ``best_iteration`` of ``model``.
        best_params: Winning trial hyperparameter dictionary.
        feature_names: Ordered feature names expected by ``model``.
        seed: Random seed recorded from ``config.yaml``.
    """

    model: XGBClassifier
    calibrated_threshold: float
    best_val_pr_auc: float
    best_iteration: int
    best_params: dict[str, Any]
    feature_names: list[str]
    seed: int


@dataclass(frozen=True)
class XGBTrainingResult:
    """Complete result from XGBoost random search tuning and threshold calibration.

    Attributes:
        best_model: Fitted ``xgboost.XGBClassifier`` achieving the highest ``val`` PR-AUC.
        best_params: Hyperparameter dictionary of the winning trial.
        best_iteration: Early-stopped ``best_iteration`` of the winning trial.
        best_val_pr_auc: Highest ``val`` PR-AUC achieved across all trials.
        calibrated_threshold: Binary probability threshold calibrated on ``val`` for max F1.
        trials: List of ``XGBTrialResult`` records ranked descending by ``val_pr_auc``.
    """

    best_model: XGBClassifier
    best_params: dict[str, Any]
    best_iteration: int
    best_val_pr_auc: float
    calibrated_threshold: float
    trials: list[XGBTrialResult]

    def to_artifact(self, feature_names: Sequence[str], seed: int) -> XGBModelArtifact:
        """Build an ``XGBModelArtifact`` persistence bundle from this training result.

        Args:
            feature_names: Ordered feature names aligned with the training matrix.
            seed: Random seed recorded from ``config.yaml``.

        Returns:
            Populated ``XGBModelArtifact`` ready for ``save_xgb_model``.
        """
        return XGBModelArtifact(
            model=self.best_model,
            calibrated_threshold=self.calibrated_threshold,
            best_val_pr_auc=self.best_val_pr_auc,
            best_iteration=self.best_iteration,
            best_params=dict(self.best_params),
            feature_names=[str(name) for name in feature_names],
            seed=int(seed),
        )


def _to_python_scalar(value: Any) -> Any:
    """Convert NumPy scalar values to native Python primitives for JSON safety."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def _normalize_params(params: Mapping[str, Any]) -> dict[str, Any]:
    """Return a plain dict copy of hyperparameter values with native Python scalars."""
    return {str(key): _to_python_scalar(val) for key, val in params.items()}


def _validate_train_val_splits(train_data: SplitData, val_data: SplitData) -> None:
    """Verify non-empty, two-class, feature-aligned ``train`` and ``val`` splits."""
    for split_name, split_data in (("train", train_data), ("val", val_data)):
        if split_data.X.shape[0] == 0:
            raise ValueError(f"Cannot tune XGBoost on an empty {split_name} split.")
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


def sample_xgb_param_grid(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Sample bounded XGBoost hyperparameter configurations deterministically.

    Draws ``n_trials`` candidate configurations via ``sklearn.model_selection.ParameterSampler``
    over ``modeling.xgboost.param_distributions`` seeded by ``config['seed']``.

    Args:
        config: Pipeline configuration dictionary loaded from ``config.yaml``.

    Returns:
        List of hyperparameter dictionaries ready to pass to ``xgboost.XGBClassifier``.

    Raises:
        ValueError: If ``n_trials < 1`` or ``param_distributions`` is empty or contains
            an empty candidate sequence.
    """
    seed = int(config["seed"])
    xgb_cfg: Mapping[str, Any] = config["modeling"]["xgboost"]
    n_trials = int(xgb_cfg["n_trials"])
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}.")

    raw_distributions: Mapping[str, Any] = xgb_cfg["param_distributions"]
    if not raw_distributions:
        raise ValueError("modeling.xgboost.param_distributions must be non-empty.")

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


def _fit_single_xgb_trial(
    trial_idx: int,
    params: Mapping[str, Any],
    train_data: SplitData,
    val_data: SplitData,
    fixed_xgb_params: Mapping[str, Any],
) -> tuple[XGBClassifier, XGBTrialResult, npt.NDArray[np.float64]]:
    """Fit one ``XGBClassifier`` candidate with ``val`` early stopping and compute metrics."""
    merged_params = {**fixed_xgb_params, **params}
    model = XGBClassifier(**merged_params)
    model.fit(
        train_data.X,
        train_data.y,
        eval_set=[(val_data.X, val_data.y)],
        verbose=False,
    )

    train_probs = np.asarray(model.predict_proba(train_data.X)[:, 1], dtype=np.float64)
    val_probs = np.asarray(model.predict_proba(val_data.X)[:, 1], dtype=np.float64)

    trial_result = XGBTrialResult(
        trial_idx=trial_idx,
        params=_normalize_params(params),
        best_iteration=int(model.best_iteration),
        train_pr_auc=float(average_precision_score(train_data.y, train_probs)),
        val_pr_auc=float(average_precision_score(val_data.y, val_probs)),
        val_roc_auc=float(roc_auc_score(val_data.y, val_probs)),
    )
    return model, trial_result, val_probs


def tune_xgboost(
    train_data: SplitData,
    val_data: SplitData,
    config: Mapping[str, Any],
) -> XGBTrainingResult:
    """Run seeded XGBoost random search on ``train_data`` with ``val_data`` early stopping.

    Samples hyperparameter candidates from ``config['modeling']['xgboost']``, fits each
    ``XGBClassifier`` strictly on ``train_data`` with early stopping monitored on
    ``val_data``, selects the trial achieving the highest ``val`` PR-AUC
    (``average_precision_score``), and calibrates the binary decision threshold on
    ``val_data`` for maximum F1 via ``calibrate_f1_threshold``.

    Never accesses ``test`` data.

    Args:
        train_data: Training ``SplitData`` containing scaled features and binary labels.
        val_data: Validation ``SplitData`` used for early stopping, model selection,
            and F1 threshold calibration.
        config: Pipeline configuration dictionary loaded from ``config.yaml``.

    Returns:
        ``XGBTrainingResult`` holding the best fitted model, hyperparameters, metrics,
        calibrated threshold, and per-trial history.

    Raises:
        ValueError: If splits are empty, lack both classes, have mismatched features, or
            configured tuning/calibration parameters are invalid.
    """
    _validate_train_val_splits(train_data, val_data)

    seed = int(config["seed"])
    xgb_cfg: Mapping[str, Any] = config["modeling"]["xgboost"]
    early_stopping_rounds = int(xgb_cfg["early_stopping_rounds"])
    n_estimators_max = int(xgb_cfg["n_estimators_max"])
    if early_stopping_rounds < 1:
        raise ValueError(f"early_stopping_rounds must be >= 1, got {early_stopping_rounds}.")
    if n_estimators_max < 1:
        raise ValueError(f"n_estimators_max must be >= 1, got {n_estimators_max}.")

    cal_cfg: Mapping[str, Any] = config["modeling"]["calibration"]
    cal_objective = str(cal_cfg["objective"])
    if cal_objective != "f1":
        raise ValueError(f"Unsupported calibration objective {cal_objective!r}; expected 'f1'.")
    grid_steps = int(cal_cfg["threshold_grid_steps"])

    fixed_xgb_params: dict[str, Any] = {
        "n_estimators": n_estimators_max,
        "early_stopping_rounds": early_stopping_rounds,
        "eval_metric": str(xgb_cfg["eval_metric"]),
        "tree_method": str(xgb_cfg["tree_method"]),
        "n_jobs": int(xgb_cfg["n_jobs"]),
        "random_state": seed,
    }

    param_candidates = sample_xgb_param_grid(config)

    trials: list[XGBTrialResult] = []
    best_model: XGBClassifier | None = None
    best_trial: XGBTrialResult | None = None
    best_val_probs: npt.NDArray[np.float64] | None = None

    for trial_idx, params in enumerate(param_candidates):
        model, trial_result, val_probs = _fit_single_xgb_trial(
            trial_idx=trial_idx,
            params=params,
            train_data=train_data,
            val_data=val_data,
            fixed_xgb_params=fixed_xgb_params,
        )
        trials.append(trial_result)

        if best_trial is None or trial_result.val_pr_auc > best_trial.val_pr_auc:
            best_model = model
            best_trial = trial_result
            best_val_probs = val_probs

    if best_model is None or best_trial is None or best_val_probs is None:
        raise RuntimeError("XGBoost tuning completed zero trials.")

    calibrated_threshold, _ = calibrate_f1_threshold(
        val_data.y,
        best_val_probs,
        grid_steps=grid_steps,
    )
    ranked_trials = sorted(
        trials,
        key=lambda trial: (-trial.val_pr_auc, trial.trial_idx),
    )

    return XGBTrainingResult(
        best_model=best_model,
        best_params=dict(best_trial.params),
        best_iteration=best_trial.best_iteration,
        best_val_pr_auc=best_trial.val_pr_auc,
        calibrated_threshold=calibrated_threshold,
        trials=ranked_trials,
    )


def resolve_xgb_model_path(config: Mapping[str, Any]) -> Path:
    """Resolve the output path for the best XGBoost model JSON from config.

    Args:
        config: Pipeline configuration dictionary loaded from ``config.yaml``.

    Returns:
        Resolved ``Path`` combining ``modeling.paths.model_dir`` and
        ``modeling.paths.xgb_model_filename``.
    """
    paths_cfg: Mapping[str, Any] = config["modeling"]["paths"]
    return Path(str(paths_cfg["model_dir"])) / str(paths_cfg["xgb_model_filename"])


def resolve_xgb_trials_path(config: Mapping[str, Any]) -> Path:
    """Resolve the output path for the XGBoost random search trials JSON from config.

    Args:
        config: Pipeline configuration dictionary loaded from ``config.yaml``.

    Returns:
        Resolved ``Path`` configured at ``modeling.paths.trials_path``.
    """
    paths_cfg: Mapping[str, Any] = config["modeling"]["paths"]
    return Path(str(paths_cfg["trials_path"]))


def _metadata_path_for_model(model_path: Path) -> Path:
    """Return the companion metadata JSON path associated with ``model_path``."""
    return model_path.with_name(f"{model_path.stem}.metadata.json")


def _write_json_object(json_path: Path, payload: Mapping[str, Any]) -> Path:
    """Write ``payload`` as formatted UTF-8 JSON, creating parent directories if needed."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return json_path


def _read_json_object(json_path: Path, missing_label: str) -> dict[str, Any]:
    """Read a JSON file and validate that it parses into a JSON object."""
    if not json_path.is_file():
        raise FileNotFoundError(f"{missing_label} not found: {json_path}")
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected JSON object in {json_path}, got {type(loaded).__name__}.")
    return loaded


def save_xgb_model(artifact: XGBModelArtifact, output_path: str | Path) -> Path:
    """Persist an ``XGBModelArtifact`` as native XGBoost JSON plus companion metadata JSON.

    Args:
        artifact: Fitted XGBoost model and threshold metadata bundle.
        output_path: Destination path for the XGBoost JSON model file.

    Returns:
        Resolved ``Path`` where the XGBoost JSON model was written.
    """
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    artifact.model.save_model(dest)

    metadata_payload = {
        "calibrated_threshold": float(artifact.calibrated_threshold),
        "best_val_pr_auc": float(artifact.best_val_pr_auc),
        "best_iteration": int(artifact.best_iteration),
        "best_params": _normalize_params(artifact.best_params),
        "feature_names": [str(name) for name in artifact.feature_names],
        "seed": int(artifact.seed),
    }
    _write_json_object(_metadata_path_for_model(dest), metadata_payload)
    return dest


def load_xgb_model(model_path: str | Path) -> XGBModelArtifact:
    """Load an ``XGBModelArtifact`` from native XGBoost JSON and companion metadata JSON.

    Args:
        model_path: Path to the saved XGBoost JSON model file.

    Returns:
        Loaded ``XGBModelArtifact`` instance.

    Raises:
        FileNotFoundError: If ``model_path`` or its companion metadata JSON does not exist.
        ValueError: If the metadata JSON is malformed or missing required fields.
    """
    src = Path(model_path)
    if not src.is_file():
        raise FileNotFoundError(f"XGBoost model artifact not found: {src}")
    meta_path = _metadata_path_for_model(src)
    metadata = _read_json_object(meta_path, "XGBoost model metadata")

    missing_keys = [key for key in _REQUIRED_MODEL_METADATA_KEYS if key not in metadata]
    if missing_keys:
        raise ValueError(f"Missing keys in {meta_path}: {missing_keys}.")

    raw_params = metadata["best_params"]
    if not isinstance(raw_params, Mapping):
        raise ValueError(
            f"Expected JSON object for 'best_params' in {meta_path}, got {type(raw_params).__name__}."
        )
    raw_feature_names = metadata["feature_names"]
    if not isinstance(raw_feature_names, list):
        raise ValueError(
            f"Expected JSON list for 'feature_names' in {meta_path}, "
            f"got {type(raw_feature_names).__name__}."
        )

    model = XGBClassifier()
    model.load_model(src)

    return XGBModelArtifact(
        model=model,
        calibrated_threshold=float(metadata["calibrated_threshold"]),
        best_val_pr_auc=float(metadata["best_val_pr_auc"]),
        best_iteration=int(metadata["best_iteration"]),
        best_params=_normalize_params(raw_params),
        feature_names=[str(name) for name in raw_feature_names],
        seed=int(metadata["seed"]),
    )


def save_xgb_trials(result: XGBTrainingResult, output_path: str | Path) -> Path:
    """Persist XGBoost random search summary and per-trial metrics to JSON.

    Args:
        result: Completed ``XGBTrainingResult`` from ``tune_xgboost``.
        output_path: Destination JSON file path (e.g., ``outputs/xgb_trials.json``).

    Returns:
        Resolved ``Path`` where the trials JSON was written.
    """
    dest = Path(output_path)
    payload = {
        "best_val_pr_auc": float(result.best_val_pr_auc),
        "best_iteration": int(result.best_iteration),
        "calibrated_threshold": float(result.calibrated_threshold),
        "best_params": _normalize_params(result.best_params),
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
    return _write_json_object(dest, payload)


def load_xgb_trials(trials_path: str | Path) -> dict[str, Any]:
    """Load persisted XGBoost random search trials JSON from disk.

    Args:
        trials_path: Path to the saved trials JSON file.

    Returns:
        Parsed trials dictionary.

    Raises:
        FileNotFoundError: If ``trials_path`` does not exist.
        ValueError: If the file does not contain a valid trials JSON object.
    """
    src = Path(trials_path)
    loaded = _read_json_object(src, "XGBoost trials JSON")
    if not isinstance(loaded.get("trials"), list):
        raise ValueError(f"Expected 'trials' list in {src}.")
    return loaded

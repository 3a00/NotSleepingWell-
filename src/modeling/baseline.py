"""Logistic Regression baseline training, F1 threshold calibration, and persistence."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib  # type: ignore[import-untyped]
import numpy as np
import numpy.typing as npt
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]

from src.modeling.dataset import SplitData

_REQUIRED_CLASSES = 2
_TIE_TOLERANCE = 1e-12


@dataclass(frozen=True)
class LogisticBaselineArtifact:
    """Persisted Logistic Regression baseline model and threshold metadata.

    Attributes:
        model: Fitted ``sklearn.linear_model.LogisticRegression`` estimator.
        calibrated_threshold: Binary probability threshold calibrated on ``val`` for max F1.
        val_f1: F1 score achieved on ``val`` at ``calibrated_threshold``.
        feature_names: Ordered feature names expected by ``model``.
        seed: Random seed recorded from ``config.yaml``.
        hyperparameters: Logistic Regression hyperparameter dictionary from ``config.yaml``.
    """

    model: LogisticRegression
    calibrated_threshold: float
    val_f1: float
    feature_names: list[str]
    seed: int
    hyperparameters: dict[str, Any]


def train_logistic_baseline(
    train_data: SplitData,
    config: Mapping[str, Any],
) -> LogisticRegression:
    """Fit a deterministic ``LogisticRegression`` baseline strictly on ``train_data``.

    Args:
        train_data: Training ``SplitData`` containing scaled feature matrix ``X``
            and binary labels ``y``.
        config: Pipeline configuration dictionary loaded from ``config.yaml``.

    Returns:
        Fitted ``sklearn.linear_model.LogisticRegression`` estimator.

    Raises:
        ValueError: If ``train_data`` is empty or does not contain both classes.
    """
    if train_data.X.shape[0] == 0:
        raise ValueError("Cannot train LogisticRegression on an empty train split.")
    if len(np.unique(train_data.y)) < _REQUIRED_CLASSES:
        raise ValueError("train_data.y must contain both negative (0) and positive (1) classes.")

    seed = int(config["seed"])
    lr_cfg: Mapping[str, Any] = config["modeling"]["logistic_regression"]

    model = LogisticRegression(
        C=float(lr_cfg["C"]),
        max_iter=int(lr_cfg["max_iter"]),
        class_weight=lr_cfg["class_weight"],
        solver=str(lr_cfg["solver"]),
        random_state=seed,
    )
    model.fit(train_data.X, train_data.y)
    return model


def calibrate_f1_threshold(
    y_true: npt.ArrayLike,
    y_prob: npt.ArrayLike,
    grid_steps: int,
) -> tuple[float, float]:
    """Select the binary decision threshold maximizing F1 over a uniform grid.

    Evaluates ``grid_steps`` evenly spaced candidate thresholds strictly inside
    ``(0, 1)`` using ``y_prob >= threshold`` and returns the threshold achieving
    the highest F1 score (breaking ties by selecting the midpoint of optimal
    thresholds).

    Args:
        y_true: Ground-truth binary labels of shape ``(n_windows,)``.
        y_prob: Predicted positive-class probabilities of shape ``(n_windows,)``.
        grid_steps: Number of uniform threshold grid points (must be ``>= 1``).

    Returns:
        Tuple ``(best_threshold, best_f1)`` as Python floats.

    Raises:
        ValueError: If ``grid_steps < 1``, arrays are empty or mismatched in shape,
            or ``y_prob`` contains non-finite values.
    """
    if grid_steps < 1:
        raise ValueError(f"grid_steps must be >= 1, got {grid_steps}.")

    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)

    if y_true_arr.ndim != 1 or y_prob_arr.ndim != 1:
        raise ValueError("y_true and y_prob must be 1D arrays.")
    if y_true_arr.size == 0:
        raise ValueError("y_true and y_prob must be non-empty.")
    if y_true_arr.shape != y_prob_arr.shape:
        raise ValueError(
            f"Shape mismatch: y_true has {y_true_arr.shape}, y_prob has {y_prob_arr.shape}."
        )
    if not np.all(np.isfinite(y_prob_arr)):
        raise ValueError("y_prob contains non-finite (NaN/Inf) values.")

    thresholds = np.linspace(0.0, 1.0, grid_steps + 2, dtype=np.float64)[1:-1]

    preds = y_prob_arr[:, None] >= thresholds[None, :]
    pos_mask = (y_true_arr == 1)[:, None]
    neg_mask = ~pos_mask

    tp = np.sum(preds & pos_mask, axis=0, dtype=np.float64)
    fp = np.sum(preds & neg_mask, axis=0, dtype=np.float64)
    fn = np.sum((~preds) & pos_mask, axis=0, dtype=np.float64)

    denom = 2.0 * tp + fp + fn
    f1_scores = np.divide(
        2.0 * tp,
        denom,
        out=np.zeros_like(denom, dtype=np.float64),
        where=denom > 0.0,
    )

    best_f1 = float(np.max(f1_scores))
    best_indices = np.flatnonzero(f1_scores >= best_f1 - _TIE_TOLERANCE)
    mid_idx = int(best_indices[len(best_indices) // 2])
    return float(thresholds[mid_idx]), best_f1


def resolve_baseline_model_path(config: Mapping[str, Any]) -> Path:
    """Resolve the output ``.joblib`` path for the Logistic Regression baseline from config.

    Args:
        config: Pipeline configuration dictionary loaded from ``config.yaml``.

    Returns:
        Resolved ``Path`` combining ``modeling.paths.model_dir`` and
        ``modeling.paths.logreg_model_filename``.
    """
    paths_cfg: Mapping[str, Any] = config["modeling"]["paths"]
    return Path(str(paths_cfg["model_dir"])) / str(paths_cfg["logreg_model_filename"])


def save_logistic_baseline(
    artifact: LogisticBaselineArtifact,
    output_path: str | Path,
) -> Path:
    """Persist a ``LogisticBaselineArtifact`` to disk via ``joblib``.

    Args:
        artifact: Baseline model and threshold metadata artifact.
        output_path: Destination ``.joblib`` file path.

    Returns:
        Resolved ``Path`` where the artifact was written.
    """
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, dest)
    return dest


def load_logistic_baseline(model_path: str | Path) -> LogisticBaselineArtifact:
    """Load a persisted ``LogisticBaselineArtifact`` from disk via ``joblib``.

    Args:
        model_path: Path to the saved ``.joblib`` artifact.

    Returns:
        Loaded ``LogisticBaselineArtifact`` instance.

    Raises:
        FileNotFoundError: If ``model_path`` does not exist.
        ValueError: If the loaded object is not a ``LogisticBaselineArtifact``.
    """
    src = Path(model_path)
    if not src.is_file():
        raise FileNotFoundError(f"Baseline model artifact not found: {src}")
    loaded = joblib.load(src)
    if not isinstance(loaded, LogisticBaselineArtifact):
        raise ValueError(
            f"Expected LogisticBaselineArtifact in {src}, got {type(loaded).__name__}."
        )
    return loaded


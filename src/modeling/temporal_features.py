"""Within-Recording normalization, Wake-gap-safe temporal context, and split helpers."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.stats import rankdata  # type: ignore[import-untyped]

from src.modeling.dataset import SplitData

_CONSTANT_RANK_VALUE = 0.5


def _validate_split_data(split_data: SplitData, label: str = "split_data") -> None:
    """Validate shapes, lengths, and finiteness of a ``SplitData`` instance."""
    n_rows = split_data.X.shape[0]
    if split_data.X.ndim != 2:
        raise ValueError(f"{label}.X must be 2D, got shape {split_data.X.shape}.")
    if n_rows == 0:
        raise ValueError(f"{label} must contain at least one Window.")
    if split_data.X.shape[1] != len(split_data.feature_names):
        raise ValueError(
            f"{label} feature count mismatch: X has {split_data.X.shape[1]} columns, "
            f"feature_names has {len(split_data.feature_names)}."
        )
    if split_data.y.shape[0] != n_rows or split_data.recording_ids.shape[0] != n_rows:
        raise ValueError(f"{label} row count mismatch across X, y, and recording_ids.")
    if len(split_data.metadata) != n_rows:
        raise ValueError(f"{label}.metadata length ({len(split_data.metadata)}) != X rows ({n_rows}).")
    if not np.all(np.isfinite(split_data.X)):
        raise ValueError(f"{label}.X contains non-finite (NaN/Inf) values.")


def _resolve_feature_indices(
    feature_names: Sequence[str],
    explicit_columns: Sequence[str],
    prefixes: Sequence[str],
    exclude_columns: Sequence[str],
    context_label: str,
) -> list[tuple[int, str]]:
    """Resolve matching ``(col_idx, col_name)`` pairs preserving ``feature_names`` order."""
    explicit_set = {str(name) for name in explicit_columns}
    prefix_tuple = tuple(str(prefix) for prefix in prefixes)
    exclude_set = {str(name) for name in exclude_columns}

    if not explicit_set and not prefix_tuple:
        raise ValueError(f"{context_label} requires at least one feature column or prefix.")

    matched: list[tuple[int, str]] = []
    for idx, name in enumerate(feature_names):
        col = str(name)
        if col in exclude_set:
            continue
        if col in explicit_set or (prefix_tuple and col.startswith(prefix_tuple)):
            matched.append((idx, col))

    if not matched:
        raise ValueError(
            f"{context_label} matched zero features from {len(feature_names)} input columns."
        )
    return matched


def _clone_split_with_features(
    split_data: SplitData,
    X_new: npt.NDArray[np.float32],
    feature_names_new: list[str],
) -> SplitData:
    """Create a new ``SplitData`` copying metadata and labels with updated ``X`` and names."""
    if not np.all(np.isfinite(X_new)):
        raise ValueError("Engineered feature matrix contains non-finite (NaN/Inf) values.")
    return SplitData(
        X=X_new,
        y=split_data.y.copy(),
        recording_ids=split_data.recording_ids.copy(),
        metadata=split_data.metadata.copy(deep=True),
        feature_names=feature_names_new,
    )


def _group_row_indices_by_recording(recording_ids: npt.NDArray[Any]) -> list[npt.NDArray[np.intp]]:
    """Return deterministic row-index arrays grouped by unique Recording ID."""
    rec_to_indices: dict[str, list[int]] = {}
    for row_idx, rec_id in enumerate(recording_ids):
        key = str(rec_id)
        rec_to_indices.setdefault(key, []).append(row_idx)
    return [np.asarray(indices, dtype=np.intp) for indices in rec_to_indices.values()]


def add_within_recording_normalization(
    split_data: SplitData,
    config: Mapping[str, Any],
) -> SplitData:
    """Append per-Recording robust z-scores and percentile ranks to ``split_data``.

    For each configured feature column and strictly within each ``recording_id``,
    computes:
    - ``{col}__rec_z``: ``clip((x - median) / max(IQR, iqr_epsilon), -clip, clip)``
    - ``{col}__rec_pct``: within-Recording average percentile rank scaled to ``[0, 1]``
      (``0.5`` when a Recording has a single Window or constant feature values).

    Original features and row ordering are preserved. Never uses statistics from
    any other Recording or split.

    Args:
        split_data: Input ``SplitData`` containing base features and ``recording_ids``.
        config: Pipeline configuration mapping containing ``modeling_v2.features``.

    Returns:
        New ``SplitData`` with original features followed by ``__rec_z`` and
        ``__rec_pct`` columns in ``float32`` with zero ``NaN``/``Inf``.

    Raises:
        ValueError: If inputs are invalid, clipping/epsilon bounds are non-positive,
            or zero features match the configured normalization lists.
    """
    _validate_split_data(split_data, "split_data")
    feat_cfg: Mapping[str, Any] = config["modeling_v2"]["features"]

    robust_z_clip = float(feat_cfg["robust_z_clip"])
    iqr_epsilon = float(feat_cfg["iqr_epsilon"])
    if robust_z_clip <= 0.0 or not np.isfinite(robust_z_clip):
        raise ValueError(f"robust_z_clip must be finite and > 0, got {robust_z_clip}.")
    if iqr_epsilon <= 0.0 or not np.isfinite(iqr_epsilon):
        raise ValueError(f"iqr_epsilon must be finite and > 0, got {iqr_epsilon}.")

    target_cols = _resolve_feature_indices(
        feature_names=split_data.feature_names,
        explicit_columns=feat_cfg.get("norm_features", ()),
        prefixes=feat_cfg.get("norm_feature_prefixes", ()),
        exclude_columns=feat_cfg.get("norm_exclude_features", ()),
        context_label="modeling_v2.features normalization",
    )

    n_rows = split_data.X.shape[0]
    n_targets = len(target_cols)
    norm_block = np.empty((n_rows, 2 * n_targets), dtype=np.float64)
    new_names: list[str] = []

    rec_groups = _group_row_indices_by_recording(split_data.recording_ids)
    for out_idx, (col_idx, col_name) in enumerate(target_cols):
        new_names.append(f"{col_name}__rec_z")
        new_names.append(f"{col_name}__rec_pct")
        col_values = split_data.X[:, col_idx].astype(np.float64, copy=False)

        z_col = norm_block[:, 2 * out_idx]
        pct_col = norm_block[:, 2 * out_idx + 1]

        for row_indices in rec_groups:
            rec_vals = col_values[row_indices]
            median = float(np.median(rec_vals))
            q25, q75 = np.percentile(rec_vals, [25.0, 75.0])
            denom = max(float(q75 - q25), iqr_epsilon)
            z_vals = np.clip((rec_vals - median) / denom, -robust_z_clip, robust_z_clip)

            n_rec = rec_vals.size
            if n_rec == 1:
                pct_vals = np.full(1, _CONSTANT_RANK_VALUE, dtype=np.float64)
            else:
                ranks = rankdata(rec_vals, method="average")
                pct_vals = (ranks - 1.0) / float(n_rec - 1)

            z_col[row_indices] = z_vals
            pct_col[row_indices] = pct_vals

    X_out = np.hstack([split_data.X, norm_block.astype(np.float32)])
    return _clone_split_with_features(
        split_data=split_data,
        X_new=X_out,
        feature_names_new=[*split_data.feature_names, *new_names],
    )


def _parse_int_sequence(
    raw_values: Any,
    field_name: str,
    *,
    require_non_empty: bool = False,
) -> list[int]:
    """Validate and convert a configured sequence of non-boolean integers."""
    if not isinstance(raw_values, Sequence) or isinstance(raw_values, (str, bytes)):
        raise ValueError(f"modeling_v2.features.{field_name} must be a sequence of integers.")
    values: list[int] = []
    for item in raw_values:
        if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
            raise ValueError(f"{field_name} entries must be integers, got {item!r}.")
        values.append(int(item))
    if require_non_empty and not values:
        raise ValueError(f"modeling_v2.features.{field_name} must be non-empty.")
    return values


def _parse_lag_offsets(raw_offsets: Any) -> list[int]:
    """Validate configured non-zero integer lag/lead offsets."""
    offsets = _parse_int_sequence(raw_offsets, "lag_offsets")
    for offset in offsets:
        if offset == 0:
            raise ValueError("lag_offsets cannot contain 0 (current Window is already included).")
    return offsets


def _parse_rolling_windows(raw_windows: Any) -> list[int]:
    """Validate configured odd integer centered rolling window widths (>= 3)."""
    windows = _parse_int_sequence(raw_windows, "rolling_windows")
    for width in windows:
        if width < 3 or width % 2 == 0:
            raise ValueError(f"Centered rolling window width must be odd and >= 3, got {width}.")
    return windows


def _lag_suffix(offset: int) -> str:
    """Format column suffix for a lag (negative offset) or lead (positive offset)."""
    return f"lag_{-offset}" if offset < 0 else f"lead_{offset}"


def _shifted_with_nan(matrix: npt.NDArray[np.float64], offset: int) -> npt.NDArray[np.float64]:
    """Shift ``matrix`` along axis 0 by ``offset``, filling out-of-bounds entries with ``NaN``."""
    n_rows, n_cols = matrix.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if offset == 0:
        out[:] = matrix
    elif offset > 0:
        if offset < n_rows:
            out[: n_rows - offset] = matrix[offset:]
    else:
        shift = -offset
        if shift < n_rows:
            out[shift:] = matrix[: n_rows - shift]
    return out


def _compute_run_temporal_stats(
    run_matrix: npt.NDArray[np.float64],
    lag_offsets: Sequence[int],
    rolling_windows: Sequence[int],
) -> list[npt.NDArray[np.float64]]:
    """Compute ordered temporal feature matrices for a single contiguous ``window_idx`` run."""
    run_len = run_matrix.shape[0]
    indices = np.arange(run_len)
    stats: list[npt.NDArray[np.float64]] = []

    for offset in lag_offsets:
        clamped = np.clip(indices + offset, 0, run_len - 1)
        stats.append(run_matrix[clamped])

    prev_clamped = np.clip(indices - 1, 0, run_len - 1)
    next_clamped = np.clip(indices + 1, 0, run_len - 1)
    stats.append(run_matrix - run_matrix[prev_clamped])
    stats.append(run_matrix[next_clamped] - run_matrix)

    for width in rolling_windows:
        radius = width // 2
        stacked = np.stack(
            [_shifted_with_nan(run_matrix, shift) for shift in range(-radius, radius + 1)],
            axis=0,
        )
        stats.append(np.nanmean(stacked, axis=0))
        stats.append(np.nanstd(stacked, axis=0, ddof=0))
        stats.append(np.nanmin(stacked, axis=0))
        stats.append(np.nanmax(stacked, axis=0))

    return stats


def add_temporal_context_features(
    split_data: SplitData,
    config: Mapping[str, Any],
) -> SplitData:
    """Append Wake-gap-safe temporal lag/lead, difference, and rolling features.

    Groups Windows by ``recording_id``, sorts each Recording by ``metadata['window_idx']``,
    splits into maximal contiguous ``window_idx`` runs (so Wake gaps where ``window_idx``
    jumps are never bridged), and computes:
    - Lag/lead values for each offset in ``lag_offsets`` (clamped to the contiguous run)
    - First differences ``x[t] - x[t-1]`` (``__diff_prev``) and ``x[t+1] - x[t]`` (``__diff_next``)
    - Centered rolling ``mean``, ``std`` (``ddof=0``), ``min``, and ``max`` per ``rolling_windows``

    Original row order of ``split_data`` is restored on output.

    Args:
        split_data: Input ``SplitData`` containing ``metadata['window_idx']``.
        config: Pipeline configuration mapping containing ``modeling_v2.features``.

    Returns:
        New ``SplitData`` with original columns followed by temporal context features
        in ``float32`` with zero ``NaN``/``Inf``.

    Raises:
        ValueError: If ``window_idx`` is missing/non-finite/duplicated within a Recording,
            temporal config settings are invalid, or zero features match.
    """
    _validate_split_data(split_data, "split_data")
    if "window_idx" not in split_data.metadata.columns:
        raise ValueError("split_data.metadata must contain 'window_idx' column.")

    window_idxs_raw = split_data.metadata["window_idx"].to_numpy()
    if not np.issubdtype(window_idxs_raw.dtype, np.integer):
        if not np.all(np.isfinite(window_idxs_raw)):
            raise ValueError("split_data.metadata['window_idx'] contains non-finite values.")
    window_idxs = window_idxs_raw.astype(np.int64, copy=False)

    feat_cfg: Mapping[str, Any] = config["modeling_v2"]["features"]
    lag_offsets = _parse_lag_offsets(feat_cfg.get("lag_offsets", ()))
    rolling_windows = _parse_rolling_windows(feat_cfg.get("rolling_windows", ()))

    target_cols = _resolve_feature_indices(
        feature_names=split_data.feature_names,
        explicit_columns=feat_cfg.get("temporal_features", ()),
        prefixes=feat_cfg.get("temporal_feature_prefixes", ()),
        exclude_columns=(),
        context_label="modeling_v2.features temporal context",
    )

    target_indices = [col_idx for col_idx, _ in target_cols]
    new_names: list[str] = []
    for _, col_name in target_cols:
        for offset in lag_offsets:
            new_names.append(f"{col_name}__{_lag_suffix(offset)}")
        new_names.append(f"{col_name}__diff_prev")
        new_names.append(f"{col_name}__diff_next")
        for width in rolling_windows:
            new_names.extend(
                [
                    f"{col_name}__roll{width}_mean",
                    f"{col_name}__roll{width}_std",
                    f"{col_name}__roll{width}_min",
                    f"{col_name}__roll{width}_max",
                ]
            )

    per_feat_stats = len(lag_offsets) + 2 + 4 * len(rolling_windows)
    n_rows = split_data.X.shape[0]
    n_targets = len(target_cols)
    temporal_block = np.empty((n_rows, n_targets * per_feat_stats), dtype=np.float64)

    base_matrix = split_data.X[:, target_indices].astype(np.float64, copy=False)
    rec_groups = _group_row_indices_by_recording(split_data.recording_ids)

    for row_indices in rec_groups:
        rec_windows = window_idxs[row_indices]
        sort_order = np.argsort(rec_windows, kind="mergesort")
        sorted_orig_indices = row_indices[sort_order]
        sorted_windows = rec_windows[sort_order]

        if sorted_windows.size > 1:
            diffs = np.diff(sorted_windows)
            if np.any(diffs == 0):
                rec_name = str(split_data.recording_ids[row_indices[0]])
                raise ValueError(f"Duplicate window_idx values found in Recording {rec_name!r}.")
            gap_positions = np.flatnonzero(diffs != 1) + 1
            boundaries = [0, *gap_positions.tolist(), int(sorted_windows.size)]
        else:
            boundaries = [0, 1]

        for start, end in zip(boundaries[:-1], boundaries[1:]):
            run_orig_indices = sorted_orig_indices[start:end]
            run_matrix = base_matrix[run_orig_indices]
            stat_matrices = _compute_run_temporal_stats(
                run_matrix=run_matrix,
                lag_offsets=lag_offsets,
                rolling_windows=rolling_windows,
            )
            for stat_idx, stat_matrix in enumerate(stat_matrices):
                temporal_block[run_orig_indices, stat_idx::per_feat_stats] = stat_matrix

    X_out = np.hstack([split_data.X, temporal_block.astype(np.float32)])
    return _clone_split_with_features(
        split_data=split_data,
        X_new=X_out,
        feature_names_new=[*split_data.feature_names, *new_names],
    )


def _add_sleep_stage_features(
    split_data: SplitData,
    sleep_stage_values: Sequence[int],
) -> SplitData:
    """Append fixed-order one-hot Sleep stage indicators from ``metadata['sleep_stage']``."""
    if "sleep_stage" not in split_data.metadata.columns:
        raise ValueError("split_data.metadata must contain 'sleep_stage' when include_sleep_stage is true.")

    stages = split_data.metadata["sleep_stage"].to_numpy(dtype=np.int64, copy=False)
    stage_cols = np.column_stack(
        [(stages == int(stage_val)).astype(np.float32) for stage_val in sleep_stage_values]
    )
    stage_names = [f"sleep_stage_{int(stage_val)}" for stage_val in sleep_stage_values]
    X_out = np.hstack([split_data.X, stage_cols])
    return _clone_split_with_features(
        split_data=split_data,
        X_new=X_out,
        feature_names_new=[*split_data.feature_names, *stage_names],
    )


def _parse_sleep_stage_values(raw_values: Any) -> list[int]:
    """Validate configured canonical integer Sleep stage codes."""
    values = _parse_int_sequence(raw_values, "sleep_stage_values", require_non_empty=True)
    if len(set(values)) != len(values):
        raise ValueError(f"sleep_stage_values must not contain duplicates: {values}.")
    return values


def _assert_aligned_feature_names(splits: Sequence[tuple[str, SplitData]]) -> list[str]:
    """Verify every ``SplitData`` in ``splits`` shares identical ordered ``feature_names``."""
    ref_name, ref_split = splits[0]
    ref_features = list(ref_split.feature_names)
    for split_name, split_data in splits[1:]:
        if list(split_data.feature_names) != ref_features:
            raise ValueError(
                f"Feature name mismatch between {ref_name!r} ({len(ref_features)} cols) "
                f"and {split_name!r} ({len(split_data.feature_names)} cols)."
            )
    return ref_features


def build_v2_feature_splits(
    splits: Mapping[str, SplitData],
    config: Mapping[str, Any],
) -> dict[str, SplitData]:
    """Enrich ``train``/``val``/``test`` splits with v2 normalized and temporal features.

    Applies within-Recording normalization, Wake-gap-safe temporal context features,
    and optional fixed-vocabulary ``sleep_stage`` one-hot encoding independently to each
    split in ``splits`` with zero cross-split or cross-Recording leakage.

    Args:
        splits: Mapping from split name (e.g., ``'train'``, ``'val'``, ``'test'``)
            to validated ``SplitData`` instances sharing identical ``feature_names``.
        config: Pipeline configuration mapping containing ``modeling_v2.features``.

    Returns:
        Dictionary mapping each split name to its transformed ``SplitData`` with
        identical ordered ``feature_names`` and zero ``NaN``/``Inf``.

    Raises:
        ValueError: If ``splits`` is empty, input splits have misaligned features,
            or any feature engineering step encounters invalid data/config.
    """
    if not splits:
        raise ValueError("splits mapping must be non-empty.")

    split_items = list(splits.items())
    for split_name, split_data in split_items:
        _validate_split_data(split_data, split_name)
    _assert_aligned_feature_names(split_items)

    feat_cfg: Mapping[str, Any] = config["modeling_v2"]["features"]
    include_sleep_stage = bool(feat_cfg["include_sleep_stage"])
    stage_values = (
        _parse_sleep_stage_values(feat_cfg["sleep_stage_values"])
        if include_sleep_stage
        else []
    )

    enriched: dict[str, SplitData] = {}
    for split_name, split_data in split_items:
        normed = add_within_recording_normalization(split_data, config)
        with_temporal = add_temporal_context_features(normed, config)
        if include_sleep_stage:
            with_temporal = _add_sleep_stage_features(with_temporal, stage_values)
        enriched[split_name] = with_temporal

    _assert_aligned_feature_names(list(enriched.items()))
    return enriched


def _resolve_boolean_mask(
    mask: Sequence[bool] | npt.NDArray[np.bool_],
    feature_names: Sequence[str],
) -> tuple[list[int], list[str]]:
    """Validate a 1D boolean feature mask and return selected indices and names."""
    mask_arr = np.asarray(mask, dtype=np.bool_)
    if mask_arr.size != len(feature_names):
        raise ValueError(
            f"Feature mask length ({mask_arr.size}) != feature count ({len(feature_names)})."
        )
    indices = np.flatnonzero(mask_arr).tolist()
    if not indices:
        raise ValueError("At least one feature must be selected.")
    return indices, [str(feature_names[idx]) for idx in indices]


def _resolve_selected_feature_indices(
    feature_names: Sequence[str],
    feature_mask_or_names: Sequence[bool] | Sequence[str] | npt.NDArray[np.bool_],
) -> tuple[list[int], list[str]]:
    """Resolve column indices and ordered names from a boolean mask or name sequence."""
    if isinstance(feature_mask_or_names, (str, bytes)):
        raise ValueError("feature_mask_or_names must be a boolean mask or sequence of names, not str.")

    if isinstance(feature_mask_or_names, np.ndarray):
        if feature_mask_or_names.ndim != 1:
            raise ValueError(
                f"Boolean feature mask must be 1D, got shape {feature_mask_or_names.shape}."
            )
        if not np.issubdtype(feature_mask_or_names.dtype, np.bool_):
            raise ValueError(
                f"Unsupported ndarray dtype {feature_mask_or_names.dtype} for feature_mask_or_names."
            )
        return _resolve_boolean_mask(feature_mask_or_names, feature_names)

    items = list(feature_mask_or_names)
    if not items:
        raise ValueError("At least one feature must be selected.")

    if all(isinstance(item, (bool, np.bool_)) for item in items):
        return _resolve_boolean_mask([bool(item) for item in items], feature_names)

    if all(isinstance(item, str) for item in items):
        name_to_idx = {str(name): idx for idx, name in enumerate(feature_names)}
        selected_indices: list[int] = []
        selected_names: list[str] = []
        seen: set[str] = set()
        for raw_name in items:
            name = str(raw_name)
            if name in seen:
                raise ValueError(f"Duplicate feature name in selection: {name!r}.")
            if name not in name_to_idx:
                raise ValueError(f"Unknown feature name in selection: {name!r}.")
            seen.add(name)
            selected_indices.append(name_to_idx[name])
            selected_names.append(name)
        return selected_indices, selected_names

    raise ValueError("feature_mask_or_names must contain all booleans or all feature-name strings.")


def select_features_on_train(
    train_data: SplitData,
    val_data: SplitData,
    test_data: SplitData,
    feature_mask_or_names: Sequence[bool] | Sequence[str] | npt.NDArray[np.bool_],
) -> tuple[SplitData, SplitData, SplitData]:
    """Apply a train-derived feature mask or name list consistently across all splits.

    Args:
        train_data: Training ``SplitData`` from which feature selection was derived.
        val_data: Validation ``SplitData`` aligned with ``train_data``.
        test_data: Held-out test ``SplitData`` aligned with ``train_data``.
        feature_mask_or_names: Either a 1D boolean mask matching
            ``len(train_data.feature_names)`` or an ordered sequence of retained
            feature names.

    Returns:
        Tuple ``(selected_train, selected_val, selected_test)`` with identical ordered
        ``feature_names`` and sliced ``float32`` feature matrices.

    Raises:
        ValueError: If splits are invalid/misaligned, the mask length mismatches,
            unknown/duplicate names are given, or zero features are selected.
    """
    split_pairs = [("train", train_data), ("val", val_data), ("test", test_data)]
    for split_name, split_data in split_pairs:
        _validate_split_data(split_data, split_name)
    ref_features = _assert_aligned_feature_names(split_pairs)

    selected_indices, selected_names = _resolve_selected_feature_indices(
        feature_names=ref_features,
        feature_mask_or_names=feature_mask_or_names,
    )

    selected_splits = tuple(
        _clone_split_with_features(
            split_data=split_data,
            X_new=np.ascontiguousarray(split_data.X[:, selected_indices], dtype=np.float32),
            feature_names_new=list(selected_names),
        )
        for _, split_data in split_pairs
    )
    return selected_splits[0], selected_splits[1], selected_splits[2]

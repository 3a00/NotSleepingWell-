"""Dataset loader and leakage validation for scaled UCDDB modeling splits."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd  # type: ignore[import-untyped]


@dataclass(frozen=True)
class SplitData:
    """Tabular Window-level features and metadata for a single dataset split.

    Attributes:
        X: Feature matrix of shape ``(n_windows, n_features)`` with dtype ``float32``.
        y: Binary Apnea label array of shape ``(n_windows,)`` with dtype ``int64``.
        recording_ids: Per-Window Recording ID array of shape ``(n_windows,)``.
        metadata: DataFrame containing canonical non-feature Window metadata columns.
        feature_names: Ordered list of feature column names aligned with columns of ``X``.
    """

    X: npt.NDArray[np.float32]
    y: npt.NDArray[np.int64]
    recording_ids: npt.NDArray[Any]
    metadata: pd.DataFrame
    feature_names: list[str]


def load_splits_manifest(config: Mapping[str, Any]) -> dict[str, Any]:
    """Load and parse the split manifest JSON configured in ``config.yaml``.

    Args:
        config: Pipeline configuration dictionary loaded from ``config.yaml``.

    Returns:
        Parsed JSON dictionary from ``splits.json``.

    Raises:
        FileNotFoundError: If the configured ``splits.json`` file does not exist.
        ValueError: If the manifest file does not contain a JSON object.
    """
    paths_cfg: Mapping[str, Any] = config["paths"]
    splits_path = Path(str(paths_cfg["splits_path"]))
    if not splits_path.is_file():
        raise FileNotFoundError(f"Splits manifest not found: {splits_path}")
    manifest = json.loads(splits_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"Expected JSON object in {splits_path}, got {type(manifest).__name__}.")
    return manifest


def _assert_pairwise_disjoint_recordings(
    split_recordings: Mapping[str, set[str]],
    source_label: str,
) -> None:
    """Verify that Recording ID sets are pairwise disjoint across splits."""
    split_names = list(split_recordings.keys())
    for idx, left_name in enumerate(split_names):
        for right_name in split_names[idx + 1 :]:
            overlap = split_recordings[left_name] & split_recordings[right_name]
            if overlap:
                raise ValueError(
                    f"Recording ID overlap in {source_label} between {left_name!r} and "
                    f"{right_name!r}: {sorted(overlap)}."
                )


def _load_and_validate_split(
    split_name: str,
    parquet_path: Path,
    feature_cols: Sequence[str],
    metadata_cols: Sequence[str],
) -> SplitData:
    """Read a single split Parquet file and validate column alignment and finiteness."""
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Split Parquet not found: {parquet_path}")
    df = pd.read_parquet(parquet_path)

    missing_meta = [col for col in metadata_cols if col not in df.columns]
    if missing_meta:
        raise ValueError(f"Split {split_name!r} missing metadata columns: {missing_meta}.")

    metadata_col_set = set(metadata_cols)
    observed_feature_cols = [str(col) for col in df.columns if col not in metadata_col_set]
    expected_feature_cols = list(feature_cols)
    if observed_feature_cols != expected_feature_cols:
        raise ValueError(
            f"Feature column alignment mismatch in split {split_name!r}: "
            f"expected {len(expected_feature_cols)} features matching splits.json, "
            f"got {len(observed_feature_cols)}."
        )

    X = df[expected_feature_cols].to_numpy(dtype=np.float32, copy=True)
    if not np.all(np.isfinite(X)):
        raise ValueError(f"Non-finite (NaN/Inf) values detected in {split_name!r} features.")

    metadata = df[list(metadata_cols)].copy(deep=True)
    numeric_meta = metadata.select_dtypes(include=[np.number]).to_numpy()
    if numeric_meta.size > 0 and not np.all(np.isfinite(numeric_meta)):
        raise ValueError(f"Non-finite (NaN/Inf) values detected in {split_name!r} metadata.")

    return SplitData(
        X=X,
        y=df["label"].to_numpy(dtype=np.int64, copy=True),
        recording_ids=df["recording_id"].to_numpy(copy=True),
        metadata=metadata,
        feature_names=expected_feature_cols,
    )


def load_modeling_splits(config: Mapping[str, Any]) -> dict[str, SplitData]:
    """Load scaled Parquet splits and validate schema alignment and split integrity.

    Args:
        config: Pipeline configuration dictionary loaded from ``config.yaml``.

    Returns:
        Dictionary mapping each configured split name (``'train'``, ``'val'``, ``'test'``)
        to its validated ``SplitData`` instance.

    Raises:
        FileNotFoundError: If ``splits.json`` or any split Parquet file is missing.
        ValueError: If feature columns do not align, non-finite values exist, or
            Recording IDs overlap across splits.
    """
    processed_dir = Path(str(config["paths"]["processed_dir"]))
    dataset_cfg: Mapping[str, Any] = config["modeling"]["dataset"]
    required_splits = [str(name) for name in dataset_cfg["required_splits"]]
    metadata_cols = [str(col) for col in dataset_cfg["metadata_columns"]]

    manifest = load_splits_manifest(config)
    manifest_splits = manifest.get("splits", {})
    expected_ids_by_split: dict[str, set[str]] = {}
    for split_name in required_splits:
        if split_name not in manifest_splits:
            raise ValueError(f"Missing required split {split_name!r} in splits.json.")
        expected_ids_by_split[split_name] = {str(rid) for rid in manifest_splits[split_name]}
    _assert_pairwise_disjoint_recordings(expected_ids_by_split, "splits.json")

    feature_cols = [str(col) for col in manifest.get("feature_columns", [])]
    if not feature_cols:
        raise ValueError("splits.json 'feature_columns' is missing or empty.")

    expected_count = dataset_cfg.get("expected_feature_count")
    if expected_count is not None and len(feature_cols) != int(expected_count):
        raise ValueError(
            f"Expected {int(expected_count)} feature columns in splits.json, got {len(feature_cols)}."
        )

    result: dict[str, SplitData] = {}
    observed_ids_by_split: dict[str, set[str]] = {}
    for split_name in required_splits:
        split_data = _load_and_validate_split(
            split_name=split_name,
            parquet_path=processed_dir / f"{split_name}.parquet",
            feature_cols=feature_cols,
            metadata_cols=metadata_cols,
        )
        result[split_name] = split_data
        observed_ids_by_split[split_name] = {str(rid) for rid in split_data.recording_ids}

    _assert_pairwise_disjoint_recordings(observed_ids_by_split, "Parquet splits")
    for split_name in required_splits:
        if observed_ids_by_split[split_name] != expected_ids_by_split[split_name]:
            raise ValueError(
                f"Recording ID mismatch for split {split_name!r}: "
                f"Parquet has {sorted(observed_ids_by_split[split_name])}, "
                f"splits.json expects {sorted(expected_ids_by_split[split_name])}."
            )

    return result

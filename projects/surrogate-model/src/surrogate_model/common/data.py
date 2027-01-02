# projects/surrogate-model/src/surrogate_model/common/data.py


from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Sequence

import numpy as np
import polars as pl
from numpy.typing import DTypeLike
from polars.lazyframe.frame import LazyFrame

AFFINITY_COLUMN_NAME = "affinity_kcal_mol"


class TargetType(StrEnum):
    BINARY = "binary"
    REGRESSION = "regression"


@dataclass(frozen=True)
class TrainData:
    train_features_paths: list[str]
    train_labels_paths: list[str]
    validation_features_path: str | None
    validation_labels_path: str
    features: list[str]
    threshold: float
    random_seed: int
    target_type: TargetType
    eval_percents: Sequence[float]
    scratch_dir: str | None = None
    hyperparameters: dict[str, Any] = field(default_factory=dict)


def load_and_clean_data(
    feature_paths: list[str],
    labels_paths: list[str],
    features: list[str],
    require_valid: bool = True,
) -> pl.DataFrame:
    lf_features: LazyFrame = pl.scan_parquet(source=feature_paths)
    if require_valid:
        lf_features: LazyFrame = lf_features.filter(
            pl.all_horizontal(pl.col(name="^.*_valid$"))
        )

    lf_features: LazyFrame = lf_features.select(["id", *features]).unique(
        subset=["id"], keep="first"
    )

    lf_labels: LazyFrame = (
        pl.scan_parquet(source=labels_paths)
        .select("id", pl.col(AFFINITY_COLUMN_NAME).clip(upper_bound=0.0))
        .unique(subset=["id"], keep="first")
    )

    return lf_features.join(other=lf_labels, on="id", how="inner").collect()


def _col_width(series: pl.Series) -> int:
    if isinstance(series.dtype, pl.List):
        first_len = series.list.len().drop_nulls().first()
        if isinstance(first_len, int):
            return first_len
        return 0
    if isinstance(series.dtype, pl.Array):
        return series.dtype.size
    return 1


def _col_to_2d_array(series: pl.Series, width: int, dtype: DTypeLike) -> np.ndarray:
    if isinstance(series.dtype, pl.List):
        arr = series.list.to_array(width).to_numpy()
    else:
        arr = series.to_numpy()

    if arr.ndim == 1:
        arr = arr[:, None]

    return arr.astype(dtype, copy=False)


def flatten_features(
    df: pl.DataFrame,
    feature_cols: list[str] | None = None,
    dtype: DTypeLike = np.float32,
) -> np.ndarray:
    if not feature_cols:
        return np.empty(shape=(len(df), 0), dtype=dtype)

    n_rows: int = len(df)
    col_widths: list[int] = [_col_width(series=df[col]) for col in feature_cols]

    x = np.empty(shape=(n_rows, sum(col_widths)), dtype=dtype)
    offset = 0
    for col, width in zip(feature_cols, col_widths):
        if width > 0:
            x[:, offset : offset + width] = _col_to_2d_array(
                df[col], width, dtype=dtype
            )
            offset += width

    return x


def compute_labels(raw: pl.Series | np.ndarray, threshold: float) -> np.ndarray:
    if isinstance(raw, pl.Series):
        raw = raw.to_numpy()

    labels = (raw <= threshold).astype(int)

    return labels


def prepare_dataset(
    feature_paths: list[str],
    labels_paths: list[str],
    features: list[str],
    threshold: float,
    target_type: TargetType = TargetType.BINARY,
    dtype: DTypeLike = np.float32,
) -> tuple[np.ndarray, np.ndarray]:
    df_cleaned = load_and_clean_data(feature_paths, labels_paths, features)

    raw_affinity = df_cleaned[AFFINITY_COLUMN_NAME]
    if target_type == TargetType.BINARY:
        y = compute_labels(raw_affinity, threshold=threshold)
    else:
        y = raw_affinity.to_numpy().astype(np.float32, copy=False)

    x = flatten_features(df_cleaned, features, dtype=dtype)
    del df_cleaned
    return x, y

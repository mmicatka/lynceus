# projects/surrogate-model/src/surrogate_model/common/selection.py


from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from surrogate_model.common.io import (
    aligned_chunks,
    resolve_parquet_files,
    stream_tables,
)
from surrogate_model.common.model import SurrogateModel

VALID_SUFFIX = "_valid"
UNMODELED_SCORE = 0.0


@dataclass(frozen=True)
class SelectionParams:
    num_top: int
    num_uncertain: int
    num_random: int
    seed: int
    id_column: str
    batch_size: int
    uncertain_min_quantile: float = 0.01
    uncertain_max_quantile: float = 0.10


@dataclass(frozen=True)
class Selection:
    top: np.ndarray
    uncertain: np.ndarray
    random: np.ndarray
    eligible_total: int
    remaining_total: int

    @property
    def positions(self) -> np.ndarray:
        return np.sort(np.concatenate([self.top, self.uncertain, self.random]))


def id_column_type(file: str, id_column: str) -> pa.DataType:
    return pq.ParquetFile(file).schema_arrow.field(id_column).type


def exclusion_files(exclude_inputs: tuple[str, ...], output_path: str) -> list[str]:
    output = Path(output_path)
    return [
        file
        for pattern in exclude_inputs
        for file in resolve_parquet_files(pattern)
        if Path(file) != output
    ]


def load_excluded_ids(
    files: list[str], id_column: str, id_type: pa.DataType
) -> pa.Array | None:
    if not files:
        return None
    ids = (
        pa.concat_tables([pq.read_table(file, columns=[id_column]) for file in files])
        .column(id_column)
        .combine_chunks()
    )
    if ids.type != id_type:
        raise RuntimeError(
            f"Excluded id type {ids.type} does not match featurized id type {id_type}"
        )
    return ids


def _select_uncertain(
    scores: np.ndarray,
    excluded: np.ndarray,
    num_uncertain: int,
    rng: np.random.Generator,
    min_quantile: float,
    max_quantile: float,
    rank_decay: float = 0.75,
) -> np.ndarray:
    if num_uncertain <= 0:
        return np.empty(0, dtype=np.int64)
    if not (0.0 <= min_quantile < max_quantile <= 1.0):
        raise ValueError(
            f"Expected 0 <= min_quantile < max_quantile <= 1, "
            f"got [{min_quantile}, {max_quantile}]"
        )

    eligible_positions = np.flatnonzero(~np.isnan(scores))
    eligible_total = len(eligible_positions)
    low_rank = int(eligible_total * min_quantile)
    high_rank = int(eligible_total * max_quantile)

    ranked_positions = eligible_positions[np.argsort(scores[eligible_positions])[::-1]]
    band_positions = ranked_positions[low_rank:high_rank]
    if len(excluded) > 0:
        band_positions = band_positions[~np.isin(band_positions, excluded)]

    k = min(num_uncertain, len(band_positions))
    if k == 0:
        return np.empty(0, dtype=np.int64)
    if k == len(band_positions):
        return np.sort(band_positions)

    if rank_decay > 0.0:
        ranks = np.arange(1, len(band_positions) + 1, dtype=np.float64)
        weights = ranks ** (-rank_decay)
        probs = weights / weights.sum()
    else:
        probs = None

    chosen = rng.choice(band_positions, size=k, replace=False, p=probs)
    return np.sort(chosen)


def _valid_columns(file: str) -> list[str]:
    return [
        name
        for name in pq.ParquetFile(file).schema_arrow.names
        if name.endswith(VALID_SUFFIX)
    ]


def _excluded_mask(
    chunk: pa.Table, id_column: str, excluded_ids: pa.Array
) -> np.ndarray:
    ids = chunk.column(id_column).combine_chunks()
    lookup = pc.SetLookupOptions(value_set=excluded_ids)
    return pc.call_function("is_in", [ids], lookup).to_numpy(zero_copy_only=False)


def _eligible_mask(
    chunk: pa.Table,
    valid_cols: list[str],
    id_column: str,
    excluded_ids: pa.Array | None,
) -> np.ndarray:
    mask = np.ones(chunk.num_rows, dtype=bool)
    if valid_cols:
        mask &= (
            pl.DataFrame(chunk.select(valid_cols))
            .select(pl.all_horizontal(valid_cols).fill_null(False))
            .to_series()
            .to_numpy()
        )
    if excluded_ids is not None:
        mask &= ~_excluded_mask(chunk, id_column, excluded_ids)
    return mask


def _eligible_scores(
    model: SurrogateModel | None,
    featurized_chunk: pa.Table,
    preprocessed_chunk: pa.Table | None,
    eligible: np.ndarray,
) -> np.ndarray:
    if model is None:
        return np.full(int(eligible.sum()), UNMODELED_SCORE, dtype=np.float32)
    return model.score_eligible(featurized_chunk, preprocessed_chunk, eligible)


def _score_chunk(
    model: SurrogateModel | None,
    featurized_chunk: pa.Table,
    preprocessed_chunk: pa.Table | None,
    valid_cols: list[str],
    id_column: str,
    excluded_ids: pa.Array | None,
) -> np.ndarray:
    scores = np.full(featurized_chunk.num_rows, np.nan, dtype=np.float32)
    eligible = _eligible_mask(featurized_chunk, valid_cols, id_column, excluded_ids)
    if eligible.any():
        scores[eligible] = _eligible_scores(
            model, featurized_chunk, preprocessed_chunk, eligible
        )
    return scores


def _stream_columns(
    model: SurrogateModel | None,
    valid_cols: list[str],
    id_column: str,
) -> list[str]:
    modeled = model.feature_cols if model is not None else []
    return list(dict.fromkeys([id_column, *modeled, *valid_cols]))


def _score_all(
    model: SurrogateModel | None,
    featurized_files: list[str],
    preprocessed_files: list[str],
    excluded_ids: pa.Array | None,
    total_rows: int,
    params: SelectionParams,
) -> np.ndarray:
    valid_cols = _valid_columns(featurized_files[0])
    scores = np.empty(total_rows, dtype=np.float32)
    offset = 0

    if model is not None and model.requires_conformers:
        for feat_chunk, prep_chunk in aligned_chunks(
            featurized_files, preprocessed_files, params.id_column, params.batch_size
        ):
            end = offset + feat_chunk.num_rows
            scores[offset:end] = _score_chunk(
                model,
                feat_chunk,
                prep_chunk,
                valid_cols,
                params.id_column,
                excluded_ids,
            )
            offset = end
        return scores

    columns = _stream_columns(model, valid_cols, params.id_column)
    for feat_chunk in stream_tables(featurized_files, columns, params.batch_size):
        end = offset + feat_chunk.num_rows
        scores[offset:end] = _score_chunk(
            model, feat_chunk, None, valid_cols, params.id_column, excluded_ids
        )
        offset = end
    return scores


def select_positions(
    model: SurrogateModel | None,
    featurized_files: list[str],
    preprocessed_files: list[str],
    excluded_ids: pa.Array | None,
    total_rows: int,
    params: SelectionParams,
) -> Selection:
    scores = _score_all(
        model, featurized_files, preprocessed_files, excluded_ids, total_rows, params
    )
    rng = np.random.default_rng(params.seed)
    top, eligible_total = _select_top(scores, params.num_top)
    uncertain = _select_uncertain(
        scores,
        top,
        0 if model is None else params.num_uncertain,
        rng,
        params.uncertain_min_quantile,
        params.uncertain_max_quantile,
    )
    excluded = np.concatenate([top, uncertain])
    random, remaining_total = _select_random(scores, excluded, params.num_random, rng)
    return Selection(top, uncertain, random, eligible_total, remaining_total)


def _select_top(scores: np.ndarray, num_top: int) -> tuple[np.ndarray, int]:
    scored_positions = np.flatnonzero(~np.isnan(scores))
    n_scored = len(scored_positions)
    k = min(num_top, n_scored)
    if k == 0:
        return np.empty(0, dtype=np.int64), n_scored
    if k == n_scored:
        return scored_positions, n_scored
    top = np.argpartition(scores[scored_positions], -k)[-k:]
    return np.sort(scored_positions[top]), n_scored


def _select_random(
    scores: np.ndarray,
    excluded: np.ndarray,
    num_random: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    candidates = ~np.isnan(scores)
    candidates[excluded] = False
    remaining_positions = np.flatnonzero(candidates)
    k = min(num_random, len(remaining_positions))
    chosen = rng.choice(remaining_positions, size=k, replace=False)
    return np.sort(chosen), len(remaining_positions)

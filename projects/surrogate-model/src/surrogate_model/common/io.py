# projects/surrogate-model/src/surrogate_model/common/io.py

import errno
import glob
import os
import pickle
import shutil
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from lynceus_core.logging import get_lynceus_logger

from surrogate_model.common.model import (
    SurrogateModel,
    TargetType,
    deserialize_surrogate,
)
from surrogate_model.models.painn.adapter import PaiNNConfig

PARQUET_PATTERN = "*.parquet"
CONFORMERS_COLUMN = "mol_binary"
COMPRESSION = "zstd"
DEFAULT_BATCH_SIZE = 50_000

STAGED_MODEL_TRANSFERS = 1
logger = get_lynceus_logger()


def save_model(model: SurrogateModel, path: Path) -> None:
    logger.info("Saving model", path=str(path))
    save_model_staged(model, str(path), scratch_dir=str(path.parent))
    logger.info("Model saved successfully", path=str(path))


def _write_direct_stream(src: Path, target: Path) -> None:
    with src.open("rb") as rfp, target.open("wb") as wfp:
        shutil.copyfileobj(rfp, wfp, length=1024 * 1024)
        wfp.flush()
        os.fsync(wfp.fileno())


def save_model_staged(
    model: SurrogateModel,
    model_path: str,
    scratch_dir: str | None = None,
) -> None:
    target = Path(model_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    stage_root: Path | None = None
    if scratch_dir is not None:
        stage_root = Path(scratch_dir)
        stage_root.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(dir=stage_root, delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        if hasattr(model, "save_checkpoint") and callable(model.save_checkpoint):
            model.save_checkpoint(tmp_path)
        else:
            payload = {
                "model_type": str(model.model_type),
                "target_type": str(model.target_type),
                "feature_cols": model.feature_cols,
                "payload": model.to_bundle(),
            }
            with tmp_path.open("wb") as f:
                pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

        try:
            os.replace(tmp_path, target)
        except OSError as exc:
            if exc.errno not in (errno.EXDEV, errno.EIO, errno.EPERM):
                raise
            _write_direct_stream(tmp_path, target)
            # If the direct stream wrote to a staging target, make sure it lands on target.
    finally:
        tmp_path.unlink(missing_ok=True)


def _load_ckpt(path: Path) -> SurrogateModel:
    # Lazy import avoids circular dependency between common.io and models.painn.surrogate.
    from surrogate_model.models.painn.surrogate import load_painn_from_checkpoint

    with torch.serialization.safe_globals([TargetType, PaiNNConfig]):
        return load_painn_from_checkpoint(path)


def load_surrogate(model_path: str | Path | None) -> SurrogateModel | None:
    if model_path is None:
        return None

    path = Path(model_path)
    if path.suffix == ".ckpt":
        return _load_ckpt(path)

    with path.open("rb") as f:
        header = f.read(2)

    if header == b"PK":
        # Lightning/PyTorch zip archives can omit the .ckpt suffix.
        return _load_ckpt(path)

    with path.open("rb") as f:
        obj = pickle.load(f)

    if isinstance(obj, SurrogateModel):
        return obj
    if isinstance(obj, dict) and "payload" in obj and "model_type" in obj:
        return deserialize_surrogate(obj)
    return deserialize_surrogate(obj)


def resolve_parquet_files(pattern: str) -> list[str]:
    files: list[str] = []
    for match in sorted(glob.glob(pattern, recursive=True)):
        if os.path.isdir(match):
            files.extend(sorted(glob.glob(os.path.join(match, PARQUET_PATTERN))))
        else:
            files.append(match)

    unique_files = list(dict.fromkeys(files))
    if not unique_files:
        raise RuntimeError(f"Resolved zero parquet files at {pattern}")
    return unique_files


def count_rows(files: list[str]) -> int:
    return sum(pq.ParquetFile(path).metadata.num_rows for path in files)


def stream_batches(
    files: list[str], columns: list[str] | None, batch_size: int
) -> Iterator[pa.RecordBatch]:
    for path in files:
        yield from pq.ParquetFile(path).iter_batches(
            batch_size=batch_size, columns=columns
        )


def rechunk(batches: Iterable[pa.RecordBatch], size: int) -> Iterator[pa.Table]:
    pending: list[pa.RecordBatch] = []
    pending_rows = 0
    for batch in batches:
        pending.append(batch)
        pending_rows += batch.num_rows
        while pending_rows >= size:
            table = pa.Table.from_batches(pending)
            yield table.slice(0, size)
            remainder = table.slice(size)
            pending = remainder.to_batches()
            pending_rows = remainder.num_rows
    if pending_rows:
        yield pa.Table.from_batches(pending)


def stream_tables(
    files: list[str], columns: list[str] | None, batch_size: int
) -> Iterator[pa.Table]:
    return rechunk(stream_batches(files, columns, batch_size), batch_size)


def write_selection(
    featurized_files: list[str],
    positions: np.ndarray,
    output_file: str,
    batch_size: int,
    extra_columns: dict[str, np.ndarray] | None = None,
) -> None:
    positions = np.sort(positions)
    extra = extra_columns or {}
    writer: pq.ParquetWriter | None = None
    offset = 0
    try:
        for featurized in stream_tables(featurized_files, None, batch_size):
            end = offset + featurized.num_rows
            lo, hi = np.searchsorted(positions, [offset, end])
            indices = pa.array(positions[lo:hi] - offset, type=pa.int64())
            selected = featurized.take(indices)
            for name, values in extra.items():
                selected = selected.append_column(name, pa.array(values[lo:hi]))
            if writer is None:
                writer = pq.ParquetWriter(
                    output_file, selected.schema, compression=COMPRESSION
                )
            writer.write_table(selected)
            offset = end
    finally:
        if writer is not None:
            writer.close()


def verify_written(output_path: str, expected_rows: int) -> None:
    written = pq.ParquetFile(output_path).metadata.num_rows
    if written != expected_rows:
        raise RuntimeError(f"Wrote {written} rows, expected {expected_rows}")

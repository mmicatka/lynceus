# projects/candidates/src/candidates/featurize/featurize_candidate_shard.py


import datetime
import os
import time
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, TypeVar

import click
import pyarrow as pa
import pyarrow.parquet as pq
from lynceus_core.cli import NumWorkers
from lynceus_core.io.staged_io import staged_output
from lynceus_core.logging import get_lynceus_logger, wide_log
from lynceus_core.manifest.common import Manifest
from rdkit import rdBase
from rdkit.Chem import Mol

from candidates.featurize.generators import FEATURE_GENERATOR_REGISTRY
from candidates.featurize.generators.feature_generator import (
    FeatureChunk,
    FeatureGenerator,
)
from candidates.preprocess.shard_processor import (
    MOL_BINARY_COLUMN,
)

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

STAGED_OUTPUT_TRANSFERS = 1
RUN_TIME_KEY = "run_time"
NUM_ROWS_KEY = "num_rows"
MANIFEST_FILE_SUFFIX = ".manifest.json"
MAX_TASKS_PER_CHILD = 100
DROPPED_COLUMNS = []

logger = get_lynceus_logger()

rdBase.DisableLog("rdApp.*")

T = TypeVar("T")

_WORKER_GENERATORS: dict[str, FeatureGenerator] | None = None


@dataclass(frozen=True)
class ProcessingSettings:
    batch_size: int
    chunk_size: int
    num_workers: int


def _manifest_path(manifest_dir: Path, output_path: Path) -> Path:
    return manifest_dir / f"{output_path.stem}{MANIFEST_FILE_SUFFIX}"


def _input_manifest(
    input_paths: list[str],
    manifest_path: Path,
    source_root: Path,
    expected_state: dict,
) -> Manifest:
    return Manifest(filepath=manifest_path, data=expected_state).set_source_files(
        input_paths, source_root
    )


def _is_up_to_date(manifest: Manifest, output_path: Path) -> bool:
    try:
        return output_path.is_file() and manifest.exists_superset()
    except Exception as error:
        logger.warning(
            "Failed to load existing manifest, re-generating.", error=str(error)
        )
        return False


def _build_feature_generators(generator_names: list[str]) -> list[FeatureGenerator]:
    return [FEATURE_GENERATOR_REGISTRY[name]() for name in generator_names]


def _init_worker(generator_names: list[str]) -> None:
    global _WORKER_GENERATORS
    _WORKER_GENERATORS = {
        generator.name: generator
        for generator in _build_feature_generators(generator_names)
    }


def _chunked(items: list[T], size: int) -> Iterator[list[T]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _deserialize_mol(mol_binary: bytes | None) -> Mol | None:
    if not mol_binary:
        return None
    try:
        mol = Mol(mol_binary)
    except Exception:
        return None
    return mol if mol.GetNumConformers() > 0 else None


def _deserialize_chunk(chunk: list[bytes | None]) -> list[Mol | None]:
    return [_deserialize_mol(mol_binary) for mol_binary in chunk]


def _generate_chunk(generator_name: str, chunk: list[bytes | None]) -> FeatureChunk:
    if _WORKER_GENERATORS is None:
        raise RuntimeError("worker not initialized: _WORKER_GENERATORS is None")
    return _WORKER_GENERATORS[generator_name].generate_feature_chunk(
        _deserialize_chunk(chunk)
    )


def _extract_mol_binaries(batch: pa.RecordBatch) -> list[bytes | None]:
    return batch.column(MOL_BINARY_COLUMN).to_pylist()


def _submit_chunks(
    executor: ProcessPoolExecutor,
    generators: list[FeatureGenerator],
    chunks: list[list[bytes | None]],
) -> dict[str, list[Future[FeatureChunk]]]:
    return {
        generator.name: [
            executor.submit(_generate_chunk, generator.name, chunk) for chunk in chunks
        ]
        for generator in generators
    }


def _feature_columns(
    generators: list[FeatureGenerator],
    pending: dict[str, list[Future[FeatureChunk]]],
) -> list[tuple[str, pa.Array]]:
    columns: list[tuple[str, pa.Array]] = []
    for generator in generators:
        results = [future.result() for future in pending[generator.name]]
        columns.extend(generator.to_columns(results))
    return columns


def _with_feature_columns(
    batch: pa.RecordBatch, columns: list[tuple[str, pa.Array]]
) -> pa.RecordBatch:
    drop_cols = [name for name in DROPPED_COLUMNS if name in batch.schema.names]
    base = batch.drop_columns(drop_cols)
    return pa.RecordBatch.from_arrays(
        [*base.columns, *(array for _, array in columns)],
        names=[*base.schema.names, *(name for name, _ in columns)],
    )


def _process_batch(
    batch: pa.RecordBatch,
    generators: list[FeatureGenerator],
    chunk_size: int,
    executor: ProcessPoolExecutor,
) -> pa.RecordBatch:
    chunks = list(_chunked(_extract_mol_binaries(batch), chunk_size))
    pending = _submit_chunks(executor, generators, chunks)
    return _with_feature_columns(batch, _feature_columns(generators, pending))


def _expected_schema_fields(
    input_schema: pa.Schema, generators: list[FeatureGenerator]
) -> set[str]:
    field_names = set(input_schema.names) - set(DROPPED_COLUMNS)
    for generator in generators:
        field_names.update(name for name, _ in generator.output_fields())
    return field_names


def _expected_state(
    feature_names: list[str],
    settings: ProcessingSettings,
    expected_fields: set[str],
) -> dict:
    return {
        "batch_size": settings.batch_size,
        "chunk_size": settings.chunk_size,
        "features": sorted(feature_names),
        "expected_fields": sorted(expected_fields),
    }


def _write_feature_file(
    input_files: list[pq.ParquetFile],
    output_file: Path,
    generators: list[FeatureGenerator],
    settings: ProcessingSettings,
) -> None:
    total_rows = sum(f.metadata.num_rows for f in input_files)
    processed_rows = 0
    batch_index = 0
    writer: pq.ParquetWriter | None = None

    with ExitStack() as stack:
        executor = stack.enter_context(
            ProcessPoolExecutor(
                max_workers=settings.num_workers,
                initializer=_init_worker,
                initargs=([generator.name for generator in generators],),
                max_tasks_per_child=MAX_TASKS_PER_CHILD,
            )
        )
        for input_file in input_files:
            for batch in input_file.iter_batches(batch_size=settings.batch_size):
                batch_index += 1
                new_batch = _process_batch(
                    batch, generators, settings.chunk_size, executor
                )
                if writer is None:
                    writer = stack.enter_context(
                        pq.ParquetWriter(output_file, new_batch.schema)
                    )
                writer.write_batch(new_batch)
                processed_rows += new_batch.num_rows

                logger.info(
                    "Processed batch",
                    batch_index=batch_index,
                    processed=processed_rows,
                    total_rows=total_rows,
                )


def _generate_via_staged_output(
    input_files: list[pq.ParquetFile],
    output_path: Path,
    generators: list[FeatureGenerator],
    settings: ProcessingSettings,
    scratch_dir: str | None,
) -> None:
    with staged_output(
        output_path.parent,
        transfers=STAGED_OUTPUT_TRANSFERS,
        scratch_dir=scratch_dir,
    ) as local_output:
        _write_feature_file(
            input_files, local_output / output_path.name, generators, settings
        )


def _save_run_manifest(
    manifest: Manifest, elapsed_seconds: float, num_rows: int
) -> None:
    manifest.data[RUN_TIME_KEY] = str(datetime.timedelta(seconds=elapsed_seconds))
    manifest.data[NUM_ROWS_KEY] = num_rows
    manifest.save()


@click.command("generate_features")
@click.option(
    "--source-root",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Directory to base the relative paths on in the manifest.",
)
@click.option(
    "--input",
    "input_paths",
    required=True,
    multiple=True,
    type=click.Path(exists=True, dir_okay=False, readable=True),
    help="Path to an input Parquet file (repeatable).",
)
@click.option(
    "--output",
    "output_path",
    required=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Path to the output Parquet file.",
)
@click.option(
    "--manifest-dir",
    "manifest_dir",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Directory the shard manifest is written to, named after the output file.",
)
@click.option(
    "--batch-size",
    "batch_size",
    default=2_500,
    type=click.IntRange(min=1),
    show_default=True,
    help="Parquet read batch size.",
)
@click.option(
    "--chunk-size",
    "chunk_size",
    default=50,
    type=click.IntRange(min=1),
    show_default=True,
    help="Worker chunk size for the feature generation process pool.",
)
@click.option(
    "--num-workers",
    "num_workers",
    default="auto",
    type=NumWorkers(),
    show_default=True,
    help="Number of parallel workers (integer >= 1 or 'auto').",
)
@click.option(
    "--features",
    "-f",
    "features",
    multiple=True,
    type=click.Choice(list(FEATURE_GENERATOR_REGISTRY), case_sensitive=False),
    default=list(FEATURE_GENERATOR_REGISTRY),
    show_default=True,
    help="Features to generate.",
)
@click.option(
    "--scratch-dir",
    type=str,
    default=None,
    help="Local directory for the feature file before it is copied to --output "
    "(defaults to the system temp directory).",
)
@wide_log(logger)
def featurize_candidate_shard(
    source_root: Path,
    input_paths: tuple[str, ...],
    output_path: Path,
    manifest_dir: Path,
    batch_size: int,
    chunk_size: int,
    num_workers: int,
    features: tuple[str, ...],
    scratch_dir: str | None,
) -> None:
    inputs = list(input_paths)
    click.echo(f"Processing {len(inputs)} input file(s) into {output_path}...")

    feature_names = list(features)
    generators = _build_feature_generators(feature_names)
    settings = ProcessingSettings(batch_size, chunk_size, num_workers)

    input_files = [pq.ParquetFile(path) for path in inputs]
    num_rows = sum(f.metadata.num_rows for f in input_files)
    expected_fields = _expected_schema_fields(input_files[0].schema_arrow, generators)

    manifest = _input_manifest(
        inputs,
        _manifest_path(manifest_dir, output_path),
        source_root,
        _expected_state(feature_names, settings, expected_fields),
    )

    if _is_up_to_date(manifest, output_path):
        logger.info(
            "Valid manifest found. Features already generated.",
            manifest=manifest.data,
        )
        click.echo("Done!")
        return

    logger.info(
        "Generating features",
        sources=inputs,
        output_path=output_path,
        source_root=str(source_root),
        workers=num_workers,
        features=feature_names,
        scratch_dir=scratch_dir,
    )

    start_time = time.perf_counter()
    _generate_via_staged_output(
        input_files, output_path, generators, settings, scratch_dir
    )
    _save_run_manifest(manifest, time.perf_counter() - start_time, num_rows)

    logger.info("Finished generating features", manifest=manifest.data)
    click.echo("Done!")


if __name__ == "__main__":
    featurize_candidate_shard()

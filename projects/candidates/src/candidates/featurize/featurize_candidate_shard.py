# projects/candidates/src/candidates/featurize/featurize_candidate_shard.py


import datetime
import inspect
import json
import os
import time
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from typing import Sequence

import click
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from lynceus_core.cli import NumWorkers
from lynceus_core.io.staged_io import staged_output
from lynceus_core.logging import get_lynceus_logger, wide_log
from lynceus_core.manifest.common import Manifest
from rdkit import rdBase
from rdkit.Chem import Mol, MolFromMolBlock

from candidates.featurize.generators import FEATURE_GENERATOR_REGISTRY
from candidates.featurize.generators.feature_generator import (
    FeatureChunk,
    FeatureGenerator,
)
from candidates.preprocess.shard_processor import (
    BOLTZMANN_WEIGHTS_COLUMN,
    ENERGIES_COLUMN,
    MOL_BINARY_COLUMN,
    STANDARDIZED_SMILES_COLUMN,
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
DROPPED_COLUMNS = [
    "conformer",
    "smiles",
    STANDARDIZED_SMILES_COLUMN,
    MOL_BINARY_COLUMN,
    ENERGIES_COLUMN,
    BOLTZMANN_WEIGHTS_COLUMN,
]

logger = get_lynceus_logger()

rdBase.DisableLog("rdApp.*")

_WORKER_GENERATORS: dict[str, FeatureGenerator] | None = None


def _manifest_path(manifest_dir: Path, output_path: Path) -> Path:
    return manifest_dir / f"{output_path.stem}{MANIFEST_FILE_SUFFIX}"


def _input_manifest(
    input_path: str,
    manifest_path: Path,
    source_root: Path,
    expected_state: dict,
) -> Manifest:
    return Manifest(filepath=manifest_path, data=expected_state).set_source_files(
        [input_path], source_root
    )


def _already_generated(manifest: Manifest, output_path: Path) -> bool:
    return output_path.is_file() and manifest.exists_superset()


def _init_worker(
    generator_names: list[str],
    checkpoint_path: Path | None = None,
) -> None:
    global _WORKER_GENERATORS
    _WORKER_GENERATORS = {
        generator.name: generator
        for generator in _build_feature_generators(generator_names, checkpoint_path)
    }


def _build_feature_generators(
    generator_names: list[str],
    checkpoint_path: Path | None = None,
) -> list[FeatureGenerator]:
    generators: list[FeatureGenerator] = []
    for name in generator_names:
        factory = FEATURE_GENERATOR_REGISTRY[name]
        params = inspect.signature(factory).parameters
        if checkpoint_path is not None and "artifact_path" in params:
            generators.append(factory(artifact_path=checkpoint_path))
        else:
            generators.append(factory())
    return generators


def _chunk_list(input_list: list, size: int):
    for i in range(0, len(input_list), size):
        yield input_list[i : i + size]


def _attach_boltzmann_weights(
    mol: Mol,
    weights: Sequence[float] | None,
) -> Mol:
    n_confs = mol.GetNumConformers()
    if n_confs == 0:
        return mol

    if weights is not None and len(weights) == n_confs:
        arr = np.asarray(weights, dtype=np.float64)
        total = float(arr.sum())
        norm = (arr / total) if total > 0 else np.full(n_confs, 1.0 / n_confs)
    else:
        norm = np.full(n_confs, 1.0 / n_confs)

    for cid, w in enumerate(norm):
        mol.GetConformer(cid).SetDoubleProp("boltzmann_weight", float(w))

    mol.SetProp("_boltzmann_weights", json.dumps(norm.tolist()))
    return mol


def _deserialize_mol(
    mol_binary: bytes | None,
    weights: list[float] | None = None,
    fallback_molblock: str | None = None,
) -> Mol | None:
    mol: Mol | None = None
    if mol_binary:
        try:
            mol = Mol(mol_binary)  # type: ignore[arg-type]
        except Exception:
            mol = None
    elif fallback_molblock:
        mol = MolFromMolBlock(fallback_molblock, removeHs=False)

    if mol is None or mol.GetNumConformers() == 0:
        return None
    return _attach_boltzmann_weights(mol, weights)


def _deserialize_chunk(
    chunk: list[tuple[bytes | None, list[float] | None, str | None]],
) -> list[Mol | None]:
    return [
        _deserialize_mol(mol_binary, weights, fallback)
        for mol_binary, weights, fallback in chunk
    ]


def _generate_cpu_chunk(
    generator_name: str,
    chunk: list[tuple[bytes | None, list[float] | None, str | None]],
) -> FeatureChunk:
    if _WORKER_GENERATORS is None:
        raise RuntimeError("worker not initialized: _WORKER_GENERATORS is None")
    return _WORKER_GENERATORS[generator_name].generate_feature_chunk(
        _deserialize_chunk(chunk)
    )


def _extract_input_rows(
    batch: pa.RecordBatch,
) -> list[tuple[bytes | None, list[float] | None, str | None]]:
    col_names = set(batch.schema.names)
    binaries = (
        batch[MOL_BINARY_COLUMN].to_pylist()
        if MOL_BINARY_COLUMN in col_names
        else [None] * batch.num_rows
    )
    weights = (
        batch[BOLTZMANN_WEIGHTS_COLUMN].to_pylist()
        if BOLTZMANN_WEIGHTS_COLUMN in col_names
        else [None] * batch.num_rows
    )
    fallbacks = (
        batch["conformer"].to_pylist()
        if "conformer" in col_names
        else [None] * batch.num_rows
    )
    return list(zip(binaries, weights, fallbacks))


def _submit_cpu_chunks(
    executor: ProcessPoolExecutor,
    cpu_generators: list[FeatureGenerator],
    chunks: list[list[tuple[bytes | None, list[float] | None, str | None]]],
) -> dict[str, list[Future[FeatureChunk]]]:
    return {
        generator.name: [
            executor.submit(_generate_cpu_chunk, generator.name, chunk)
            for chunk in chunks
        ]
        for generator in cpu_generators
    }


def _process_batch(
    batch: pa.RecordBatch,
    feature_generators: list[FeatureGenerator],
    chunk_size: int,
    executor: ProcessPoolExecutor,
) -> pa.RecordBatch:
    cpu_generators = [g for g in feature_generators if g.device == "cpu"]
    gpu_generators = [g for g in feature_generators if g.device == "gpu"]

    rows = _extract_input_rows(batch)
    chunks = list(_chunk_list(rows, chunk_size))
    pending_cpu = _submit_cpu_chunks(executor, cpu_generators, chunks)

    gpu_chunks_by_name: dict[str, list[FeatureChunk]] = {}
    if gpu_generators:
        batch_mols = _deserialize_chunk(rows)
        for generator in gpu_generators:
            gpu_chunks_by_name[generator.name] = [
                generator.generate_feature_chunk(batch_mols)
            ]

    drop_cols = [c for c in DROPPED_COLUMNS if c in batch.schema.names]
    base = batch.drop_columns(drop_cols)
    arrays = list(base.columns)
    names = list(base.schema.names)

    for generator in feature_generators:
        results = (
            [future.result() for future in pending_cpu.pop(generator.name)]
            if generator.device == "cpu"
            else gpu_chunks_by_name[generator.name]
        )
        for field_name, array in generator.to_columns(results):
            arrays.append(array)
            names.append(field_name)

    return pa.RecordBatch.from_arrays(arrays, names=names)


def _expected_schema_fields(
    input_schema: pa.Schema, feature_generators: list[FeatureGenerator]
) -> set[str]:
    field_names = set(input_schema.names) - set(DROPPED_COLUMNS)
    for generator in feature_generators:
        field_names.update(name for name, _ in generator.output_fields())
    return field_names


def _write_feature_file(
    input_path: str,
    output_file: Path,
    feature_generators: list[FeatureGenerator],
    batch_size: int,
    chunk_size: int,
    num_workers: int,
    checkpoint_path: Path | None = None,
) -> None:
    parquet_file = pq.ParquetFile(input_path)
    num_rows = parquet_file.metadata.num_rows
    cpu_names = [g.name for g in feature_generators if g.device == "cpu"]
    writer = None

    try:
        with ProcessPoolExecutor(
            max_workers=num_workers,
            initializer=_init_worker,
            initargs=(cpu_names, checkpoint_path),
            max_tasks_per_child=MAX_TASKS_PER_CHILD,
        ) as executor:
            for i, batch in enumerate(parquet_file.iter_batches(batch_size=batch_size)):
                new_batch = _process_batch(
                    batch, feature_generators, chunk_size, executor
                )

                if writer is None:
                    writer = pq.ParquetWriter(output_file, new_batch.schema)

                writer.write_batch(new_batch)
                del batch, new_batch

                logger.info(
                    "Processed batch",
                    batch_index=i + 1,
                    processed=min((i + 1) * batch_size, num_rows),
                    total_rows=num_rows,
                )
    finally:
        if writer is not None:
            writer.close()


def _generate_via_staged_output(
    input_path: str,
    output_path: Path,
    feature_generators: list[FeatureGenerator],
    batch_size: int,
    chunk_size: int,
    num_workers: int,
    scratch_dir: str | None,
) -> None:
    with staged_output(
        output_path.parent,
        transfers=STAGED_OUTPUT_TRANSFERS,
        scratch_dir=scratch_dir,
    ) as local_output:
        _write_feature_file(
            input_path,
            local_output / output_path.name,
            feature_generators,
            batch_size,
            chunk_size,
            num_workers,
        )


@click.command("generate_features")
@click.option(
    "--source-root",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Directory to base the relative paths on in the manifest.",
)
@click.option(
    "--input",
    "input_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, readable=True),
    help="Path to the input Parquet file.",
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
@click.option(
    "--checkpoint-path",
    "checkpoint_path",
    type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path),
    default=None,
    help="Path to the model checkpoint/artifact file.",
)
@wide_log(logger)
def featurize_candidate_shard(
    source_root: Path,
    input_path: str,
    output_path: Path,
    manifest_dir: Path,
    batch_size: int,
    chunk_size: int,
    num_workers: int,
    features: tuple[str, ...],
    scratch_dir: str | None,
    checkpoint_path: Path | None,
) -> None:
    click.echo(f"Processing {input_path}...")

    feature_names = list(features)
    feature_generators = _build_feature_generators(feature_names, checkpoint_path)
    expected_fields = _expected_schema_fields(
        pq.ParquetFile(input_path).schema_arrow, feature_generators
    )

    expected_state = {
        "batch_size": batch_size,
        "chunk_size": chunk_size,
        "features": sorted(feature_names),
        "expected_fields": sorted(expected_fields),
    }
    if checkpoint_path is not None:
        expected_state["checkpoint_path"] = str(checkpoint_path.resolve())

    manifest = _input_manifest(
        input_path,
        _manifest_path(manifest_dir, output_path),
        source_root,
        expected_state,
    )

    try:
        if _already_generated(manifest, output_path):
            logger.info(
                "Valid manifest found. Features already generated.",
                manifest=manifest.data,
            )
            click.echo("Done!")
            return
    except Exception as e:
        logger.warning("Failed to load existing manifest, re-generating.", error=str(e))

    logger.info(
        "Generating features",
        source=input_path,
        output_path=output_path,
        source_root=str(source_root),
        workers=num_workers,
        features=feature_names,
        scratch_dir=scratch_dir,
    )

    start_time = time.perf_counter()

    _generate_via_staged_output(
        input_path,
        Path(output_path),
        feature_generators,
        batch_size,
        chunk_size,
        num_workers,
        scratch_dir,
    )

    elapsed_time = time.perf_counter() - start_time
    manifest.data[RUN_TIME_KEY] = str(datetime.timedelta(seconds=elapsed_time))
    manifest.data[NUM_ROWS_KEY] = pq.ParquetFile(input_path).metadata.num_rows
    manifest.save()

    logger.info("Finished generating features", manifest=manifest.data)
    click.echo("Done!")


if __name__ == "__main__":
    featurize_candidate_shard()

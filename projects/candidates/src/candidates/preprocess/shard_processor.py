# projects/candidates/src/candidates/preprocess/shard_processor.py


from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from lynceus_core.io.staged_io import staged_output
from lynceus_core.logging import get_lynceus_logger

from candidates.preprocess.conformer_ensemble import (
    ConformerConfig,
    ConformerResult,
    build_embed_params,
    generate_ligand_ensemble,
)

STAGED_OUTPUT_TRANSFERS = 1

STANDARDIZED_SMILES_COLUMN = "standardized_smiles"
MOL_BINARY_COLUMN = "mol_binary"
NUM_CONFORMERS_COLUMN = "num_conformers"
ENERGIES_COLUMN = "energies"
BOLTZMANN_WEIGHTS_COLUMN = "boltzmann_weights"

logger = get_lynceus_logger()


def _process_chunk(
    smiles_chunk: list[tuple[str, str]],
    config: ConformerConfig,
) -> list[ConformerResult]:
    embed_params = build_embed_params(config)
    return [
        generate_ligand_ensemble(str(mol_id), smiles, config, embed_params)
        for mol_id, smiles in smiles_chunk
    ]


def _chunk_list(input_list: list, size: int):
    for i in range(0, len(input_list), size):
        yield input_list[i : i + size]


def _output_schema(input_schema: pa.Schema) -> pa.Schema:
    return (
        input_schema.append(pa.field(STANDARDIZED_SMILES_COLUMN, pa.string()))
        .append(pa.field(MOL_BINARY_COLUMN, pa.binary()))
        .append(pa.field(NUM_CONFORMERS_COLUMN, pa.int32()))
        .append(pa.field(ENERGIES_COLUMN, pa.list_(pa.float32())))
        .append(pa.field(BOLTZMANN_WEIGHTS_COLUMN, pa.list_(pa.float32())))
    )


def _generate_batch_conformers(
    executor: ProcessPoolExecutor,
    batch: pa.RecordBatch,
    chunk_size: int,
    config: ConformerConfig,
) -> pa.RecordBatch:
    id_smiles = list(zip(batch["id"].to_pylist(), batch["smiles"].to_pylist()))
    futures = [
        executor.submit(_process_chunk, chunk, config)
        for chunk in _chunk_list(id_smiles, chunk_size)
    ]

    results = [item for future in futures for item in future.result()]

    return (
        batch.append_column(
            STANDARDIZED_SMILES_COLUMN,
            pa.array([r.standardized_smiles for r in results], type=pa.string()),
        )
        .append_column(
            MOL_BINARY_COLUMN,
            pa.array([r.mol_binary for r in results], type=pa.binary()),
        )
        .append_column(
            NUM_CONFORMERS_COLUMN,
            pa.array([r.num_conformers for r in results], type=pa.int32()),
        )
        .append_column(
            ENERGIES_COLUMN,
            pa.array([r.energies for r in results], type=pa.list_(pa.float32())),
        )
        .append_column(
            BOLTZMANN_WEIGHTS_COLUMN,
            pa.array(
                [r.boltzmann_weights for r in results], type=pa.list_(pa.float32())
            ),
        )
    )


def _write_conformer_file(
    input_path: str,
    output_file: Path,
    batch_size: int,
    chunk_size: int,
    num_workers: int,
    config: ConformerConfig,
) -> None:
    parquet_file = pq.ParquetFile(input_path)
    num_rows = parquet_file.metadata.num_rows
    schema = _output_schema(parquet_file.schema_arrow)

    with (
        ProcessPoolExecutor(max_workers=num_workers) as executor,
        pq.ParquetWriter(output_file, schema) as writer,
    ):
        for i, batch in enumerate(parquet_file.iter_batches(batch_size=batch_size)):
            writer.write_batch(
                _generate_batch_conformers(executor, batch, chunk_size, config)
            )
            logger.info(
                "Processed batch",
                batch_index=i + 1,
                processed=min((i + 1) * batch_size, num_rows),
                total_rows=num_rows,
            )


def process_conformer_shard(
    input_path: str,
    output_path: Path,
    batch_size: int,
    chunk_size: int,
    num_workers: int,
    scratch_dir: str | None,
    config: ConformerConfig,
) -> None:
    with staged_output(
        output_path.parent,
        transfers=STAGED_OUTPUT_TRANSFERS,
        scratch_dir=scratch_dir,
    ) as local_output:
        _write_conformer_file(
            input_path,
            local_output / output_path.name,
            batch_size,
            chunk_size,
            num_workers,
            config,
        )

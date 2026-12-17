import multiprocessing as mp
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

_WORKER_CONFIG: ConformerConfig | None = None
_WORKER_EMBED_PARAMS = None
_WORKER_FALLBACK_PARAMS = None


def _init_worker(config: ConformerConfig) -> None:
    global _WORKER_CONFIG, _WORKER_EMBED_PARAMS, _WORKER_FALLBACK_PARAMS
    _WORKER_CONFIG = config
    _WORKER_EMBED_PARAMS = build_embed_params(config)
    _WORKER_FALLBACK_PARAMS = build_embed_params(config, use_random_coords=True)


def _process_row(idx: int, mol_id: str, smiles: str) -> tuple[int, ConformerResult]:
    assert _WORKER_CONFIG is not None
    result = generate_ligand_ensemble(
        mol_id,
        smiles,
        _WORKER_CONFIG,
        _WORKER_EMBED_PARAMS,  # ty: ignore[invalid-argument-type]
        _WORKER_FALLBACK_PARAMS,
    )
    return idx, result


def _output_schema(input_schema: pa.Schema) -> pa.Schema:
    return (
        input_schema.append(pa.field(STANDARDIZED_SMILES_COLUMN, pa.string()))
        .append(pa.field(MOL_BINARY_COLUMN, pa.binary()))
        .append(pa.field(NUM_CONFORMERS_COLUMN, pa.int32()))
        .append(pa.field(ENERGIES_COLUMN, pa.list_(pa.float32())))
        .append(pa.field(BOLTZMANN_WEIGHTS_COLUMN, pa.list_(pa.float32())))
    )


def _generate_table_conformers(
    executor: ProcessPoolExecutor,
    table: pa.Table,
) -> pa.Table:
    rows = [
        (idx, str(mol_id), smiles)
        for idx, (mol_id, smiles) in enumerate(
            zip(table["id"].to_pylist(), table["smiles"].to_pylist())
        )
    ]
    rows.sort(key=lambda r: len(r[2]), reverse=True)

    futures = [
        executor.submit(_process_row, idx, mol_id, smiles)
        for idx, mol_id, smiles in rows
    ]

    results: list[ConformerResult | None] = [None] * len(rows)
    for future in futures:
        idx, result = future.result()
        results[idx] = result

    ordered: list[ConformerResult] = [r for r in results if r is not None]

    return (
        table.append_column(
            STANDARDIZED_SMILES_COLUMN,
            pa.array([r.standardized_smiles for r in ordered], type=pa.string()),
        )
        .append_column(
            MOL_BINARY_COLUMN,
            pa.array([r.mol_binary for r in ordered], type=pa.binary()),
        )
        .append_column(
            NUM_CONFORMERS_COLUMN,
            pa.array([r.num_conformers for r in ordered], type=pa.int32()),
        )
        .append_column(
            ENERGIES_COLUMN,
            pa.array([r.energies for r in ordered], type=pa.list_(pa.float32())),
        )
        .append_column(
            BOLTZMANN_WEIGHTS_COLUMN,
            pa.array(
                [r.boltzmann_weights for r in ordered], type=pa.list_(pa.float32())
            ),
        )
    )


def _write_conformer_file(
    input_path: str,
    output_file: Path,
    num_workers: int,
    config: ConformerConfig,
) -> None:
    with ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=mp.get_context("forkserver"),
        initializer=_init_worker,
        initargs=(config,),
    ) as executor:
        table = pq.read_table(input_path)
        schema = _output_schema(table.schema)
        output_table = _generate_table_conformers(executor, table)

    pq.write_table(output_table.cast(schema), output_file)
    logger.info("Processed shard", total_rows=table.num_rows)


def process_conformer_shard(
    input_path: str,
    output_path: Path,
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
            num_workers,
            config,
        )

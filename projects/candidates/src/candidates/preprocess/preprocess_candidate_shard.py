# projects/candidates/src/candidates/preprocess/preprocess_candidate_shard.py


import datetime
import time
from dataclasses import asdict
from pathlib import Path

import click
import pyarrow.parquet as pq
from lynceus_core.cli import NumWorkers
from lynceus_core.logging import get_lynceus_logger, wide_log
from lynceus_core.manifest.common import Manifest

from candidates.preprocess.conformer_ensemble import ConformerConfig
from candidates.preprocess.shard_processor import process_conformer_shard

RUN_TIME_KEY = "run_time"
NUM_ROWS_KEY = "num_rows"
MANIFEST_FILE_SUFFIX = ".manifest.json"

logger = get_lynceus_logger()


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


@click.command("preprocess_candidate_shard")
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
)
@click.option(
    "--manifest-dir",
    "manifest_dir",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Directory the shard manifest is written to, named after the output file.",
)
@click.option(
    "--batch-size", default=10_000, type=click.IntRange(min=1), show_default=True
)
@click.option("--chunk-size", default=25, type=click.IntRange(min=1), show_default=True)
@click.option("--num-workers", default="auto", type=NumWorkers(), show_default=True)
@click.option(
    "--num-raw-conformers", default=64, type=click.IntRange(min=1), show_default=True
)
@click.option(
    "--max-conformers", default=16, type=click.IntRange(min=1), show_default=True
)
@click.option(
    "--energy-window-kcal",
    default=6.0,
    type=click.FloatRange(min=0.0),
    show_default=True,
)
@click.option(
    "--rmsd-threshold", default=0.75, type=click.FloatRange(min=0.0), show_default=True
)
@click.option("--scratch-dir", type=str, default=None)
@wide_log(logger)
def preprocess_candidate_shard(
    source_root: Path,
    input_path: str,
    output_path: Path,
    manifest_dir: Path,
    batch_size: int,
    chunk_size: int,
    num_workers: int,
    num_raw_conformers: int,
    max_conformers: int,
    energy_window_kcal: float,
    rmsd_threshold: float,
    scratch_dir: str | None,
) -> None:
    click.echo(f"Processing {input_path}...")

    config = ConformerConfig(
        num_raw_conformers=num_raw_conformers,
        max_conformers=max_conformers,
        energy_window_kcal=energy_window_kcal,
        rmsd_threshold=rmsd_threshold,
    )
    expected_state = {
        "batch_size": batch_size,
        "chunk_size": chunk_size,
        **asdict(config),
    }
    manifest = _input_manifest(
        input_path,
        _manifest_path(manifest_dir, output_path),
        source_root,
        expected_state,
    )

    try:
        if _already_generated(manifest, output_path):
            logger.info("Valid manifest found.", manifest=manifest.data)
            click.echo("Done!")
            return
    except Exception as e:
        logger.warning("Failed to load existing manifest, re-generating.", error=str(e))

    logger.info(
        "Preprocessing",
        source=input_path,
        output_path=output_path,
        source_root=str(source_root),
        workers=num_workers,
        scratch_dir=scratch_dir,
        **asdict(config),
    )

    start_time = time.perf_counter()
    process_conformer_shard(
        input_path,
        output_path,
        batch_size,
        chunk_size,
        num_workers,
        scratch_dir,
        config,
    )

    elapsed_time = time.perf_counter() - start_time
    manifest.data[RUN_TIME_KEY] = str(datetime.timedelta(seconds=elapsed_time))
    manifest.data[NUM_ROWS_KEY] = pq.ParquetFile(input_path).metadata.num_rows
    manifest.save()

    logger.info("Finished preprocessing", manifest=manifest.data)
    click.echo("Done!")


if __name__ == "__main__":
    preprocess_candidate_shard()

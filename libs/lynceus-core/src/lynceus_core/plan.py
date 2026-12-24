# libs/lynceus-core/src/lynceus_core/plan.py


import json
import math
from pathlib import Path
from typing import Any

import click

from lynceus_core.manifest.common import (
    PATH_FIELD,
    SOURCE_FILES_KEY,
    Manifest,
)

SourceEntry = dict[str, Any]
BatchEntry = dict[str, Any]


def _scan_files(source_root: Path, source_glob: str) -> list[SourceEntry]:
    paths = (path for path in source_root.glob(source_glob) if path.is_file())
    return Manifest.describe_files(paths, source_root)


def _extract_sources(files: list[SourceEntry]) -> list[str]:
    return [Path(entry[PATH_FIELD]).name for entry in files]


def _file_sizes(source_root: Path, files: list[SourceEntry]) -> list[tuple[str, int]]:
    sized: list[tuple[str, int]] = []
    for entry in files:
        rel_path = Path(entry[PATH_FIELD])
        size_bytes = (source_root / rel_path).stat().st_size
        sized.append((rel_path.name, size_bytes))
    return sized


def _pack_batches(
    source_root: Path,
    files: list[SourceEntry],
    target_batch_mb: int | None,
    min_batches: int,
    max_batches: int | None,
) -> list[BatchEntry]:
    sized = _file_sizes(source_root, files)
    if target_batch_mb is None:
        return [
            {"output": name, "inputs": [name]}
            for name, _ in sorted(sized, key=lambda item: item[0])
        ]

    total_bytes = sum(size for _, size in sized)
    target_bytes = target_batch_mb * 1024 * 1024
    raw_count = math.ceil(total_bytes / target_bytes) if total_bytes > 0 else 1
    num_batches = max(min_batches, raw_count)
    if max_batches is not None:
        num_batches = min(num_batches, max_batches)
    num_batches = min(num_batches, len(sized))

    buckets: list[list[str]] = [[] for _ in range(num_batches)]
    bucket_sizes = [0] * num_batches

    for name, size in sorted(sized, key=lambda item: (-item[1], item[0])):
        target_idx = min(range(num_batches), key=lambda i: bucket_sizes[i])
        buckets[target_idx].append(name)
        bucket_sizes[target_idx] += size

    suffix = Path(sized[0][0]).suffix
    return [
        {"output": f"shard_{i}{suffix}", "inputs": sorted(inputs)}
        for i, inputs in enumerate(buckets)
    ]


def _write_plan(
    sources: list[str],
    batches: list[BatchEntry],
    output_file: Path,
) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {"sources": sources, "batches": batches}
    output_file.write_text(json.dumps(payload, separators=(",", ":")))


def _persist_source_files(files: list[SourceEntry], persist_file: Path) -> None:
    Manifest(data={SOURCE_FILES_KEY: files}, filepath=persist_file).save()


@click.command()
@click.option(
    "--source-root",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Directory to scan for files.",
)
@click.option(
    "--source-glob",
    default="*",
    show_default=True,
    help="Glob, relative to --source-root, selecting the files.",
)
@click.option(
    "--output-file",
    default="/tmp/manifest.json",
    show_default=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="File the plan JSON is written to (read as an Argo output parameter).",
)
@click.option(
    "--persist-file",
    required=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="File the planned source files and their fingerprints are persisted to.",
)
@click.option(
    "--target-batch-mb",
    default=None,
    type=click.IntRange(min=1),
    help="Target combined input size per batch in MiB.",
)
@click.option(
    "--min-batches",
    default=1,
    show_default=True,
    type=click.IntRange(min=1),
    help="Minimum number of batches to emit (capped at the number of input files).",
)
@click.option(
    "--max-batches",
    default=None,
    type=click.IntRange(min=1),
    help="Optional upper bound on the number of batches to emit.",
)
def generate_plan(
    source_root: Path,
    source_glob: str,
    output_file: Path,
    persist_file: Path,
    target_batch_mb: int | None,
    min_batches: int,
    max_batches: int | None,
) -> None:
    files = _scan_files(source_root, source_glob)
    if not files:
        raise click.ClickException(
            f"No files matched {source_glob!r} under {source_root}"
        )

    sources = _extract_sources(files)
    batches = _pack_batches(
        source_root,
        files,
        target_batch_mb=target_batch_mb,
        min_batches=min_batches,
        max_batches=max_batches,
    )
    _persist_source_files(files, persist_file)
    _write_plan(sources, batches, output_file)
    click.echo(f"Planned {len(sources)} files into {len(batches)} batches")

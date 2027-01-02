# libs/lynceus_core/shards/filter.py

import datetime
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import click
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from lynceus_core.logging import get_lynceus_logger, wide_log
from lynceus_core.manifest.common import Manifest

logger = get_lynceus_logger()

_OPS = {
    "<": pc.less,
    "<=": pc.less_equal,
    ">": pc.greater,
    ">=": pc.greater_equal,
    "=": pc.equal,
    "!=": pc.not_equal,
}

# Match: <column> <op> <value>
_FILTER_RE = re.compile(r"^\s*([\w.]+)\s*(<=|>=|!=|==|=|<|>)\s*(.+?)\s*$")


@dataclass(frozen=True)
class FilterSpec:
    column: str
    op: str
    raw_value: str

    def as_dict(self) -> dict[str, str]:
        return {
            "column": self.column,
            "op": self.op,
            "value": self.raw_value,
        }


def _parse_filter_expr(expr: str) -> FilterSpec:
    match = _FILTER_RE.match(expr)
    if not match:
        raise click.BadParameter(
            f"Invalid filter expression {expr!r}. Expected '<col><op><value>',"
            " e.g. 'mw<500' or 'logp<=5'."
        )
    column, op, raw_value = match.groups()
    if op == "==":
        op = "="
    if op not in _OPS:
        raise click.BadParameter(f"Unsupported operator {op!r} in filter {expr!r}.")
    return FilterSpec(column=column, op=op, raw_value=raw_value)


def _coerce_value(raw_value: str, field_type: pa.DataType) -> Any:
    if pa.types.is_boolean(field_type):
        lowered = raw_value.lower()
        if lowered in {"true", "1", "yes"}:
            return True
        if lowered in {"false", "0", "no"}:
            return False
        raise click.BadParameter(f"Cannot parse boolean value {raw_value!r}.")

    if pa.types.is_integer(field_type):
        return int(raw_value)

    if pa.types.is_floating(field_type) or pa.types.is_decimal(field_type):
        return float(raw_value)

    if pa.types.is_string(field_type) or pa.types.is_large_string(field_type):
        return raw_value.strip("'\"")

    return pa.scalar(raw_value).cast(field_type).as_py()


def _is_null_check(spec: FilterSpec) -> bool:
    return spec.op in {"=", "!="} and spec.raw_value.lower() in {"null", "none"}


def _build_mask(batch: pa.RecordBatch, filters: list[FilterSpec]) -> pa.Array:
    combined_mask: pa.Array | None = None

    for spec in filters:
        col_idx = batch.schema.get_field_index(spec.column)
        if col_idx == -1:
            raise click.BadParameter(
                f"Column {spec.column!r} not found in schema: {batch.schema.names}"
            )

        field = batch.schema.field(col_idx)
        column = batch.column(col_idx)
        pc_op = _OPS[spec.op]

        if _is_null_check(spec):
            mask = pc.is_null(column)
            if spec.op == "!=":
                mask = pc.invert(mask)
        else:
            value = _coerce_value(spec.raw_value, field.type)
            scalar = pa.scalar(value, type=field.type)
            mask = pc_op(column, scalar)

        combined_mask = mask if combined_mask is None else pc.and_(combined_mask, mask)

    assert combined_mask is not None
    return combined_mask


def _normalize_filters_for_manifest(filters: list[FilterSpec]) -> list[dict[str, str]]:
    return sorted(
        (f.as_dict() for f in filters),
        key=lambda d: (d["column"], d["op"], d["value"]),
    )


def _manifest_path(output_path: Path, manifest_dir: Path) -> Path:
    return manifest_dir / f"{output_path.stem}.manifest.json"


@click.command("filter")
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
    type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path),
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
    "--filter",
    "filter_exprs",
    multiple=True,
    help="Filter condition '<col><op><value>' (repeatable, ANDed together),"
    " e.g. --filter 'mw<500'.",
)
@click.option(
    "--batch-size",
    default=100_000,
    show_default=True,
    type=click.IntRange(min=1),
    help="Number of rows per read batch.",
)
@wide_log(logger)
def filter_shard(
    source_root: Path,
    input_paths: tuple[Path, ...],
    output_path: Path,
    manifest_dir: Path,
    filter_exprs: tuple[str, ...],
    batch_size: int,
) -> None:
    inputs = list(input_paths)
    filters = [_parse_filter_expr(expr) for expr in filter_exprs]

    click.echo(f"Processing {len(inputs)} input file(s) into {output_path}...")

    relative_inputs = [
        str(p.resolve().relative_to(source_root.resolve()))
        if p.resolve().is_relative_to(source_root.resolve())
        else str(p)
        for p in inputs
    ]

    manifest_data = {
        "source_root": str(source_root),
        "inputs": relative_inputs,
        "output": str(output_path),
        "filters": _normalize_filters_for_manifest(filters),
        "batch_size": batch_size,
    }
    manifest_path = _manifest_path(output_path, manifest_dir)
    manifest = Manifest(data=manifest_data, filepath=str(manifest_path))

    try:
        if manifest.exists_superset() and output_path.exists():
            logger.info("Valid manifest found.", manifest=manifest.data)
            click.echo("Done!")
            return
    except Exception as e:
        logger.warning("Failed to load existing manifest, re-generating.", error=str(e))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.perf_counter()

    input_files = [pq.ParquetFile(path) for path in inputs]
    schema = input_files[0].schema_arrow

    for pq_file in input_files[1:]:
        if not pq_file.schema_arrow.equals(schema, check_metadata=False):
            raise RuntimeError(
                f"Schema mismatch in {pq_file}: expected {schema.names},"
                f" got {pq_file.schema_arrow.names}"
            )

    input_rows = 0
    output_rows = 0

    writer = pq.ParquetWriter(output_path, schema, compression="zstd")
    try:
        for pq_file in input_files:
            for batch in pq_file.iter_batches(batch_size=batch_size):
                input_rows += batch.num_rows
                if not filters:
                    filtered_batch = batch
                else:
                    mask = _build_mask(batch, filters)
                    filtered_batch = batch.filter(mask)

                if filtered_batch.num_rows > 0:
                    writer.write_batch(filtered_batch)
                    output_rows += filtered_batch.num_rows
    finally:
        writer.close()

    elapsed_time = time.perf_counter() - start_time
    manifest.data["input_rows"] = input_rows
    manifest.data["output_rows"] = output_rows
    manifest.data["run_time"] = str(datetime.timedelta(seconds=elapsed_time))
    manifest.save()

    logger.info(
        "Filtered parquet files",
        input_files=len(input_files),
        input_rows=input_rows,
        output_rows=output_rows,
        filters=len(filters),
        output=str(output_path),
    )
    click.echo(f"Done! Kept {output_rows} / {input_rows} rows.")

# utils/src/utils/split_parquet.py


from pathlib import Path

import click
import pyarrow as pa
import pyarrow.parquet as pq


@click.command()
@click.argument(
    "input_path", type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.argument("output_dir", type=click.Path(file_okay=False, path_type=Path))
@click.option(
    "-n",
    "--num-rows",
    default=1000,
    show_default=True,
    type=click.IntRange(min=1),
    help="Maximum number of rows per output Parquet file.",
)
@click.option(
    "--prefix",
    default=None,
    help="Filename prefix for split files (defaults to input filename stem).",
)
def split_parquet(
    input_path: Path, output_dir: Path, num_rows: int, prefix: str | None
) -> None:
    """Split INPUT_PATH into multiple Parquet files of up to NUM_ROWS each in OUTPUT_DIR."""
    output_dir.mkdir(parents=True, exist_ok=True)
    file_prefix = prefix or input_path.stem

    parquet_file = pq.ParquetFile(input_path)
    batches: list[pa.RecordBatch] = []
    rows_collected = 0
    part_idx = 0

    def flush_chunk(chunk_batches: list[pa.RecordBatch], index: int) -> None:
        table = pa.Table.from_batches(chunk_batches)
        out_file = output_dir / f"{file_prefix}_part_{index:04d}.parquet"
        pq.write_table(table, out_file)
        click.echo(f"Saved {table.num_rows} rows to {out_file}")

    for batch in parquet_file.iter_batches(batch_size=num_rows):
        offset = 0
        while offset < batch.num_rows:
            needed = num_rows - rows_collected
            slice_len = min(needed, batch.num_rows - offset)
            batches.append(batch.slice(offset, slice_len))
            rows_collected += slice_len
            offset += slice_len

            if rows_collected == num_rows:
                flush_chunk(batches, part_idx)
                batches = []
                rows_collected = 0
                part_idx += 1

    # Write any remaining rows in the final partial chunk
    if batches:
        flush_chunk(batches, part_idx)
        part_idx += 1
    elif part_idx == 0:
        # Handle completely empty input parquet
        out_file = output_dir / f"{file_prefix}_part_0000.parquet"
        pq.write_table(parquet_file.schema_arrow.empty_table(), out_file)
        click.echo(f"Saved 0 rows to {out_file}")
        part_idx = 1

    click.echo(f"Done. Split into {part_idx} file(s).")


if __name__ == "__main__":
    split_parquet()

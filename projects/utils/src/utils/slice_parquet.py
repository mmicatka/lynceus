# utils/src/utils/slice_parquet.py


import click
import pyarrow as pa
import pyarrow.parquet as pq


@click.command()
@click.argument("input_path", type=click.Path(exists=True, dir_okay=False))
@click.argument("output_path", type=click.Path(dir_okay=False))
@click.option(
    "-n",
    "--num-rows",
    default=1000,
    show_default=True,
    type=click.IntRange(min=1),
    help="Number of top rows to extract.",
)
def slice_parquet(input_path: str, output_path: str, num_rows: int) -> None:
    """Extract the top N rows from INPUT_PATH and write them to OUTPUT_PATH."""
    parquet_file = pq.ParquetFile(input_path)
    batches = []
    rows_collected = 0

    for batch in parquet_file.iter_batches(batch_size=num_rows):
        remaining = num_rows - rows_collected
        if batch.num_rows > remaining:
            batch = batch.slice(0, remaining)
        batches.append(batch)
        rows_collected += batch.num_rows
        if rows_collected >= num_rows:
            break

    if batches:
        table = pa.Table.from_batches(batches)
    else:
        table = parquet_file.schema_arrow.empty_table()

    pq.write_table(table, output_path)
    click.echo(f"Saved {table.num_rows} rows to {output_path}")


if __name__ == "__main__":
    slice_parquet()

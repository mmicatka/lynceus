# workflows/src/workflows/templates/common/plan.py


def generate_plan_template(
    base_path: str,
    input_prefix: str,
    persist_file: str,
    source_glob: str = "*",
    output_file: str = "/tmp/manifest.json",
    target_batch_mb: int | None = None,
    min_batches: int | None = None,
    max_batches: int | None = None,
):
    import os
    import subprocess

    cmd = [
        "generate-plan",
        "--source-root",
        base_path,
        "--source-glob",
        os.path.join(input_prefix, source_glob),
        "--output-file",
        output_file,
        "--persist-file",
        os.path.join(base_path, persist_file),
    ]

    if target_batch_mb is not None:
        cmd.extend(["--target-batch-mb", str(target_batch_mb)])
    if min_batches is not None:
        cmd.extend(["--min-batches", str(min_batches)])
    if max_batches is not None:
        cmd.extend(["--max-batches", str(max_batches)])

    subprocess.run(cmd, check=True)

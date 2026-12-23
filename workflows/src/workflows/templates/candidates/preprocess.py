# workflows/src/workflows/templates/candidates/preprocess.py


def preprocess_candidate_shard_template(
    base_path: str,
    batch: list[str],
    output_file: str,
    input_prefix: str,
    output_prefix: str,
    manifest_prefix: str,
    num_workers: str = "auto",
    batch_size: int = 10000,
    num_raw_conformers: int = 24,
    max_conformers: int = 16,
    energy_window_kcal: float = 6.0,
    rmsd_threshold: float = 0.50,
    scratch_dir: str | None = None,
):
    import os
    import subprocess

    cmd = ["preprocess-candidate-shard", "--source-root", base_path]

    for source in batch:
        cmd.extend(["--input", os.path.join(base_path, input_prefix, source)])

    cmd.extend(
        [
            "--output",
            os.path.join(base_path, output_prefix, output_file),
            "--manifest-dir",
            os.path.join(base_path, manifest_prefix),
            "--batch-size",
            str(batch_size),
            "--num-workers",
            str(num_workers),
            "--num-raw-conformers",
            str(num_raw_conformers),
            "--max-conformers",
            str(max_conformers),
            "--energy-window-kcal",
            str(energy_window_kcal),
            "--rmsd-threshold",
            str(rmsd_threshold),
        ]
    )

    if scratch_dir is not None:
        cmd.extend(["--scratch-dir", scratch_dir])

    subprocess.run(cmd, check=True)

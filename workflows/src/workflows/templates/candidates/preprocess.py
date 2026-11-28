# workflows/src/workflows/templates/candidates/preprocess.py


def preprocess_candidate_shard_template(
    base_path: str,
    source: str,
    input_prefix: str,
    output_prefix: str,
    manifest_prefix: str,
    num_workers: str = "auto",
    batch_size: int = 10000,
    chunk_size: int = 25,
    num_raw_conformers: int = 32,
    max_conformers: int = 16,
    energy_window_kcal: float = 6.0,
    rmsd_threshold: float = 0.75,
    scratch_dir: str | None = None,
):
    import os
    import subprocess

    cmd = [
        "preprocess-candidate-shard",
        "--source-root",
        base_path,
        "--input",
        os.path.join(base_path, input_prefix, source),
        "--output",
        os.path.join(base_path, output_prefix, source),
        "--manifest-dir",
        os.path.join(base_path, manifest_prefix),
        "--batch-size",
        str(batch_size),
        "--chunk-size",
        str(chunk_size),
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

    if scratch_dir is not None:
        cmd.extend(["--scratch-dir", scratch_dir])

    subprocess.run(cmd, check=True)

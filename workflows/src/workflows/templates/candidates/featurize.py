# workflows/src/workflows/templates/candidates/featurize.py


def featurize_candidate_shard_template(
    base_path: str,
    batch: list[str],
    output_file: str,
    input_prefix: str,
    output_prefix: str,
    manifest_prefix: str,
    features: list[str],
    num_workers: str = "auto",
):
    import os
    import subprocess

    cmd = ["featurize-candidate-shard", "--source-root", base_path]

    for source in batch:
        cmd.extend(["--input", os.path.join(base_path, input_prefix, source)])

    cmd.extend(
        [
            "--output",
            os.path.join(base_path, output_prefix, output_file),
            "--manifest-dir",
            os.path.join(base_path, manifest_prefix),
            "--num-workers",
            str(num_workers),
        ]
    )

    for feature in features:
        cmd.extend(["--features", feature])

    subprocess.run(cmd, check=True)

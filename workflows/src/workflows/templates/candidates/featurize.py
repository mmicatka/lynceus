# workflows/src/workflows/templates/candidates/featurize.py


def featurize_candidate_shard_template(
    base_path: str,
    source: str,
    input_prefix: str,
    output_prefix: str,
    manifest_prefix: str,
    features: list[str],
    num_workers: str = "auto",
    checkpoint_path: str | None = None,
):
    import os
    import subprocess

    cmd = [
        "featurize-candidate-shard",
        "--source-root",
        base_path,
        "--input",
        os.path.join(base_path, input_prefix, source),
        "--output",
        os.path.join(base_path, output_prefix, source),
        "--manifest-dir",
        os.path.join(base_path, manifest_prefix),
        "--num-workers",
        str(num_workers),
    ]

    if checkpoint_path is not None:
        resolved_checkpoint = (
            checkpoint_path
            if os.path.isabs(checkpoint_path)
            else os.path.join(base_path, checkpoint_path)
        )
        cmd.extend(["--checkpoint-path", resolved_checkpoint])

    for feature in features:
        cmd.extend(["--features", feature])

    subprocess.run(cmd, check=True)

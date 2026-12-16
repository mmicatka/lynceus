# workflows/src/workflows/templates/surrogate/sample.py


import json
import os
from typing import Any

from workflows.registry.common.manifest_gate import MANIFEST_PATH


def plan_surrogate_sample_template(
    base_path: str,
    featurized_prefix: str,
    preprocessed_prefix: str,
    persist_file: str,
    source_glob: str = "*.parquet",
    model_path: str | None = None,
    output_file: str = MANIFEST_PATH,
) -> None:
    import subprocess

    cmd = [
        "plan-surrogate-sample",
        "--source-root",
        base_path,
        "--featurized-glob",
        os.path.join(featurized_prefix, source_glob),
        "--preprocessed-glob",
        os.path.join(preprocessed_prefix, source_glob),
        "--output-file",
        output_file,
        "--persist-file",
        os.path.join(base_path, persist_file),
    ]

    if model_path is not None:
        cmd.extend(["--model-file", os.path.join(base_path, model_path)])

    subprocess.run(cmd, check=True)


def surrogate_sample_template(
    base_path: str,
    source: str,
    featurized_input_prefix: str,
    preprocessed_input_prefix: str,
    output_prefix: str,
    seed: int,
    num_random: int,
    model_path: str | None = None,
    model_type: str | None = None,
    num_top: int = 0,
    num_uncertain: int = 0,
    uncertain_min_quantile: float | None = None,
    uncertain_max_quantile: float | None = None,
    exclude_inputs: list[str] | None = None,
    hyperparameters: dict[str, Any] | None = None,
) -> None:
    import subprocess

    cmd = [
        "surrogate-sample",
        "--source-root",
        base_path,
        "--featurized-input",
        os.path.join(base_path, featurized_input_prefix, source),
        "--preprocessed-input",
        os.path.join(base_path, preprocessed_input_prefix, source),
        "--output",
        os.path.join(base_path, output_prefix, source),
        "--num-random",
        str(num_random),
        "--seed",
        str(seed),
    ]

    if model_type is not None:
        cmd.extend(["--model-type", model_type])

    if model_path is not None:
        cmd.extend(
            [
                "--model",
                os.path.join(base_path, model_path),
                "--num-top",
                str(num_top),
                "--num-uncertain",
                str(num_uncertain),
            ]
        )
        if uncertain_min_quantile is not None:
            cmd.extend(["--uncertain-min-quantile", str(uncertain_min_quantile)])
        if uncertain_max_quantile is not None:
            cmd.extend(["--uncertain-max-quantile", str(uncertain_max_quantile)])

    if hyperparameters:
        cmd.extend(["--hyperparameters", json.dumps(hyperparameters)])

    for pattern in exclude_inputs or ():
        cmd.extend(["--exclude-input", os.path.join(base_path, pattern)])

    subprocess.run(cmd, check=True)

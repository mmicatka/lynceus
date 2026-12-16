# workflows/src/workflows/templates/surrogate/train.py


import json
from typing import Any


def surrogate_train_template(
    base_path: str,
    train_labels: str,
    validation_labels: str,
    model_path: str,
    model_type: str | None = None,
    target_type: str | None = None,
    train_features: str | None = None,
    validation_features: str | None = None,
    train_preprocessed: str | None = None,
    validation_preprocessed: str | None = None,
    features: list[str] | None = None,
    eval_percents: list[float] | None = None,
    active_percentile: float | None = None,
    hyperparameters: dict[str, Any] | None = None,
) -> None:
    import subprocess

    cmd = [
        "surrogate-train",
        "--source-root",
        base_path,
        "--train-labels",
        train_labels,
        "--validation-labels",
        validation_labels,
        "--model-path",
        model_path,
    ]

    if model_type is not None:
        cmd.extend(["--model-type", model_type])

    if target_type is not None:
        cmd.extend(["--target-type", target_type])

    if train_features is not None:
        cmd.extend(["--train-features", train_features])

    if validation_features is not None:
        cmd.extend(["--validation-features", validation_features])

    if train_preprocessed is not None:
        cmd.extend(["--train-preprocessed", train_preprocessed])

    if validation_preprocessed is not None:
        cmd.extend(["--validation-preprocessed", validation_preprocessed])

    if active_percentile is not None:
        cmd.extend(["--active-percentile", str(active_percentile)])

    if features:
        for feature in features:
            cmd.extend(["--features", feature])

    if eval_percents:
        for pct in eval_percents:
            cmd.extend(["--eval-percents", str(pct)])

    if hyperparameters:
        cmd.extend(["--hyperparameters", json.dumps(hyperparameters)])

    subprocess.run(cmd, check=True)

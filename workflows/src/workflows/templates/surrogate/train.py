# workflows/src/workflows/templates/surrogate/train.py


import json
from typing import Any, Mapping, Optional, Sequence


def surrogate_train_template(
    base_path: str,
    train_labels: str,
    validation_labels: str,
    model_path: str,
    train_features: Optional[str] = None,
    validation_features: Optional[str] = None,
    model_type: Optional[str] = None,
    target_type: Optional[str] = None,
    features: Optional[Sequence[str]] = None,
    eval_percents: Optional[Sequence[float]] = None,
    scratch_dir: Optional[str] = None,
    active_percentile: Optional[float] = None,
    hyperparameters: Optional[Mapping[str, Any]] = None,
):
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

    if train_features:
        cmd.extend(["--train-features", train_features])
    if validation_features:
        cmd.extend(["--validation-features", validation_features])
    if model_type:
        cmd.extend(["--model-type", model_type])
    if target_type:
        cmd.extend(["--target-type", target_type])
    if features:
        for feature in features:
            cmd.extend(["--features", feature])
    if eval_percents:
        for pct in eval_percents:
            cmd.extend(["--eval-percents", str(pct)])
    if scratch_dir:
        cmd.extend(["--scratch-dir", scratch_dir])
    if active_percentile is not None:
        cmd.extend(["--active-percentile", str(active_percentile)])
    if hyperparameters is not None:
        cmd.extend(["--hyperparameters", json.dumps(dict(hyperparameters))])

    subprocess.run(cmd, check=True)

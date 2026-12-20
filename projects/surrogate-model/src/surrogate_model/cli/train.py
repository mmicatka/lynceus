# projects/surrogate-model/src/surrogate_model/cli/train.py


import datetime
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import click
from lynceus_core.cli import PATH_SEPARATOR, split_paths
from lynceus_core.logging import get_lynceus_logger, wide_log
from lynceus_core.manifest.common import Manifest

import surrogate_model.models  # noqa: F401
from surrogate_model.common.cli import (
    features_option,
    model_type_option,
    target_type_option,
)
from surrogate_model.common.io import save_model_staged
from surrogate_model.common.manifest import input_manifest, is_up_to_date
from surrogate_model.common.metrics import DEFAULT_EVAL_PERCENTS
from surrogate_model.common.model import (
    ModelSpec,
    ModelType,
    TargetType,
    TrainData,
    get_model_spec,
    resolve_target_type,
)
from surrogate_model.common.threshold import get_validation_threshold

RANDOM_SEED = 1000
RUN_TIME_KEY = "run_time"

logger = get_lynceus_logger()


def _optional_split_paths(
    ctx: click.Context, param: click.Parameter, value: str | None
) -> list[str]:
    if not value:
        return []
    return split_paths(ctx, param, value)


def _validate_inputs(
    spec: ModelSpec,
    train_features_paths: list[str],
    validation_features_path: str | None,
    train_preprocessed_paths: list[str],
    validation_preprocessed_path: str | None,
) -> None:
    if spec.requires_features and (
        not train_features_paths or not validation_features_path
    ):
        raise click.UsageError(
            f"--model-type {spec.model_type} requires --train-features"
            f" and --validation-features."
        )
    if spec.requires_conformers and (
        not train_preprocessed_paths or not validation_preprocessed_path
    ):
        raise click.UsageError(
            f"--model-type {spec.model_type} requires --train-preprocessed"
            f" and --validation-preprocessed."
        )


def _expected_state(
    spec: ModelSpec,
    features: list[str],
    threshold: float,
    eval_percents: Sequence[float],
    target_type: TargetType,
    model_config: dict[str, Any],
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "threshold": threshold,
        "seed": RANDOM_SEED,
        "eval_percents": list(eval_percents),
        "model_type": str(spec.model_type),
        "target_type": str(target_type),
        "model_config": model_config,
    }
    if spec.requires_features:
        state["features"] = list(features)
    return state


def _parse_hyperparameters(
    ctx: click.Context,
    param: click.Parameter,
    value: str | None,
) -> dict[str, Any]:
    if not value:
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise click.BadParameter(f"must be valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise click.BadParameter("must be a JSON object")
    return parsed


@click.command()
@click.option(
    "--source-root",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Directory to base the relative paths on in the manifest.",
)
@click.option(
    "--train-features",
    "train_features_paths",
    type=str,
    default=None,
    callback=_optional_split_paths,
    help=f"{PATH_SEPARATOR}-separated paths to the input featurized files.",
)
@click.option(
    "--train-preprocessed",
    "train_preprocessed_paths",
    type=str,
    default=None,
    callback=_optional_split_paths,
    help=f"{PATH_SEPARATOR}-separated paths to the input conformer files.",
)
@click.option(
    "--train-labels",
    "train_labels_paths",
    type=str,
    required=True,
    callback=split_paths,
    help=f"{PATH_SEPARATOR}-separated paths to the input label files.",
)
@click.option(
    "--validation-features",
    "validation_features_path",
    type=str,
    default=None,
    help="Path to the validation featurized file.",
)
@click.option(
    "--validation-preprocessed",
    "validation_preprocessed_path",
    type=str,
    default=None,
    help="Path to the validation conformer file.",
)
@click.option(
    "--validation-labels",
    "validation_labels_path",
    type=str,
    required=True,
    help="Path to the validation label file.",
)
@click.option(
    "--model-path",
    "model_path",
    type=str,
    required=True,
    help="Output path to save the model.",
)
@model_type_option
@target_type_option
@features_option
@click.option(
    "--eval-percents",
    "eval_percents",
    type=click.FloatRange(min=0.0, min_open=True, max=1.0),
    multiple=True,
    default=DEFAULT_EVAL_PERCENTS,
    show_default=True,
    help="Fractions (in (0, 1]) of top predictions to evaluate metrics at.",
)
@click.option(
    "--scratch-dir",
    type=str,
    default=None,
    help="Local directory for the model file before it is copied to --model-path "
    "(defaults to the system temp directory).",
)
@click.option(
    "--active-percentile",
    type=float,
    default=1.0,
    help="active percentile",
)
@click.option(
    "--hyperparameters",
    callback=_parse_hyperparameters,
    default=None,
    help="JSON object of model-specific hyperparameter overrides.",
)
@wide_log(logger)
def train_model(
    source_root: Path,
    train_features_paths: list[str],
    train_preprocessed_paths: list[str],
    train_labels_paths: list[str],
    validation_features_path: str | None,
    validation_preprocessed_path: str | None,
    validation_labels_path: str,
    features: tuple[str, ...],
    model_path: str,
    model_type: ModelType,
    target_type: TargetType | None,
    eval_percents: tuple[float, ...],
    scratch_dir: str | None,
    active_percentile: float,
    hyperparameters: dict[str, Any],
) -> None:
    spec = get_model_spec(model_type)
    try:
        resolved_target = resolve_target_type(model_type, target_type)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc

    _validate_inputs(
        spec,
        train_features_paths,
        validation_features_path,
        train_preprocessed_paths,
        validation_preprocessed_path,
    )

    click.echo(f"Training {model_type} ({resolved_target}) surrogate model...")

    feature_cols = list(features)
    threshold = get_validation_threshold(validation_labels_path, active_percentile)
    logger.info("threshold", threshold=threshold, active_percentile=active_percentile)

    input_files = [
        *train_features_paths,
        *train_preprocessed_paths,
        *train_labels_paths,
        *([validation_features_path] if validation_features_path else []),
        *([validation_preprocessed_path] if validation_preprocessed_path else []),
        validation_labels_path,
    ]
    model_config: dict[str, Any] = {
        **spec.default_config_fn(resolved_target),
        **hyperparameters,
    }

    manifest: Manifest = input_manifest(
        input_files,
        model_path,
        source_root,
        _expected_state(
            spec,
            feature_cols,
            threshold,
            eval_percents,
            resolved_target,
            model_config,
        ),
    )

    if is_up_to_date(manifest, model_path):
        logger.info("Valid manifest found.", manifest=manifest.data)
        click.echo("Done!")
        return

    logger.info(
        "Training surrogate model",
        manifest=manifest.data,
        source_root=str(source_root),
        scratch_dir=scratch_dir,
    )

    start_time = time.perf_counter()

    model, results = spec.train_fn(
        TrainData(
            train_features_paths=train_features_paths,
            train_labels_paths=train_labels_paths,
            train_preprocessed_paths=train_preprocessed_paths,
            validation_features_path=validation_features_path,
            validation_labels_path=validation_labels_path,
            validation_preprocessed_path=validation_preprocessed_path,
            features=feature_cols,
            threshold=threshold,
            random_seed=RANDOM_SEED,
            target_type=resolved_target,
            eval_percents=eval_percents,
            scratch_dir=scratch_dir,
            hyperparameters=hyperparameters,
        )
    )

    save_model_staged(model, model_path, scratch_dir)

    elapsed_time = time.perf_counter() - start_time
    manifest.data[RUN_TIME_KEY] = str(datetime.timedelta(seconds=elapsed_time))
    manifest.data.update(results)
    manifest.save()

    click.echo("Done!")

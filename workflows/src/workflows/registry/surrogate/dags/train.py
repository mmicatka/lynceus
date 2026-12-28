# workflows/src/workflows/registry/surrogate/dags/train.py


import glob
import json
import os
from collections.abc import Sequence
from typing import Any

from hera.workflows import DAG, Parameter

from workflows.config.screen import LightGBMStageConfig, StageConfig
from workflows.registry.common.manifest_gate import (
    MATCHES_PATH,
    json_arg,
    when_unmatched,
)
from workflows.registry.surrogate.common import SampleSpec, SampleTemplates, TaskFactory
from workflows.registry.surrogate.dags.sample import state_path
from workflows.registry.surrogate.layout import (
    SITE_PARAMETERS,
    VALIDATION_LABEL,
    StageLayout,
)

TRAINED_KEY = "trained"


def _train_expected_fields(stage: StageConfig) -> dict[str, Any]:
    features = (
        [f.value for f in stage.feature_types]
        if isinstance(stage, LightGBMStageConfig)
        else []
    )
    return {
        "model_type": stage.model_type.value,
        "target_type": stage.target_type.value,
        "active_percentile": stage.active_percentile,
        "features": features,
        "hyperparameters": stage.hyperparameters.model_dump(mode="json"),
    }


def _train_arguments(
    stage: StageConfig,
    spec: SampleSpec,
    layout: StageLayout,
    training_labels: Sequence[str],
) -> dict[str, Any]:
    features = (
        [f.value for f in stage.feature_types]
        if isinstance(stage, LightGBMStageConfig)
        else []
    )
    return {
        "base_path": layout.base_path,
        "model_type": stage.model_type.value,
        "target_type": stage.target_type.value,
        "train_features": layout.features_paths(training_labels),
        "train_labels": layout.labels_paths(training_labels),
        "validation_features": layout.site.features_path(VALIDATION_LABEL),
        "validation_labels": layout.site.docking_results_path(VALIDATION_LABEL),
        "model_path": layout.model_path(spec.label),
        "active_percentile": stage.active_percentile,
        "features": features,
        "hyperparameters": json.dumps(stage.hyperparameters.model_dump(mode="json")),
    }


def _train_source_globs(
    spec: SampleSpec,
    layout: StageLayout,
    training_labels: Sequence[str],
) -> list[str]:
    return [
        *[
            glob.escape(os.path.relpath(path, layout.base_path))
            for path in layout.features_path_list(training_labels)
        ],
        *[glob.escape(layout.docking_results_file(lbl)) for lbl in training_labels],
        glob.escape(layout.site.features_file(VALIDATION_LABEL)),
        glob.escape(layout.site.docking_results_file(VALIDATION_LABEL)),
        glob.escape(layout.model_file(spec.label)),
    ]


def build_train_dag(
    templates: SampleTemplates,
    train_task_factory: TaskFactory,
    stage: StageConfig,
    spec: SampleSpec,
    layout: StageLayout,
    training_labels: Sequence[str],
) -> DAG:
    expected = _train_expected_fields(stage)
    state_file = layout.model_state_file(spec.label)
    source_globs = _train_source_globs(spec, layout, training_labels)

    with DAG(
        name=f"train-dag-{spec.task_suffix}",
        inputs=[Parameter(name=name) for name in SITE_PARAMETERS],
    ) as dag:
        check_trained = templates.verify_manifest(
            name="check-trained",
            arguments={
                "base_path": layout.base_path,
                "manifest": state_file,
                "expect": json_arg({**expected, TRAINED_KEY: True}),
                "source_globs": source_globs,
                "result_file": MATCHES_PATH,
            },
        )
        gate = when_unmatched(check_trained)

        train_task = train_task_factory(
            name="train",
            when=gate,
            arguments=_train_arguments(stage, spec, layout, training_labels),
        )
        mark_trained = templates.update_manifest(
            name="mark-trained",
            when=gate,
            arguments={
                "base_path": layout.base_path,
                "source": state_path(layout, spec),
                "output": state_file,
                "fields": json_arg({**expected, TRAINED_KEY: True}),
            },
        )

        check_trained >> train_task >> mark_trained  # type: ignore

    return dag

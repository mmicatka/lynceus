# workflows/src/workflows/registry/surrogate/sample_site.py


from collections.abc import Sequence
from dataclasses import replace

from hera.workflows import DAG, Parameter, Task
from hera.workflows.models import ValueFrom

from workflows.config.candidates import CandidatesConfig
from workflows.config.core import WorkflowConfigs
from workflows.config.screen import (
    LightGBMStageConfig,
    PaiNNStageConfig,
    RoundConfig,
    StageConfig,
    SurrogateConfig,
    SurrogateModelType,
)
from workflows.config.templates import TemplateName
from workflows.registry.common.manifest_gate import (
    MANIFEST_OUTPUT,
    MANIFEST_PATH,
    MATCHES_OUTPUT,
    MATCHES_PATH,
    json_arg,
)
from workflows.registry.surrogate.common import (
    SampleSpec,
    SampleTemplates,
    TaskFactory,
)
from workflows.registry.surrogate.dags import (
    SAMPLE_PARAMETERS,
    as_task,
    build_sample_dag,
)
from workflows.registry.surrogate.dags.common import docking_arguments
from workflows.registry.surrogate.dags.validation import build_validation_dag
from workflows.registry.surrogate.layout import (
    LIGHTGBM_MODEL_FILENAME,
    PAINN_MODEL_FILENAME,
    SITE_PARAMETERS,
    SURVIVORS_DIRNAME,
    VALIDATION_LABEL,
    SiteLayout,
    SplitLayout,
    StageLayout,
    ref,
)
from workflows.templates import (
    merge_shards_template,
    run_docking_template,
    surrogate_sample_template,
    surrogate_train_template,
    verify_manifest_template,
)
from workflows.templates.builders import TemplateFactory
from workflows.templates.common.manifest import update_manifest_template
from workflows.templates.surrogate.sample import plan_surrogate_sample_template

SURROGATE_SITE_DAG = "surrogate-site-dag"


def _build_verify_manifest(templates: TemplateFactory) -> TaskFactory:
    return templates.build(
        TemplateName.VERIFY_MANIFEST_SURROGATE,
        verify_manifest_template,
        outputs=[
            Parameter(name=MATCHES_OUTPUT, value_from=ValueFrom(path=MATCHES_PATH))
        ],
    )


def _round_label(index: int) -> str:
    return f"round_{index}"


def _validation_spec(
    surrogate: SurrogateConfig, candidates: CandidatesConfig
) -> SampleSpec:
    validation = surrogate.validation
    return SampleSpec(
        stage=VALIDATION_LABEL,
        label=VALIDATION_LABEL,
        seed=validation.seed,
        num_random=validation.size // candidates.candidate_pool.sharding.num_shards,
    )


def _train_arguments(
    stage: StageConfig,
    spec: SampleSpec,
    layout: StageLayout,
    training_labels: Sequence[str],
) -> dict:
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
        "hyperparameters": json_arg(stage.hyperparameters.model_dump(mode="json")),
    }


def _round_labels(stage: StageConfig) -> list[str]:
    return [_round_label(index) for index in range(len(stage.rounds))]


def _prior_round_labels(index: int) -> list[str]:
    return [_round_label(prior) for prior in range(index)]


def _round_model_path(
    index: int, round_config: RoundConfig, layout: StageLayout
) -> str | None:
    if round_config.top == 0 and round_config.uncertain == 0:
        return None
    if index == 0:
        raise ValueError("Round 0 has no prior model, its top and uncertain must be 0")
    return layout.model_path(_round_label(index - 1))


def _round_spec(
    index: int,
    round_config: RoundConfig,
    stage: StageConfig,
    candidates: CandidatesConfig,
    layout: StageLayout,
    extra_exclusions: Sequence[str] = (),
) -> SampleSpec:
    exclusions = [
        layout.site.features_path(VALIDATION_LABEL),
        *extra_exclusions,
        *layout.features_path_list(_prior_round_labels(index)),
    ]
    model_path = _round_model_path(index, round_config, layout)
    num_shards = candidates.candidate_pool.sharding.num_shards
    return SampleSpec(
        stage=layout.stage,
        label=_round_label(index),
        seed=stage.random_seed + 1 + index,
        num_top=round_config.top // num_shards,
        num_uncertain=round_config.uncertain // num_shards,
        num_random=round_config.random // num_shards,
        model_path=model_path,
        model_type=stage.model_type.value if model_path is not None else None,
        exclude_inputs=tuple(exclusions),
        hyperparameters=stage.hyperparameters.model_dump(mode="json"),
    )


def _round_specs(
    stage: StageConfig,
    candidates: CandidatesConfig,
    layout: StageLayout,
    extra_exclusions: Sequence[str] = (),
) -> list[SampleSpec]:
    return [
        _round_spec(
            index,
            round_config,
            stage,
            candidates,
            layout,
            extra_exclusions=extra_exclusions,
        )
        for index, round_config in enumerate(stage.rounds)
    ]


def _survivor_gate_spec(
    configs: WorkflowConfigs,
    stage1_layout: StageLayout,
) -> SampleSpec:
    surrogate = configs.screen.filter.surrogate
    sample = configs.candidates.samples[configs.screen.candidates]
    num_shards = configs.candidates.candidate_pool.sharding.num_shards
    survivors_total = int(sample.num_samples * surrogate.survivor_fraction)
    final_stage1_label = _round_label(len(surrogate.stage1.rounds) - 1)
    exclusions = [
        stage1_layout.site.features_path(VALIDATION_LABEL),
        *stage1_layout.features_path_list(_round_labels(surrogate.stage1)),
    ]
    return SampleSpec(
        stage=stage1_layout.stage,
        label=SURVIVORS_DIRNAME,
        seed=surrogate.stage1.random_seed + 999,
        num_top=survivors_total // num_shards,
        num_uncertain=0,
        num_random=0,
        model_path=stage1_layout.model_path(final_stage1_label),
        model_type=surrogate.stage1.model_type.value,
        exclude_inputs=tuple(exclusions),
        hyperparameters=surrogate.stage1.hyperparameters.model_dump(mode="json"),
    )


def _sample_and_dock(
    spec: SampleSpec,
    layout: SplitLayout,
    sample_dag: DAG,
    dock: TaskFactory,
) -> tuple[Task, Task]:
    sample_name = f"sample-{spec.task_suffix}"
    sample_task = as_task(
        sample_dag(
            name=sample_name,
            arguments={name: ref(name) for name in SAMPLE_PARAMETERS},
        ),
        sample_name,
    )
    dock_task = dock(
        name=f"dock-{spec.task_suffix}",
        arguments=docking_arguments(spec, layout),
    )
    sample_task >> dock_task  # type: ignore
    return sample_task, dock_task


def _train(
    stage: StageConfig,
    spec: SampleSpec,
    layout: StageLayout,
    train_task_factory: TaskFactory,
    training_labels: Sequence[str],
) -> Task:
    return train_task_factory(
        name=f"train-{spec.task_suffix}",
        arguments=_train_arguments(stage, spec, layout, training_labels),
    )


def _build_base_sample_templates(templates: TemplateFactory) -> SampleTemplates:
    return SampleTemplates(
        sample=templates.build(
            TemplateName.SURROGATE_SAMPLE_BY_PREDICTION,
            surrogate_sample_template,
        ),
        merge_shards=templates.build(TemplateName.MERGE_SHARDS, merge_shards_template),
        plan=templates.build(
            TemplateName.PLAN_SURROGATE_SAMPLE,
            plan_surrogate_sample_template,
            outputs=[
                Parameter(
                    name=MANIFEST_OUTPUT,
                    value_from=ValueFrom(path=MANIFEST_PATH),
                ),
            ],
        ),
        verify_manifest=_build_verify_manifest(templates),
        update_manifest=templates.build(
            TemplateName.UPDATE_MANIFEST_SURROGATE, update_manifest_template
        ),
    )


def _templates_for_stage(
    templates: TemplateFactory,
    base_sample_templates: SampleTemplates,
    stage: StageConfig,
) -> tuple[SampleTemplates, TaskFactory]:
    match stage:
        case PaiNNStageConfig():
            return (
                replace(
                    base_sample_templates,
                    sample=templates.build(
                        TemplateName.SURROGATE_SAMPLE_PAINN,
                        surrogate_sample_template,
                    ),
                ),
                templates.build(
                    TemplateName.SURROGATE_TRAIN_PAINN, surrogate_train_template
                ),
            )
        case LightGBMStageConfig():
            return (
                base_sample_templates,
                templates.build(TemplateName.SURROGATE_TRAIN, surrogate_train_template),
            )


def _model_filename_for(stage: StageConfig) -> str:
    if stage.model_type == SurrogateModelType.PAINN:
        return PAINN_MODEL_FILENAME
    return LIGHTGBM_MODEL_FILENAME


def _wire_stage_rounds(
    stage: StageConfig,
    round_specs: Sequence[SampleSpec],
    layout: StageLayout,
    sample_dags: dict[str, DAG],
    dock: TaskFactory,
    train_factory: TaskFactory,
    previous_task: Task,
) -> Task:
    round_labels = _round_labels(stage)
    for index, spec in enumerate(round_specs):
        sample_task, dock_task = _sample_and_dock(
            spec,
            layout,
            sample_dags[spec.label],
            dock,
        )
        train_task = _train(
            stage, spec, layout, train_factory, round_labels[: index + 1]
        )

        previous_task >> sample_task  # type: ignore
        dock_task >> train_task  # type: ignore
        previous_task = train_task

    return previous_task


def build_surrogate_site_dag(
    templates: TemplateFactory,
    configs: WorkflowConfigs,
) -> DAG:
    surrogate = configs.screen.filter.surrogate
    site_layout = SiteLayout(paths=configs.paths)
    stage1_layout = site_layout.stage("stage1", _model_filename_for(surrogate.stage1))
    stage2_layout = site_layout.stage("stage2", _model_filename_for(surrogate.stage2))

    dock = templates.build(TemplateName.RUN_DOCKING, run_docking_template)
    base_sample_templates = _build_base_sample_templates(templates)
    stage1_sample_templates, stage1_train = _templates_for_stage(
        templates, base_sample_templates, surrogate.stage1
    )
    stage2_sample_templates, stage2_train = _templates_for_stage(
        templates, base_sample_templates, surrogate.stage2
    )

    validation_spec = _validation_spec(surrogate, configs.candidates)
    validation_dag = build_validation_dag(
        stage1_sample_templates,
        configs,
        site_layout,
        validation_spec,
        build_sample_dag(
            stage1_sample_templates, configs, site_layout, validation_spec
        ),
        dock,
    )

    stage1_specs = _round_specs(surrogate.stage1, configs.candidates, stage1_layout)
    stage1_sample_dags = {
        spec.label: build_sample_dag(
            stage1_sample_templates, configs, stage1_layout, spec
        )
        for spec in stage1_specs
    }

    survivor_spec = _survivor_gate_spec(configs, stage1_layout)
    survivor_dag = build_sample_dag(
        stage1_sample_templates,
        configs,
        stage1_layout,
        survivor_spec,
        shard_output_prefix=stage1_layout.survivors_prefix,
        merge_shards=False,
    )

    stage1_docked_exclusions = stage1_layout.features_path_list(
        _round_labels(surrogate.stage1)
    )
    stage2_specs = _round_specs(
        surrogate.stage2,
        configs.candidates,
        stage2_layout,
        extra_exclusions=stage1_docked_exclusions,
    )
    stage2_sample_dags = {
        spec.label: build_sample_dag(
            stage2_sample_templates,
            configs,
            stage2_layout,
            spec,
            featurized_shards=stage1_layout.survivors_featurized_prefix,
            preprocessed_shards=stage1_layout.survivors_preprocessed_prefix,
        )
        for spec in stage2_specs
    }

    with DAG(
        name=SURROGATE_SITE_DAG,
        inputs=[Parameter(name=name) for name in SITE_PARAMETERS],
    ) as site_dag:
        validation_task = as_task(
            validation_dag(
                name="validation",
                arguments={name: ref(name) for name in SITE_PARAMETERS},
            ),
            "validation",
        )

        stage1_final_task = _wire_stage_rounds(
            surrogate.stage1,
            stage1_specs,
            stage1_layout,
            stage1_sample_dags,
            dock,
            stage1_train,
            validation_task,
        )

        survivor_task = as_task(
            survivor_dag(
                name="filter-stage1-survivors",
                arguments={name: ref(name) for name in SAMPLE_PARAMETERS},
            ),
            "filter-stage1-survivors",
        )
        stage1_final_task >> survivor_task  # type: ignore

        _wire_stage_rounds(
            surrogate.stage2,
            stage2_specs,
            stage2_layout,
            stage2_sample_dags,
            dock,
            stage2_train,
            survivor_task,
        )

    return site_dag

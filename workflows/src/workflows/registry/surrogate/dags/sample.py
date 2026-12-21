# workflows/src/workflows/registry/surrogate/dags/sample.py


import glob
import os
from pathlib import Path
from typing import Any, Mapping

from hera.workflows import DAG, Parameter, Task

from workflows.config.core import WorkflowConfigs
from workflows.config.paths import SamplePaths
from workflows.registry.common.core import ITEM_PARAM
from workflows.registry.common.manifest_gate import (
    MANIFEST_OUTPUT,
    MATCHES_PATH,
    json_arg,
    when_unmatched,
)
from workflows.registry.surrogate.common import SampleSpec, SampleTemplates
from workflows.registry.surrogate.layout import SplitLayout

SAMPLE_PARAMETERS = ("ensemble", "site_id")

SOURCE_GLOB = "*.parquet"
PLAN_SUFFIX = ".plan.json"
STATE_SUFFIX = ".state.json"

SAMPLED_KEY = "sampled"
MERGED_KEY = "merged"


def resolve_sample_paths(configs: WorkflowConfigs) -> SamplePaths:
    return configs.paths.sample(configs.screen.candidates)


def _shards_param(plan_task: Task) -> str:
    return (
        f"{{{{=fromJSON(tasks['{plan_task.name}'].outputs.parameters"
        f"['{MANIFEST_OUTPUT}']).featurized}}}}"
    )


def _plan_path(layout: SplitLayout, spec: SampleSpec) -> str:
    return str(Path(layout.manifest_file(spec.label)).with_suffix(PLAN_SUFFIX))


def state_path(layout: SplitLayout, spec: SampleSpec) -> str:
    return str(Path(layout.manifest_file(spec.label)).with_suffix(STATE_SUFFIX))


def _model_globs(layout: SplitLayout, spec: SampleSpec) -> list[str]:
    model_path = spec.plan_arguments().get("model_path")
    if not model_path:
        return []
    return [glob.escape(os.path.relpath(model_path, layout.base_path))]


def _exclusion_globs(layout: SplitLayout, spec: SampleSpec) -> list[str]:
    return [
        os.path.relpath(pattern, layout.base_path) for pattern in spec.exclude_inputs
    ]


def _source_globs(
    featurized_shards: str,
    preprocessed_shards: str,
    layout: SplitLayout,
    spec: SampleSpec,
) -> list[str]:
    return [
        f"{featurized_shards}/{SOURCE_GLOB}",
        f"{preprocessed_shards}/{SOURCE_GLOB}",
        *_model_globs(layout, spec),
        *_exclusion_globs(layout, spec),
    ]


def _manifest_fields(spec: SampleSpec) -> dict[str, Any]:
    return spec.shard_arguments()


def _plan_task(
    templates: SampleTemplates,
    featurized_shards: str,
    preprocessed_shards: str,
    layout: SplitLayout,
    spec: SampleSpec,
) -> Task:
    return templates.plan(
        name="plan-sources",
        arguments={
            "base_path": layout.base_path,
            "featurized_prefix": featurized_shards,
            "preprocessed_prefix": preprocessed_shards,
            "persist_file": _plan_path(layout, spec),
            **spec.plan_arguments(),
        },
    )


def check_task(
    templates: SampleTemplates,
    featurized_shards: str,
    preprocessed_shards: str,
    layout: SplitLayout,
    spec: SampleSpec,
    name: str,
    completion_key: str,
    extra: Mapping[str, Any] | None = None,
) -> Task:
    expected = {
        **_manifest_fields(spec),
        **(extra or {}),
        completion_key: True,
    }
    return templates.verify_manifest(
        name=name,
        arguments={
            "base_path": layout.base_path,
            "manifest": state_path(layout, spec),
            "expect": json_arg(expected),
            "source_globs": _source_globs(
                featurized_shards, preprocessed_shards, layout, spec
            ),
            "result_file": MATCHES_PATH,
        },
    )


def update_manifest_task(
    templates: SampleTemplates,
    layout: SplitLayout,
    spec: SampleSpec,
    name: str,
    source: str,
    fields: dict[str, Any],
    when: str,
) -> Task:
    return templates.update_manifest(
        name=name,
        when=when,
        arguments={
            "base_path": layout.base_path,
            "source": source,
            "output": state_path(layout, spec),
            "fields": json_arg(fields),
        },
    )


def _sample_shards_task(
    templates: SampleTemplates,
    featurized_shards: str,
    preprocessed_shards: str,
    output_prefix: str,
    layout: SplitLayout,
    spec: SampleSpec,
    plan_task: Task,
    when: str,
) -> Task:
    return templates.sample(
        name="sample-shards",
        when=when,
        with_param=_shards_param(plan_task),
        arguments={
            "base_path": layout.base_path,
            "source": ITEM_PARAM,
            "featurized_input_prefix": featurized_shards,
            "preprocessed_input_prefix": preprocessed_shards,
            "output_prefix": output_prefix,
            **spec.shard_arguments(),
        },
    )


def _merge_samples_task(
    templates: SampleTemplates,
    layout: SplitLayout,
    spec: SampleSpec,
    when: str,
) -> Task:
    return templates.merge_shards(
        name="merge-samples",
        when=when,
        arguments={
            "base_path": layout.base_path,
            "input_path": layout.staging_prefix(spec.label),
            "output_path": layout.features_file(spec.label),
        },
    )


def build_sample_dag(
    templates: SampleTemplates,
    configs: WorkflowConfigs,
    layout: SplitLayout,
    spec: SampleSpec,
    featurized_shards: str | None = None,
    preprocessed_shards: str | None = None,
    shard_output_prefix: str | None = None,
    merge_shards: bool = True,
) -> DAG:
    default_paths = resolve_sample_paths(configs)
    in_featurized = featurized_shards or default_paths.featurized_shards
    in_preprocessed = preprocessed_shards or default_paths.preprocessed_shards
    out_prefix = shard_output_prefix or layout.staging_prefix(spec.label)

    with DAG(
        name=spec.dag_name,
        inputs=[Parameter(name=name) for name in SAMPLE_PARAMETERS],
    ) as dag:
        plan_task = _plan_task(templates, in_featurized, in_preprocessed, layout, spec)
        fields = _manifest_fields(spec)

        check_sampled = check_task(
            templates,
            in_featurized,
            in_preprocessed,
            layout,
            spec,
            "check-sampled",
            SAMPLED_KEY,
        )
        sample_gate = when_unmatched(check_sampled)

        sample_task = _sample_shards_task(
            templates,
            in_featurized,
            in_preprocessed,
            out_prefix,
            layout,
            spec,
            plan_task,
            sample_gate,
        )
        write_task = update_manifest_task(
            templates,
            layout,
            spec,
            "write-manifest",
            _plan_path(layout, spec),
            {**fields, SAMPLED_KEY: True},
            sample_gate,
        )

        plan_task >> check_sampled >> sample_task >> write_task  # type: ignore

        if merge_shards:
            check_merged = check_task(
                templates,
                in_featurized,
                in_preprocessed,
                layout,
                spec,
                "check-merged",
                MERGED_KEY,
            )
            merge_gate = when_unmatched(check_merged)
            merge_task = _merge_samples_task(templates, layout, spec, merge_gate)
            mark_task = update_manifest_task(
                templates,
                layout,
                spec,
                "mark-merged",
                state_path(layout, spec),
                {MERGED_KEY: True},
                merge_gate,
            )

            plan_task >> check_merged  # pyright: ignore[reportUnusedExpression]
            write_task >> merge_task  # pyright: ignore[reportUnusedExpression]
            check_merged >> merge_task >> mark_task  # type: ignore

    return dag

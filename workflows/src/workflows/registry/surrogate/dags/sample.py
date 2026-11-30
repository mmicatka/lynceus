# workflows/src/workflows/registry/surrogate/dags/sample.py


import glob
import os
import re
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
from workflows.registry.surrogate.layout import SiteLayout

SAMPLE_PARAMETERS = ("ensemble", "site_id")

SOURCE_GLOB = "*.parquet"
PLAN_SUFFIX = ".plan.json"
STATE_SUFFIX = ".state.json"

NUM_SHARDS_KEY = "num_shards"
SAMPLED_KEY = "sampled"
MERGED_KEY = "merged"


def resolve_sample_paths(configs: WorkflowConfigs) -> SamplePaths:
    return configs.paths.sample(configs.screen.candidates)


def _featurized_shards_expr(plan_task: Task, sample_paths: SamplePaths) -> str:
    prefix = re.escape(sample_paths.featurized_shards.rstrip("/") + "/")
    return (
        f"jsonpath(tasks['{plan_task.name}'].outputs.parameters['{MANIFEST_OUTPUT}'], "
        f"'$.source_files[?(@.path =~ \"^{prefix}.*\")].path')"
    )


def _shards_param(plan_task: Task, sample_paths: SamplePaths) -> str:
    return f"{{{{{_featurized_shards_expr(plan_task, sample_paths)}}}}}"


def _num_shards_param(plan_task: Task, sample_paths: SamplePaths) -> str:
    return f"{{{{len(fromJSON({_featurized_shards_expr(plan_task, sample_paths)}))}}}}"


def _plan_path(layout: SiteLayout, spec: SampleSpec) -> str:
    return str(Path(layout.manifest_path(spec.label)).with_suffix(PLAN_SUFFIX))


def state_path(layout: SiteLayout, spec: SampleSpec) -> str:
    return str(Path(layout.manifest_path(spec.label)).with_suffix(STATE_SUFFIX))


def _model_globs(layout: SiteLayout, spec: SampleSpec) -> list[str]:
    model_path = spec.plan_arguments().get("model_path")
    if not model_path:
        return []
    return [glob.escape(os.path.relpath(model_path, layout.base_path))]


def _exclusion_globs(layout: SiteLayout, spec: SampleSpec) -> list[str]:
    return [
        os.path.relpath(pattern, layout.base_path) for pattern in spec.exclude_inputs
    ]


def _source_globs(
    sample_paths: SamplePaths, layout: SiteLayout, spec: SampleSpec
) -> list[str]:
    return [
        f"{sample_paths.featurized}/{SOURCE_GLOB}",
        f"{sample_paths.preprocessed}/{SOURCE_GLOB}",
        *_model_globs(layout, spec),
        *_exclusion_globs(layout, spec),
    ]


def _manifest_fields(
    plan_task: Task, sample_paths: SamplePaths, spec: SampleSpec
) -> dict[str, Any]:
    num_shards = _num_shards_param(plan_task, sample_paths)
    return {NUM_SHARDS_KEY: num_shards, **spec.shard_arguments(num_shards)}


def _plan_task(
    templates: SampleTemplates,
    sample_paths: SamplePaths,
    layout: SiteLayout,
    spec: SampleSpec,
) -> Task:
    return templates.plan(
        name="plan-sources",
        arguments={
            "base_path": layout.base_path,
            "featurized_prefix": sample_paths.featurized_shards,
            "preprocessed_prefix": sample_paths.preprocessed_shards,
            "persist_file": _plan_path(layout, spec),
            **spec.plan_arguments(),
        },
    )


def check_task(
    templates: SampleTemplates,
    sample_paths: SamplePaths,
    layout: SiteLayout,
    spec: SampleSpec,
    plan_task: Task,
    name: str,
    completion_key: str,
    extra: Mapping[str, Any] | None = None,
) -> Task:
    expected = {
        **_manifest_fields(plan_task, sample_paths, spec),
        **(extra or {}),
        completion_key: True,
    }
    return templates.verify_manifest(
        name=name,
        arguments={
            "base_path": layout.base_path,
            "manifest": state_path(layout, spec),
            "expect": json_arg(expected),
            "source_globs": _source_globs(sample_paths, layout, spec),
            "result_file": MATCHES_PATH,
        },
    )


def update_manifest_task(
    templates: SampleTemplates,
    layout: SiteLayout,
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
    sample_paths: SamplePaths,
    layout: SiteLayout,
    spec: SampleSpec,
    plan_task: Task,
    when: str,
) -> Task:
    num_shards = _num_shards_param(plan_task, sample_paths)

    return templates.sample(
        name="sample-shards",
        when=when,
        with_param=_shards_param(plan_task, sample_paths),
        arguments={
            "base_path": layout.base_path,
            "source": ITEM_PARAM,
            "featurized_input_prefix": sample_paths.featurized_shards,
            "preprocessed_input_prefix": sample_paths.preprocessed_shards,
            "output_prefix": layout.staging_prefix(spec.label),
            **spec.shard_arguments(num_shards),
        },
    )


def _merge_samples_task(
    templates: SampleTemplates,
    layout: SiteLayout,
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
    layout: SiteLayout,
    spec: SampleSpec,
) -> DAG:
    sample_paths = resolve_sample_paths(configs)

    with DAG(
        name=spec.dag_name,
        inputs=[Parameter(name=name) for name in SAMPLE_PARAMETERS],
    ) as dag:
        plan_task = _plan_task(templates, sample_paths, layout, spec)
        fields = _manifest_fields(plan_task, sample_paths, spec)

        check_sampled = check_task(
            templates,
            sample_paths,
            layout,
            spec,
            plan_task,
            "check-sampled",
            SAMPLED_KEY,
        )
        check_merged = check_task(
            templates,
            sample_paths,
            layout,
            spec,
            plan_task,
            "check-merged",
            MERGED_KEY,
        )
        sample_gate = when_unmatched(check_sampled)
        merge_gate = when_unmatched(check_merged)

        sample_task = _sample_shards_task(
            templates, sample_paths, layout, spec, plan_task, sample_gate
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

        plan_task >> [check_sampled, check_merged]  # type: ignore
        check_sampled >> sample_task >> write_task >> merge_task  # type: ignore
        check_merged >> merge_task  # type: ignore
        merge_task >> mark_task  # type: ignore

    return dag

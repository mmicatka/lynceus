# workflows/src/workflows/registry/surrogate/core.py

from hera.workflows import DAG, Workflow

from workflows.config.core import WorkflowConfigs
from workflows.config.templates import TemplateName
from workflows.registry.common.core import (
    ENTRYPOINT_DAG,
    get_template_factory,
    new_workflow,
)
from workflows.registry.surrogate.layout import SiteLayout
from workflows.registry.surrogate.stage import (
    StagePlan,
    build_stage_plan,
    build_surrogate_stage_site_dag,
    model_filename_for,
)
from workflows.templates import resolve_binding_sites_template


def _build_stage_workflow(configs: WorkflowConfigs, plan: StagePlan) -> Workflow:
    templates = get_template_factory(configs.templates)
    paths = configs.paths

    with new_workflow(configs.screen.name, f"surrogate-{plan.stage_name}") as w:
        resolve_sites = templates.build(
            TemplateName.RESOLVE_BINDING_SITES, resolve_binding_sites_template
        )
        site_dag = build_surrogate_stage_site_dag(templates, configs, plan)

        with DAG(name=ENTRYPOINT_DAG):
            resolve_task = resolve_sites(
                name="resolve-sites",
                arguments={
                    "base_path": paths.mount_path,
                    "ensembles_prefix": paths.ensembles,
                    "ensemble_ids": [e.id for e in configs.screen.targets.ensembles],
                },
            )
            site_task = site_dag(
                name=f"surrogate-{plan.stage_name}-site",
                arguments={
                    "ensemble": "{{item.ensemble}}",
                    "site_id": "{{item.site_id}}",
                    "member_id": "{{item.member_id}}",
                    "center": "{{item.center}}",
                },
                with_param=resolve_task.result,
            )
            resolve_task >> site_task  # pyright: ignore[reportUnusedExpression]

    return w


def build_surrogate_stage1_workflow(configs: WorkflowConfigs) -> Workflow:
    surrogate = configs.screen.filter.surrogate
    stage1 = surrogate.stage("stage1")
    plan = build_stage_plan(
        configs,
        stage1.stage,
        stage1.config,
        emit_survivors=stage1.survivor_fraction is not None,
    )
    return _build_stage_workflow(configs, plan)


def build_surrogate_stage2_workflow(configs: WorkflowConfigs) -> Workflow:
    surrogate = configs.screen.filter.surrogate
    stage1 = surrogate.stage("stage1")
    stage2 = surrogate.stage("stage2")
    site_layout = SiteLayout(paths=configs.paths)
    stage1_layout = site_layout.stage(
        stage1.stage,
        stage1.slug,
        stage1.validation.dirname,
        model_filename_for(stage1.config),
    )
    plan = build_stage_plan(
        configs,
        stage2.stage,
        stage2.config,
        featurized_shards=stage1_layout.survivors_prefix(stage1.survivor_fraction),
        emit_survivors=stage2.survivor_fraction is not None,
    )
    return _build_stage_workflow(configs, plan)

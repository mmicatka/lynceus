# workflows/src/workflows/registry/surrogate/core.py


from hera.workflows import DAG, Workflow

from workflows.config.core import WorkflowConfigs
from workflows.config.templates import TemplateName
from workflows.registry.common.core import (
    ENTRYPOINT_DAG,
    get_template_factory,
    new_workflow,
)
from workflows.registry.surrogate.stage import (
    StagePlan,
    build_stage1_plan,
    build_surrogate_stage_site_dag,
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
    return _build_stage_workflow(configs, build_stage1_plan(configs))

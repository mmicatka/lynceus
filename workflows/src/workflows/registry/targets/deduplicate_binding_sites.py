# workflows/src/workflows/registry/targets/deduplicate_binding_sites.py


import re

from hera.workflows import DAG

from workflows.config.core import WorkflowConfigs
from workflows.config.templates import TemplateName
from workflows.templates import deduplicate_binding_sites_template
from workflows.templates.builders import TemplateFactory

DEDUPLICATE_BINDING_SITES_DAG = "deduplicate-binding-sites-dag"


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def _task_name(stage: str, ensemble_id: str) -> str:
    return f"{stage}-{_slug(ensemble_id)}"


def build_deduplicate_binding_sites_dag(
    templates: TemplateFactory,
    configs: WorkflowConfigs,
) -> DAG:
    paths = configs.paths
    targets = configs.screen.targets
    dedup = targets.dedup

    deduplicate_binding_sites = templates.build(
        TemplateName.DEDUPLICATE_BINDING_SITES, deduplicate_binding_sites_template
    )

    with DAG(name=DEDUPLICATE_BINDING_SITES_DAG) as deduplicate_binding_sites_dag:
        for ensemble in targets.ensembles:
            binding_sites_dir = paths.volume_path(paths.binding_sites(ensemble.id))
            deduplicate_binding_sites(
                name=_task_name("deduplicate-sites", ensemble.id),
                arguments={
                    "ensemble_path": paths.volume_path(
                        paths.target_structures(ensemble.id)
                    ),
                    "sites_file": f"{binding_sites_dir}/binding_sites_filtered.json",
                    "output_path": f"{binding_sites_dir}/binding_sites_dedup.json",
                    "jaccard_threshold": dedup.jaccard_threshold,
                    "consensus_fraction": dedup.consensus_fraction,
                    "containment_threshold": dedup.containment_threshold,
                    "min_reference_coverage": dedup.min_reference_coverage,
                },
            )

    return deduplicate_binding_sites_dag

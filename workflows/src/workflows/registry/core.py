# workflows/src/workflows/registry/core.py

from collections.abc import Callable

from hera.workflows import Workflow

from workflows.config.core import WorkflowConfigs
from workflows.registry.candidates import (
    build_featurize_candidates_workflow,
    build_load_candidates_workflow,
    build_preprocess_candidates_workflow,
    build_sample_candidates_workflow,
)
from workflows.registry.surrogate.core import (
    build_surrogate_stage1_workflow,
    build_surrogate_stage2_workflow,
)
from workflows.registry.targets import build_targets_workflow

WorkflowBuilder = Callable[[WorkflowConfigs], Workflow]

WORKFLOW_REGISTRY: dict[str, WorkflowBuilder] = {
    "load-candidates-workflow": build_load_candidates_workflow,
    "sample-candidates-workflow": build_sample_candidates_workflow,
    "preprocess-candidates-workflow": build_preprocess_candidates_workflow,
    "featurize-candidates-workflow": build_featurize_candidates_workflow,
    "targets-workflow": build_targets_workflow,
    "surrogate-stage1-workflow": build_surrogate_stage1_workflow,
    "surrogate-stage2-workflow": build_surrogate_stage2_workflow,
}

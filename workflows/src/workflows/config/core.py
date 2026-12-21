# workflows/src/workflows/config/core.py


from dataclasses import dataclass
from pathlib import Path
from typing import Self

from hera.workflows.models import TTLStrategy

from workflows.config.candidates import CandidatesConfig, load_candidates_config
from workflows.config.paths import WorkflowPaths
from workflows.config.screen import ScreenConfig, load_screen_config
from workflows.config.templates import TemplatesConfig, load_templates_config

TTL_STRATEGY = TTLStrategy(
    seconds_after_completion=86400,
    seconds_after_success=60,
    seconds_after_failure=86400,
)


@dataclass(frozen=True, slots=True)
class WorkflowConfigs:
    candidates: CandidatesConfig
    templates: TemplatesConfig
    screen: ScreenConfig
    priority: int | None = None
    pod_priority_class_name: str | None = None
    ttl_strategy: TTLStrategy | None = None

    @property
    def paths(self) -> WorkflowPaths:
        return WorkflowPaths(
            self.candidates,
            self.screen,
            self.templates.volume.mount_path,
        )

    @classmethod
    def load(
        cls,
        *,
        candidates_path: Path,
        templates_path: Path,
        screen_path: Path,
        priority: int | None = None,
        pod_priority_class_name: str | None = None,
        ttl_strategy: TTLStrategy = TTL_STRATEGY,
    ) -> Self:
        candidates = load_candidates_config(candidates_path)
        templates = load_templates_config(templates_path)
        screen = load_screen_config(screen_path, candidates)
        return cls(
            candidates=candidates,
            templates=templates,
            screen=screen,
            priority=priority,
            pod_priority_class_name=pod_priority_class_name,
            ttl_strategy=ttl_strategy,
        )

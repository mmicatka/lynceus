# workflows/src/workflows/registry/surrogate/common.py


from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from hera.workflows import Task

TaskFactory = Callable[..., Task]


@dataclass(frozen=True)
class SampleSpec:
    label: str
    seed: int
    num_random: int
    num_uncertain: int = 0
    num_top: int = 0
    model_path: str | None = None
    exclude_inputs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (self.model_path is None) != (self.num_top == 0):
            raise ValueError(f"{self.label}: num_top requires model_path")
        if (self.model_path is None) != (self.num_uncertain == 0):
            raise ValueError(f"{self.label}: num_uncertain requires model_path")

    @property
    def task_suffix(self) -> str:
        return self.label.replace("_", "-")

    @property
    def dag_name(self) -> str:
        return f"sample-dag-{self.task_suffix}"

    def plan_arguments(self) -> dict[str, Any]:
        return {} if self.model_path is None else {"model_path": self.model_path}

    def shard_arguments(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "num_top": self.num_top,
            "num_uncertain": self.num_uncertain,
            "num_random": self.num_random,
            "model_path": self.model_path or "",
            "exclude_inputs": list(self.exclude_inputs),
        }


@dataclass(frozen=True)
class SampleTemplates:
    sample: TaskFactory
    merge_shards: TaskFactory
    plan: TaskFactory
    verify_manifest: TaskFactory
    update_manifest: TaskFactory

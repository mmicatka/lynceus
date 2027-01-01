# workflows/src/workflows/registry/surrogate/common.py


from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from hera.workflows import Task

TaskFactory = Callable[..., Task]

QUOTA_FIELDS = ("num_top", "num_uncertain", "num_random")


@dataclass(frozen=True)
class SampleSpec:
    stage: str
    label: str
    seed: int
    num_random: int
    num_uncertain: int = 0
    num_top: int = 0
    model_path: str | None = None
    model_type: str | None = None
    exclude_inputs: tuple[str, ...] = ()
    hyperparameters: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        has_model = self.model_path is not None
        has_scored_sampling = self.num_top > 0 or self.num_uncertain > 0
        if has_model != has_scored_sampling:
            raise ValueError(
                f"{self.stage}/{self.label}: num_top/num_uncertain require model_path"
            )
        if has_model and self.model_type is None:
            raise ValueError(
                f"{self.stage}/{self.label}: model_type is required when"
                " model_path is set"
            )

    @property
    def task_suffix(self) -> str:
        return f"{self.stage}-{self.label}".replace("_", "-")

    @property
    def dag_name(self) -> str:
        return f"sample-dag-{self.task_suffix}"

    def plan_arguments(self) -> dict[str, Any]:
        return {} if self.model_path is None else {"model_path": self.model_path}

    def manifest_fields(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "num_top": self.num_top,
            "num_uncertain": self.num_uncertain,
            "num_random": self.num_random,
            "model_path": self.model_path or "",
            "model_type": self.model_type or "",
            "exclude_inputs": list(self.exclude_inputs),
        }

    def shard_arguments(self, per_shard: Callable[[int], Any]) -> dict[str, Any]:
        quotas = {name: per_shard(getattr(self, name)) for name in QUOTA_FIELDS}
        return {**self.manifest_fields(), **quotas}


@dataclass(frozen=True)
class SampleTemplates:
    sample: TaskFactory
    merge_shards: TaskFactory
    plan: TaskFactory
    verify_manifest: TaskFactory
    update_manifest: TaskFactory

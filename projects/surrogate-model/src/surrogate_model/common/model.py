# projects/surrogate-model/src/surrogate_model/common/model.py


from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pyarrow as pa

from surrogate_model.common.data import TargetType, TrainData
from surrogate_model.common.io import publish_staged


class ModelType(StrEnum):
    LIGHTGBM = "lightgbm"
    PAINN = "painn"


DEFAULT_MODEL_TYPE = ModelType.LIGHTGBM


class SurrogateModel(Protocol):
    model_type: ModelType
    target_type: TargetType
    feature_cols: list[str]
    requires_conformers: bool

    def score_eligible(
        self,
        featurized_chunk: pa.Table,
        eligible: np.ndarray,
    ) -> np.ndarray: ...

    def to_bundle(self) -> dict[str, Any]: ...

    def save(self, path: Path) -> None: ...

    @classmethod
    def load(cls, path: Path) -> "SurrogateModel": ...


@dataclass(frozen=True)
class ModelSpec:
    model_type: ModelType
    supported_targets: frozenset[TargetType]
    default_target: TargetType
    requires_features: bool
    requires_conformers: bool
    train_fn: Callable[[TrainData], tuple[SurrogateModel, dict[str, Any]]]
    from_bundle_fn: Callable[[TargetType, list[str], dict[str, Any]], SurrogateModel]
    load_fn: Callable[[Path], SurrogateModel]
    default_config_fn: Callable[[TargetType], dict[str, Any]]


_MODEL_REGISTRY: dict[ModelType, ModelSpec] = {}


def register_model(spec: ModelSpec) -> ModelSpec:
    _MODEL_REGISTRY[spec.model_type] = spec
    return spec


def get_model_spec(model_type: ModelType) -> ModelSpec:
    if not _MODEL_REGISTRY:
        import surrogate_model.models  # noqa: F401
    try:
        return _MODEL_REGISTRY[model_type]
    except KeyError as exc:
        raise ValueError(f"Unsupported model type: {model_type}") from exc


def resolve_target_type(
    model_type: ModelType, requested: TargetType | None
) -> TargetType:
    spec = get_model_spec(model_type)
    target = spec.default_target if requested is None else requested
    if target not in spec.supported_targets:
        supported = ", ".join(sorted(t.value for t in spec.supported_targets))
        raise ValueError(
            f"Model '{model_type}' does not support target '{target}' "
            f"(supported: {supported})."
        )
    return target


def save_surrogate(
    model: SurrogateModel,
    model_path: str | Path,
    scratch_dir: str | None = None,
) -> None:
    publish_staged(model_path, model.save, scratch_dir=scratch_dir)


def load_surrogate(
    model_path: str | Path,
    model_type: ModelType | None = None,
) -> SurrogateModel:
    path = Path(model_path)
    if model_type is None:
        model_type = ModelType.PAINN if path.suffix == ".ckpt" else ModelType.LIGHTGBM
    spec = get_model_spec(model_type)
    return spec.load_fn(path)

# projects/surrogate-model/src/surrogate_model/common/model.py

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

import numpy as np
import pyarrow as pa


class ModelType(StrEnum):
    LIGHTGBM = "lightgbm"
    MLP = "mlp"
    PAINN = "painn"


class TargetType(StrEnum):
    CLASSIFICATION = "classification"
    REGRESSION = "regression"


DEFAULT_MODEL_TYPE = ModelType.LIGHTGBM


@dataclass(frozen=True)
class TrainData:
    train_features_paths: list[str]
    train_labels_paths: list[str]
    train_preprocessed_paths: list[str]
    validation_features_path: str | None
    validation_labels_path: str
    validation_preprocessed_path: str | None
    features: list[str]
    threshold: float
    random_seed: int
    target_type: TargetType
    eval_percents: Sequence[float]
    scratch_dir: str | None = None
    hyperparameters: dict[str, Any] = field(default_factory=dict)


class SurrogateModel(Protocol):
    model_type: ModelType
    target_type: TargetType
    feature_cols: list[str]
    requires_conformers: bool

    def score_eligible(
        self,
        featurized_chunk: pa.Table,
        preprocessed_chunk: pa.Table | None,
        eligible: np.ndarray,
    ) -> np.ndarray:
        """
        Returns 1D float32 scores for eligible rows where higher = stronger binder.
        """
        ...

    def to_bundle(self) -> dict[str, Any]:
        """Returns a pure-CPU serializable dictionary for persistence."""
        ...


@dataclass(frozen=True)
class ModelSpec:
    model_type: ModelType
    supported_targets: frozenset[TargetType]
    default_target: TargetType
    requires_features: bool
    requires_conformers: bool
    train_fn: Callable[[TrainData], tuple[SurrogateModel, dict[str, Any]]]
    from_bundle_fn: Callable[[TargetType, list[str], dict[str, Any]], SurrogateModel]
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


def serialize_surrogate(model: SurrogateModel) -> dict[str, Any]:
    return {
        "model_type": str(model.model_type),
        "target_type": str(model.target_type),
        "feature_cols": list(model.feature_cols),
        "payload": model.to_bundle(),
    }


def deserialize_surrogate(bundle: dict[str, Any]) -> SurrogateModel:
    model_type = ModelType(bundle["model_type"])
    target_type = TargetType(bundle["target_type"])
    feature_cols = list(bundle.get("feature_cols", []))
    spec = get_model_spec(model_type)
    return spec.from_bundle_fn(target_type, feature_cols, bundle["payload"])

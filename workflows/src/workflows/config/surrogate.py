# workflows/src/workflows/config/surrogate.py

from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

from workflows.config.candidates import FeatureTypes
from workflows.config.common import (
    COMMON_FILENAME,
    ConfigError,
    ConfigSlug,
    StrictModel,
    deep_merge,
    read_yaml_mapping,
)

Percent = Annotated[float, Field(gt=0, le=100)]
TopFraction = Annotated[float, Field(ge=0, lt=1)]
UncertainFraction = Annotated[float, Field(ge=0, lt=1)]
UnitFraction = Annotated[float, Field(gt=0, le=1)]

DEFAULT_TOP_FRACTION = 0.5
DEFAULT_UNCERTAIN_FRACTION = 0.45
DEFAULT_SURVIVOR_FRACTION = 0.20


class SurrogateModelType(StrEnum):
    LIGHTGBM = "lightgbm"
    PAINN = "painn"


class SurrogateTargetType(StrEnum):
    BINARY = "binary"
    REGRESSION = "regression"


class ValidationConfig(StrictModel):
    size: PositiveInt
    seed: int

    @property
    def dirname(self) -> str:
        return f"n{self.size}_seed{self.seed}"


class RoundConfig(StrictModel):
    top: NonNegativeInt
    uncertain: NonNegativeInt
    random: NonNegativeInt

    @property
    def total(self) -> int:
        return self.top + self.uncertain + self.random

    @classmethod
    def random_only(cls, size: PositiveInt) -> Self:
        return cls(top=0, uncertain=0, random=size)

    @classmethod
    def split(
        cls,
        size: PositiveInt,
        top_fraction: TopFraction,
        uncertain_fraction: UncertainFraction,
    ) -> Self:
        top = int(size * top_fraction)
        uncertain = int(size * uncertain_fraction)
        return cls(top=top, uncertain=uncertain, random=size - top - uncertain)


class LightGBMHyperparameters(StrictModel):
    num_leaves: PositiveInt = 200
    n_estimators: PositiveInt = 750
    lr: PositiveFloat = 0.1


class PaiNNHyperparameters(StrictModel):
    hidden_dim: PositiveInt = 128
    num_layers: PositiveInt = 4
    num_rbf: PositiveInt = 20
    cutoff: PositiveFloat = 5.0
    lr: PositiveFloat = 1e-3
    max_epochs: PositiveInt = 40
    batch_size: PositiveInt = 128
    single_conformer: bool = True


SurrogateHyperparameters = LightGBMHyperparameters | PaiNNHyperparameters


class BaseStageConfig(StrictModel):
    target_type: SurrogateTargetType
    samples_per_round: PositiveInt
    num_rounds: PositiveInt
    top_fraction: TopFraction = DEFAULT_TOP_FRACTION
    uncertain_fraction: UncertainFraction = DEFAULT_UNCERTAIN_FRACTION
    random_seed: int
    active_percentile: Percent

    @property
    def rounds(self) -> tuple[RoundConfig, ...]:
        first = RoundConfig.random_only(self.samples_per_round)
        rest = RoundConfig.split(
            self.samples_per_round, self.top_fraction, self.uncertain_fraction
        )
        return (first, *(rest for _ in range(self.num_rounds - 1)))

    @property
    def total_samples(self) -> int:
        return sum(round_.total for round_ in self.rounds)


class LightGBMStageConfig(BaseStageConfig):
    model_type: Literal[SurrogateModelType.LIGHTGBM] = SurrogateModelType.LIGHTGBM
    target_type: SurrogateTargetType = SurrogateTargetType.BINARY
    feature_types: FeatureTypes = Field(min_length=1)
    hyperparameters: LightGBMHyperparameters = Field(
        default_factory=LightGBMHyperparameters
    )


class PaiNNStageConfig(BaseStageConfig):
    model_type: Literal[SurrogateModelType.PAINN] = SurrogateModelType.PAINN
    target_type: SurrogateTargetType = SurrogateTargetType.REGRESSION
    hyperparameters: PaiNNHyperparameters = Field(default_factory=PaiNNHyperparameters)


StageConfig = Annotated[
    LightGBMStageConfig | PaiNNStageConfig,
    Field(discriminator="model_type"),
]


class SurrogateStageRef(StrictModel):
    stage: ConfigSlug
    slug: ConfigSlug
    survivor_fraction: UnitFraction | None = None


class SurrogateFilterRefs(StrictModel):
    stages: tuple[SurrogateStageRef, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_stages(self) -> Self:
        names = [ref.stage for ref in self.stages]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"duplicate surrogate stage names: {duplicates}")
        for ref in self.stages[:-1]:
            if ref.survivor_fraction is None:
                raise ValueError(
                    f"non-final surrogate stage {ref.stage!r}"
                    " must specify survivor_fraction"
                )
        if self.stages[-1].survivor_fraction is not None:
            raise ValueError(
                f"final surrogate stage {self.stages[-1].stage!r}"
                " must not specify survivor_fraction"
            )
        return self


class SurrogateStageConfig(StrictModel):
    stage: ConfigSlug
    slug: ConfigSlug
    validation: ValidationConfig
    config: StageConfig
    survivor_fraction: UnitFraction | None = None

    @property
    def total_samples(self) -> int:
        return self.validation.size + self.config.total_samples


class SurrogateConfig(StrictModel):
    stages: tuple[SurrogateStageConfig, ...] = Field(min_length=1)

    @property
    def total_samples(self) -> int:
        return sum(stage.total_samples for stage in self.stages)

    def stage(self, name: str) -> SurrogateStageConfig:
        for entry in self.stages:
            if entry.stage == name:
                return entry
        raise KeyError(
            f"unknown surrogate stage {name!r}, available: "
            f"{[s.stage for s in self.stages]}"
        )


def _read_optional_common(directory: Path) -> dict[str, object]:
    common_path = directory / COMMON_FILENAME
    return read_yaml_mapping(common_path) if common_path.exists() else {}


def _read_required_instance(directory: Path, slug: str) -> dict[str, object]:
    path = directory / f"{slug}.yaml"
    if not path.exists():
        raise ConfigError(f"required config file missing: {path}")
    return read_yaml_mapping(path)


def load_surrogate_config(
    surrogate_dir: Path, refs: SurrogateFilterRefs
) -> SurrogateConfig:
    common = _read_optional_common(surrogate_dir)

    stages_payload: list[dict[str, object]] = []
    for ref in refs.stages:
        stage_dir = surrogate_dir / ref.stage
        if not stage_dir.is_dir():
            raise ConfigError(f"surrogate stage directory missing: {stage_dir}")
        stage_merged = deep_merge(
            _read_optional_common(stage_dir),
            _read_required_instance(stage_dir, ref.slug),
        )
        validation_raw = stage_merged.pop("validation", None)
        if validation_raw is None:
            raise ConfigError(
                f"surrogate stage {ref.stage!r} ({ref.slug}) missing required"
                "'validation' block"
            )
        stages_payload.append(
            {
                "stage": ref.stage,
                "slug": ref.slug,
                "validation": validation_raw,
                "config": stage_merged,
                "survivor_fraction": ref.survivor_fraction,
            }
        )

    payload = deep_merge(common, {"stages": stages_payload})
    return SurrogateConfig.model_validate(payload)

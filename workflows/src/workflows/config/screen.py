# workflows/src/workflows/config/screen.py


import math
from pathlib import Path
from typing import Annotated, Self

from pydantic import (
    AfterValidator,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    StringConstraints,
    model_validator,
)

from workflows.config.candidates import (
    CandidatesConfig,
    FeatureTypes,
)
from workflows.config.common import (
    ConfigError,
    ConfigSlug,
    StrictModel,
    load_config,
)

Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

PdbId = Annotated[
    str,
    StringConstraints(strip_whitespace=True, pattern=r"^[0-9][A-Za-z0-9]{3}$"),
]

Percent = Annotated[float, Field(gt=0, le=100)]
TopFraction = Annotated[float, Field(ge=0, lt=1)]
UncertainFraction = Annotated[float, Field(ge=0, lt=1)]
UnitFraction = Annotated[float, Field(gt=0, le=1)]

DEFAULT_TOP_FRACTION = 0.5
DEFAULT_UNCERTAIN_FRACTION = 0.45
WEIGHT_SUM_TOLERANCE = 1e-6

DEFAULT_JACCARD_THRESHOLD = 0.5
DEFAULT_CONSENSUS_FRACTION = 0.5
DEFAULT_CONTAINMENT_THRESHOLD = 0.9
DEFAULT_MIN_REFERENCE_COVERAGE = 0.9


def _require_unique(values: tuple[str, ...], label: str) -> tuple[str, ...]:
    duplicates = sorted({value for value in values if values.count(value) > 1})
    if duplicates:
        raise ValueError(f"{label} must be unique, duplicated: {duplicates}")
    return values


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


class HyperparametersConfig(StrictModel):
    num_leaves: PositiveInt = 200
    n_estimators: PositiveInt = 750
    learning_rate: PositiveFloat = 0.1


class SurrogateConfig(StrictModel):
    feature_types: FeatureTypes
    validation: ValidationConfig
    samples_per_round: PositiveInt
    num_rounds: PositiveInt
    top_fraction: TopFraction = DEFAULT_TOP_FRACTION
    uncertain_fraction: UncertainFraction = DEFAULT_UNCERTAIN_FRACTION
    random_seed: int
    active_percentile: Percent
    hyperparameters: HyperparametersConfig = Field(
        default_factory=HyperparametersConfig
    )

    @property
    def rounds(self) -> tuple[RoundConfig, ...]:
        first = RoundConfig.random_only(self.samples_per_round)
        rest = RoundConfig.split(
            self.samples_per_round, self.top_fraction, self.uncertain_fraction
        )
        return (first, *(rest for _ in range(self.num_rounds - 1)))

    @property
    def total_samples(self) -> int:
        return self.validation.size + sum(round_.total for round_ in self.rounds)


class FilterConfig(StrictModel):
    surrogate: SurrogateConfig


class MemberConfig(StrictModel):
    pdb_id: PdbId
    weight: PositiveFloat


class EnsembleConfig(StrictModel):
    id: Label
    members: tuple[MemberConfig, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_members(self) -> Self:
        _require_unique(self.pdb_ids, "pdb_id values")
        total = sum(member.weight for member in self.members)
        if not math.isclose(total, 1.0, abs_tol=WEIGHT_SUM_TOLERANCE):
            raise ValueError(f"member weights must sum to 1.0, got {total}")
        return self

    @property
    def pdb_ids(self) -> tuple[str, ...]:
        return tuple(member.pdb_id for member in self.members)

    @property
    def weights(self) -> dict[str, float]:
        return {member.pdb_id: member.weight for member in self.members}


class DedupConfig(StrictModel):
    jaccard_threshold: UnitFraction = DEFAULT_JACCARD_THRESHOLD
    consensus_fraction: UnitFraction = DEFAULT_CONSENSUS_FRACTION
    containment_threshold: UnitFraction = DEFAULT_CONTAINMENT_THRESHOLD
    min_reference_coverage: UnitFraction = DEFAULT_MIN_REFERENCE_COVERAGE

    @model_validator(mode="after")
    def _validate_thresholds(self) -> Self:
        if self.containment_threshold < self.jaccard_threshold:
            raise ValueError(
                "containment_threshold must be >= jaccard_threshold, got "
                f"{self.containment_threshold} < {self.jaccard_threshold}"
            )
        return self


class TargetConfig(StrictModel):
    ensembles: Annotated[
        tuple[EnsembleConfig, ...],
        Field(min_length=1),
        AfterValidator(
            lambda ensembles: (
                _require_unique(tuple(e.id for e in ensembles), "ensemble ids")
                and ensembles
            )
        ),
    ]
    min_pocket_score: NonNegativeFloat
    dedup: DedupConfig = Field(default_factory=DedupConfig)


class ScreenConfig(StrictModel):
    name: Label
    candidates: ConfigSlug
    targets: TargetConfig
    filter: FilterConfig

    def validate_against(self, candidates_config: CandidatesConfig) -> None:
        sample = candidates_config.samples.get(self.candidates)
        if sample is None:
            raise ConfigError(
                f"unknown candidates sample {self.candidates!r}, "
                f"available: {sorted(candidates_config.samples)}"
            )

        surrogate = self.filter.surrogate
        unknown = set(surrogate.feature_types) - set(sample.feature_types)
        if unknown:
            raise ConfigError(
                f"surrogate.feature_types not in sample {self.candidates!r} "
                f"feature_types: {sorted(feature.value for feature in unknown)}"
            )

        if surrogate.total_samples > sample.num_samples:
            raise ConfigError(
                f"surrogate requests {surrogate.total_samples} candidates "
                f"(validation + rounds) but sample {self.candidates!r} "
                f"has {sample.num_samples}"
            )


def load_screen_config(path: Path, candidates_config: CandidatesConfig) -> ScreenConfig:
    screen = load_config(path, ScreenConfig)
    screen.validate_against(candidates_config)
    return screen

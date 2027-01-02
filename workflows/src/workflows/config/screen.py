# workflows/src/workflows/config/screen.py


import math
from pathlib import Path
from typing import Annotated, Self

from pydantic import (
    AfterValidator,
    Field,
    NonNegativeFloat,
    PositiveFloat,
    StringConstraints,
    model_validator,
)

from workflows.config.candidates import CandidatesConfig
from workflows.config.common import (
    ConfigError,
    ConfigSlug,
    StrictModel,
    load_config,
    load_with_defaults,
)
from workflows.config.filters import (
    FilterConfig,
    FiltersRef,
    PhysiochemicalFilterConfig,
    load_physiochemical_config,
)
from workflows.config.surrogate import (
    LightGBMHyperparameters,
    LightGBMStageConfig,
    PaiNNHyperparameters,
    PaiNNStageConfig,
    RoundConfig,
    StageConfig,
    SurrogateConfig,
    SurrogateFilterRefs,
    SurrogateModelType,
    SurrogateStageConfig,
    SurrogateStageRef,
    SurrogateTargetType,
    ValidationConfig,
    load_surrogate_config,
)

Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

PdbId = Annotated[
    str,
    StringConstraints(strip_whitespace=True, pattern=r"^[0-9][A-Za-z0-9]{3}$"),
]

UnitFraction = Annotated[float, Field(gt=0, le=1)]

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


class ScreenFiltersRef(FiltersRef):
    physiochemical: ConfigSlug


class ScreenManifest(StrictModel):
    name: Label
    candidates: ConfigSlug
    targets: ConfigSlug
    filters: ScreenFiltersRef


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
        for stage_entry in surrogate.stages:
            if isinstance(stage_entry.config, LightGBMStageConfig):
                unknown = set(stage_entry.config.feature_types) - set(
                    sample.feature_types
                )
                if unknown:
                    raise ConfigError(
                        f"surrogate.{stage_entry.stage}.feature_types not in sample"
                        f" {self.candidates!r} feature_types: "
                        f"{sorted(feature.value for feature in unknown)}"
                    )

        if surrogate.total_samples > sample.num_samples:
            raise ConfigError(
                f"surrogate requests {surrogate.total_samples} candidates "
                f"(validation + stages) but sample {self.candidates!r} "
                f"has {sample.num_samples}"
            )

        expected_survivors = sample.num_samples
        for stage_entry in surrogate.stages[:-1]:
            assert stage_entry.survivor_fraction is not None
            expected_survivors = int(expected_survivors * stage_entry.survivor_fraction)
            if stage_entry.config.total_samples > expected_survivors:
                raise ConfigError(
                    f"surrogate.{stage_entry.stage} requests "
                    f"{stage_entry.config.total_samples} candidates but cumulative "
                    f"survivor_fraction={stage_entry.survivor_fraction} yields only "
                    f"{expected_survivors} survivors"
                )


def load_target_config(targets_dir: Path, slug: str) -> TargetConfig:
    return load_with_defaults(targets_dir, slug, TargetConfig)


def load_screen_config(
    screen_path: Path,
    configs_dir: Path,
    candidates_config: CandidatesConfig,
) -> ScreenConfig:
    manifest = load_config(screen_path, ScreenManifest)
    targets = load_target_config(configs_dir / "targets", manifest.targets)
    physiochemical = load_physiochemical_config(
        configs_dir / "filters" / "physiochemical",
        manifest.filters.physiochemical,
    )
    surrogate = load_surrogate_config(
        configs_dir / "filters" / "surrogate",
        manifest.filters.surrogate,
    )
    screen = ScreenConfig(
        name=manifest.name,
        candidates=manifest.candidates,
        targets=targets,
        filter=FilterConfig(
            physiochemical=physiochemical,
            surrogate=surrogate,
        ),
    )
    screen.validate_against(candidates_config)
    return screen


__all__ = [
    "DedupConfig",
    "EnsembleConfig",
    "FilterConfig",
    "LightGBMHyperparameters",
    "LightGBMStageConfig",
    "MemberConfig",
    "PaiNNHyperparameters",
    "PaiNNStageConfig",
    "PhysiochemicalFilterConfig",
    "RoundConfig",
    "ScreenConfig",
    "ScreenFiltersRef",
    "ScreenManifest",
    "StageConfig",
    "SurrogateConfig",
    "SurrogateFilterRefs",
    "SurrogateModelType",
    "SurrogateStageConfig",
    "SurrogateStageRef",
    "SurrogateTargetType",
    "TargetConfig",
    "ValidationConfig",
    "load_physiochemical_config",
    "load_screen_config",
    "load_surrogate_config",
    "load_target_config",
]

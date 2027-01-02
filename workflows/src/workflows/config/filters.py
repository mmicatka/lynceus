# workflows/src/workflows/config/filters.py


from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, PositiveFloat

from workflows.config.common import StrictModel, load_with_defaults
from workflows.config.surrogate import SurrogateConfig, SurrogateFilterRefs

UnitFraction = Annotated[float, Field(gt=0, le=1)]


class RuleGateConfig(StrictModel):
    enabled: bool = True
    mode: Literal["hard", "soft"] = "hard"
    min: float | None = None
    max: float | None = None
    min_score: float | None = None
    weight: PositiveFloat = 1.0


class PhysiochemicalRulesConfig(StrictModel):
    mw: RuleGateConfig | None = None
    logp: RuleGateConfig | None = None
    hbd: RuleGateConfig | None = None
    pains: RuleGateConfig | None = None
    cns_mpo: RuleGateConfig | None = None


class PainsCatalogConfig(StrictModel):
    catalog: str


class CnsMpoConfig(StrictModel):
    preset: str


class PhysiochemicalFilterConfig(StrictModel):
    pains: PainsCatalogConfig | None = None
    cns_mpo: CnsMpoConfig | None = None
    rules: PhysiochemicalRulesConfig = Field(default_factory=PhysiochemicalRulesConfig)


class FilterConfig(StrictModel):
    physiochemical: PhysiochemicalFilterConfig = Field(
        default_factory=PhysiochemicalFilterConfig
    )
    surrogate: SurrogateConfig


class FiltersRef(StrictModel):
    physiochemical: str
    surrogate: SurrogateFilterRefs


def load_physiochemical_config(phys_dir: Path, slug: str) -> PhysiochemicalFilterConfig:
    return load_with_defaults(phys_dir, slug, PhysiochemicalFilterConfig)

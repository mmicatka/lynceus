# projects/targets/src/targets/models.py


from typing import Annotated, Any, Literal, Self, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

Point3 = tuple[float, float, float]

UnitFraction = Annotated[float, Field(gt=0, le=1)]


class _StrictModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="allow")


class PointCloud(_StrictModel):
    kind: Literal["point_cloud"] = "point_cloud"
    points: list[Point3] = Field(min_length=1)


class Sphere(_StrictModel):
    kind: Literal["sphere"] = "sphere"
    center: Point3
    radius: float = Field(gt=0)


BoundingVolume = Annotated[Union[PointCloud, Sphere], Field(discriminator="kind")]


class ResidueRef(_StrictModel):
    chain: str = Field(min_length=1)
    resid: int
    icode: str
    resname: str = Field(min_length=1)


class BindingSite(_StrictModel):
    schema_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    site_id: str = Field(min_length=1)
    member_id: str = Field(min_length=1)
    center: Point3
    extent: BoundingVolume
    lining_residues: list[ResidueRef] = Field(min_length=1)
    pocket_score: float
    correspondence_cluster: str | None = None
    weight: float | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True, exclude_defaults=False)


class EnsembleBindingSites(_StrictModel):
    ensemble_id: str = Field(min_length=1)
    binding_sites: list[BindingSite] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True, exclude_defaults=False)


class DedupParameters(_StrictModel):
    jaccard_threshold: UnitFraction
    consensus_fraction: UnitFraction
    containment_threshold: UnitFraction
    min_reference_coverage: UnitFraction

    @model_validator(mode="after")
    def _validate_thresholds(self) -> Self:
        if self.containment_threshold < self.jaccard_threshold:
            raise ValueError(
                "containment_threshold must be >= jaccard_threshold, got "
                f"{self.containment_threshold} < {self.jaccard_threshold}"
            )
        return self


class ClusterMember(_StrictModel):
    member_id: str = Field(min_length=1)
    source_site_id: str = Field(min_length=1)
    center: Point3
    pocket_score: float
    weight: float


class BindingSiteCluster(_StrictModel):
    site_id: str = Field(min_length=1)
    members: list[ClusterMember] = Field(min_length=1)
    consensus_residues: list[int] = Field(min_length=1)
    union_residues: list[int] = Field(min_length=1)
    ensemble_weight: float
    contains: list[str] = Field(default_factory=list)
    contained_by: list[str] = Field(default_factory=list)

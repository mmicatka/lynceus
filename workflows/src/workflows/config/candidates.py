# workflows/src/workflows/config/candidates.py


# workflows/src/workflows/config/candidates.py

from collections.abc import Mapping
from enum import StrEnum
from pathlib import PurePosixPath
from typing import Annotated, Any

from pydantic import AfterValidator, Field, PositiveInt

from workflows.config.common import (
    COMMON_FILENAME,
    ConfigError,
    ConfigSlug,
    StoragePrefix,
    StrictModel,
    deep_merge,
    read_yaml_mapping,
)
from workflows.config.storage import BasedPrefixGroup, PrefixGroup

SAMPLES_DIRNAME = "samples"


class CandidateFeature(StrEnum):
    ATOM_PAIR = "atom_pair"
    AUTOCORR = "autocorr"
    DESCRIPTORS = "descriptors"
    ECFP = "ecfp"
    FUNCTIONAL_GROUPS = "functional_groups"
    MORSE = "morse"
    RDF = "rdf"
    TOPOLOGICAL_TORSION = "topological_torsion"
    USRCAT = "usrcat"
    WHIM = "whim"


def _reject_duplicate_features(
    features: tuple[CandidateFeature, ...],
) -> tuple[CandidateFeature, ...]:
    if len(set(features)) != len(features):
        raise ValueError("feature_types must not contain duplicates")
    return features


FeatureTypes = Annotated[
    tuple[CandidateFeature, ...],
    Field(min_length=1),
    AfterValidator(_reject_duplicate_features),
]


class ShardPrefixes(PrefixGroup):
    staging: StoragePrefix
    merged: StoragePrefix
    manifests: StoragePrefix


class PoolStorage(BasedPrefixGroup):
    smiles: StoragePrefix
    parquet: StoragePrefix
    shards: ShardPrefixes


class SampleStorage(PrefixGroup):
    raw: StoragePrefix
    preprocessed: StoragePrefix
    featurized: StoragePrefix


class ShardingConfig(StrictModel):
    max_batch_gib: PositiveInt
    num_shards: PositiveInt


class BatchingConfig(StrictModel):
    target_batch_mb: PositiveInt
    min_batches: PositiveInt = 1
    max_batches: PositiveInt | None = None


class StandardizationConfig(StrictModel):
    enabled: bool = True
    strip_salts: bool = True
    normalize_charges: bool = True
    canonical_tautomers: bool = False
    deduplicate_inchi_key: bool = True


class PreprocessBatchingConfig(BatchingConfig):
    standardization: StandardizationConfig = Field(
        default_factory=StandardizationConfig
    )


class CandidatePoolConfig(StrictModel):
    storage: PoolStorage
    sharding: ShardingConfig

    def base_prefix(self, root: PurePosixPath) -> PurePosixPath:
        return root / self.storage.base

    def smiles_prefix(self, root: PurePosixPath) -> PurePosixPath:
        return self.base_prefix(root) / self.storage.smiles

    def parquet_prefix(self, root: PurePosixPath) -> PurePosixPath:
        return self.base_prefix(root) / self.storage.parquet

    def staging_prefix(self, root: PurePosixPath) -> PurePosixPath:
        return self.base_prefix(root) / self.storage.shards.staging

    def merged_prefix(self, root: PurePosixPath) -> PurePosixPath:
        return self.base_prefix(root) / self.storage.shards.merged

    def manifests_prefix(self, root: PurePosixPath) -> PurePosixPath:
        return self.base_prefix(root) / self.storage.shards.manifests


class CandidateSampleConfig(StrictModel):
    num_samples: PositiveInt
    storage: SampleStorage
    feature_types: FeatureTypes

    @property
    def feature_names(self) -> list[str]:
        return sorted(feature.value for feature in self.feature_types)

    def raw_prefix(self, sample_root: PurePosixPath) -> PurePosixPath:
        return sample_root / self.storage.raw

    def preprocessed_prefix(self, sample_root: PurePosixPath) -> PurePosixPath:
        return sample_root / self.storage.preprocessed

    def featurized_prefix(self, sample_root: PurePosixPath) -> PurePosixPath:
        return sample_root / self.storage.featurized


class CandidatesStorage(BasedPrefixGroup):
    pass


class CandidatesConfig(StrictModel):
    storage: CandidatesStorage
    candidate_pool: CandidatePoolConfig
    preprocess_batching: PreprocessBatchingConfig = Field(
        default_factory=lambda: PreprocessBatchingConfig(target_batch_mb=64)
    )
    featurize_batching: BatchingConfig = Field(
        default_factory=lambda: BatchingConfig(target_batch_mb=256)
    )
    samples: Mapping[ConfigSlug, CandidateSampleConfig]

    @property
    def root(self) -> PurePosixPath:
        return PurePosixPath(self.storage.base)

    def sample_root(self, name: str) -> PurePosixPath:
        if name not in self.samples:
            raise KeyError(
                f"unknown sample {name!r}, available: {sorted(self.samples)}"
            )
        return self.root / name


def load_candidates_config(candidates_dir) -> CandidatesConfig:
    common_path = candidates_dir / COMMON_FILENAME
    samples_dir = candidates_dir / SAMPLES_DIRNAME
    if not samples_dir.is_dir():
        raise ConfigError(f"candidates samples directory missing: {samples_dir}")

    sample_files = sorted(samples_dir.glob("*.yaml"))
    if not sample_files:
        raise ConfigError(f"no candidate sample YAML files found in {samples_dir}")

    base = read_yaml_mapping(common_path) if common_path.exists() else {}
    samples: dict[str, Any] = {
        sample_path.stem: read_yaml_mapping(sample_path) for sample_path in sample_files
    }

    payload = deep_merge(base, {"samples": samples})
    return CandidatesConfig.model_validate(payload)

# projects/lynceus-notebooks/src/lynceus_notebooks/stage2/__init__.py


from typing import Literal

from pydantic import BaseModel, ConfigDict

Precision = Literal[
    "32-true", "16-mixed", "bf16-mixed", "16-true", "bf16-true", "64-true"
]


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ColumnConfig(FrozenModel):
    id: str = "id"
    score: str = "score"
    descriptors: tuple[str, ...] = ()


class LossWeightConfig(FrozenModel):
    cutoff: float
    tail_weight: float = 5.0
    temperature: float = 0.5


class ModelConfig(FrozenModel):
    message_passing: Literal["bond", "atom"] = "bond"
    hidden_size: int = 300
    depth: int = 3
    message_dropout: float = 0.0
    ffn_hidden_size: int = 300
    ffn_layers: int = 2
    ffn_dropout: float = 0.1
    batch_norm: bool = False
    warmup_epochs: int = 2
    init_lr: float = 1e-4
    max_lr: float = 1e-3
    final_lr: float = 1e-4


class TrainConfig(FrozenModel):
    batch_size: int = 512
    max_epochs: int = 60
    patience: int = 8
    validation_fraction: float = 0.1
    num_workers: int = 4
    cache_graphs: bool = True
    precision: Precision = "32-true"
    accelerator: str = "auto"
    inference_batch_size: int = 2048
    inference_chunk_size: int = 200_000


class EnsembleConfig(FrozenModel):
    n_members: int = 5
    base_seed: int = 0


class StageConfig(FrozenModel):
    loss: LossWeightConfig
    columns: ColumnConfig = ColumnConfig()
    model: ModelConfig = ModelConfig()
    train: TrainConfig = TrainConfig()
    ensemble: EnsembleConfig = EnsembleConfig()

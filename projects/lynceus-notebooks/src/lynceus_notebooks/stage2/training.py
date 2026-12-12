# projects/lynceus-notebooks/src/lynceus_notebooks/stage2/training.py # noqa: E501


import tempfile
from dataclasses import dataclass

import numpy as np
import torch
from chemprop.models import MPNN
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

from .config import StageConfig, TrainConfig
from .datasets import build_datapoints, build_loader
from .model import build_model
from .preprocessing import Inputs, Standardizer, sample_weights, split_indices


@dataclass(frozen=True)
class TrainedMember:
    model: MPNN
    target_scaler: Standardizer
    descriptor_scaler: Standardizer
    seed: int


def make_trainer(
    train: TrainConfig,
    callbacks: list | None = None,
    max_epochs: int = 1,
    progress_bar: bool = True,
) -> Trainer:
    return Trainer(
        max_epochs=max_epochs,
        accelerator=train.accelerator,
        devices=1,
        precision=train.precision,
        logger=False,
        enable_checkpointing=any(
            isinstance(c, ModelCheckpoint) for c in callbacks or []
        ),
        enable_model_summary=False,
        enable_progress_bar=progress_bar,
        callbacks=callbacks,
    )


def train_member(
    inputs: Inputs, scores: np.ndarray, config: StageConfig, seed: int
) -> TrainedMember:
    seed_everything(seed, workers=True)
    train_idx, val_idx = split_indices(
        len(inputs), config.train.validation_fraction, seed
    )
    train_inputs, val_inputs = inputs.take(train_idx), inputs.take(val_idx)
    train_scores, val_scores = scores[train_idx], scores[val_idx]

    descriptor_scaler = Standardizer.fit(train_inputs.descriptors)
    target_scaler = Standardizer.fit(train_scores.reshape(-1, 1))

    def loader(part: Inputs, part_scores: np.ndarray, shuffle: bool):
        points = build_datapoints(
            part.smiles,
            descriptor_scaler.transform(part.descriptors),
            target_scaler.transform(part_scores.reshape(-1, 1)).ravel(),
            sample_weights(part_scores, config.loss),
        )
        return build_loader(
            points,
            config.train.batch_size,
            config.train.num_workers,
            shuffle,
            config.train.cache_graphs,
        )

    model = build_model(config.model, inputs.descriptors.shape[1])
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = ModelCheckpoint(
            dirpath=directory, monitor="val_loss", mode="min", save_top_k=1
        )
        stopping = EarlyStopping(
            monitor="val_loss", mode="min", patience=config.train.patience
        )
        trainer = make_trainer(
            config.train, [checkpoint, stopping], config.train.max_epochs
        )
        trainer.fit(
            model,
            loader(train_inputs, train_scores, shuffle=True),
            loader(val_inputs, val_scores, shuffle=False),
        )
        state = torch.load(
            checkpoint.best_model_path, map_location="cpu", weights_only=False
        )
        model.load_state_dict(state["state_dict"])

    return TrainedMember(model.eval(), target_scaler, descriptor_scaler, seed)


def train_ensemble(
    inputs: Inputs, scores: np.ndarray, config: StageConfig
) -> list[TrainedMember]:
    return [
        train_member(inputs, scores, config, config.ensemble.base_seed + i)
        for i in range(config.ensemble.n_members)
    ]

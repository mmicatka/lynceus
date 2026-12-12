# projects/lynceus-notebooks/src/lynceus_notebooks/stage2/inference.py # noqa: E501


import numpy as np
import torch

from .config import TrainConfig
from .datasets import build_datapoints, build_loader
from .preprocessing import Inputs
from .training import TrainedMember, make_trainer


def chunk_slices(n: int, size: int) -> list[slice]:
    return [slice(start, min(start + size, n)) for start in range(0, n, size)]


def collect_predictions(batches: object) -> np.ndarray:
    if not isinstance(batches, list):
        raise TypeError(f"Unexpected prediction output: {type(batches).__name__}")
    tensors = [batch for batch in batches if isinstance(batch, torch.Tensor)]
    if len(tensors) != len(batches):
        raise TypeError("Every prediction batch must be a tensor")
    return torch.cat(tensors).float().cpu().numpy().reshape(-1, 1)


def predict_member(
    member: TrainedMember, inputs: Inputs, train: TrainConfig
) -> np.ndarray:
    trainer = make_trainer(train, progress_bar=False)
    parts = []
    for chunk in chunk_slices(len(inputs), train.inference_chunk_size):
        points = build_datapoints(
            inputs.smiles[chunk],
            member.descriptor_scaler.transform(inputs.descriptors[chunk]),
        )
        loader = build_loader(
            points, train.inference_batch_size, train.num_workers, False, False
        )
        parts.append(collect_predictions(trainer.predict(member.model, loader)))
    return member.target_scaler.inverse(np.concatenate(parts)).ravel()


def predict_ensemble(
    members: list[TrainedMember], inputs: Inputs, train: TrainConfig
) -> np.ndarray:
    return np.stack([predict_member(member, inputs, train) for member in members])

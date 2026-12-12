# projects/lynceus-notebooks/src/lynceus_notebooks/stage2/preprocessing.py # noqa: E501


from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.special import expit

from .config import ColumnConfig, LossWeightConfig


@dataclass(frozen=True)
class Standardizer:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "Standardizer":
        mean = np.nan_to_num(np.nanmean(values, axis=0))
        scale = np.nan_to_num(np.nanstd(values, axis=0))
        return cls(mean=mean, scale=np.where(scale > 0, scale, 1.0))

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.scale

    def inverse(self, values: np.ndarray) -> np.ndarray:
        return values * self.scale + self.mean


@dataclass(frozen=True)
class Inputs:
    smiles: list[str]
    descriptors: np.ndarray

    def __len__(self) -> int:
        return len(self.smiles)

    def take(self, indices: np.ndarray) -> "Inputs":
        return Inputs(
            smiles=[self.smiles[i] for i in indices],
            descriptors=self.descriptors[indices],
        )


def extract_inputs(frame: pl.DataFrame, columns: ColumnConfig) -> Inputs:
    descriptors = (
        frame.select(list(columns.descriptors)).to_numpy().astype(np.float32)
        if columns.descriptors
        else np.empty((frame.height, 0), dtype=np.float32)
    )
    return Inputs(smiles=frame[columns.id].to_list(), descriptors=descriptors)


def extract_scores(frame: pl.DataFrame, columns: ColumnConfig) -> np.ndarray:
    return frame[columns.score].to_numpy().astype(np.float64)


def sample_weights(scores: np.ndarray, loss: LossWeightConfig) -> np.ndarray:
    tail = expit((loss.cutoff - scores) / loss.temperature)
    return 1.0 + (loss.tail_weight - 1.0) * tail


def split_indices(
    n: int, held_out_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    order = np.random.default_rng(seed).permutation(n)
    n_held_out = max(1, int(round(n * held_out_fraction)))
    return np.sort(order[n_held_out:]), np.sort(order[:n_held_out])

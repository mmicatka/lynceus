# projects/lynceus-notebooks/src/lynceus_notebooks/metrics/common.py


from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import polars as pl

ScoresByRound = Mapping[int, np.ndarray]


@dataclass(frozen=True)
class ValidationSet:
    cleaned: pl.DataFrame
    labels: np.ndarray
    threshold: float


BEDROC_PREFIX = "BEDROC"


def fraction_label(fraction: float) -> str:
    return f"{fraction * 100:g}%"

# projects/lynceus-notebooks/src/lynceus_notebooks/stage2/ensembling.py


import numpy as np


def summarize(
    matrix: np.ndarray, n_members: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    subset = matrix if n_members is None else matrix[:n_members]
    spread = (
        subset.std(axis=0, ddof=1) if subset.shape[0] > 1 else np.zeros(subset.shape[1])
    )
    return subset.mean(axis=0), spread


def optimistic_score(mean: np.ndarray, spread: np.ndarray, kappa: float) -> np.ndarray:
    return mean - kappa * spread

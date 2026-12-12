# projects/lynceus-notebooks/src/lynceus_notebooks/stage2/evaluation.py # noqa: E501


import numpy as np
import polars as pl
from scipy.stats import rankdata

from .ensembling import optimistic_score, summarize


def active_mask(scores: np.ndarray, cutoff: float) -> np.ndarray:
    return scores <= cutoff


def wilson_interval(
    successes: int, trials: int, z: float = 1.96
) -> tuple[float, float]:
    if trials == 0:
        return float("nan"), float("nan")
    p = successes / trials
    denominator = 1 + z**2 / trials
    centre = (p + z**2 / (2 * trials)) / denominator
    margin = z * np.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2)) / denominator
    return float(centre - margin), float(centre + margin)


def keep_indices(rank_score: np.ndarray, fraction: float) -> np.ndarray:
    n_keep = max(1, int(round(fraction * len(rank_score))))
    return np.argsort(rank_score, kind="stable")[:n_keep]


def evaluate_ranking(
    scores: np.ndarray,
    rank_score: np.ndarray,
    cutoff: float,
    fractions: tuple[float, ...],
) -> pl.DataFrame:
    active = active_mask(scores, cutoff)
    total = int(active.sum())
    rows = []
    for fraction in fractions:
        kept = keep_indices(rank_score, fraction)
        hits = int(active[kept].sum())
        low, high = wilson_interval(hits, total)
        recall = hits / total if total else float("nan")
        rows.append(
            {
                "keep_fraction": fraction,
                "n_keep": len(kept),
                "n_active": total,
                "recall": recall,
                "recall_low": low,
                "recall_high": high,
                "enrichment": recall * len(scores) / len(kept),
            }
        )
    return pl.DataFrame(rows)


def rank_correlation(scores: np.ndarray, predictions: np.ndarray) -> float:
    return float(np.corrcoef(rankdata(scores), rankdata(predictions))[0, 1])


def compare_rankings(
    scores: np.ndarray,
    rankings: dict[str, np.ndarray],
    cutoff: float,
    fractions: tuple[float, ...],
) -> pl.DataFrame:
    return pl.concat(
        [
            evaluate_ranking(scores, rank_score, cutoff, fractions).with_columns(
                pl.lit(name).alias("model"),
                pl.lit(rank_correlation(scores, rank_score)).alias("spearman"),
            )
            for name, rank_score in rankings.items()
        ]
    )


def ensemble_size_report(
    scores: np.ndarray,
    matrix: np.ndarray,
    cutoff: float,
    fractions: tuple[float, ...],
    kappa: float = 0.0,
) -> pl.DataFrame:
    rankings = {}
    for size in range(1, matrix.shape[0] + 1):
        mean, spread = summarize(matrix, size)
        rankings[f"ensemble_{size}"] = optimistic_score(mean, spread, kappa)
    return compare_rankings(scores, rankings, cutoff, fractions)

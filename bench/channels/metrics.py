"""AUROC for channel scores, with a bootstrap interval (Phase 3.1).

Convention throughout the channel benchmarks: a label of 1 means the argument was *wrong*, and a
higher score is supposed to mean *more likely correct*. AUROC is therefore P(score of a correct
argument > score of a wrong one), ties counting one half; 0.5 is no signal, 1.0 is perfect
separation, below 0.5 means the channel points the wrong way. It is computed from ranks
(Mann-Whitney), so it is exact and needs no threshold.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import rankdata


def auroc(scores: NDArray[np.float64], wrong: NDArray[np.int64]) -> float:
    """P(score_correct > score_wrong) + ½·P(tie). ``nan`` when either class is empty."""
    scores = np.asarray(scores, dtype=np.float64)
    wrong = np.asarray(wrong, dtype=np.int64)
    if scores.shape != wrong.shape or scores.ndim != 1:
        raise ValueError("scores and wrong must be one-dimensional and the same length")
    n_wrong = int(wrong.sum())
    n_right = int(wrong.size - n_wrong)
    if n_wrong == 0 or n_right == 0:
        return float("nan")
    ranks = rankdata(scores, method="average")
    rank_sum_right = float(ranks[wrong == 0].sum())
    return (rank_sum_right - n_right * (n_right + 1) / 2.0) / (n_right * n_wrong)


@dataclass(frozen=True, slots=True)
class AurocEstimate:
    value: float
    ci_low: float
    ci_high: float
    n: int
    n_wrong: int
    bootstrap: int

    def to_json(self) -> dict[str, float | int]:
        return {
            "auroc": self.value,
            "ci95_low": self.ci_low,
            "ci95_high": self.ci_high,
            "n": self.n,
            "n_wrong": self.n_wrong,
            "bootstrap_resamples": self.bootstrap,
        }


CI_TAILS = (2.5, 97.5)
"""The percentiles of the resampled AUROC that bound the interval."""
CI_LEVEL = (CI_TAILS[1] - CI_TAILS[0]) / 100
"""The interval's coverage, 0.95, as the pages print it."""


def auroc_with_ci(
    scores: NDArray[np.float64],
    wrong: NDArray[np.int64],
    *,
    rng: np.random.Generator,
    bootstrap: int = 1000,
) -> AurocEstimate:
    """Point AUROC and a percentile bootstrap interval at ``CI_LEVEL`` over items."""
    scores = np.asarray(scores, dtype=np.float64)
    wrong = np.asarray(wrong, dtype=np.int64)
    point = auroc(scores, wrong)
    n = int(scores.size)
    draws = np.empty(bootstrap, dtype=np.float64)
    for b in range(bootstrap):
        idx = rng.integers(0, n, size=n)
        draws[b] = auroc(scores[idx], wrong[idx])
    finite = draws[np.isfinite(draws)]
    if finite.size == 0:
        low = high = float("nan")
    else:
        low, high = (float(q) for q in np.percentile(finite, list(CI_TAILS)))
    return AurocEstimate(point, low, high, n, int(wrong.sum()), bootstrap)

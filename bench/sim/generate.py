"""Synthetic scorers for the simulation studies.

``BinormalModel`` and ``seed_from`` live in ``clearance.stats.synthetic`` (the provisioning
calculator needs them too) and are re-exported here. ``NonMonotoneModel`` places wrong arguments in
a band of middling scores and a sliver at the very top, so R(λ) rises, falls and rises again as λ
decreases. It exists to show that fixed-sequence LTT stays valid when selective risk is not
monotone (Phase 1.2 verify c).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from clearance.stats.synthetic import BinormalModel, seed_from, separation_for_auroc

__all__ = ["BinormalModel", "NonMonotoneModel", "seed_from", "separation_for_auroc"]


@dataclass(frozen=True, slots=True)
class NonMonotoneModel:
    """Correct scores ~ U(0, 1). Wrong scores: with probability ``top_share`` ~ U(top_lo, 1),
    otherwise ~ U(band_lo, band_hi). Selective risk is high at the very top, drops through the
    clean zone, and climbs again once the band is admitted."""

    base_rate: float
    top_share: float = 0.15
    top_lo: float = 0.97
    band_lo: float = 0.45
    band_hi: float = 0.60

    def sample(
        self, rng: np.random.Generator, n: int
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        scores, labels = self.sample_many(rng, 1, n)
        return scores[0], labels[0]

    def sample_many(
        self, rng: np.random.Generator, resplits: int, n: int
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        """``resplits`` independent calibration sets at once: shapes (resplits, n)."""
        shape = (resplits, n)
        labels = (rng.random(shape) < self.base_rate).astype(np.int64)
        correct = rng.random(shape)
        in_top = rng.random(shape) < self.top_share
        wrong = np.where(
            in_top,
            rng.uniform(self.top_lo, 1.0, shape),
            rng.uniform(self.band_lo, self.band_hi, shape),
        )
        scores = np.where(labels == 1, wrong, correct)
        return np.asarray(scores, dtype=np.float64), labels

    def clear_rate_given(self, wrong: bool, threshold: float) -> float:
        t = min(max(threshold, 0.0), 1.0)
        if not wrong:
            return 1.0 - t
        top = max(0.0, (1.0 - max(t, self.top_lo)) / (1.0 - self.top_lo))
        band = max(
            0.0, min(1.0, (self.band_hi - max(t, self.band_lo)) / (self.band_hi - self.band_lo))
        )
        return self.top_share * top + (1.0 - self.top_share) * band

    def selective_risk(self, threshold: float) -> float:
        wrong = self.base_rate * self.clear_rate_given(True, threshold)
        right = (1.0 - self.base_rate) * self.clear_rate_given(False, threshold)
        total = wrong + right
        return wrong / total if total > 0.0 else 0.0

    def selective_risk_on_grid(self, grid: Sequence[float]) -> NDArray[np.float64]:
        return np.asarray([self.selective_risk(float(g)) for g in grid], dtype=np.float64)

    def automation_rate(self, threshold: float) -> float:
        return self.base_rate * self.clear_rate_given(True, threshold) + (
            1.0 - self.base_rate
        ) * self.clear_rate_given(False, threshold)

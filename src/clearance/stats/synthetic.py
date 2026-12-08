"""Synthetic (score, label) streams with known ground truth, used by provisioning and the studies.

The binormal model: a latent z is N(0, 1) for a correct argument and N(−d, 1) for a wrong one, so
wrong arguments score lower on average; the score is Φ(z) ∈ [0, 1]. The separation d fixes the
scorer's AUROC exactly: AUROC = Φ(d / √2). Because the score is a monotone map of z, every
population quantity is available in closed form, in particular the true selective risk

    R(λ) = P(wrong | s ≥ λ)
         = μ·P(z_wrong ≥ Φ⁻¹(λ)) / [μ·P(z_wrong ≥ Φ⁻¹(λ)) + (1−μ)·P(z_ok ≥ Φ⁻¹(λ))].

That lets the resplit studies check the *guarantee* (true risk at the certified threshold) rather
than a noisy test-split estimate, and lets the provisioning calculator answer "how many labels"
for an assumed base rate and scorer quality. Seeds are SHA-256 derived from a tag, never Python
``hash()``.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm


def seed_from(tag: str) -> int:
    """A 64-bit seed from the SHA-256 of ``tag``. Deterministic across processes and platforms."""
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "big")


def separation_for_auroc(auroc: float) -> float:
    """The binormal separation d with Φ(d/√2) = AUROC."""
    if not 0.5 <= auroc < 1.0:
        raise ValueError(f"auroc must be in [0.5, 1), got {auroc}")
    return float(math.sqrt(2.0) * norm.ppf(auroc))


@dataclass(frozen=True, slots=True)
class BinormalModel:
    """Scores for correct arguments ~ Φ(N(0,1)); for wrong ones ~ Φ(N(−d, 1)); P(wrong) = μ."""

    base_rate: float
    auroc: float

    @property
    def separation(self) -> float:
        return separation_for_auroc(self.auroc)

    def sample(
        self, rng: np.random.Generator, n: int
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        labels = (rng.random(n) < self.base_rate).astype(np.int64)
        z = rng.standard_normal(n) - self.separation * labels
        scores = np.asarray(norm.cdf(z), dtype=np.float64)
        return scores, labels

    def sample_many(
        self, rng: np.random.Generator, resplits: int, n: int
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        """``resplits`` independent calibration sets at once: shapes (resplits, n)."""
        labels = (rng.random((resplits, n)) < self.base_rate).astype(np.int64)
        z = rng.standard_normal((resplits, n)) - self.separation * labels
        scores = np.asarray(norm.cdf(z), dtype=np.float64)
        return scores, labels

    def sample_blocks(
        self, rng: np.random.Generator, resplits: int, n: int, rows: int
    ) -> Iterator[tuple[NDArray[np.float64], NDArray[np.int64]]]:
        """``sample_many`` a block of at most ``rows`` resplits at a time, for when (resplits, n)
        is too large to hold at once. The blocks are its rows, drawn from the same numbers in the
        same order (every label's uniform first, then every latent normal), so they concatenate
        to exactly what ``sample_many`` returns and leave ``rng`` where it would. Only the labels
        are held whole, one bit per value. Consume every block, in order."""
        if rows < 1:
            raise ValueError(f"rows must be at least 1, got {rows}")
        spans = [(lo, min(lo + rows, resplits)) for lo in range(0, resplits, rows)]
        wrong = np.empty((resplits, (n + 7) // 8), dtype=np.uint8)
        for lo, hi in spans:
            wrong[lo:hi] = np.packbits(rng.random((hi - lo, n)) < self.base_rate, axis=1)
        for lo, hi in spans:
            labels = np.unpackbits(wrong[lo:hi], axis=1, count=n).astype(np.int64)
            z = rng.standard_normal((hi - lo, n)) - self.separation * labels
            yield np.asarray(norm.cdf(z), dtype=np.float64), labels

    def clear_rate_given(self, wrong: bool, threshold: float) -> float:
        """P(s ≥ λ | y) in closed form."""
        if threshold <= 0.0:
            return 1.0
        if threshold >= 1.0:
            return 0.0
        cut = float(norm.ppf(threshold))
        shift = self.separation if wrong else 0.0
        return float(norm.sf(cut + shift))

    def selective_risk(self, threshold: float) -> float:
        """True P(wrong | s ≥ λ). Returns 0.0 when nothing clears (λ = 1)."""
        wrong = self.base_rate * self.clear_rate_given(True, threshold)
        right = (1.0 - self.base_rate) * self.clear_rate_given(False, threshold)
        total = wrong + right
        return wrong / total if total > 0.0 else 0.0

    def selective_risk_on_grid(self, grid: Sequence[float]) -> NDArray[np.float64]:
        return np.asarray([self.selective_risk(float(g)) for g in grid], dtype=np.float64)

    def marginal_risk(self, threshold: float) -> float:
        """True P(wrong and s ≥ λ)."""
        return self.base_rate * self.clear_rate_given(True, threshold)

    def automation_rate(self, threshold: float) -> float:
        """True P(s ≥ λ)."""
        return self.base_rate * self.clear_rate_given(True, threshold) + (
            1.0 - self.base_rate
        ) * self.clear_rate_given(False, threshold)

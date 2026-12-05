"""Learn-Then-Test with fixed-sequence testing, per role (BUILD_SPEC §7).

For one role with calibration pairs (s_i, y_i), s_i ∈ [0, 1] the combined score and y_i = 1 iff
the argument was wrong:

1. Candidate thresholds λ on the fixed grid Λ = {1.00, 0.99, …, 0.00}, most conservative first.
2. For each λ: cleared set C(λ) = {i : s_i ≥ λ}, m(λ) = |C(λ)|, k(λ) = Σ_{i ∈ C(λ)} y_i.
3. Null H_λ: risk R(λ) > α. Selective risk uses p(λ) = P(Bin(m(λ), α) ≤ k(λ)); marginal risk
   uses P(Bin(n, α) ≤ k(λ)) because the 0/1 loss y_i·1{s_i ≥ λ} sums to k(λ) over all n.
   An empty cleared set has p = 1: nothing observed certifies nothing.
4. Fixed-sequence testing from ``starts`` pre-declared, equally spaced grid positions. Each start
   walks Λ towards the permissive end at level δ/starts, rejecting while p(λ) ≤ δ/starts and
   stopping at its first non-rejection. The certified threshold is the most permissive rejected
   λ over all starts; if nothing is rejected there is no threshold (UNCERTIFIABLE).
   ``starts=1`` is the single walk from λ = 1.00 written in §7; ``starts=len(grid)`` is the
   Bonferroni correction. Multi-start is MAPIE's ``FWERFixedSequenceTesting(n_starts)``.
5. Guarantee: P(R(λ̂) ≤ α) ≥ 1 − δ, finite-sample, distribution-free, under exchangeability of
   calibration and deployment calls for the role. Each start is a fixed-sequence test at level
   δ/starts: it can only falsely certify by rejecting the first true null it meets, and that
   single exact test has level δ/starts. A union bound over the starts gives family-wise error
   ≤ δ, whether or not R(λ) is monotone in λ. Non-monotone risk costs power, never validity.

Why more than one start (Phase 1.2 finding). With selective risk the most conservative λ has the
*fewest* cleared calls, and a continuous score never equals 1.00 exactly, so m(1.00) = 0, p = 1,
and a single walk stops before it starts: §7 as written certifies nothing unless many calibration
calls score exactly 1.00. Extra starts, fixed before any data is seen, let the walk begin where
there is evidence, at the price of δ/starts per start. The default is chosen from the resplit
study in ``bench/sim/ltt_resplit.py`` and recorded on every certificate.

Hoeffding-Bentkus p-values are available as an option so the result can be compared like for like
with MAPIE (Phase 1.2 verify b). Certificates always use exact binomial p-values (Hard Rule 3).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.stats import binom

from clearance.config import RiskDefinition
from clearance.errors import AssumptionViolationError

GRID: tuple[float, ...] = tuple(round(1.0 - i / 100, 2) for i in range(101))
"""The committed threshold grid, 1.00 down to 0.00 in steps of 0.01. Conservative first."""

DEFAULT_STARTS = 4
"""Pre-declared fixed-sequence starts: grid positions 0, 25, 50, 75 → λ = 1.00, 0.75, 0.50, 0.25.
Chosen in Phase 1.2 from the resplit study (see ``bench/results/ltt-resplit.json``)."""

type PValueKind = Literal["exact", "hoeffding_bentkus"]


@dataclass(frozen=True, slots=True)
class GridPoint:
    """One grid point of the procedure."""

    threshold: float
    cleared: int
    errors: int
    pvalue: float
    rejected: bool


@dataclass(frozen=True, slots=True)
class LTTResult:
    """The outcome of Learn-Then-Test for one role."""

    threshold: float | None
    """Most permissive rejected λ, or ``None`` when nothing could be certified."""

    alpha: float
    delta: float
    n: int
    risk: RiskDefinition
    pvalue_kind: PValueKind
    starts: int
    path: tuple[GridPoint, ...]
    """Every grid point in grid order (the whole grid, so the picture is complete)."""

    @property
    def certified(self) -> bool:
        return self.threshold is not None

    @property
    def level(self) -> float:
        """The per-start significance level δ / starts."""
        return self.delta / self.starts

    @property
    def at_threshold(self) -> GridPoint | None:
        if self.threshold is None:
            return None
        for point in self.path:
            if point.threshold == self.threshold:
                return point
        raise AssumptionViolationError("threshold is not on the grid")  # pragma: no cover

    @property
    def cleared_at_threshold(self) -> int:
        point = self.at_threshold
        return point.cleared if point is not None else 0

    @property
    def errors_at_threshold(self) -> int:
        point = self.at_threshold
        return point.errors if point is not None else 0

    @property
    def rejected_thresholds(self) -> tuple[float, ...]:
        return tuple(point.threshold for point in self.path if point.rejected)


def start_positions(grid_size: int, starts: int) -> tuple[int, ...]:
    """Grid indices of the ``starts`` equally spaced walk origins (MAPIE's layout)."""
    if not 1 <= starts <= grid_size:
        raise AssumptionViolationError(f"starts must be in [1, {grid_size}], got {starts!r}")
    branch = grid_size // starts
    return tuple(i * branch for i in range(starts))


def _as_arrays(
    scores: Sequence[float] | NDArray[np.float64], labels: Sequence[int] | NDArray[np.int64]
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels).reshape(-1)
    if s.shape != y.shape:
        raise AssumptionViolationError(f"scores and labels differ in length: {s.size} vs {y.size}")
    if s.size and (np.isnan(s).any() or s.min() < 0.0 or s.max() > 1.0):
        raise AssumptionViolationError("every score must be a number in [0, 1]")
    if not np.isin(y, (0, 1)).all():
        raise AssumptionViolationError("every label must be 0 (correct) or 1 (wrong)")
    return s, y.astype(np.int64)


def _check_grid(grid: Sequence[float]) -> tuple[float, ...]:
    grid_values = tuple(float(g) for g in grid)
    if not grid_values:
        raise AssumptionViolationError("the grid is empty")
    if any(b >= a for a, b in itertools.pairwise(grid_values)):
        raise AssumptionViolationError("the grid must be strictly decreasing (conservative first)")
    return grid_values


def counts_on_grid(
    scores: NDArray[np.float64], labels: NDArray[np.int64], grid: Sequence[float] = GRID
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """For every λ in ``grid``: (m(λ), k(λ)) = (# with s ≥ λ, # of those with y = 1)."""
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    grid_array = np.asarray(grid, dtype=np.float64)
    # s ≥ λ  ⟺  -s ≤ -λ ; searchsorted(side="right") counts those.
    cleared = np.searchsorted(-sorted_scores, -grid_array, side="right").astype(np.int64)
    cumulative_errors = np.concatenate(([0], np.cumsum(sorted_labels))).astype(np.int64)
    errors = cumulative_errors[cleared]
    return cleared, errors


def counts_on_grid_batch(
    scores: NDArray[np.float64], labels: NDArray[np.int64], grid: Sequence[float] = GRID
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """``counts_on_grid`` for many calibration sets at once: inputs (R, n), outputs (R, |grid|).

    Each score is binned by how many grid values lie at or below it; a reverse cumulative sum of
    the per-row histograms gives m(λ) and k(λ) for every λ without sorting.
    """
    if scores.ndim != 2 or scores.shape != labels.shape:
        raise AssumptionViolationError("batch inputs must be 2-D arrays of the same shape")
    grid_values = _check_grid(grid)
    size = len(grid_values)
    ascending = np.asarray(grid_values[::-1], dtype=np.float64)
    rows = scores.shape[0]
    # position p ∈ [0, size]: number of grid values ≤ s; s ≥ λ_j (grid index j) ⟺ p ≥ size − j.
    position = np.searchsorted(ascending, scores, side="right")
    flat = (np.arange(rows)[:, None] * (size + 1) + position).ravel()
    hist_all = np.bincount(flat, minlength=rows * (size + 1)).reshape(rows, size + 1)
    weighted = np.bincount(flat, weights=labels.ravel(), minlength=rows * (size + 1))
    hist_err = weighted.reshape(rows, size + 1)
    from_top_all = np.cumsum(hist_all[:, ::-1], axis=1)[:, ::-1]
    from_top_err = np.cumsum(hist_err[:, ::-1], axis=1)[:, ::-1]
    cleared = from_top_all[:, size:0:-1].astype(np.int64)
    errors = np.rint(from_top_err[:, size:0:-1]).astype(np.int64)
    return cleared, errors


def pvalues_on_grid(
    cleared: NDArray[np.int64],
    errors: NDArray[np.int64],
    n: int,
    alpha: float,
    *,
    risk: RiskDefinition,
    kind: PValueKind,
) -> NDArray[np.float64]:
    """Vectorised p-values for the null R(λ) > α at every grid point (any leading shape)."""
    trials = cleared if risk is RiskDefinition.SELECTIVE else np.full_like(cleared, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        exact = np.where(trials > 0, binom.cdf(errors, np.maximum(trials, 1), alpha), 1.0)
    exact = np.asarray(exact, dtype=np.float64)
    if kind == "exact":
        return exact
    # Hoeffding-Bentkus: min(exp(-t * KL(k/t || α)), e * exact), each 1 when nothing was observed
    # or when the empirical risk is already ≥ α.
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(trials > 0, errors / np.maximum(trials, 1), 1.0)
        a = np.clip(rate, 0.0, 1.0)
        kl = np.where(a > 0, a * np.log(a / alpha), 0.0) + np.where(
            a < 1, (1 - a) * np.log((1 - a) / (1 - alpha)), 0.0
        )
        hoeffding = np.where((trials > 0) & (rate < alpha), np.exp(-trials * kl), 1.0)
    bentkus = np.minimum(1.0, math.e * exact)
    return np.asarray(np.minimum(hoeffding, bentkus), dtype=np.float64)


def rejections_batch(pvalues: NDArray[np.float64], delta: float, starts: int) -> NDArray[np.bool_]:
    """Multi-start fixed-sequence rejections, row-wise, for p-values of shape (R, |grid|).

    Every start walks towards the permissive end at level δ/starts and stops at its first
    non-rejection; the result is the union of the walks. Equivalent to MAPIE's
    ``FWERFixedSequenceTesting(n_starts=starts)``.
    """
    size = pvalues.shape[-1]
    level = delta / starts
    below = pvalues <= level
    rejected = np.zeros_like(below)
    for origin in start_positions(size, starts):
        rejected[..., origin:] |= np.logical_and.accumulate(below[..., origin:], axis=-1)
    return rejected


def threshold_indices(rejected: NDArray[np.bool_]) -> NDArray[np.int64]:
    """Grid index of the most permissive rejected λ per row, or -1 when nothing was rejected."""
    size = rejected.shape[-1]
    any_rejected = rejected.any(axis=-1)
    last = size - 1 - np.argmax(rejected[..., ::-1], axis=-1)
    return np.where(any_rejected, last, -1).astype(np.int64)


def _check_levels(alpha: float, delta: float) -> None:
    if not 0.0 < alpha < 1.0:
        raise AssumptionViolationError(f"alpha must be strictly between 0 and 1, got {alpha!r}")
    if not 0.0 < delta < 1.0:
        raise AssumptionViolationError(f"delta must be strictly between 0 and 1, got {delta!r}")


def learn_then_test_batch(
    scores: NDArray[np.float64],
    labels: NDArray[np.int64],
    alpha: float,
    delta: float,
    *,
    risk: RiskDefinition = RiskDefinition.SELECTIVE,
    grid: Sequence[float] = GRID,
    pvalue_kind: PValueKind = "exact",
    starts: int = DEFAULT_STARTS,
) -> NDArray[np.int64]:
    """The procedure on many calibration sets at once; returns grid indices (-1 = none).

    Used by the simulation studies. ``learn_then_test`` on each row gives the same answer.
    """
    _check_levels(alpha, delta)
    grid_values = _check_grid(grid)
    if scores.size and (np.isnan(scores).any() or scores.min() < 0.0 or scores.max() > 1.0):
        raise AssumptionViolationError("every score must be a number in [0, 1]")
    if not np.isin(labels, (0, 1)).all():
        raise AssumptionViolationError("every label must be 0 (correct) or 1 (wrong)")
    cleared, errors = counts_on_grid_batch(scores, labels, grid_values)
    p = pvalues_on_grid(cleared, errors, scores.shape[1], alpha, risk=risk, kind=pvalue_kind)
    return threshold_indices(rejections_batch(p, delta, starts))


def learn_then_test(
    scores: Sequence[float] | NDArray[np.float64],
    labels: Sequence[int] | NDArray[np.int64],
    alpha: float,
    delta: float,
    *,
    risk: RiskDefinition = RiskDefinition.SELECTIVE,
    grid: Sequence[float] = GRID,
    pvalue_kind: PValueKind = "exact",
    starts: int = DEFAULT_STARTS,
) -> LTTResult:
    """Run the §7 procedure for one role. See the module docstring for the exact steps."""
    _check_levels(alpha, delta)
    grid_values = _check_grid(grid)
    start_positions(len(grid_values), starts)
    s, y = _as_arrays(scores, labels)
    n = int(s.size)
    cleared, errors = counts_on_grid(s, y, grid_values)
    p = pvalues_on_grid(cleared, errors, n, alpha, risk=risk, kind=pvalue_kind)
    rejected = rejections_batch(p, delta, starts)
    index = int(threshold_indices(rejected))
    path = tuple(
        GridPoint(
            threshold=grid_values[i],
            cleared=int(cleared[i]),
            errors=int(errors[i]),
            pvalue=float(p[i]),
            rejected=bool(rejected[i]),
        )
        for i in range(len(grid_values))
    )
    return LTTResult(
        threshold=grid_values[index] if index >= 0 else None,
        alpha=alpha,
        delta=delta,
        n=n,
        risk=risk,
        pvalue_kind=pvalue_kind,
        starts=starts,
        path=path,
    )

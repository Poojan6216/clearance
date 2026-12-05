"""Synthetic scorers for the simulation studies.

``BinormalModel`` and ``seed_from`` live in ``clearance.stats.synthetic`` (the provisioning
calculator needs them too) and are re-exported here. ``NonMonotoneModel`` places wrong arguments in
a band of middling scores and a sliver at the very top, so R(λ) rises, falls and rises again as λ
decreases. It exists to show that fixed-sequence LTT stays valid when selective risk is not
monotone (Phase 1.2 verify c).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm, rankdata

from clearance.stats.synthetic import BinormalModel, seed_from, separation_for_auroc

__all__ = [
    "ROLE_NAMES",
    "SHIFT_FACTOR",
    "VENDOR_THRESHOLD",
    "ActionModel",
    "BinormalModel",
    "NonMonotoneModel",
    "empirical_auroc",
    "latent_of_verbalized",
    "seed_from",
    "separation_for_auroc",
    "verbalize",
]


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


# -----------------------------------------------------------------------------------
# Phase 5.1: whole actions, several roles, with the knobs the grid turns
# -----------------------------------------------------------------------------------

ROLE_NAMES: tuple[str, ...] = ("target", "selector", "content")
"""The three roles of the §2 demo action, in the order the arrays use."""

type Profile = Literal["uniform", "target_only"]
CLEAN_FACTOR = 0.1
"""``target_only``: the other roles err at ``CLEAN_FACTOR`` times the cell's base rate."""

SHIFT_FACTOR = 2.0
"""``shift``: after calibration the error-prone roles err ``SHIFT_FACTOR`` times as often. The
scores' conditional distributions do not move, so a detector that watches scores alone sees the
shift only through the changed mixture. This is the prevalence shift of an agent that got worse,
the direction that voids a certificate (fewer errors would only mean more holds)."""

VERBALIZED_AUROC_PENALTY = 0.15
VERBALIZED_AUROC_FLOOR = 0.55
VERBALIZED_LOW = 0.70
VERBALIZED_SHARE_ABOVE_VENDOR = 0.85
VENDOR_THRESHOLD = 0.90
"""Verbalized confidence is modelled as a worse scorer than the channels (AUROC lower by the
penalty, never below the floor) that is also overconfident: it says 0.70 to 1.00 and rates
``VERBALIZED_SHARE_ABOVE_VENDOR`` of the *correct* arguments at or above the vendor threshold.
These four numbers are an assumption of the simulation, stated here; Tier 2 measures the real
thing."""

VERBALIZED_SQUASH = math.log(1.0 - VERBALIZED_SHARE_ABOVE_VENDOR) / math.log(
    (VENDOR_THRESHOLD - VERBALIZED_LOW) / (1.0 - VERBALIZED_LOW)
)
"""The squash exponent g in v = LOW + (1 − LOW)·u^(1/g): u is the latent uniform-marginal score
of a correct argument, so P(v ≥ vendor) = 1 − ((vendor − LOW)/(1 − LOW))^g = the share above."""


def empirical_auroc(scores: NDArray[np.float64], labels: NDArray[np.int64]) -> float:
    """P(score of a correct argument > score of a wrong one), ties counted half."""
    wrong = scores[labels == 1]
    right = scores[labels == 0]
    if wrong.size == 0 or right.size == 0:
        raise ValueError("AUROC needs both correct and wrong arguments")
    ranks = rankdata(np.concatenate([right, wrong]))
    rank_sum_right = float(ranks[: right.size].sum())
    return float((rank_sum_right - right.size * (right.size + 1) / 2.0) / (right.size * wrong.size))


def verbalize(latent: NDArray[np.float64]) -> NDArray[np.float64]:
    """The overconfident squash from a latent [0, 1] score to a stated confidence."""
    return VERBALIZED_LOW + (1.0 - VERBALIZED_LOW) * np.power(latent, 1.0 / VERBALIZED_SQUASH)


def latent_of_verbalized(confidence: float) -> float:
    """Inverse of ``verbalize`` for one threshold, clipped to the latent's range."""
    inner = (confidence - VERBALIZED_LOW) / (1.0 - VERBALIZED_LOW)
    return float(min(1.0, max(0.0, inner)) ** VERBALIZED_SQUASH)


@dataclass(frozen=True, slots=True)
class ActionModel:
    """An action with ``len(ROLE_NAMES)`` arguments, one scorer per role.

    ``base_rate`` is the error rate of the error-prone role(s): every role under ``uniform``, the
    target alone under ``target_only`` (the others at ``CLEAN_FACTOR`` times it). ``correlated``
    adds a common cause: with probability ``common_cause`` every argument of an action is wrong
    together, so errors co-occur across roles. ``shift`` changes the runtime stream only: the
    error-prone roles err ``SHIFT_FACTOR`` times as often after calibration, which breaks
    exchangeability on purpose.
    """

    base_rate: float
    auroc: float
    profile: Profile = "uniform"
    correlated: bool = False
    common_cause: float = 0.05
    shift: bool = False

    @property
    def roles(self) -> int:
        return len(ROLE_NAMES)

    def role_rates(self, *, runtime: bool = False) -> tuple[float, ...]:
        """Per-role error rate before the common cause; ``runtime`` applies the shift."""
        rate = self.base_rate
        if runtime and self.shift:
            rate = min(1.0, SHIFT_FACTOR * rate)
        if self.profile == "uniform":
            return tuple(rate for _ in ROLE_NAMES)
        return tuple(rate if name == "target" else rate * CLEAN_FACTOR for name in ROLE_NAMES)

    def marginal_rates(self, *, runtime: bool = False) -> tuple[float, ...]:
        """Per-role P(wrong) including the common cause: c + (1 − c)·μ_r."""
        c = self.common_cause if self.correlated else 0.0
        return tuple(c + (1.0 - c) * mu for mu in self.role_rates(runtime=runtime))

    @property
    def verbalized_auroc(self) -> float:
        return max(VERBALIZED_AUROC_FLOOR, self.auroc - VERBALIZED_AUROC_PENALTY)

    def role_models(self, *, runtime: bool = False) -> tuple[BinormalModel, ...]:
        """Closed forms per role on the channel scale (marginal rate, the cell's AUROC)."""
        return tuple(BinormalModel(mu, self.auroc) for mu in self.marginal_rates(runtime=runtime))

    def verbalized_models(self, *, runtime: bool = False) -> tuple[BinormalModel, ...]:
        """Closed forms per role for the latent verbalized scorer, before the squash."""
        return tuple(
            BinormalModel(mu, self.verbalized_auroc) for mu in self.marginal_rates(runtime=runtime)
        )

    def sample_labels(
        self, rng: np.random.Generator, resplits: int, n: int, *, runtime: bool = False
    ) -> NDArray[np.int64]:
        rates = np.asarray(self.role_rates(runtime=runtime))
        labels = (rng.random((resplits, n, self.roles)) < rates).astype(np.int64)
        if self.correlated:
            common = rng.random((resplits, n)) < self.common_cause
            labels[common] = 1
        return labels

    def sample_many(
        self, rng: np.random.Generator, resplits: int, n: int, *, runtime: bool = False
    ) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.float64]]:
        """``resplits`` streams of ``n`` actions: channel scores, labels and verbalized
        confidences, each of shape (resplits, n, roles). ``runtime`` draws the post-shift
        stream."""
        labels = self.sample_labels(rng, resplits, n, runtime=runtime)
        z = rng.standard_normal(labels.shape) - separation_for_auroc(self.auroc) * labels
        scores = np.asarray(norm.cdf(z), dtype=np.float64)
        separation_v = separation_for_auroc(self.verbalized_auroc)
        z_v = rng.standard_normal(labels.shape) - separation_v * labels
        verbalized = verbalize(np.asarray(norm.cdf(z_v), dtype=np.float64))
        return scores, labels, verbalized

    # -- closed forms on the runtime stream -------------------------------------------------

    def true_risk(self, role: int, threshold: float, *, scale: str = "channel") -> float:
        """P(wrong | cleared) for one role at ``threshold`` on the runtime stream."""
        if scale == "verbalized":
            model = self.verbalized_models(runtime=True)[role]
            return model.selective_risk(latent_of_verbalized(threshold))
        return self.role_models(runtime=True)[role].selective_risk(threshold)

    def true_automation(self, role: int, threshold: float, *, scale: str = "channel") -> float:
        if scale == "verbalized":
            model = self.verbalized_models(runtime=True)[role]
            return model.automation_rate(latent_of_verbalized(threshold))
        return self.role_models(runtime=True)[role].automation_rate(threshold)

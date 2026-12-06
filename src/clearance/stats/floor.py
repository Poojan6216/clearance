"""The certifiability floor and the feasibility frontier (BUILD_SPEC §7).

**Floor.** A certificate for role r is a rejection of H_λ: R(λ) > α at level L = δ_r / starts (one
fixed-sequence walk's share of the role's δ_r, see ``stats/ltt.py``). The most favourable data n
calls can produce is "everything cleared, nothing wrong": m = n, k = 0, with exact p-value
P(Bin(n, α) ≤ 0) = (1 − α)^n. It rejects iff (1 − α)^n ≤ L, i.e. iff

    α ≥ floor_alpha(n, δ_r, starts) = 1 − L^(1/n) = 1 − (δ_r / starts)^(1/n),

which is also the exact one-sided Clopper-Pearson upper bound on R after n clean observations.
No distribution-free certificate can state a smaller α with n calls, whatever the scorer, so a
role whose budget α_r is below its floor is UNCERTIFIABLE_N: not "probably fine", simply not yet
decidable. Inverting gives the smallest calibration set that could certify α at all:

    min_calibration_size(α, δ_r, starts) = ⌈ ln(δ_r / starts) / ln(1 − α) ⌉.

With one start this is the §7 floor 1 − δ^(1/n) exactly; with the default four starts the level
per walk is δ/4 and the floor is correspondingly higher. Both are derived in tests, never typed.

**Frontier.** Let μ be a role's base error rate and h the fraction of its calls a method holds
for a human. Among the cleared fraction 1 − h the selective risk must be ≤ α, so the errors
there number at most α(1 − h); every other error must sit among the held calls, at most h of
them. Hence μ ≤ α(1 − h) + h, i.e.

    h ≥ min_hold_fraction(μ, α) = (μ − α) / (1 − α)          (0 when μ ≤ α),

and no method with a valid α certificate automates more than max_automation_rate = (1 − μ) /
(1 − α) of the role's calls, a perfect scorer included. If that ceiling is below the team's
``min_useful_automation`` the role is UNCERTIFIABLE_RATE: the budget is unreachable at this
base rate, no matter how good the scorer. The derivation above is self-contained; the
simulation in ``bench/sim/floor_frontier.py`` checks it, and if they ever disagreed the formula
would be the thing to fix.

Rounding is conservative everywhere: sample sizes round up, and ``round_up`` rounds a floor or a
hold fraction *up* at display precision so a printed number never promises more than the exact one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal, localcontext

from clearance.errors import AssumptionViolationError
from clearance.stats.binomial import exact_pvalue
from clearance.stats.ltt import DEFAULT_STARTS

FLOOR_DIGITS = 40
"""Significant digits the floor is evaluated to before its one rounding to a float."""


def _check_level(alpha: float | None, delta: float, starts: int) -> float:
    if alpha is not None and not 0.0 < alpha < 1.0:
        raise AssumptionViolationError(f"alpha must be strictly between 0 and 1, got {alpha!r}")
    if not 0.0 < delta < 1.0:
        raise AssumptionViolationError(f"delta must be strictly between 0 and 1, got {delta!r}")
    if starts < 1:
        raise AssumptionViolationError(f"starts must be at least 1, got {starts!r}")
    return delta / starts


def floor_alpha(n: int, delta: float, starts: int = DEFAULT_STARTS) -> float:
    """1 − (δ/starts)^(1/n): the smallest α certifiable from n calls with zero errors.

    ``n = 0`` has floor 1.0: nothing can be said from nothing.

    Evaluated as −expm1(ln(L)/n) in decimal arithmetic, then rounded once to a float. The power
    is close to 1, so the subtraction lifts its last bit into the visible digits, and the
    platform's ``exp`` and ``log`` may differ in that bit: on a Linux runner a certificate's floor
    came out 0.002493330037518615 where macOS gave 0.002493330037518726, and the certificate's
    content hash with it. Decimal's ``ln`` and ``exp`` are correctly rounded in software, so the
    floor, and every certificate that records it, is the same on every machine.
    """
    level = _check_level(None, delta, starts)
    if n < 0:
        raise AssumptionViolationError(f"n must be non-negative, got {n!r}")
    if n == 0:
        return 1.0
    with localcontext() as ctx:
        ctx.prec = FLOOR_DIGITS
        exponent = Decimal(level).ln() / n
        return float(1 - exponent.exp())


def min_calibration_size(alpha: float, delta: float, starts: int = DEFAULT_STARTS) -> int:
    """The smallest n for which zero errors certify α: ⌈ln(δ/starts) / ln(1 − α)⌉, then checked.

    The closed form is rounded up and then nudged so that ``certifiable`` is exact at the
    boundary, which guards against the logarithms landing on the wrong side of an integer.
    """
    level = _check_level(alpha, delta, starts)
    n = max(1, math.ceil(math.log(level) / math.log(1.0 - alpha)))
    while n > 1 and certifiable(n - 1, alpha, delta, starts):
        n -= 1
    while not certifiable(n, alpha, delta, starts):
        n += 1
    return n


def certifiable(n: int, alpha: float, delta: float, starts: int = DEFAULT_STARTS) -> bool:
    """Can n clean calls reject R > α at level δ/starts? The exact test, not the closed form."""
    level = _check_level(alpha, delta, starts)
    if n <= 0:
        return False
    return exact_pvalue(0, n, alpha) <= level


def min_hold_fraction(base_rate: float, alpha: float) -> float:
    """(μ − α) / (1 − α), or 0 when the base rate is already within budget."""
    if not 0.0 <= base_rate <= 1.0:
        raise AssumptionViolationError(f"base rate must be in [0, 1], got {base_rate!r}")
    if not 0.0 < alpha < 1.0:
        raise AssumptionViolationError(f"alpha must be strictly between 0 and 1, got {alpha!r}")
    if base_rate <= alpha:
        return 0.0
    return (base_rate - alpha) / (1.0 - alpha)


def max_automation_rate(base_rate: float, alpha: float) -> float:
    """1 − min_hold_fraction: the ceiling on automation for any valid α certificate."""
    return 1.0 - min_hold_fraction(base_rate, alpha)


def round_up(value: float, digits: int) -> float:
    """Round *up* at ``digits`` decimals, so a displayed floor never understates the exact one."""
    if not math.isfinite(value):
        raise AssumptionViolationError(f"cannot round {value!r}")
    scale = 10.0**digits
    return math.ceil(value * scale - 1e-9) / scale


@dataclass(frozen=True, slots=True)
class Floor:
    """Everything a refusal message needs about one role's floor."""

    n: int
    alpha: float
    delta: float
    starts: int
    floor_alpha: float
    n_needed: int

    @property
    def level(self) -> float:
        return self.delta / self.starts

    @property
    def certifiable(self) -> bool:
        return self.n >= self.n_needed

    @property
    def more_needed(self) -> int:
        return max(0, self.n_needed - self.n)


def describe_floor(n: int, alpha: float, delta: float, starts: int = DEFAULT_STARTS) -> Floor:
    """The floor at n, and the n that would be needed, for one (α, δ, starts)."""
    return Floor(
        n=n,
        alpha=alpha,
        delta=delta,
        starts=starts,
        floor_alpha=floor_alpha(n, delta, starts),
        n_needed=min_calibration_size(alpha, delta, starts),
    )

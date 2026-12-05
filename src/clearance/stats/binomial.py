"""Exact binomial tails, the Clopper-Pearson bound, and the Hoeffding-Bentkus p-value.

Everything the certificate rests on is here, and all of it is finite-sample and exact or
provably conservative. No normal approximation, no bootstrap (Hard Rule 3). No model calls
(Hard Rule 1).

Notation, for one role at one candidate threshold: ``cleared`` = m arguments were at or above
the threshold, ``errors`` = k of them were wrong, ``alpha`` = the error budget being tested.
The null hypothesis is "the selective risk exceeds alpha"; a small p-value rejects it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from scipy.stats import beta, binom

from clearance.errors import AssumptionViolationError

type Tighter = Literal["exact", "hoeffding_bentkus"]


def _check_counts(errors: int, cleared: int) -> None:
    if isinstance(errors, bool) or isinstance(cleared, bool):
        raise AssumptionViolationError("errors and cleared must be integers, not booleans")
    if cleared < 0 or errors < 0:
        raise AssumptionViolationError(
            f"counts must be non-negative, got errors={errors} cleared={cleared}"
        )
    if errors > cleared:
        raise AssumptionViolationError(f"errors ({errors}) cannot exceed cleared ({cleared})")


def _check_unit_open(name: str, value: float) -> None:
    if not (isinstance(value, int | float) and not isinstance(value, bool)):
        raise AssumptionViolationError(f"{name} must be a number, got {value!r}")
    if math.isnan(value) or not 0.0 < value < 1.0:
        raise AssumptionViolationError(f"{name} must be strictly between 0 and 1, got {value!r}")


def binom_cdf(k: int, n: int, p: float) -> float:
    """P(Bin(n, p) ≤ k), exact."""
    if n == 0:
        return 1.0
    return float(binom.cdf(k, n, p))


def exact_pvalue(errors: int, cleared: int, alpha: float) -> float:
    """p = P(Bin(m, α) ≤ k): how surprising k or fewer errors would be if the risk were α.

    With m = 0 nothing was observed and p = 1 (never reject).
    """
    _check_counts(errors, cleared)
    _check_unit_open("alpha", alpha)
    return binom_cdf(errors, cleared, alpha)


def kl_bernoulli(a: float, b: float) -> float:
    """KL(Bernoulli(a) ‖ Bernoulli(b)), the function h₁ of the Learn-Then-Test paper."""
    if not 0.0 <= a <= 1.0 or not 0.0 < b < 1.0:
        raise AssumptionViolationError(
            f"kl_bernoulli needs a in [0,1] and b in (0,1), got {a}, {b}"
        )
    first = 0.0 if a == 0.0 else a * math.log(a / b)
    second = 0.0 if a == 1.0 else (1.0 - a) * math.log((1.0 - a) / (1.0 - b))
    return first + second


def hoeffding_pvalue(errors: int, cleared: int, alpha: float) -> float:
    """Hoeffding (Chernoff-KL) p-value: exp(−m · h₁(min(R̂, α), α)) with R̂ = k/m."""
    _check_counts(errors, cleared)
    _check_unit_open("alpha", alpha)
    if cleared == 0:
        return 1.0
    risk = errors / cleared
    if risk >= alpha:
        return 1.0
    return math.exp(-cleared * kl_bernoulli(risk, alpha))


def bentkus_pvalue(errors: int, cleared: int, alpha: float) -> float:
    """Bentkus p-value: e · P(Bin(m, α) ≤ ⌈m R̂⌉), which for 0/1 losses is e · exact."""
    _check_counts(errors, cleared)
    _check_unit_open("alpha", alpha)
    if cleared == 0:
        return 1.0
    return min(1.0, math.e * binom_cdf(errors, cleared, alpha))


def hoeffding_bentkus_pvalue(errors: int, cleared: int, alpha: float) -> float:
    """The Hoeffding-Bentkus p-value: the smaller of the two, each valid on its own."""
    return min(hoeffding_pvalue(errors, cleared, alpha), bentkus_pvalue(errors, cleared, alpha))


@dataclass(frozen=True, slots=True)
class PValues:
    """Both p-values for one (k, m, α), and which is tighter.

    For 0/1 losses the exact binomial is never looser than Hoeffding-Bentkus, so ``tighter`` is
    ``"exact"`` except at exact ties. It is reported anyway, because the spec asks for it and
    because it is a cheap sanity check that the bounds are ordered the way the theory says.
    """

    exact: float
    hoeffding_bentkus: float
    tighter: Tighter

    @property
    def tightest(self) -> float:
        return min(self.exact, self.hoeffding_bentkus)


def pvalues(errors: int, cleared: int, alpha: float) -> PValues:
    exact = exact_pvalue(errors, cleared, alpha)
    hb = hoeffding_bentkus_pvalue(errors, cleared, alpha)
    # At k = 0 the Hoeffding bound equals the exact tail analytically; floating point can put
    # either one a few ulps ahead, so a tie within 1e-12 is reported as exact.
    tighter: Tighter = "exact" if exact <= hb + 1e-12 else "hoeffding_bentkus"
    return PValues(exact=exact, hoeffding_bentkus=hb, tighter=tighter)


def clopper_pearson_upper(errors: int, cleared: int, delta: float) -> float:
    """Exact one-sided (1−δ) upper confidence bound on the error rate given k of m wrong.

    ``beta.ppf(1 − δ, k + 1, m − k)``; 1.0 when nothing was cleared or everything was wrong.
    With k = 0 this is 1 − δ^(1/m), the certifiability floor of Phase 1.4.
    """
    _check_counts(errors, cleared)
    _check_unit_open("delta", delta)
    if cleared == 0 or errors == cleared:
        return 1.0
    return float(beta.ppf(1.0 - delta, errors + 1, cleared - errors))


def certifies(errors: int, cleared: int, alpha: float, delta: float) -> bool:
    """True iff the exact test rejects "risk > α" at level δ: P(Bin(m, α) ≤ k) ≤ δ.

    Equivalent to ``clopper_pearson_upper(k, m, δ) ≤ α`` up to floating-point ties; the p-value
    form is used because it is the one the fixed-sequence test consumes.
    """
    return exact_pvalue(errors, cleared, alpha) <= delta

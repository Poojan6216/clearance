"""Phase 1.1: exact tails vs scipy and hand values; CP monotone; HB never tighter than exact."""

from __future__ import annotations

import itertools
import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.stats import binomtest

from clearance.errors import AssumptionViolationError
from clearance.stats.binomial import (
    bentkus_pvalue,
    certifies,
    clopper_pearson_upper,
    exact_pvalue,
    hoeffding_bentkus_pvalue,
    hoeffding_pvalue,
    kl_bernoulli,
    pvalues,
)

counts = st.integers(min_value=0, max_value=400).flatmap(
    lambda m: st.tuples(st.integers(min_value=0, max_value=m), st.just(m))
)
probs = st.floats(min_value=0.001, max_value=0.999)


# --- hand-computed values -------------------------------------------------------------


def test_exact_pvalue_hand_values() -> None:
    assert exact_pvalue(0, 10, 0.1) == pytest.approx(0.9**10)
    assert exact_pvalue(1, 5, 0.5) == pytest.approx(6 / 32)
    assert exact_pvalue(2, 2, 0.3) == 1.0
    assert exact_pvalue(0, 0, 0.3) == 1.0, "nothing cleared: never reject"
    assert exact_pvalue(0, 599, 0.005) == pytest.approx(0.995**599)
    # Zero-error certifiability boundary for alpha = 0.005, delta = 0.05: the smallest m with
    # 0.995**m <= 0.05 is 598 (ln 0.05 / ln 0.995 = 597.6). BUILD_SPEC's illustrative "599"
    # is off by one; the Demo 3 text is regenerated from this arithmetic in Phase 1.5.
    assert exact_pvalue(0, 598, 0.005) <= 0.05 < exact_pvalue(0, 597, 0.005)


def test_clopper_pearson_hand_values() -> None:
    # k = 0: the closed form 1 - delta^(1/m)
    assert clopper_pearson_upper(0, 59, 0.05) == pytest.approx(1 - 0.05 ** (1 / 59))
    assert clopper_pearson_upper(0, 23, 0.05) == pytest.approx(0.1221, abs=5e-4)
    assert clopper_pearson_upper(0, 599, 0.05) == pytest.approx(0.004988, abs=5e-6)
    # degenerate cases
    assert clopper_pearson_upper(0, 0, 0.05) == 1.0
    assert clopper_pearson_upper(7, 7, 0.05) == 1.0
    # textbook: 3 of 20 wrong, 95% one-sided upper bound
    assert clopper_pearson_upper(3, 20, 0.05) == pytest.approx(0.3437, abs=5e-4)


def test_kl_bernoulli() -> None:
    assert kl_bernoulli(0.1, 0.1) == 0.0
    assert kl_bernoulli(0.0, 0.2) == pytest.approx(-math.log(0.8))
    assert kl_bernoulli(1.0, 0.2) == pytest.approx(-math.log(0.2))
    assert kl_bernoulli(0.05, 0.2) > 0.0


def test_hoeffding_equals_exact_at_zero_errors_and_is_one_at_or_above_alpha() -> None:
    assert hoeffding_pvalue(0, 50, 0.02) == pytest.approx(exact_pvalue(0, 50, 0.02))
    assert hoeffding_pvalue(10, 50, 0.2) == 1.0
    assert hoeffding_pvalue(11, 50, 0.2) == 1.0
    assert hoeffding_pvalue(0, 0, 0.2) == 1.0


def test_bentkus_is_e_times_exact_capped_at_one() -> None:
    assert bentkus_pvalue(1, 100, 0.05) == pytest.approx(math.e * exact_pvalue(1, 100, 0.05))
    assert bentkus_pvalue(50, 100, 0.05) == 1.0


# --- against scipy ----------------------------------------------------------------------


@settings(max_examples=300, deadline=None)
@given(counts, probs)
def test_exact_pvalue_matches_scipy_binomtest(km: tuple[int, int], alpha: float) -> None:
    k, m = km
    if m == 0:
        assert exact_pvalue(k, m, alpha) == 1.0
        return
    expected = binomtest(k, m, alpha, alternative="less").pvalue
    assert exact_pvalue(k, m, alpha) == pytest.approx(expected, rel=1e-9, abs=1e-12)


# --- properties -------------------------------------------------------------------------


@settings(max_examples=300, deadline=None)
@given(counts, probs)
def test_hoeffding_bentkus_is_never_tighter_than_exact(km: tuple[int, int], alpha: float) -> None:
    """HB must be a valid (conservative) p-value: never below the exact binomial tail."""
    k, m = km
    exact = exact_pvalue(k, m, alpha)
    hb = hoeffding_bentkus_pvalue(k, m, alpha)
    assert hb >= exact - 1e-12, f"HB {hb} tighter than exact {exact} at k={k} m={m} alpha={alpha}"
    assert hoeffding_pvalue(k, m, alpha) >= exact - 1e-12
    assert bentkus_pvalue(k, m, alpha) >= exact - 1e-12
    assert pvalues(k, m, alpha).tighter == "exact"
    assert pvalues(k, m, alpha).tightest == pytest.approx(exact)


@settings(max_examples=300, deadline=None)
@given(st.integers(min_value=1, max_value=400), probs)
def test_cp_upper_is_monotone_in_k(m: int, delta: float) -> None:
    bounds = [clopper_pearson_upper(k, m, delta) for k in range(m + 1)]
    assert all(a <= b + 1e-12 for a, b in itertools.pairwise(bounds))
    assert bounds[-1] == 1.0


@settings(max_examples=300, deadline=None)
@given(counts, st.lists(probs, min_size=2, max_size=6))
def test_cp_upper_is_monotone_in_delta(km: tuple[int, int], deltas: list[float]) -> None:
    """A larger δ (less confidence) gives a smaller or equal upper bound."""
    k, m = km
    ordered = sorted(deltas)
    bounds = [clopper_pearson_upper(k, m, d) for d in ordered]
    assert all(a >= b - 1e-12 for a, b in itertools.pairwise(bounds))


@settings(max_examples=300, deadline=None)
@given(counts, probs, probs)
def test_pvalue_test_and_cp_bound_agree(km: tuple[int, int], alpha: float, delta: float) -> None:
    """Rejecting "risk > α" at level δ is the same as the (1−δ) CP upper bound being ≤ α."""
    k, m = km
    upper = clopper_pearson_upper(k, m, delta)
    if abs(upper - alpha) < 1e-9:
        return  # a floating-point tie; both answers are defensible
    assert certifies(k, m, alpha, delta) == (upper <= alpha)


@settings(max_examples=200, deadline=None)
@given(st.integers(min_value=1, max_value=300), probs)
def test_exact_pvalue_is_monotone_in_k_and_alpha(m: int, alpha: float) -> None:
    by_k = [exact_pvalue(k, m, alpha) for k in range(m + 1)]
    assert all(a <= b + 1e-12 for a, b in itertools.pairwise(by_k))
    k = m // 3
    assert exact_pvalue(k, m, min(0.999, alpha + 0.0005)) <= exact_pvalue(k, m, alpha) + 1e-12


# --- validation ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "call",
    [
        lambda: exact_pvalue(3, 2, 0.1),
        lambda: exact_pvalue(-1, 2, 0.1),
        lambda: exact_pvalue(0, 2, 0.0),
        lambda: exact_pvalue(0, 2, 1.0),
        lambda: exact_pvalue(0, 2, float("nan")),
        lambda: clopper_pearson_upper(0, 2, 0.0),
        lambda: clopper_pearson_upper(0, 2, 1.5),
        lambda: hoeffding_pvalue(True, 2, 0.1),
        lambda: kl_bernoulli(0.5, 0.0),
    ],
)
def test_invalid_inputs_raise(call: object) -> None:
    assert callable(call)
    with pytest.raises(AssumptionViolationError):
        call()

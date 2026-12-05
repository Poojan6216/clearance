"""Phase 1.4: the certifiability floor and the feasibility frontier, derived and simulated."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from bench.sim import floor_frontier
from bench.sim.generate import BinormalModel
from hypothesis import given, settings
from hypothesis import strategies as st

from clearance.errors import AssumptionViolationError
from clearance.stats.binomial import clopper_pearson_upper
from clearance.stats.floor import (
    certifiable,
    describe_floor,
    floor_alpha,
    max_automation_rate,
    min_calibration_size,
    min_hold_fraction,
    round_up,
)
from clearance.stats.ltt import DEFAULT_STARTS, GRID

# --- the floor ---------------------------------------------------------------------------


def test_floor_is_the_clopper_pearson_bound_after_n_clean_calls() -> None:
    for n in (1, 5, 23, 59, 598, 2000):
        for delta in (0.01, 0.05, 0.1):
            for starts in (1, 4):
                assert floor_alpha(n, delta, starts) == pytest.approx(
                    clopper_pearson_upper(0, n, delta / starts), rel=1e-12
                )
    assert floor_alpha(0, 0.05) == 1.0


def test_demo3_arithmetic_is_derived() -> None:
    # §2 Demo 3: 23 labeled runs at δ = 0.05.
    one_start = floor_alpha(23, 0.05, 1)
    assert one_start == pytest.approx(1 - 0.05 ** (1 / 23))
    assert round(one_start, 3) == 0.122  # the figure in the spec's prose
    assert round_up(one_start, 3) == 0.123  # what Clearance prints: rounded up, never down
    assert min_calibration_size(0.005, 0.05, 1) == 598  # the spec's "599" is off by one
    assert certifiable(598, 0.005, 0.05, 1)
    assert not certifiable(597, 0.005, 0.05, 1)
    # The same question at the default four starts (level δ/4 per walk).
    default = floor_alpha(23, 0.05, DEFAULT_STARTS)
    assert default == pytest.approx(1 - (0.05 / 4) ** (1 / 23))
    assert default > one_start
    n4 = min_calibration_size(0.005, 0.05, DEFAULT_STARTS)
    assert n4 == math.ceil(math.log(0.05 / 4) / math.log(0.995)) == 875
    assert certifiable(n4, 0.005, 0.05)
    assert not certifiable(n4 - 1, 0.005, 0.05)
    described = describe_floor(23, 0.005, 0.05, 1)
    assert described.n_needed == 598
    assert described.more_needed == 575
    assert not described.certifiable
    assert describe_floor(598, 0.005, 0.05, 1).certifiable


@given(
    n=st.integers(min_value=1, max_value=5000),
    delta=st.floats(min_value=0.001, max_value=0.5),
    starts=st.integers(min_value=1, max_value=101),
)
@settings(max_examples=300, deadline=None)
def test_floor_monotone_and_consistent_with_the_exact_test(
    n: int, delta: float, starts: int
) -> None:
    f = floor_alpha(n, delta, starts)
    assert 0.0 < f < 1.0
    assert floor_alpha(n + 1, delta, starts) <= f, "more calls, lower floor"
    if starts < 101:
        assert floor_alpha(n, delta, starts + 1) >= f, "more starts, higher floor"
    assert floor_alpha(n, min(0.5, delta * 1.5), starts) <= f, "looser δ, lower floor"
    # Any α above the floor is certifiable from n clean calls; below it never is. (At exact
    # equality the two sides agree analytically and differ by floating-point ulps.)
    above = f + 1e-6 * (1.0 - f)
    below = f * 0.999
    assert certifiable(n, above, delta, starts)
    assert not certifiable(n, below, delta, starts)


@given(
    alpha=st.floats(min_value=0.001, max_value=0.5),
    delta=st.floats(min_value=0.001, max_value=0.5),
    starts=st.integers(min_value=1, max_value=20),
)
@settings(max_examples=300, deadline=None)
def test_min_calibration_size_is_the_exact_boundary(
    alpha: float, delta: float, starts: int
) -> None:
    n = min_calibration_size(alpha, delta, starts)
    assert n >= 1
    assert certifiable(n, alpha, delta, starts)
    assert not certifiable(n - 1, alpha, delta, starts)
    # monotone: tighter α, tighter δ, more starts → more calls
    assert min_calibration_size(alpha / 2, delta, starts) >= n
    assert min_calibration_size(alpha, delta / 2, starts) >= n
    assert min_calibration_size(alpha, delta, starts + 1) >= n


def test_floor_input_validation() -> None:
    with pytest.raises(AssumptionViolationError):
        floor_alpha(-1, 0.05)
    with pytest.raises(AssumptionViolationError):
        floor_alpha(10, 0.0)
    with pytest.raises(AssumptionViolationError):
        floor_alpha(10, 0.05, 0)
    with pytest.raises(AssumptionViolationError):
        min_calibration_size(1.0, 0.05)
    with pytest.raises(AssumptionViolationError):
        round_up(math.inf, 3)
    assert not certifiable(0, 0.05, 0.05)


def test_round_up_is_conservative() -> None:
    assert round_up(0.12206, 3) == 0.123
    assert round_up(0.122, 3) == 0.122
    assert round_up(0.1, 3) == 0.1
    assert round_up(0.0, 3) == 0.0
    assert round_up(0.18367, 2) == 0.19


# --- the frontier --------------------------------------------------------------------------


def test_frontier_formula_hand_values() -> None:
    assert min_hold_fraction(0.2, 0.02) == pytest.approx(0.18 / 0.98)
    assert max_automation_rate(0.2, 0.02) == pytest.approx(0.8 / 0.98)
    assert min_hold_fraction(0.01, 0.02) == 0.0
    assert max_automation_rate(0.02, 0.02) == 1.0
    assert min_hold_fraction(1.0, 0.5) == 1.0
    with pytest.raises(AssumptionViolationError):
        min_hold_fraction(1.5, 0.02)
    with pytest.raises(AssumptionViolationError):
        min_hold_fraction(0.2, 0.0)


@given(
    base_rate=st.floats(min_value=0.0, max_value=1.0),
    alpha=st.floats(min_value=0.001, max_value=0.999),
)
@settings(max_examples=300, deadline=None)
def test_frontier_is_implied_by_any_valid_selective_risk(base_rate: float, alpha: float) -> None:
    """If a method clears fraction c with selective risk ≤ α, then c ≤ (1 − μ)/(1 − α)."""
    ceiling = max_automation_rate(base_rate, alpha)
    assert 0.0 <= ceiling <= 1.0
    # The most permissive clearing with risk exactly α: clear every correct call and as many
    # wrong ones as the budget allows. Its automation is the ceiling (capped at 1).
    correct = 1.0 - base_rate
    wrong_allowed = alpha * correct / (1.0 - alpha)  # risk = w / (correct + w) = α
    c = min(1.0, correct + min(wrong_allowed, base_rate))
    assert c <= ceiling + 1e-12
    if base_rate > alpha:
        assert c == pytest.approx(ceiling)


def test_frontier_holds_on_every_population_curve() -> None:
    mu, alpha = 0.2, 0.02
    ceiling = max_automation_rate(mu, alpha)
    for auroc in (0.55, 0.7, 0.9, 0.99, 0.999):
        model = BinormalModel(mu, auroc)
        for g in GRID:
            if model.selective_risk(g) <= alpha:
                assert model.automation_rate(g) <= ceiling + 1e-12, (auroc, g)
    # The perfect scorer reaches 1 − μ, which sits below the ceiling by exactly the wrong calls
    # a valid certificate could still afford to clear.
    assert 1 - mu <= ceiling


# --- verify: simulations on a reduced set of cells -----------------------------------------


def test_floor_simulation_reduced() -> None:
    cells = [
        floor_frontier.FloorCell(0.02, 0.05, 1, "perfect_discrete"),
        floor_frontier.FloorCell(0.02, 0.05, DEFAULT_STARTS, "perfect_continuous"),
        floor_frontier.FloorCell(0.005, 0.1, DEFAULT_STARTS, "perfect_discrete"),
        floor_frontier.FloorCell(0.05, 0.01, 1, "perfect_continuous"),
    ]
    for cell in cells:
        r = floor_frontier.run_floor_cell(cell, 2000)
        assert r.passed, r
        assert r.certified_below_n_min == 0
        if r.can_start:
            assert r.certified_at_n_min >= (1 - cell.delta) * 2000
        else:
            assert r.certified_at_n_min == 0, "one start cannot certify a continuous score"
        assert r.floor_at_n_min <= cell.alpha < r.floor_at_n_min_minus_one


def test_frontier_simulation_reduced() -> None:
    cells = [
        floor_frontier.FrontierCell("binormal_auroc=0.95", 1000),
        floor_frontier.FrontierCell("perfect_continuous", 1000),
    ]
    for cell in cells:
        r = floor_frontier.run_frontier_cell(cell, 2000, family_size=len(cells))
        assert r.passed, r
        assert r.population_curve_consistent
        assert r.exceedances_without_violation == 0
        assert r.certified > 0
        assert r.max_certified_automation <= r.ceiling + 1e-9 or r.violations > 0


def test_committed_floor_frontier_results_match_the_code(repo_root: Path) -> None:
    study = json.loads((repo_root / "bench/results/floor-frontier.json").read_text())
    assert study["study"] == "floor-frontier"
    assert study["resplits"] == floor_frontier.RESPLITS == 2000
    assert study["default_starts"] == DEFAULT_STARTS
    floor = study["floor"]
    assert (
        floor["summary"]["cells_passed"]
        == floor["summary"]["cells"]
        == len(floor_frontier.floor_cells())
    )
    assert floor["summary"]["max_certified_below_floor"] == 0
    assert floor["summary"]["continuous_scorer_one_start_certified_at_floor"] == 0
    assert floor["demo3"]["n_needed_alpha_0.005_one_start"] == 598
    assert floor["demo3"]["floor_one_start"] == pytest.approx(floor_alpha(23, 0.05, 1))
    frontier = study["frontier"]
    assert (
        frontier["summary"]["cells_passed"]
        == frontier["summary"]["cells"]
        == len(floor_frontier.frontier_cells())
    )
    assert frontier["summary"]["exceedances_without_violation"] == 0
    assert frontier["summary"]["all_population_curves_consistent"] is True
    assert frontier["max_automation_rate"] == pytest.approx(0.8 / 0.98)
    assert np.isclose(frontier["min_hold_fraction"], 0.18 / 0.98)

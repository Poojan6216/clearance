"""Phase 1.3: δ allocation, per-role calibration, and the union-bound guarantee in resplits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from bench.sim import mondrian_resplit
from bench.sim.generate import BinormalModel, seed_from

from clearance.config import DeltaAllocation, RiskDefinition, RoleBudget
from clearance.errors import AssumptionViolationError
from clearance.model.calls import ArgumentRole
from clearance.roles.taxonomy import DEFAULT_ALPHA
from clearance.stats.ltt import DEFAULT_STARTS, learn_then_test
from clearance.stats.mondrian import action_alpha_bound, allocate_delta, calibrate_roles

ROLES = tuple(ArgumentRole)


def budgets(weights: dict[ArgumentRole, float] | None = None) -> dict[ArgumentRole, RoleBudget]:
    weights = weights or {}
    return {
        role: RoleBudget(alpha=DEFAULT_ALPHA[role], weight=weights.get(role, 1.0)) for role in ROLES
    }


# --- allocation -------------------------------------------------------------------------


def test_equal_allocation_splits_delta_over_roles_present() -> None:
    shares = allocate_delta(0.06, ROLES)
    assert set(shares) == set(ROLES)
    assert all(s == pytest.approx(0.01) for s in shares.values())
    assert sum(shares.values()) == pytest.approx(0.06)
    three = allocate_delta(0.06, ROLES[:3])
    assert all(s == pytest.approx(0.02) for s in three.values())


def test_weighted_allocation_is_proportional_and_sums_to_delta() -> None:
    weights = {ArgumentRole.TARGET: 1.0, ArgumentRole.CONTENT: 3.0}
    shares = allocate_delta(
        0.08,
        (ArgumentRole.TARGET, ArgumentRole.CONTENT),
        allocation=DeltaAllocation.WEIGHTED,
        weights=weights,
    )
    assert shares[ArgumentRole.TARGET] == pytest.approx(0.02)
    assert shares[ArgumentRole.CONTENT] == pytest.approx(0.06)
    assert sum(shares.values()) == pytest.approx(0.08)


def test_allocation_rejects_bad_inputs() -> None:
    with pytest.raises(AssumptionViolationError):
        allocate_delta(0.0, ROLES)
    with pytest.raises(AssumptionViolationError):
        allocate_delta(0.05, ())
    with pytest.raises(AssumptionViolationError):
        allocate_delta(0.05, (ArgumentRole.TARGET, ArgumentRole.TARGET))
    with pytest.raises(AssumptionViolationError):
        allocate_delta(0.05, ROLES, allocation=DeltaAllocation.WEIGHTED)
    with pytest.raises(AssumptionViolationError):
        allocate_delta(
            0.05, ROLES, allocation=DeltaAllocation.WEIGHTED, weights={ArgumentRole.TARGET: 1.0}
        )
    with pytest.raises(AssumptionViolationError):
        allocate_delta(
            0.05,
            ROLES,
            allocation=DeltaAllocation.WEIGHTED,
            weights=dict.fromkeys(ROLES, 1.0) | {ArgumentRole.CONTENT: 0.0},
        )


def test_action_alpha_bound_is_the_union_bound_capped_at_one() -> None:
    b = budgets()
    assert action_alpha_bound(b, ROLES) == pytest.approx(sum(DEFAULT_ALPHA.values()))
    assert action_alpha_bound(b, (ArgumentRole.TARGET,)) == pytest.approx(0.01)
    loose = {role: RoleBudget(alpha=0.4) for role in ROLES}
    assert action_alpha_bound(loose, ROLES) == 1.0


# --- per-role calibration ---------------------------------------------------------------


def test_calibrate_roles_runs_ltt_per_role_at_its_share() -> None:
    rng = np.random.default_rng(seed_from("test|mondrian-calibrate"))
    data = {
        ArgumentRole.TARGET: BinormalModel(0.03, 0.9).sample(rng, 1500),
        ArgumentRole.SELECTOR: BinormalModel(0.05, 0.85).sample(rng, 1500),
        ArgumentRole.CONTENT: BinormalModel(0.10, 0.8).sample(rng, 1500),
    }
    result = calibrate_roles(data, budgets(), 0.06)
    assert result.roles_present == (
        ArgumentRole.TARGET,
        ArgumentRole.SELECTOR,
        ArgumentRole.CONTENT,
    )
    assert result.delta_allocated == pytest.approx(0.06)
    assert result.action_alpha_bound == pytest.approx(0.01 + 0.02 + 0.05)
    for role, cert in result.roles.items():
        assert cert.delta == pytest.approx(0.02)
        assert cert.alpha == DEFAULT_ALPHA[role]
        direct = learn_then_test(*data[role], DEFAULT_ALPHA[role], 0.02, starts=DEFAULT_STARTS)
        assert cert.threshold == direct.threshold
        assert cert.n == 1500
    assert set(result.certified_roles) | set(result.uncertified_roles) == set(result.roles_present)
    with pytest.raises(AssumptionViolationError):
        result.threshold(ArgumentRole.CREDENTIAL)


def test_calibrate_roles_weighted_uses_config_weights() -> None:
    rng = np.random.default_rng(seed_from("test|mondrian-weighted"))
    data = {
        ArgumentRole.CREDENTIAL: BinormalModel(0.01, 0.95).sample(rng, 800),
        ArgumentRole.CONTENT: BinormalModel(0.10, 0.8).sample(rng, 800),
    }
    b = budgets({ArgumentRole.CREDENTIAL: 1.0, ArgumentRole.CONTENT: 4.0})
    result = calibrate_roles(
        data, b, 0.05, allocation=DeltaAllocation.WEIGHTED, risk=RiskDefinition.MARGINAL
    )
    assert result.roles[ArgumentRole.CREDENTIAL].delta == pytest.approx(0.01)
    assert result.roles[ArgumentRole.CONTENT].delta == pytest.approx(0.04)
    assert result.roles[ArgumentRole.CONTENT].result.risk is RiskDefinition.MARGINAL
    assert result.allocation is DeltaAllocation.WEIGHTED


def test_calibrate_roles_rejects_empty_or_unbudgeted_roles() -> None:
    with pytest.raises(AssumptionViolationError):
        calibrate_roles({ArgumentRole.TARGET: ([], [])}, budgets(), 0.05)
    partial = {ArgumentRole.TARGET: RoleBudget(alpha=0.01)}
    with pytest.raises(AssumptionViolationError):
        calibrate_roles({ArgumentRole.CONTENT: ([0.5], [0])}, partial, 0.05)


# --- verify: six roles, one δ, global violation rate ≤ δ ---------------------------------


def test_global_violation_rate_within_delta_in_resplits() -> None:
    chosen = [c for c in mondrian_resplit.cells() if c.delta == 0.05]
    assert len(chosen) == 6
    results = [mondrian_resplit.run_cell(c, 2000, family_size=len(chosen)) for c in chosen]
    for r in results:
        assert r.passed, (r.cell.tag, r.global_violations, r.max_violations_allowed)
        assert r.delta_allocated == pytest.approx(r.cell.delta)
        # the union bound: the global rate is below the sum of role rates, which is below δ + MC
        assert r.global_violation_rate <= r.sum_of_role_violation_rates + 1e-12
    assert any(r.all_roles_certified_fraction > 0.0 for r in results)


def test_committed_mondrian_results_match_the_code(repo_root: Path) -> None:
    study = json.loads((repo_root / "bench/results/mondrian-resplit.json").read_text())
    assert study["study"] == "mondrian-resplit"
    assert study["resplits"] == mondrian_resplit.RESPLITS == 2000
    assert study["default_starts"] == DEFAULT_STARTS
    assert len(study["cells"]) == len(mondrian_resplit.cells())
    assert study["summary"]["cells_passed"] == study["summary"]["cells"]
    assert study["summary"]["max_global_violation_rate_minus_delta"] <= 0.0
    for cell in study["cells"]:
        assert cell["passed"]
        assert cell["delta_allocated"] == pytest.approx(cell["cell"]["delta"])

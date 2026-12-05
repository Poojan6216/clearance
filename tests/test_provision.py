"""Phase 1.5: the provisioning calculator — floor, frontier and expected n, with Demo 3 derived."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pytest
from bench.sim import provision_check

from clearance.errors import AssumptionViolationError
from clearance.stats.ltt import DEFAULT_STARTS, learn_then_test_batch
from clearance.stats.provision import (
    AssumedSource,
    EmpiricalSource,
    candidate_sizes,
    provision,
    success_lower_bound,
)
from clearance.stats.synthetic import BinormalModel, seed_from

# --- floor mode: exact and unconditional --------------------------------------------------


def test_demo3_text_is_derived_from_the_arithmetic() -> None:
    answer = provision(0.005, 0.05, starts=1, n_now=23)
    assert answer.n_floor == 598
    assert answer.more_needed_floor == 575
    assert answer.floor_alpha_now == pytest.approx(1 - 0.05 ** (1 / 23))
    text = "\n".join(answer.summary_lines())
    assert "with 23 samples is 0.123" in text  # 0.1221 rounded up, never down
    assert "minimum 598 labeled runs with zero observed errors; 575 more needed" in text
    assert "Your budget for this role is 0.005" in text
    # the default four starts answer the same question at level δ/4
    default = provision(0.005, 0.05, n_now=23)
    assert default.starts == DEFAULT_STARTS
    assert default.n_floor == 875
    assert default.more_needed_floor == 852
    assert default.floor_alpha_now > answer.floor_alpha_now
    assert default.source is None
    assert default.n_expected is None


def test_floor_monotonicity() -> None:
    base = provision(0.02, 0.05).n_floor
    assert provision(0.01, 0.05).n_floor > base, "tighter α needs more"
    assert provision(0.02, 0.01).n_floor > base, "tighter δ needs more"
    assert provision(0.02, 0.05, starts=1).n_floor < base, "one start is the literal §7 floor"
    assert provision(0.02, 0.05, n_now=10_000).more_needed_floor == 0


def test_frontier_is_reported_and_blocks_hopeless_budgets() -> None:
    ok = provision(0.02, 0.05, base_rate=0.05, min_useful_automation=0.5)
    assert ok.max_automation == pytest.approx(0.95 / 0.98)
    assert ok.rate_feasible is True
    hopeless = provision(
        0.02,
        0.05,
        base_rate=0.5,
        min_useful_automation=0.6,
        source=AssumedSource(BinormalModel(0.5, 0.9)),
    )
    assert hopeless.rate_feasible is False
    assert hopeless.n_expected is None, "no search when the rate makes the budget unreachable"
    assert any("UNCERTIFIABLE_RATE" in line for line in hopeless.summary_lines())
    assert "Floor: minimum" in hopeless.summary_lines()[1], "the floor is always reported"


# --- expected mode -----------------------------------------------------------------------


def test_candidate_sizes_start_at_the_floor_and_grow_geometrically() -> None:
    sizes = candidate_sizes(100, 10)
    assert sizes[0] == 100
    assert sizes[-1] <= 1000
    assert all(b > a for a, b in itertools.pairwise(sizes))
    assert candidate_sizes(1, 3) == [1, 2, 3]


def test_success_lower_bound() -> None:
    assert success_lower_bound(0, 300, 0.95) == 0.0
    assert success_lower_bound(300, 300, 0.95) == pytest.approx(0.05 ** (1 / 300))
    assert 0.85 < success_lower_bound(280, 300, 0.95) < 280 / 300


def test_expected_mode_monotonicity_on_an_assumed_source() -> None:
    def n_for(alpha: float, delta: float, mu: float, auroc: float = 0.9) -> int:
        answer = provision(
            alpha, delta, base_rate=mu, source=AssumedSource(BinormalModel(mu, auroc))
        )
        assert answer.n_expected is not None, answer.unreachable_reason
        assert answer.n_expected >= answer.n_floor
        return answer.n_expected

    base = n_for(0.05, 0.05, 0.05)
    assert n_for(0.02, 0.05, 0.05) > base, "tighter α needs more"
    assert n_for(0.05, 0.01, 0.05) > base, "tighter δ needs more"
    assert n_for(0.05, 0.05, 0.15) > base, "higher base rate needs more"
    assert n_for(0.05, 0.05, 0.05, auroc=0.98) <= base, "a better scorer never needs more"


def test_at_the_recommended_n_fresh_data_certifies_at_the_target_rate() -> None:
    mu, auroc, alpha, delta = 0.05, 0.9, 0.02, 0.05
    model = BinormalModel(mu, auroc)
    answer = provision(alpha, delta, base_rate=mu, source=AssumedSource(model), seed="test")
    assert answer.n_expected is not None
    assert answer.success_lower_bound_at_n is not None
    assert answer.success_lower_bound_at_n >= answer.target_success
    assert answer.expected_automation is not None
    assert 0.0 < answer.expected_automation <= model.automation_rate(0.0)
    rng = np.random.default_rng(seed_from("test|fresh-provision"))
    scores, labels = model.sample_many(rng, 2000, answer.n_expected)
    fresh = (learn_then_test_batch(scores, labels, alpha, delta) >= 0).mean()
    assert fresh >= answer.target_success - 0.02, fresh
    assert "binormal scorer with assumed base error rate 0.05 and AUROC 0.9" in str(answer.source)


def test_unreachable_budget_is_named_not_guessed() -> None:
    weak = AssumedSource(BinormalModel(0.2, 0.6))
    answer = provision(0.005, 0.05, base_rate=0.2, source=weak, max_multiple=5, resamples=50)
    assert answer.n_expected is None
    assert answer.unreachable_reason is not None
    assert "not reached" in answer.unreachable_reason
    assert answer.searched_up_to == 5 * answer.n_floor or answer.searched_up_to is not None
    assert "Floor: minimum" in answer.summary_lines()[1]


def test_empirical_source_bootstraps_the_observed_pairs() -> None:
    rng = np.random.default_rng(seed_from("test|empirical-source"))
    scores, labels = BinormalModel(0.05, 0.9).sample(rng, 400)
    source = EmpiricalSource(scores, labels)
    assert source.base_rate == pytest.approx(labels.mean())
    assert "nonparametric bootstrap of the 400 observed" in source.description
    s, y = source.sample_many(rng, 7, 50)
    assert s.shape == y.shape == (7, 50)
    assert set(np.unique(s)) <= set(scores.tolist())
    grid_auto = source.automation_on_grid([1.0, 0.5, 0.0])
    assert grid_auto[2] == 1.0
    assert grid_auto[0] <= grid_auto[1] <= 1.0
    answer = provision(0.05, 0.05, source=source, resamples=100)
    assert answer.base_rate == pytest.approx(labels.mean())
    assert answer.n_expected is None or answer.n_expected >= answer.n_floor
    clean = EmpiricalSource(np.full(23, 0.97), np.zeros(23, dtype=np.int64))
    assert "optimistic" in clean.description
    with pytest.raises(AssumptionViolationError):
        EmpiricalSource(np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int64))
    with pytest.raises(AssumptionViolationError):
        EmpiricalSource(np.asarray([1.5], dtype=np.float64), np.asarray([0], dtype=np.int64))


def test_input_validation() -> None:
    with pytest.raises(AssumptionViolationError):
        provision(0.02, 0.05, n_now=-1)
    with pytest.raises(AssumptionViolationError):
        provision(0.02, 0.05, target_success=1.0)
    with pytest.raises(AssumptionViolationError):
        provision(0.02, 0.05, resamples=0)


def test_committed_provision_check_matches_the_code(repo_root: Path) -> None:
    study = json.loads((repo_root / "bench/results/provision-check.json").read_text())
    assert study["study"] == "provision-check"
    assert study["resplits"] == provision_check.RESPLITS == 2000
    assert study["default_starts"] == DEFAULT_STARTS
    assert study["summary"]["scenarios"] == len(provision_check.scenarios())
    assert study["summary"]["passed"] == study["summary"]["scenarios"]
    assert study["summary"]["reachable"] >= 1
    assert study["summary"]["min_fresh_success_rate"] >= study["target_success"] - 0.03
    for row in study["scenarios"]:
        assert row["provision"]["floor"]["n_floor"] >= 1
        if row["fresh"] is not None:
            assert row["fresh"]["n"] >= row["provision"]["floor"]["n_floor"]

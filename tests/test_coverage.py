"""Phase 3.7: role coverage says which roles can be certified, and a missing role is refused."""

from __future__ import annotations

import json

import numpy as np
import pytest

from clearance.config import DeltaAllocation, RoleBudget
from clearance.errors import AssumptionViolationError
from clearance.gate.engine import decide
from clearance.model.calls import Argument, ArgumentRole, ScoredArgument, ScoredCall, ToolCall
from clearance.model.certificate import UnknownRoleError, build_certificate
from clearance.roles.coverage import CoverageStatus, coverage, pairs_from_traces
from clearance.stats.floor import floor_alpha, min_calibration_size
from clearance.stats.mondrian import calibrate_roles
from clearance.stats.synthetic import BinormalModel
from tests.fixtures.configs import base_config

WINDOW = ("2026-12-01T00:00:00Z", "2026-12-02T00:00:00Z")


def scored_call(call_id: str, **roles: ArgumentRole) -> ScoredCall:
    arguments = tuple(
        ScoredArgument(Argument.from_value(name, role, f"v-{name}"), {"schema": 1.0}, 0.9)
        for name, role in roles.items()
    )
    return ScoredCall(call_id, "submit_prior_auth", "a" * 64, arguments, "b" * 64)


def test_report_covers_every_role_and_names_the_missing_ones() -> None:
    config = base_config()
    rng = np.random.default_rng(37)
    target = BinormalModel(0.02, 0.97).sample(rng, 3000)
    content = (rng.random(30), np.zeros(30, dtype=np.int64))
    report = coverage(
        {ArgumentRole.TARGET: target, ArgumentRole.CONTENT: content},
        config.roles.as_mapping(),
        config.delta,
    )
    assert set(report.roles) == set(ArgumentRole)
    assert report.with_data == (ArgumentRole.TARGET, ArgumentRole.CONTENT)
    assert set(report.missing) == {
        ArgumentRole.CREDENTIAL,
        ArgumentRole.COMMAND,
        ArgumentRole.SELECTOR,
        ArgumentRole.CONTROL,
    }
    assert report.covered == (ArgumentRole.TARGET,)
    assert report.below_floor == (ArgumentRole.CONTENT,)

    share = config.delta / 2  # equal allocation over the two roles with data
    content_cov = report.roles[ArgumentRole.CONTENT]
    assert content_cov.status is CoverageStatus.BELOW_FLOOR
    assert content_cov.n == 30
    assert content_cov.n_wrong == 0
    assert content_cov.delta_share == share
    assert content_cov.n_needed == min_calibration_size(0.05, share, report.starts)
    assert content_cov.more_needed == content_cov.n_needed - 30
    assert content_cov.floor is not None
    assert content_cov.floor.floor_alpha == floor_alpha(30, share, report.starts)
    assert f"{content_cov.more_needed} more" in content_cov.describe()

    cred = report.roles[ArgumentRole.CREDENTIAL]
    assert cred.status is CoverageStatus.NO_DATA
    assert cred.floor is None
    assert cred.delta_share == pytest.approx(config.delta / 3)  # the share it would get
    assert cred.n_needed == min_calibration_size(0.005, config.delta / 3, report.starts)
    line = cred.describe()
    assert line.startswith("credential: no calibration data")
    assert "unknown_role" in line
    assert str(cred.n_needed) in line

    lines = report.describe()
    assert lines[0].startswith("role coverage at δ = 0.05")
    assert len(lines) == 1 + len(ArgumentRole)
    as_json = json.loads(json.dumps(report.to_json()))
    assert as_json["missing"] == ["credential", "command", "selector", "control"]
    assert as_json["roles"]["content"]["status"] == "below_floor"
    assert as_json["roles"]["target"]["status"] == "covered"


def test_weighted_allocation_uses_the_budget_weights() -> None:
    config = base_config(
        **{
            "target:     { alpha: 0.010 }": "  target:     { alpha: 0.010, weight: 3 }",
            "content:    { alpha: 0.050 }": "  content:    { alpha: 0.050, weight: 1 }",
        }
    )
    rng = np.random.default_rng(1)
    data = {
        ArgumentRole.TARGET: (rng.random(100), np.zeros(100, dtype=np.int64)),
        ArgumentRole.CONTENT: (rng.random(100), np.zeros(100, dtype=np.int64)),
    }
    report = coverage(
        data, config.roles.as_mapping(), config.delta, allocation=DeltaAllocation.WEIGHTED
    )
    assert report.roles[ArgumentRole.TARGET].delta_share == pytest.approx(0.05 * 3 / 4)
    assert report.roles[ArgumentRole.CONTENT].delta_share == pytest.approx(0.05 / 4)
    # a missing role is shown the share it would get: weight 1 among 3 + 1 + 1
    assert report.roles[ArgumentRole.SELECTOR].delta_share == pytest.approx(0.05 / 5)


def test_bad_inputs_are_refused() -> None:
    config = base_config()
    budgets = config.roles.as_mapping()
    with pytest.raises(AssumptionViolationError, match="same length"):
        coverage({ArgumentRole.TARGET: ([0.5, 0.6], [0])}, budgets, 0.05)
    with pytest.raises(AssumptionViolationError, match="0 or 1"):
        coverage({ArgumentRole.TARGET: ([0.5], [2])}, budgets, 0.05)
    with pytest.raises(AssumptionViolationError, match=r"\[0, 1\]"):
        coverage({ArgumentRole.TARGET: ([1.5], [0])}, budgets, 0.05)
    partial: dict[ArgumentRole, RoleBudget] = {
        r: b for r, b in budgets.items() if r is not ArgumentRole.CONTROL
    }
    with pytest.raises(AssumptionViolationError, match="control"):
        coverage({}, partial, 0.05)
    empty = coverage({}, budgets, 0.05)
    assert empty.with_data == ()
    assert len(empty.missing) == len(ArgumentRole)


def test_pairs_from_traces_uses_the_label_oracle_and_needs_scores() -> None:
    calls = [
        scored_call(
            "01JECOV0000000000000000001", member_id=ArgumentRole.SELECTOR, npi=ArgumentRole.TARGET
        ),
        scored_call(
            "01JECOV0000000000000000002", member_id=ArgumentRole.SELECTOR, note=ArgumentRole.CONTENT
        ),
    ]
    wrong = {("01JECOV0000000000000000001", "npi"): True}

    def oracle(call_id: str, name: str) -> bool | None:
        if name == "note":
            return None  # unlabelled: left out
        return wrong.get((call_id, name), False)

    pairs = pairs_from_traces(calls, oracle)
    assert set(pairs) == {ArgumentRole.SELECTOR, ArgumentRole.TARGET}
    assert list(pairs[ArgumentRole.TARGET][1]) == [1]
    assert list(pairs[ArgumentRole.SELECTOR][1]) == [0, 0]
    assert list(pairs[ArgumentRole.SELECTOR][0]) == [0.9, 0.9]

    unscored = ScoredCall.unscored(
        ToolCall("01JECOV0000000000000000003", "submit_prior_auth", {"npi": "1"}, "ctx"),
        (Argument.from_value("npi", ArgumentRole.TARGET, "1"),),
    )
    with pytest.raises(AssumptionViolationError, match="no combined score"):
        pairs_from_traces([unscored], lambda _c, _n: True)


def test_a_trace_set_without_credentials_reports_it_and_a_later_credential_call_is_refused() -> (
    None
):
    """The Phase 3.7 Verify, end to end: coverage → calibration → certificate → unknown_role."""
    config = base_config()
    rng = np.random.default_rng(377)
    target_scores, target_labels = BinormalModel(0.02, 0.97).sample(rng, 3000)
    calls = [
        ScoredCall(
            f"01JECOV{i:019d}",
            "submit_prior_auth",
            "a" * 64,
            (
                ScoredArgument(
                    Argument.from_value("npi", ArgumentRole.TARGET, "x"),
                    {"schema": float(target_scores[i])},
                    float(target_scores[i]),
                ),
            ),
            "b" * 64,
        )
        for i in range(3000)
    ]
    labels = {f"01JECOV{i:019d}": bool(target_labels[i]) for i in range(3000)}
    pairs = pairs_from_traces(calls, lambda call_id, _name: labels[call_id])
    report = coverage(pairs, config.roles.as_mapping(), config.delta)
    assert ArgumentRole.CREDENTIAL in report.missing
    assert any(line.startswith("credential: no calibration data") for line in report.describe())

    result = calibrate_roles(
        {role: pairs[role] for role in report.with_data},
        config.roles.as_mapping(),
        config.delta,
        allocation=config.delta_allocation,
        risk=config.risk,
    )
    certificate = build_certificate(result, config, calibration_window=WINDOW)
    assert ArgumentRole.CREDENTIAL not in certificate.roles

    later = ScoredCall(
        "01JECOV000000000000LATER01",
        "submit_prior_auth",
        "a" * 64,
        (
            ScoredArgument(
                Argument.from_value("npi", ArgumentRole.TARGET, "x"), {"schema": 1.0}, 1.0
            ),
            ScoredArgument(
                Argument.from_value("payer_portal_token", ArgumentRole.CREDENTIAL, "t"),
                {"schema": 1.0},
                1.0,
            ),
        ),
        "b" * 64,
    )
    with pytest.raises(UnknownRoleError) as info:
        decide(later, certificate, config)
    assert info.value.rule_id == "unknown_role"
    assert info.value.roles == (ArgumentRole.CREDENTIAL,)
    assert "credential" in str(info.value)
    assert "will not guess" in str(info.value)

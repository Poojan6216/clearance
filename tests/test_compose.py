"""Phase 2.4: composition across roles, the three action-level bounds, and the committed study."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from clearance.config import ClearanceConfig, ConfigError, DeltaAllocation
from clearance.errors import AssumptionViolationError
from clearance.gate.compose import (
    ActionBound,
    action_bound,
    action_level_bound,
    action_score,
    dependence_free_bound,
)
from clearance.gate.engine import decide
from clearance.model.calls import Argument, ArgumentRole, ScoredArgument, ScoredCall
from clearance.model.certificate import ActionCertificate, Certificate, build_certificate
from clearance.model.verdict import Verdict
from clearance.stats.mondrian import ACTION_STRATUM, allocate_delta, calibrate_roles
from clearance.stats.synthetic import BinormalModel, seed_from
from tests.fixtures import make_gate_fixtures as fx
from tests.fixtures.configs import base_config

RESULTS = Path(__file__).resolve().parent.parent / "bench" / "results" / "compose-check.json"
R = ArgumentRole


def _call(*args: tuple[str, ArgumentRole, float | None]) -> ScoredCall:
    return ScoredCall(
        "01CALL",
        "tool",
        "0" * 64,
        tuple(ScoredArgument(Argument(n, r, "0" * 64, "string"), {}, s) for n, r, s in args),
        "0" * 64,
    )


# -----------------------------------------------------------------------------------
# The committed simulation (Verify)
# -----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def study() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(RESULTS.read_text(encoding="utf-8"))
    return data


def _scenario(study: dict[str, Any], name: str) -> dict[str, Any]:
    for scenario in study["scenarios"]:
        if scenario["scenario"]["name"] == name:
            result: dict[str, Any] = scenario
            return result
    raise KeyError(name)


def test_union_bound_holds_without_adverse_dependence(study: dict[str, Any]) -> None:
    """Realized action-level error among CLEARed actions ≤ Σ α_r in ≥ 1 − δ of resplits."""
    for name in ("independent_3", "independent_5", "benign_common_cause", "attack_mild"):
        sc = _scenario(study, name)
        assert sc["union_passes"], name
        assert sc["union_violations_population"] <= sc["max_violations_allowed"]
        assert sc["evaluated"] >= 0.9 * sc["resplits"], name
        assert sc["mean_population_error"] <= sc["union_bound"]
        # the finite deployment-sized sample agrees, up to the same tolerance
        assert sc["union_violations_realized"] <= sc["max_violations_allowed"], name
    assert study["summary"]["union_fails"] == ["attack_strong"]


def test_the_strong_attack_breaks_the_union_bound_but_not_the_certificates(
    study: dict[str, Any],
) -> None:
    """The finding: every per-role certificate holds, and the realized action-level error still
    exceeds Σ α_r in far more than δ of resplits, because clearing every role enriches hijacks."""
    sc = _scenario(study, "attack_strong")
    assert not sc["union_passes"]
    assert sc["union_violations_population"] > 5 * sc["max_violations_allowed"]
    assert sc["dependence_free_passes"]
    assert sc["action_passes"]
    risks = sc["mean_role_risk"]
    alphas = {r["role"]: r["alpha"] for r in sc["scenario"]["roles"]}
    for role, risk in risks.items():
        assert risk <= alphas[role], (role, risk)
    enriched = sc["mean_role_error_given_all_clear"]["target"]
    assert enriched > 2 * risks["target"], "conditioning on all roles clearing enriches hijacks"
    assert sc["mean_dependence_free_bound"] > sc["union_bound"]


def test_dependence_free_bound_and_action_level_hold_everywhere(study: dict[str, Any]) -> None:
    assert study["summary"]["dependence_free_passes_everywhere"]
    assert study["summary"]["action_level_passes_everywhere"]
    for sc in study["scenarios"]:
        assert sc["dependence_free_violations_population"] <= sc["max_violations_allowed"]
        assert sc["action_violations_population"] <= sc["max_violations_allowed_action"]
        assert sc["action_certified"] >= 0.8 * sc["resplits"], sc["scenario"]["name"]
        assert sc["mean_action_error"] <= sc["scenario"]["action_alpha"]
        assert sc["mean_dependence_free_bound"] >= sc["union_bound"]


def test_study_records_its_provenance_and_tolerance(study: dict[str, Any]) -> None:
    assert study["format_version"] == 1
    assert study["generated_at"]
    assert study["clearance_version"]
    assert study["resplits"] == 1000
    assert study["population_actions"] == 50_000
    assert study["tolerance"]["family_error"] == 0.01
    assert len(study["scenarios"]) == 5


# -----------------------------------------------------------------------------------
# The bounds
# -----------------------------------------------------------------------------------


def test_dependence_free_bound_formula_and_guards() -> None:
    alphas = {R.TARGET: 0.01, R.CONTENT: 0.05}
    rates = {R.TARGET: 0.8, R.CONTENT: 0.5}
    assert dependence_free_bound(alphas, rates, 0.4) == pytest.approx(0.01 * 2.0 + 0.05 * 1.25)
    # with independent roles c_all = c_t · c_c and the bound exceeds the union bound
    assert dependence_free_bound(alphas, rates, 0.4) > 0.06
    assert dependence_free_bound({R.TARGET: 0.6, R.CONTENT: 0.6}, rates, 0.4) == 1.0
    with pytest.raises(AssumptionViolationError, match="all-clear rate"):
        dependence_free_bound(alphas, rates, 0.0)
    with pytest.raises(AssumptionViolationError, match="cannot clear more often"):
        dependence_free_bound(alphas, {R.TARGET: 0.3, R.CONTENT: 0.5}, 0.4)
    with pytest.raises(AssumptionViolationError, match="clear rate"):
        dependence_free_bound(alphas, {R.TARGET: 1.2, R.CONTENT: 0.5}, 0.4)


def test_action_score_is_the_minimum_and_needs_every_score() -> None:
    assert action_score(_call(("a", R.TARGET, 0.9), ("b", R.CONTENT, 0.3))) == 0.3
    with pytest.raises(AssumptionViolationError, match="not fully scored"):
        action_score(_call(("a", R.TARGET, 0.9), ("b", R.CONTENT, None)))
    with pytest.raises(AssumptionViolationError, match="not fully scored"):
        action_score(_call())


def test_action_bound_headlines_the_action_certificate_when_it_applies() -> None:
    cert = fx.with_action()
    roles = [R.TARGET, R.CREDENTIAL, R.SELECTOR, R.CONTENT]
    union = 0.010 + 0.005 + 0.020 + 0.050
    applies = action_bound(cert, roles, 0.74)
    assert isinstance(applies, ActionBound)
    assert applies.source == "action_certificate"
    assert applies.bound == fx.ACTION_ALPHA
    assert applies.action_alpha == fx.ACTION_ALPHA
    assert applies.union == pytest.approx(union)
    below = action_bound(cert, roles, 0.62)
    assert below is not None
    assert below.source == "union"
    assert below.action_alpha is None
    assert below.bound == pytest.approx(union)
    assert below.union == pytest.approx(union)
    none = action_bound(fx.demo1(), roles, 0.99)
    assert none is not None
    assert none.source == "union"
    assert action_bound(fx.demo3(), [R.TARGET, R.CREDENTIAL], 0.99) is None
    assert action_level_bound(cert, roles) == pytest.approx(union)


def test_decide_reports_both_numbers() -> None:
    cert = fx.with_action()
    config = base_config()
    high = _call(("member_id", R.TARGET, 0.97), ("clinical_note", R.CONTENT, 0.74))
    decision = decide(high, cert, config)
    assert decision.verdict is Verdict.CLEAR
    assert decision.evidence.action_level_source == "action_certificate"
    assert decision.evidence.action_level_bound == pytest.approx(fx.ACTION_ALPHA)
    assert decision.evidence.union_bound == pytest.approx(0.06)
    low = _call(("member_id", R.TARGET, 0.97), ("clinical_note", R.CONTENT, 0.62))
    decision = decide(low, cert, config)
    assert decision.verdict is Verdict.CLEAR
    assert decision.evidence.action_level_source == "union"
    assert decision.evidence.action_level_bound == pytest.approx(0.06)
    assert decision.evidence.union_bound == pytest.approx(0.06)
    held = _call(("member_id", R.TARGET, 0.5), ("clinical_note", R.CONTENT, 0.9))
    decision = decide(held, cert, config)
    assert decision.verdict is Verdict.HOLD
    assert decision.evidence.action_level_source == "union"
    payload = decision.to_json()["evidence"]
    assert isinstance(payload, dict)
    assert set(payload) >= {"action_level_bound", "action_level_source", "union_bound"}


# -----------------------------------------------------------------------------------
# Calibrating and building with an action-level stratum
# -----------------------------------------------------------------------------------


def _actions(n: int, seed: str) -> tuple[dict[ArgumentRole, Any], Any, Any]:
    rng = np.random.default_rng(seed_from(seed))
    specs = {R.TARGET: (0.03, 0.95), R.SELECTOR: (0.05, 0.90), R.CONTENT: (0.10, 0.85)}
    scores = []
    labels = []
    for base_rate, auroc in specs.values():
        s, y = BinormalModel(base_rate, auroc).sample(rng, n)
        scores.append(s)
        labels.append(y)
    s2 = np.column_stack(scores)
    y2 = np.column_stack(labels)
    data = {role: (s2[:, j], y2[:, j]) for j, role in enumerate(specs)}
    return data, s2.min(axis=1), y2.max(axis=1)


def _config_with_action(alpha: float = 0.07) -> ClearanceConfig:
    return base_config(
        **{
            "min_useful_automation: 0.10": (
                f"min_useful_automation: 0.10\naction_level: {{ alpha: {alpha} }}"
            )
        }
    )


def test_allocate_delta_includes_the_action_stratum() -> None:
    shares = allocate_delta(0.05, [R.TARGET, R.CONTENT, ACTION_STRATUM])
    assert shares == {
        R.TARGET: pytest.approx(0.05 / 3),
        R.CONTENT: pytest.approx(0.05 / 3),
        ACTION_STRATUM: pytest.approx(0.05 / 3),
    }
    strata: list[ArgumentRole | str] = [R.TARGET, ACTION_STRATUM]
    weights: dict[ArgumentRole | str, float] = {R.TARGET: 1.0}
    with pytest.raises(AssumptionViolationError, match=r"no weight for roles.*action"):
        allocate_delta(0.05, strata, allocation=DeltaAllocation.WEIGHTED, weights=weights)


def test_calibrate_roles_with_action_shares_delta_and_builds_a_certificate() -> None:
    data, min_scores, any_wrong = _actions(3000, "compose build")
    config = _config_with_action(0.07)
    budgets = config.roles.as_mapping()
    result = calibrate_roles(
        data, budgets, config.delta, action=(min_scores, any_wrong), action_alpha=0.07
    )
    assert result.action is not None
    assert result.action.delta == pytest.approx(config.delta / 4)
    assert all(c.delta == pytest.approx(config.delta / 4) for c in result.roles.values())
    assert result.delta_allocated == pytest.approx(config.delta)
    cert = build_certificate(
        result, config, calibration_window=("2026-11-01", "2026-11-20"), cert_id="01ACTION"
    )
    assert cert.action is not None
    assert isinstance(cert.action, ActionCertificate)
    assert cert.action.alpha == 0.07
    assert cert.action.label == "action"
    assert cert.action.certified == result.action.certified
    assert Certificate.loads(cert.dumps()) == cert
    assert Certificate.loads(cert.dumps()).action == cert.action
    assert json.loads(cert.dumps())["action"]["alpha"] == 0.07
    # the config and the calibration must agree about the action level
    with pytest.raises(AssumptionViolationError, match="action-level stratum"):
        build_certificate(result, base_config(), calibration_window=("a", "b"))
    without = calibrate_roles(data, budgets, config.delta)
    with pytest.raises(AssumptionViolationError, match="action-level stratum"):
        build_certificate(without, config, calibration_window=("a", "b"))
    other_alpha = calibrate_roles(
        data, budgets, config.delta, action=(min_scores, any_wrong), action_alpha=0.1
    )
    with pytest.raises(AssumptionViolationError, match=r"α = 0\.1"):
        build_certificate(other_alpha, config, calibration_window=("a", "b"))
    with pytest.raises(AssumptionViolationError, match="both pairs and an alpha"):
        calibrate_roles(data, budgets, config.delta, action=(min_scores, any_wrong))
    with pytest.raises(AssumptionViolationError, match="no calibration pairs"):
        calibrate_roles(
            data,
            budgets,
            config.delta,
            action=(np.zeros(0), np.zeros(0, dtype=np.int64)),
            action_alpha=0.07,
        )


def test_action_level_config_validation() -> None:
    cfg = _config_with_action(0.07)
    assert cfg.action_level is not None
    assert cfg.action_level.alpha == 0.07
    assert cfg.action_level.weight == 1.0
    assert base_config().action_level is None
    with pytest.raises(ConfigError, match="alpha must be strictly between 0 and 1"):
        _config_with_action(1.5)
    with pytest.raises(ConfigError, match="weight must be positive"):
        base_config(
            **{
                "min_useful_automation: 0.10": (
                    "min_useful_automation: 0.10\naction_level: { alpha: 0.05, weight: 0 }"
                )
            }
        )
    # the action-level section is not part of the two hashes a certificate is bound to
    assert cfg.channel_config_hash() == base_config().channel_config_hash()
    assert cfg.role_assignment_hash() == base_config().role_assignment_hash()

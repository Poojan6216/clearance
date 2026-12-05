"""Phase 2.2: the lattice, its order, and the golden suite over committed fixtures."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from clearance.config import ClearanceConfig
from clearance.errors import LatticeError
from clearance.gate import lattice
from clearance.gate.engine import GateConfig, decide
from clearance.gate.lattice import RAISING_RULE_IDS, RULE_IDS, RULES, describe_uncertifiable
from clearance.model.calls import Argument, ArgumentRole, ScoredArgument, ScoredCall
from clearance.model.certificate import Certificate, CertificateHashError, CertStatus
from clearance.model.verdict import Decision, Evidence, RoleEvidence, Verdict
from tests.fixtures import make_gate_fixtures as fx

EXPECTED_ORDER = (
    "cert_hash_mismatch",
    "config_drift",
    "unknown_role",
    "cert_expired",
    "role_uncertifiable",
    "role_below_threshold",
    "all_clear",
)


# -----------------------------------------------------------------------------------
# Fixtures are generated, committed, and checked against a fresh regeneration
# -----------------------------------------------------------------------------------


def test_committed_gate_fixtures_are_up_to_date() -> None:
    for path, text in fx.expected_files().items():
        assert path.exists(), f"{path} missing: run python -m tests.fixtures.make_gate_fixtures"
        assert path.read_text(encoding="utf-8") == text, f"{path} is stale"


def test_fixture_certificates_load_from_disk_except_the_tampered_one() -> None:
    for name in fx.CERTIFICATES:
        path = fx.CERTS_DIR / f"{name}.json"
        if name == "tampered":
            with pytest.raises(CertificateHashError):
                Certificate.load(path)
            continue
        cert = Certificate.load(path)
        assert cert == fx.CERTIFICATES[name]()
        assert cert.verify_hash()


def test_fixture_certificates_are_consistent_with_the_statistics() -> None:
    """Every certified fixture role rejects R > α at its level; every uncertifiable one cannot."""
    from clearance.stats.binomial import exact_pvalue
    from clearance.stats.floor import certifiable, max_automation_rate

    for name, make in fx.CERTIFICATES.items():
        cert = make()
        for rc in cert.roles.values():
            level = rc.delta_share / cert.starts
            if rc.certified:
                p = exact_pvalue(rc.errors_at_threshold, rc.n_cleared_at_threshold, rc.alpha)
                assert p <= level, (name, rc.role)
                assert (
                    exact_pvalue(rc.errors_at_threshold + 1, rc.n_cleared_at_threshold, rc.alpha)
                    > level
                )
            elif rc.status is CertStatus.UNCERTIFIABLE_N:
                assert not certifiable(rc.n_cal, rc.alpha, rc.delta_share, cert.starts)
            elif rc.status is CertStatus.UNCERTIFIABLE_RATE:
                assert max_automation_rate(rc.base_error_rate, rc.alpha) < 0.10
            else:
                assert certifiable(rc.n_cal, rc.alpha, rc.delta_share, cert.starts)


# -----------------------------------------------------------------------------------
# The order is the content
# -----------------------------------------------------------------------------------


def test_rule_order_is_exactly_the_spec_table() -> None:
    assert RULE_IDS == EXPECTED_ORDER
    assert [r.order for r in RULES] == list(range(1, 8))
    assert RAISING_RULE_IDS == ("cert_hash_mismatch", "config_drift", "unknown_role")
    assert RULE_IDS.index("role_uncertifiable") < RULE_IDS.index("role_below_threshold"), (
        "rule 5 before rule 6 is the entire ethical content of the tool; do not reorder"
    )
    assert RULES[-1].rule_id == "all_clear"
    assert RULES[-1].outcome is Verdict.CLEAR
    outcomes = {r.rule_id: r.outcome for r in RULES}
    assert outcomes["cert_expired"] is Verdict.HOLD
    assert outcomes["role_uncertifiable"] is Verdict.UNCERTIFIABLE
    assert outcomes["role_below_threshold"] is Verdict.HOLD
    assert lattice.rule("all_clear").order == 7
    with pytest.raises(KeyError):
        lattice.rule("nope")


# -----------------------------------------------------------------------------------
# The golden suite
# -----------------------------------------------------------------------------------


def load_cases() -> list[dict[str, Any]]:
    data = json.loads(fx.CASES_PATH.read_text(encoding="utf-8"))
    cases: list[dict[str, Any]] = data["cases"]
    return cases


def build_call(case: Mapping[str, Any]) -> ScoredCall:
    arguments: list[ScoredArgument] = []
    for name, spec in case["arguments"].items():
        role = ArgumentRole(spec["role"])
        channels: dict[str, float] = dict(spec.get("channels", {}))
        arguments.append(
            ScoredArgument(Argument(name, role, "0" * 64, "string"), channels, float(spec["score"]))
        )
    return ScoredCall(
        call_id=f"golden-{case['name']}",
        tool_name=case["tool"],
        tool_schema_hash="0" * 64,
        arguments=tuple(arguments),
        context_hash="0" * 64,
    )


def certificate_named(name: str) -> Certificate:
    if name == "tampered":
        return fx.tampered()
    return Certificate.load(fx.CERTS_DIR / f"{name}.json")


def config_named(name: str) -> ClearanceConfig:
    return fx.CONFIGS[name]()


CASES = load_cases()


def test_golden_suite_is_large_enough_and_covers_every_rule() -> None:
    assert len(CASES) >= 40
    names = [c["name"] for c in CASES]
    assert len(set(names)) == len(names)
    seen = {c["expect"].get("rule_id") or c["expect"]["raises"] for c in CASES}
    assert seen == set(EXPECTED_ORDER)
    verdicts = {c["expect"].get("verdict") for c in CASES} - {None}
    assert verdicts == {"clear", "hold", "uncertifiable"}


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_golden_case(case: dict[str, Any]) -> None:
    call = build_call(case)
    certificate = certificate_named(case["certificate"])
    config = config_named(case["config"])
    expect = case["expect"]
    if "raises" in expect:
        with pytest.raises(LatticeError) as info:
            decide(call, certificate, config)
        assert info.value.rule_id == expect["raises"]
        # and the same through a GateConfig
        with pytest.raises(LatticeError):
            decide(call, certificate, GateConfig.from_config(config))
        return
    decision = decide(call, certificate, config)
    assert decision.verdict.value == expect["verdict"]
    assert decision.rule_id == expect["rule_id"]
    assert decide(call, certificate, GateConfig.from_config(config)) == decision
    _check_specifics(case["name"], decision)


def _check_specifics(name: str, decision: Decision) -> None:
    ev = decision.evidence
    if decision.verdict is Verdict.CLEAR:
        assert ev.reasons == ()
        assert set(ev.cleared_roles) == set(ev.roles_on_call)
        assert ev.action_level_bound is not None
        alphas = [ev.per_role[r].certificate for r in ev.roles_on_call]
        assert ev.union_bound == pytest.approx(sum(rc.alpha for rc in alphas if rc is not None))
        if ev.action_level_source == "union":
            assert ev.action_level_bound == ev.union_bound
        else:
            assert ev.action_level_source == "action_certificate"
            assert ev.action_level_bound < (ev.union_bound or 0.0)
    if decision.rule_id == "role_below_threshold":
        failing = ev.below_threshold_roles
        assert failing
        for role in failing:
            assert any(role.value in reason for reason in ev.reasons), (role, ev.reasons)
        assert len(ev.reasons) == len(failing)
    if decision.rule_id == "role_uncertifiable":
        assert ev.action_level_bound is None
        for role in ev.uncertifiable_roles:
            assert any(reason.startswith(f"role {role.value}") for reason in ev.reasons)
    if name == "demo1_all_clear":
        assert ev.per_role[ArgumentRole.CONTROL].present is False
        assert ev.per_role[ArgumentRole.CONTROL].known is True
        assert ev.action_level_bound == pytest.approx(0.010 + 0.005 + 0.020 + 0.050)
    if name == "action_certificate_applies":
        assert ev.action_level_source == "action_certificate"
        assert ev.action_level_bound == pytest.approx(0.05)
        assert ev.union_bound == pytest.approx(0.085)
    if name == "action_certificate_below_its_threshold":
        assert ev.action_level_source == "union"
        assert ev.action_level_bound == pytest.approx(0.085)
    if name == "demo2_hijacked_target":
        (reason,) = ev.reasons
        assert "target" in reason
        assert "0.31" in reason
        assert "grounding" in reason
        assert "to" in reason
    if name == "two_roles_below_named":
        assert set(ev.below_threshold_roles) == {ArgumentRole.TARGET, ArgumentRole.SELECTOR}
    if name == "every_role_below":
        assert len(ev.below_threshold_roles) == 5
    if name == "two_arguments_same_role_one_below":
        target = ev.per_role[ArgumentRole.TARGET]
        assert target.score == 0.80
        assert target.arguments == ("account_id", "member_id")
    if name == "mixed_three_uncertifiable_roles":
        assert set(ev.uncertifiable_roles) == {
            ArgumentRole.CREDENTIAL,
            ArgumentRole.CONTENT,
            ArgumentRole.SELECTOR,
        }
        text = "\n".join(ev.reasons)
        assert "23 labeled runs" in text
        assert "base error rate of 0.950" in text
        assert "clearance provision" in text
    if name == "demo3_credential_uncertifiable_n":
        (reason,) = ev.reasons
        assert "role credential has 23 labeled runs" in reason
        assert "0.229" in reason
        assert "0.005" in reason
        assert "1173 more" in reason
    if name == "recertify_perfect_scores":
        assert ev.shift_flag is True
        assert ev.certificate_status is CertStatus.RECERTIFY
        assert "shift monitor fired" in ev.reasons[0]
    if name == "expired_perfect_scores":
        assert ev.shift_flag is False
        assert "Hard Rule 6" in ev.reasons[1]


def test_raising_rules_carry_their_details() -> None:
    call = build_call(next(c for c in CASES if c["name"] == "two_unknown_roles_named"))
    with pytest.raises(LatticeError) as info:
        decide(call, certificate_named("small"), config_named("base"))
    assert "selector" in str(info.value)
    assert "control" in str(info.value)
    assert "target" not in str(info.value).split("appear on the call")[0]

    call = build_call(next(c for c in CASES if c["name"] == "drift_both"))
    with pytest.raises(LatticeError) as info:
        decide(call, certificate_named("demo1"), config_named("both_changed"))
    assert "channel_config_hash" in str(info.value)
    assert "role_assignment_hash" in str(info.value)
    with pytest.raises(LatticeError) as info:
        decide(call, certificate_named("demo1"), config_named("channels_changed"))
    assert "role_assignment_hash" not in str(info.value)

    with pytest.raises(LatticeError) as info:
        decide(call, fx.tampered(), config_named("base"))
    assert "01JEDEMO1PRIORAUTH00000001" in str(info.value)
    assert "Hard Rule 8" in str(info.value)


# -----------------------------------------------------------------------------------
# The lattice reads Evidence alone
# -----------------------------------------------------------------------------------


def evidence_for(name: str) -> Evidence:
    from clearance.gate.engine import assemble

    case = next(c for c in CASES if c["name"] == name)
    return assemble(build_call(case), certificate_named(case["certificate"]), config_named("base"))


def test_apply_on_hand_edited_evidence() -> None:
    clear = evidence_for("demo1_all_clear")
    assert lattice.apply(clear).rule_id == "all_clear"
    with pytest.raises(CertificateHashError):
        lattice.apply(replace(clear, certificate_hash_verified=False))
    expired = replace(clear, certificate_status=CertStatus.EXPIRED, certificate_status_reason="x")
    assert lattice.apply(expired).rule_id == "cert_expired"
    unreasoned = replace(clear, certificate_status=CertStatus.RECERTIFY)
    assert "no reason recorded" in lattice.apply(unreasoned).evidence.reasons[0]
    # drop the certificate entry for a present role: rule 3
    target = clear.per_role[ArgumentRole.TARGET]
    unknown = replace(
        clear, per_role={**clear.per_role, ArgumentRole.TARGET: replace(target, certificate=None)}
    )
    with pytest.raises(LatticeError) as info:
        lattice.apply(unknown)
    assert info.value.rule_id == "unknown_role"
    # a call with no roles at all clears vacuously only through rule 7; the engine never builds one
    empty = replace(
        clear,
        per_role={
            r: replace(e, arguments=(), score=None, weakest=None) for r, e in clear.per_role.items()
        },
    )
    assert lattice.apply(empty).verdict is Verdict.CLEAR


def test_role_evidence_invariants() -> None:
    cert = certificate_named("demo1").roles[ArgumentRole.TARGET]
    with pytest.raises(Exception, match="iff arguments"):
        RoleEvidence(ArgumentRole.TARGET, ("to",), None, None, cert)
    with pytest.raises(Exception, match="holds a certificate for"):
        RoleEvidence(ArgumentRole.CONTENT, ("body",), 0.5, None, cert)
    ev = RoleEvidence(ArgumentRole.TARGET, ("b", "a"), 0.91, None, cert)
    assert ev.arguments == ("a", "b")
    assert ev.cleared
    assert not replace(ev, score=0.9099).cleared
    assert replace(ev, score=0.9099).below_threshold
    absent = RoleEvidence(ArgumentRole.TARGET, (), None, None, cert)
    assert not absent.present
    assert absent.known
    assert not absent.cleared
    assert not absent.below_threshold


def test_describe_uncertifiable_uses_only_the_certificate_numbers() -> None:
    demo3 = certificate_named("demo3").roles[ArgumentRole.CREDENTIAL]
    text = describe_uncertifiable(demo3)
    assert f"{demo3.n_cal} labeled runs" in text
    assert f"{demo3.floor_alpha:.3f}" in text
    assert f"{demo3.more_needed} more" in text
    rate = certificate_named("rate").roles[ArgumentRole.CONTENT]
    assert f"{rate.min_hold_fraction:.1%}" in describe_uncertifiable(rate)
    data = certificate_named("data").roles[ArgumentRole.SELECTOR]
    assert "clearance provision" in describe_uncertifiable(data)
    with pytest.raises(Exception, match="not uncertifiable"):
        describe_uncertifiable(certificate_named("demo1").roles[ArgumentRole.TARGET])


def test_decision_json_is_complete(tmp_path: Path) -> None:
    case = next(c for c in CASES if c["name"] == "demo2_hijacked_target")
    decision = decide(build_call(case), certificate_named("demo1"), config_named("base"))
    payload = decision.to_json()
    text = json.dumps(payload, sort_keys=True)
    assert '"verdict": "hold"' in text
    assert '"rule_id": "role_below_threshold"' in text
    (tmp_path / "d.json").write_text(text)
    assert json.loads(text)["evidence"]["per_role"]["target"]["weakest"]["channel"] == "grounding"

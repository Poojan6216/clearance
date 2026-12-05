"""Phase 2.1: certificates round-trip, detect every edit, and refuse a drifted configuration."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from clearance.config import ClearanceConfig, DeltaAllocation, RiskDefinition
from clearance.errors import AssumptionViolationError
from clearance.model.calls import ArgumentRole
from clearance.model.certificate import (
    CERTIFICATE_FORMAT_VERSION,
    Certificate,
    CertificateError,
    CertificateHashError,
    CertStatus,
    ConfigDriftError,
    RoleCertificate,
    UnknownRoleError,
    build_certificate,
    observed_base_rate,
    role_status,
)
from clearance.stats.mondrian import calibrate_roles
from clearance.stats.synthetic import BinormalModel, seed_from
from tests.fixtures.configs import base_config

WINDOW = ("2026-11-01T00:00:00+00:00", "2026-11-20T23:59:59+00:00")


def calibration_data() -> dict[ArgumentRole, tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]]:
    """Four roles chosen to land on each role status."""
    rng = np.random.default_rng(seed_from("test_certificate"))
    target_scores, target_labels = BinormalModel(0.02, 0.97).sample(rng, 3000)
    cred_scores = rng.random(23)
    cred_labels = np.zeros(23, dtype=np.int64)
    content_scores = rng.random(400)
    content_labels = (rng.random(400) < 0.95).astype(np.int64)
    selector_scores = rng.random(1000)
    selector_labels = (rng.random(1000) < 0.5).astype(np.int64)
    return {
        ArgumentRole.TARGET: (target_scores, target_labels),
        ArgumentRole.CREDENTIAL: (cred_scores, cred_labels),
        ArgumentRole.CONTENT: (content_scores, content_labels),
        ArgumentRole.SELECTOR: (selector_scores, selector_labels),
    }


@pytest.fixture(scope="module")
def config() -> ClearanceConfig:
    return base_config()


@pytest.fixture(scope="module")
def certificate(config: ClearanceConfig) -> Certificate:
    result = calibrate_roles(
        calibration_data(),
        config.roles.as_mapping(),
        config.delta,
        allocation=config.delta_allocation,
        risk=config.risk,
    )
    return build_certificate(result, config, calibration_window=WINDOW, cert_id="01TESTCERT")


# -----------------------------------------------------------------------------------
# Building
# -----------------------------------------------------------------------------------


def test_build_lands_every_role_status(certificate: Certificate) -> None:
    statuses = {role.value: rc.status for role, rc in certificate.roles.items()}
    assert statuses == {
        "content": CertStatus.UNCERTIFIABLE_RATE,
        "credential": CertStatus.UNCERTIFIABLE_N,
        "selector": CertStatus.UNCERTIFIABLE_DATA,
        "target": CertStatus.CERTIFIED,
    }
    for rc in certificate.roles.values():
        assert (rc.threshold is None) == (not rc.certified)
    target = certificate.roles[ArgumentRole.TARGET]
    assert target.threshold is not None
    assert 0.0 < target.threshold < 1.0
    assert target.n_cleared_at_threshold > 0
    assert target.errors_at_threshold <= target.n_cleared_at_threshold
    assert target.n_cal == 3000
    credential = certificate.roles[ArgumentRole.CREDENTIAL]
    assert credential.n_cal == 23
    assert credential.floor_alpha > credential.alpha
    assert credential.more_needed == credential.n_needed - 23 > 0
    assert credential.n_cleared_at_threshold == 0
    assert credential.errors_at_threshold == 0
    content = certificate.roles[ArgumentRole.CONTENT]
    assert content.base_error_rate > 0.9
    assert content.min_hold_fraction > 0.9
    selector = certificate.roles[ArgumentRole.SELECTOR]
    assert selector.n_cal >= selector.n_needed
    assert selector.more_needed == 0


def test_build_records_the_calibration_and_the_config(
    certificate: Certificate, config: ClearanceConfig
) -> None:
    assert certificate.cert_id == "01TESTCERT"
    assert certificate.version == 1
    assert certificate.status is CertStatus.CERTIFIED
    assert certificate.in_force
    assert certificate.status_reason is None
    assert certificate.delta == config.delta
    assert certificate.delta_allocation is DeltaAllocation.EQUAL
    assert certificate.starts == 4
    assert certificate.pvalue_kind == "exact"
    assert certificate.channel_config_hash == config.channel_config_hash()
    assert certificate.role_assignment_hash == config.role_assignment_hash()
    assert certificate.calibration_window == WINDOW
    assert certificate.horizon_calls == 5000
    # the union bound runs over certified roles only; target is the one certified role
    assert certificate.action_level_bound == pytest.approx(0.010)
    assert certificate.certified_roles == (ArgumentRole.TARGET,)
    assert set(certificate.uncertified_roles) == {
        ArgumentRole.CONTENT,
        ArgumentRole.CREDENTIAL,
        ArgumentRole.SELECTOR,
    }
    shares = sum(rc.delta_share for rc in certificate.roles.values())
    assert shares == pytest.approx(config.delta)
    assert [r.value for r in certificate.roles] == sorted(r.value for r in certificate.roles)
    assert certificate.verify_hash()
    certificate.check_hash()
    assert ArgumentRole.TARGET in certificate
    assert ArgumentRole.COMMAND not in certificate


def test_build_refuses_a_calibration_the_config_did_not_ask_for(config: ClearanceConfig) -> None:
    data = calibration_data()
    budgets = config.roles.as_mapping()
    other_delta = calibrate_roles(data, budgets, 0.10)
    with pytest.raises(AssumptionViolationError, match=r"δ = 0\.1"):
        build_certificate(other_delta, config, calibration_window=WINDOW)
    other_risk = calibrate_roles(data, budgets, config.delta, risk=RiskDefinition.MARGINAL)
    with pytest.raises(AssumptionViolationError, match="marginal"):
        build_certificate(other_risk, config, calibration_window=WINDOW)
    other_alloc = calibrate_roles(data, budgets, config.delta, allocation=DeltaAllocation.WEIGHTED)
    with pytest.raises(AssumptionViolationError, match="weighted"):
        build_certificate(other_alloc, config, calibration_window=WINDOW)
    looser = {role: budget.model_copy(update={"alpha": 0.2}) for role, budget in budgets.items()}
    other_alpha = calibrate_roles(data, looser, config.delta)
    with pytest.raises(AssumptionViolationError, match=r"α = 0\.2"):
        build_certificate(other_alpha, config, calibration_window=WINDOW)


def test_role_status_order() -> None:
    kw = {"min_useful_automation": 0.10}
    assert (
        role_status(certified=True, below_floor=False, automation_ceiling=0.05, **kw)
        is CertStatus.UNCERTIFIABLE_RATE
    ), "the frontier wins even over a certified threshold: the team said such a cert is useless"
    assert (
        role_status(certified=True, below_floor=False, automation_ceiling=0.9, **kw)
        is CertStatus.CERTIFIED
    )
    assert (
        role_status(certified=False, below_floor=True, automation_ceiling=0.9, **kw)
        is CertStatus.UNCERTIFIABLE_N
    )
    assert (
        role_status(certified=False, below_floor=False, automation_ceiling=0.9, **kw)
        is CertStatus.UNCERTIFIABLE_DATA
    )


def test_observed_base_rate_reads_the_last_grid_point(certificate: Certificate) -> None:
    rng = np.random.default_rng(1)
    scores, labels = BinormalModel(0.3, 0.8).sample(rng, 500)
    from clearance.stats.ltt import learn_then_test

    result = learn_then_test(scores, labels, 0.05, 0.05)
    assert observed_base_rate(result) == pytest.approx(labels.mean())
    short_grid = learn_then_test(scores, labels, 0.05, 0.05, grid=(1.0, 0.9, 0.5), starts=1)
    with pytest.raises(AssumptionViolationError, match="never clears every"):
        observed_base_rate(short_grid)
    assert certificate.roles[ArgumentRole.SELECTOR].base_error_rate == pytest.approx(0.5, abs=0.05)


# -----------------------------------------------------------------------------------
# Round trip
# -----------------------------------------------------------------------------------


def test_round_trip_text_json_and_file(certificate: Certificate, tmp_path: Path) -> None:
    text = certificate.dumps()
    assert Certificate.loads(text) == certificate
    assert Certificate.from_json(json.loads(text)) == certificate
    path = certificate.save(tmp_path / "certs" / "x.json")
    assert Certificate.load(path) == certificate
    assert Certificate.load(path).dumps() == text
    assert certificate.default_path(tmp_path).name == "01TESTCERT.v1.json"
    obj = json.loads(text)
    assert obj["format_version"] == CERTIFICATE_FORMAT_VERSION
    assert set(obj) == set(certificate.to_json())


def _leaf_paths(obj: object, prefix: tuple[str | int, ...] = ()) -> list[tuple[str | int, ...]]:
    if isinstance(obj, dict):
        return [p for k, v in obj.items() for p in _leaf_paths(v, (*prefix, k))]
    if isinstance(obj, list):
        return [p for i, v in enumerate(obj) for p in _leaf_paths(v, (*prefix, i))]
    return [prefix]


def _mutate(value: object) -> object:
    if value is None:
        return "x"
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, float):
        return value + 1e-3 if value < 0.5 else value - 1e-3
    if isinstance(value, str):
        return value + "x"
    raise TypeError(type(value))


def _set(obj: Any, path: tuple[str | int, ...], value: object) -> None:
    for key in path[:-1]:
        obj = obj[key]
    obj[path[-1]] = value


def test_every_field_edit_breaks_the_hash(certificate: Certificate) -> None:
    original = certificate.to_json()
    paths = [p for p in _leaf_paths(original) if p != ("content_hash",)]
    assert len(paths) > 60
    for path in paths:
        edited = copy.deepcopy(original)
        current: Any = edited
        for key in path:
            current = current[key]
        _set(edited, path, _mutate(current))
        with pytest.raises(CertificateHashError):
            Certificate.from_json(edited)
    # the hash itself edited: also a mismatch
    edited = copy.deepcopy(original)
    edited["content_hash"] = "0" * 64
    with pytest.raises(CertificateHashError):
        Certificate.from_json(edited)


def test_tampered_object_fails_check_hash(certificate: Certificate) -> None:
    forged = replace(certificate, content_hash="0" * 64)
    assert not forged.verify_hash()
    with pytest.raises(CertificateHashError) as info:
        forged.check_hash()
    assert info.value.rule_id == "cert_hash_mismatch"
    assert isinstance(info.value, AssumptionViolationError)
    # an edited threshold that is resealed is a different certificate, not a tampered one
    target = certificate.roles[ArgumentRole.TARGET]
    assert target.threshold is not None
    looser = replace(target, threshold=0.5 if target.threshold != 0.5 else 0.6)
    resealed = replace(certificate, roles={**certificate.roles, ArgumentRole.TARGET: looser}).seal()
    assert resealed.verify_hash()
    assert resealed.content_hash != certificate.content_hash


def test_resealed_edits_still_need_a_valid_shape(certificate: Certificate) -> None:
    obj = certificate.to_json()
    del obj["content_hash"]
    with pytest.raises(CertificateError, match="content_hash"):
        Certificate.from_json(obj)
    with pytest.raises(CertificateError, match="JSON object"):
        Certificate.from_json([1, 2])
    with pytest.raises(CertificateError, match="not valid JSON"):
        Certificate.loads("{not json")

    def resealed(mutation: dict[str, object]) -> dict[str, object]:
        content = {k: v for k, v in certificate.to_json().items() if k != "content_hash"}
        content.update(mutation)
        from clearance.hashing import hash_json

        return {**content, "content_hash": hash_json(content)}

    with pytest.raises(CertificateError, match="unknown field"):
        Certificate.from_json(resealed({"extra": 1}))
    with pytest.raises(CertificateError, match="format_version is 2"):
        Certificate.from_json(resealed({"format_version": 2}))
    with pytest.raises(CertificateError, match="status"):
        Certificate.from_json(resealed({"status": "uncertifiable_n"}))
    with pytest.raises(CertificateError, match="status_reason"):
        Certificate.from_json(resealed({"status": "expired"}))
    with pytest.raises(CertificateError, match="pvalue_kind"):
        Certificate.from_json(resealed({"pvalue_kind": "bootstrap"}))
    with pytest.raises(CertificateError, match="calibration_window"):
        Certificate.from_json(resealed({"calibration_window": ["2026-11-01"]}))
    renamed = dict(certificate.to_json()["roles"])  # type: ignore[call-overload]
    renamed["payload"] = renamed.pop("content")
    with pytest.raises(CertificateError, match="roles key"):
        Certificate.from_json(resealed({"roles": renamed}))
    greedy = copy.deepcopy(certificate.to_json()["roles"])
    greedy["target"]["delta_share"] = 0.9  # type: ignore[index]
    with pytest.raises(CertificateError, match="δ shares"):
        Certificate.from_json(resealed({"roles": greedy}))
    phantom = copy.deepcopy(certificate.to_json()["roles"])
    phantom["credential"]["threshold"] = 0.5  # type: ignore[index]
    with pytest.raises(CertificateError, match="threshold must be present iff"):
        Certificate.from_json(resealed({"roles": phantom}))


def test_missing_certificate_file_is_named(tmp_path: Path) -> None:
    with pytest.raises(CertificateError, match="no certificate at"):
        Certificate.load(tmp_path / "missing.json")


# -----------------------------------------------------------------------------------
# Hard Rule 8: configuration drift
# -----------------------------------------------------------------------------------


def test_same_config_passes(certificate: Certificate, config: ClearanceConfig) -> None:
    certificate.check_config(config)
    # alpha and delta are not part of the two hashed sections; a budget edit is not drift
    certificate.check_config(
        base_config(**{"target:     { alpha: 0.010 }": "  target:     { alpha: 0.020 }"})
    )


def test_channel_config_drift_is_refused_naming_the_field(certificate: Certificate) -> None:
    other = base_config(**{"combine: min": "  combine: mean"})
    with pytest.raises(ConfigDriftError) as info:
        certificate.check_config(other)
    message = str(info.value)
    # Phase 3.6: the certificate carries its channel snapshot, so the drift names the field
    assert "channels.combine" in message
    assert 'certificate "min", this gate "mean"' in message
    assert "channel_config_hash" not in message
    assert info.value.rule_id == "config_drift"
    assert info.value.fields == (("channels.combine", '"min"', '"mean"'),)
    assert certificate.channel_config == certificate.channel_config  # carried, not recomputed
    assert certificate.channel_config is not None
    assert certificate.channel_config["combine"] == "min"


def test_a_certificate_without_a_snapshot_names_the_hash(certificate: Certificate) -> None:
    """Certificates written before Phase 3.6 carry no channel_config: the hashes are named."""
    from dataclasses import replace

    legacy = replace(certificate, channel_config=None).seal()
    other = base_config(**{"combine: min": "  combine: mean"})
    with pytest.raises(ConfigDriftError, match="channel_config_hash"):
        legacy.check_config(other)
    reloaded = Certificate.loads(legacy.dumps())
    assert reloaded.channel_config is None
    assert reloaded == legacy


def test_a_snapshot_that_does_not_hash_to_its_hash_is_refused(certificate: Certificate) -> None:
    import json

    obj = json.loads(certificate.dumps())
    obj["channel_config"]["combine"] = "mean"
    text = json.dumps(obj)
    with pytest.raises(Exception, match=r"content_hash|does not hash"):
        Certificate.loads(text)


def test_role_assignment_drift_is_refused_naming_the_field(certificate: Certificate) -> None:
    other = base_config(
        **{'pattern: "(to|recipient)$"': '    - { pattern: "(to|recipient|url)$", role: target }'}
    )
    with pytest.raises(ConfigDriftError) as info:
        certificate.check_config(other)
    assert [name for name, _, _ in info.value.fields] == ["role_assignment_hash"]
    both = base_config(
        **{
            "combine: min": "  combine: mean",
            'pattern: "(to|recipient)$"': '    - { pattern: "(to|recipient|url)$", role: target }',
        }
    )
    with pytest.raises(ConfigDriftError) as info:
        certificate.check_config(both)
    assert [name for name, _, _ in info.value.fields] == [
        "channels.combine",
        "role_assignment_hash",
    ]


# -----------------------------------------------------------------------------------
# Roles and lifecycle
# -----------------------------------------------------------------------------------


def test_unknown_role_raises_with_rule_id(certificate: Certificate) -> None:
    with pytest.raises(UnknownRoleError) as info:
        certificate.role_certificate(ArgumentRole.COMMAND)
    assert info.value.rule_id == "unknown_role"
    assert "command" in str(info.value)
    assert certificate.missing_roles([ArgumentRole.TARGET]) == ()
    assert certificate.missing_roles(
        [ArgumentRole.CONTROL, ArgumentRole.COMMAND, ArgumentRole.TARGET, ArgumentRole.COMMAND]
    ) == (ArgumentRole.COMMAND, ArgumentRole.CONTROL)
    assert certificate.role_certificate(ArgumentRole.TARGET).role is ArgumentRole.TARGET


def test_status_transitions_reseal_and_never_go_back(certificate: Certificate) -> None:
    expired = certificate.with_status(CertStatus.EXPIRED, "horizon of 5000 gated calls reached")
    assert expired.status is CertStatus.EXPIRED
    assert not expired.in_force
    assert expired.status_reason == "horizon of 5000 gated calls reached"
    assert expired.cert_id == certificate.cert_id
    assert expired.version == certificate.version
    assert expired.verify_hash()
    assert expired.content_hash != certificate.content_hash
    assert Certificate.loads(expired.dumps()) == expired
    recert = certificate.with_status(CertStatus.RECERTIFY, "  shift on role target, window 7  ")
    assert recert.status_reason == "shift on role target, window 7"
    with pytest.raises(AssumptionViolationError, match="recertify"):
        expired.with_status(CertStatus.CERTIFIED, "undo")
    with pytest.raises(AssumptionViolationError, match="reason"):
        certificate.with_status(CertStatus.EXPIRED, "   ")
    with pytest.raises(AssumptionViolationError, match="expired or recertify"):
        certificate.with_status(CertStatus.UNCERTIFIABLE_N, "nope")


def test_dataclass_invariants(certificate: Certificate) -> None:
    target = certificate.roles[ArgumentRole.TARGET]
    with pytest.raises(AssumptionViolationError, match="certificate-level status"):
        replace(target, status=CertStatus.EXPIRED)
    with pytest.raises(AssumptionViolationError, match="threshold must be present iff"):
        replace(target, status=CertStatus.UNCERTIFIABLE_DATA)
    with pytest.raises(AssumptionViolationError, match="errors_at_threshold"):
        replace(target, errors_at_threshold=target.n_cleared_at_threshold + 1)
    with pytest.raises(AssumptionViolationError, match="n_needed"):
        replace(target, n_needed=0)
    with pytest.raises(AssumptionViolationError, match="role status, not a certificate"):
        replace(certificate, status=CertStatus.UNCERTIFIABLE_RATE, status_reason="x")
    with pytest.raises(AssumptionViolationError, match="status_reason"):
        replace(certificate, status=CertStatus.EXPIRED)
    with pytest.raises(AssumptionViolationError, match="at least one role"):
        replace(certificate, roles={})
    with pytest.raises(AssumptionViolationError, match="holds a certificate for"):
        replace(certificate, roles={ArgumentRole.COMMAND: target})
    with pytest.raises(AssumptionViolationError, match="hex SHA-256"):
        replace(certificate, channel_config_hash="abc")
    with pytest.raises(AssumptionViolationError, match="calibration_window"):
        replace(certificate, calibration_window=("2026-11-01", ""))
    with pytest.raises(AssumptionViolationError, match="horizon_calls"):
        replace(certificate, horizon_calls=0)
    with pytest.raises(AssumptionViolationError, match="version"):
        replace(certificate, version=0)
    assert isinstance(target, RoleCertificate)


def test_certificate_with_no_certified_role_round_trips(config: ClearanceConfig) -> None:
    """Regression: an empty α sum used to be the integer 0, so the sealed hash covered ``0``
    while a reload parsed ``0.0``, and no all-uncertifiable certificate could be loaded."""
    rng = np.random.default_rng(seed_from("no certified role"))
    data = {ArgumentRole.CREDENTIAL: (rng.random(23), np.zeros(23, dtype=np.int64))}
    result = calibrate_roles(data, config.roles.as_mapping(), config.delta)
    cert = build_certificate(result, config, calibration_window=WINDOW, cert_id="01NOCERT")
    assert cert.certified_roles == ()
    assert cert.action_level_bound == 0.0
    assert isinstance(cert.action_level_bound, float)
    assert Certificate.loads(cert.dumps()) == cert
    assert Certificate.from_json(json.loads(cert.dumps())).verify_hash()

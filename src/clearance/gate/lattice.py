"""The verdict lattice: seven ordered rules, first match wins (BUILD_SPEC §7, Phase 2.2).

| # | rule_id              | condition                                            | outcome       |
|---|----------------------|------------------------------------------------------|---------------|
| 1 | cert_hash_mismatch   | certificate content_hash does not verify             | raise         |
| 2 | config_drift         | channel or role-assignment hash differs from cert's  | raise         |
| 3 | unknown_role         | a role on the call is absent from the certificate    | raise         |
| 4 | cert_expired         | certificate status is EXPIRED or RECERTIFY           | HOLD          |
| 5 | role_uncertifiable   | a role on the call is uncertifiable                  | UNCERTIFIABLE |
| 6 | role_below_threshold | a certified role on the call scores below threshold  | HOLD          |
| 7 | all_clear            | every role on the call is certified and at/above     | CLEAR         |

Rule 5 before rule 6 is the entire ethical content of the tool: a role with a high score and no
certificate is not "probably fine", it is uncertified. The order is data (``RULES``) and a test
asserts it. The lattice reads ``Evidence`` and nothing else: no call, no file, no clock, no
model (Hard Rules 1 and 7).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from clearance.errors import AssumptionViolationError
from clearance.model.certificate import (
    CertificateHashError,
    CertStatus,
    ConfigDriftError,
    RoleCertificate,
    UnknownRoleError,
)
from clearance.model.verdict import Decision, Evidence, RoleEvidence, Verdict

type Outcome = Verdict | None
"""``None`` means the rule raises instead of deciding."""


@dataclass(frozen=True, slots=True)
class Rule:
    order: int
    rule_id: str
    outcome: Outcome
    condition: str
    """The §7 wording, for documentation and the verdict block."""

    matches: Callable[[Evidence], bool]


def _hash_mismatch(e: Evidence) -> bool:
    return not e.certificate_hash_verified


def _config_drift(e: Evidence) -> bool:
    return bool(e.config_drift)


def _unknown_role(e: Evidence) -> bool:
    return bool(e.unknown_roles)


def _cert_expired(e: Evidence) -> bool:
    return e.certificate_status in (CertStatus.EXPIRED, CertStatus.RECERTIFY)


def _role_uncertifiable(e: Evidence) -> bool:
    return bool(e.uncertifiable_roles)


def _role_below_threshold(e: Evidence) -> bool:
    return bool(e.below_threshold_roles)


def _all_clear(e: Evidence) -> bool:
    present = [ev for ev in e.per_role.values() if ev.present]
    return all(ev.cleared for ev in present)


RULES: tuple[Rule, ...] = (
    Rule(1, "cert_hash_mismatch", None, "certificate content_hash does not verify", _hash_mismatch),
    Rule(
        2,
        "config_drift",
        None,
        "channel_config_hash or role_assignment_hash differs from the certificate's",
        _config_drift,
    ),
    Rule(
        3,
        "unknown_role",
        None,
        "a role on the call is absent from the certificate entirely",
        _unknown_role,
    ),
    Rule(
        4,
        "cert_expired",
        Verdict.HOLD,
        "certificate status is EXPIRED or RECERTIFY",
        _cert_expired,
    ),
    Rule(
        5,
        "role_uncertifiable",
        Verdict.UNCERTIFIABLE,
        "a role present on the call is uncertifiable (floor, frontier or data)",
        _role_uncertifiable,
    ),
    Rule(
        6,
        "role_below_threshold",
        Verdict.HOLD,
        "a CERTIFIED role present has score < threshold",
        _role_below_threshold,
    ),
    Rule(
        7,
        "all_clear",
        Verdict.CLEAR,
        "every role present is CERTIFIED and at/above threshold",
        _all_clear,
    ),
)

RULE_IDS: tuple[str, ...] = tuple(rule.rule_id for rule in RULES)
RAISING_RULE_IDS: tuple[str, ...] = tuple(rule.rule_id for rule in RULES if rule.outcome is None)


def rule(rule_id: str) -> Rule:
    for candidate in RULES:
        if candidate.rule_id == rule_id:
            return candidate
    raise KeyError(rule_id)


def first_match(evidence: Evidence) -> Rule:
    """The first rule whose condition holds. Rule 7 is the fall-through, so there is always one."""
    for candidate in RULES:
        if candidate.matches(evidence):
            return candidate
    raise AssumptionViolationError("the lattice has no fall-through rule")  # pragma: no cover


def apply(evidence: Evidence) -> Decision:
    """Evaluate the lattice. Rules 1-3 raise ``LatticeError`` subclasses carrying their rule_id."""
    matched = first_match(evidence)
    if matched.rule_id == "cert_hash_mismatch":
        raise CertificateHashError(
            f"certificate {evidence.certificate_id} v{evidence.certificate_version}: content_hash "
            f"{evidence.certificate_hash[:12]}… does not match its content. The certificate was "
            "altered after it was written; Clearance will not decide under it (Hard Rule 8)"
        )
    if matched.rule_id == "config_drift":
        raise ConfigDriftError(
            evidence.certificate_id,
            [(d.field, d.certificate_value, d.gate_value) for d in evidence.config_drift],
        )
    if matched.rule_id == "unknown_role":
        raise UnknownRoleError(evidence.certificate_id, evidence.unknown_roles)
    if matched.outcome is None:  # pragma: no cover
        raise AssumptionViolationError(f"rule {matched.rule_id} raises but has no exception")
    reasons = _reasons(matched, evidence)
    return Decision(
        verdict=matched.outcome,
        rule_id=matched.rule_id,
        evidence=replace(evidence, reasons=reasons),
    )


def _reasons(matched: Rule, evidence: Evidence) -> tuple[str, ...]:
    if matched.rule_id == "cert_expired":
        why = evidence.certificate_status_reason or "no reason recorded"
        headline = (
            f"certificate {evidence.certificate_id} v{evidence.certificate_version} is "
            f"{evidence.certificate_status.value}: {why}"
        )
        return (headline, "an expired or recertify certificate cannot clear anything (Hard Rule 6)")
    if matched.rule_id == "role_uncertifiable":
        return tuple(
            _uncertifiable_reason(evidence.per_role[role]) for role in evidence.uncertifiable_roles
        )
    if matched.rule_id == "role_below_threshold":
        return tuple(
            _below_reason(evidence.per_role[role]) for role in evidence.below_threshold_roles
        )
    return ()


def _uncertifiable_reason(ev: RoleEvidence) -> str:
    cert = ev.certificate
    if cert is None:  # pragma: no cover
        raise AssumptionViolationError("uncertifiable role without a certificate entry")
    return describe_uncertifiable(cert)


def describe_uncertifiable(cert: RoleCertificate) -> str:
    """One sentence per uncertifiable status, from the certificate's own numbers."""
    role = cert.role.value
    if cert.status is CertStatus.UNCERTIFIABLE_N:
        return (
            f"role {role} has {cert.n_cal} labeled runs; at its δ share the smallest selective "
            f"error rate a certificate can state with {cert.n_cal} runs is {cert.floor_alpha:.3f}, "
            f"and the budget is {cert.alpha:g}. {cert.more_needed} more labeled runs with zero "
            f"observed errors would reach the floor ({cert.n_needed} in all)"
        )
    if cert.status is CertStatus.UNCERTIFIABLE_RATE:
        return (
            f"role {role} has an observed base error rate of {cert.base_error_rate:.3f}; any "
            f"certificate at budget {cert.alpha:g} must hold at least {cert.min_hold_fraction:.1%} "
            "of its calls, below the automation this configuration calls useful. No amount of "
            "data changes that: lower the base rate or raise the budget"
        )
    if cert.status is CertStatus.UNCERTIFIABLE_DATA:
        return (
            f"role {role} has {cert.n_cal} labeled runs, above the floor, but no threshold "
            f"certified at budget {cert.alpha:g}: the observed errors among the cleared runs are "
            "too many for this sample. More labeled runs from the same scorer may fix it; "
            "`clearance provision` says how many"
        )
    raise AssumptionViolationError(  # pragma: no cover
        f"role {role} has status {cert.status.value}, which is not uncertifiable"
    )


def _below_reason(ev: RoleEvidence) -> str:
    if ev.score is None or ev.threshold is None:  # pragma: no cover
        raise AssumptionViolationError("rule 6 matched a role without a score or a threshold")
    weakest = ev.weakest
    tail = (
        f" (weakest channel {weakest.channel}={weakest.score:.2f} on argument {weakest.argument})"
        if weakest is not None
        else ""
    )
    return (
        f"role {ev.role.value} scored {ev.score:.2f}, below its threshold {ev.threshold:.2f}{tail}"
    )

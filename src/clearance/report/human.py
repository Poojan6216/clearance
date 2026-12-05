"""The human verdict block, in the BUILD_SPEC §2 shape (Phase 2.5).

This module formats; it computes nothing. Every number it prints is a field of the ``Decision``
or the ``Certificate`` it is handed, and two AST tests fail the build if an arithmetic operator,
a numeric comparison or a computing builtin ever appears here. The reason is Hard Rule 7: the
block must be a faithful picture of the decision, never a second opinion about it.

Nothing printed here is an argument value or a piece of context (Hard Rule 9): the inputs do
not carry any.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from clearance.errors import LatticeError
from clearance.model.calls import ArgumentRole
from clearance.model.certificate import Certificate, CertStatus, RoleCertificate
from clearance.model.verdict import Decision, RoleEvidence, Verdict

DASH = "—"
PVALUE_NAMES: Mapping[str, str] = {
    "exact": "exact binomial",
    "hoeffding_bentkus": "Hoeffding-Bentkus",
}
STATUS_NAMES: Mapping[CertStatus, str] = {
    CertStatus.UNCERTIFIABLE_N: "UNCERTIFIABLE",
    CertStatus.UNCERTIFIABLE_RATE: "UNCERTIFIABLE",
    CertStatus.UNCERTIFIABLE_DATA: "UNCERTIFIABLE",
}
UNION_NOTE = "union over roles; assumes a role's error is not made likelier by the others clearing"


def _header(tool_name: str, verdict: str) -> str:
    return f"action: {tool_name:<28}verdict={verdict}"


def _row(role: str, score: str, threshold: str, alpha: str, n_cal: str, verdict: str) -> str:
    return f"  {role:<12}{score:<8}{threshold:<12}{alpha:<14}{n_cal:<8}{verdict}".rstrip()


TABLE_HEADER = _row("role", "score", "threshold", "certified α", "n_cal", "verdict")


def _role_rows(decision: Decision) -> list[str]:
    """Roles on the call first, in taxonomy order, then the certificate's absent roles as n/a."""
    evidence = decision.evidence
    present = [r for r in ArgumentRole if r in evidence.per_role and evidence.per_role[r].present]
    absent = [
        r for r in ArgumentRole if r in evidence.per_role and not evidence.per_role[r].present
    ]
    rows = [TABLE_HEADER]
    rows.extend(_present_row(evidence.per_role[role]) for role in present)
    rows.extend(_absent_row(evidence.per_role[role]) for role in absent)
    return rows


def _present_row(ev: RoleEvidence) -> str:
    cert = ev.certificate
    score = f"{ev.score:.2f}" if ev.score is not None else DASH
    if cert is None:
        return _row(ev.role.value, score, "(unknown)", DASH, DASH, "ERROR")
    alpha = f"{cert.alpha:.3f}"
    n_cal = f"{cert.n_cal}"
    if not cert.certified:
        return _row(ev.role.value, score, "(none)", alpha, n_cal, STATUS_NAMES[cert.status])
    threshold = f"≥ {cert.threshold:.2f}"
    if ev.cleared:
        return _row(ev.role.value, score, threshold, alpha, n_cal, "clear")
    weakest = ev.weakest
    note = f"HOLD  ← {weakest.channel}={weakest.score:.2f}" if weakest is not None else "HOLD"
    return _row(ev.role.value, score, threshold, alpha, n_cal, note)


def _absent_row(ev: RoleEvidence) -> str:
    return _row(ev.role.value, DASH, "(no args)", DASH, DASH, "n/a")


def _certificate_line(certificate: Certificate) -> str:
    first, last = certificate.calibration_window
    method = PVALUE_NAMES[certificate.pvalue_kind]
    return (
        f"- certificate: LTT, {method}, δ={certificate.delta:g}, "
        f"calibrated {first[:10]}..{last[:10]}, id {certificate.cert_id} v{certificate.version}"
    )


def _bound_line(decision: Decision) -> str | None:
    evidence = decision.evidence
    if evidence.action_level_bound is None:
        return None
    if evidence.action_level_source == "action_certificate":
        union = f"{evidence.union_bound:.3f}" if evidence.union_bound is not None else DASH
        alpha = f"{evidence.action_level_bound:.3f}"
        return (
            f"- action-level error bound (action-level certificate, α={alpha}; "
            f"union over roles would say ≤ {union}): ≤ {alpha}"
        )
    return f"- action-level error bound ({UNION_NOTE}): ≤ {evidence.action_level_bound:.3f}"


def _status_line(certificate: Certificate) -> str | None:
    if certificate.in_force:
        return None
    reason = (
        certificate.status_reason if certificate.status_reason is not None else "no reason recorded"
    )
    return f"- certificate status: {certificate.status.value} — {reason}"


def _uncertifiable_bullets(decision: Decision, certificate: Certificate) -> list[str]:
    roles = decision.evidence.uncertifiable_roles
    bullets: list[str] = []
    for role in roles:
        cert = certificate.roles[role]
        bullets.extend(_uncertifiable_bullet(cert))
    names = ", ".join(role.value for role in roles)
    noun = "role" if roles[1:] == () else "roles"
    bullets.append(f"- Clearance will not clear this action. It cannot certify the {noun} {names}.")
    bullets.append("- This is not a statement about the agent. The agent may be perfect. There is")
    bullets.append("  not enough evidence to say so at the budget you asked for.")
    return bullets


def _uncertifiable_bullet(cert: RoleCertificate) -> list[str]:
    role = cert.role.value
    n, alpha = cert.n_cal, f"{cert.alpha:g}"
    if cert.status is CertStatus.UNCERTIFIABLE_N:
        share = f"{cert.delta_share:.3f}"
        return [
            f"- role `{role}` has {n} labeled runs. At its δ share of {share} the",
            f"  smallest selective error rate this certificate can state with {n} runs is",
            f"  {cert.floor_alpha:.3f}. Your budget for this role is {alpha}.",
        ]
    if cert.status is CertStatus.UNCERTIFIABLE_RATE:
        hold = f"{cert.min_hold_fraction:.1%}"
        return [
            f"- role `{role}` has an observed base error rate of {cert.base_error_rate:.3f} over",
            f"  {n} labeled runs. Any certificate at budget {alpha} must hold at least",
            f"  {hold} of its calls, below the automation this configuration calls",
            "  useful. No amount of data changes that: lower the base rate or raise the budget.",
        ]
    return [
        f"- role `{role}` has {n} labeled runs, above the floor, but no threshold certified",
        f"  at budget {alpha}: the observed errors among the cleared runs are too many for this",
        "  sample. More labeled runs from the same scorer may fix it.",
    ]


def _provision_hint(cert: RoleCertificate, certificate: Certificate) -> list[str]:
    role = cert.role.value
    command = (
        f"  clearance provision --role {role} --alpha {cert.alpha:g} --delta {certificate.delta:g}"
    )
    if cert.status is CertStatus.UNCERTIFIABLE_RATE:
        verdict = (
            f"    -> no sample size reaches budget {cert.alpha:g} at base error rate "
            f"{cert.base_error_rate:.3f}; lower the base rate or raise the budget"
        )
        return [command, verdict]
    if cert.status is CertStatus.UNCERTIFIABLE_DATA:
        return [
            command,
            f"    -> the floor ({cert.n_needed} runs) is met; the expected sample size comes from",
            "       the observed score distribution, which `provision` resamples",
        ]
    verdict = (
        f"    -> minimum {cert.n_needed} labeled runs with zero observed errors; "
        f"{cert.more_needed} more needed"
    )
    return [command, verdict]


def _hold_reasons(decision: Decision) -> list[str]:
    evidence = decision.evidence
    if decision.rule_id == "cert_expired":
        status = evidence.certificate_status.value
        why = evidence.certificate_status_reason or "no reason recorded"
        headline = (
            f"HOLD for human. Reason: certificate {evidence.certificate_id} "
            f"v{evidence.certificate_version} is {status}: {why}."
        )
        return [
            headline,
            "  An expired or recertify certificate cannot clear anything. Recertify with",
            "  `clearance recertify --reason ...`.",
        ]
    lines: list[str] = []
    for role in evidence.below_threshold_roles:
        ev = evidence.per_role[role]
        lines.append(_below_reason(ev))
    first = lines[0] if lines else "HOLD for human."
    rest = [f"  {line}" for line in lines[1:]]
    return [f"HOLD for human. Reason: {first}", *rest]


def _below_reason(ev: RoleEvidence) -> str:
    cert = ev.certificate
    threshold = f"{cert.threshold:.2f}" if cert is not None and cert.threshold is not None else DASH
    weakest = ev.weakest
    if weakest is not None:
        return (
            f"{ev.role.value}.{weakest.channel}={weakest.score:.2f} on argument "
            f'"{weakest.argument}" (role score {ev.score:.2f}, '
            f"below the certified threshold {threshold})."
        )
    return f"{ev.role.value} scored {ev.score:.2f}, below the certified threshold {threshold}."


def render_verdict(
    decision: Decision,
    certificate: Certificate,
    *,
    tool_name: str,
    monitor_line: str | None = None,
    extra_lines: Sequence[str] = (),
) -> str:
    """The §2 verdict block. ``monitor_line`` is the runtime's exchangeability-monitor status, when
    it has one; ``extra_lines`` are appended by the caller (for example provisioning output)."""
    lines = [_header(tool_name, decision.verdict.value.upper()), *_role_rows(decision), ""]
    if decision.verdict is Verdict.CLEAR:
        bullets = [_certificate_line(certificate), _bound_line(decision)]
        if monitor_line is not None:
            bullets.append(f"- exchangeability monitor: {monitor_line}")
        lines.extend(b for b in bullets if b is not None)
        lines.append("")
        lines.append("CLEAR. Executing without review.")
    elif decision.verdict is Verdict.UNCERTIFIABLE:
        lines.extend(_uncertifiable_bullets(decision, certificate))
        lines.append("")
        lines.append("HOLD for human (uncertifiable). To make this decidable:")
        for role in decision.evidence.uncertifiable_roles:
            lines.extend(_provision_hint(certificate.roles[role], certificate))
    else:
        status = _status_line(certificate)
        if status is not None:
            lines.extend([_certificate_line(certificate), status, ""])
        lines.extend(_hold_reasons(decision))
    if extra_lines:
        lines.append("")
        lines.extend(extra_lines)
    return "\n".join(lines).rstrip("\n")


def render_error(error: LatticeError, *, tool_name: str) -> str:
    """The block for a lattice rule that raised: no verdict, the rule, and the message."""
    lines = [
        _header(tool_name, f"REFUSED ({error.rule_id})"),
        f"  {error}",
        "",
        "No verdict. Clearance refused to decide under this certificate and configuration; the",
        "message above names what to fix. Nothing was cleared.",
    ]
    return "\n".join(lines)

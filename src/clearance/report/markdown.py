"""Render a ``LedgerReport`` as plain text, as a PR comment (markdown) or as a RESULTS fragment.

Every figure comes from the report; this module adds words, never numbers. Rates that have no
denominator are printed as "n/a (0 ...)" rather than left out, so the absence is visible.
"""

from __future__ import annotations

from dataclasses import dataclass

from clearance.runtime.report_run import LedgerReport


def _pct(value: float | None, numerator: int, denominator: int, what: str) -> str:
    if value is None:
        return f"n/a (0 {what})"
    return f"{value:.1%} ({numerator} / {denominator} {what})"


@dataclass(frozen=True, slots=True)
class _Figures:
    """The report's rates, formatted once for every renderer."""

    automation: str
    review_load: str
    realized_error: str
    base_error: str

    @classmethod
    def of(cls, r: LedgerReport) -> _Figures:
        return cls(
            automation=_pct(r.automation_rate, r.cleared, r.decided, "decided actions CLEAR"),
            review_load=_pct(
                r.review_load, r.held + r.uncertifiable, r.decided, "held or uncertifiable"
            ),
            realized_error=_pct(
                r.realized_error, r.cleared_wrong, r.audited_cleared, "audited CLEARed actions"
            ),
            base_error=_pct(
                r.base_error_among_audited,
                r.decided_wrong,
                r.audited_decided,
                "audited decisions wrong",
            ),
        )


def _window_line(report: LedgerReport) -> str:
    w = report.window
    if w.since is None:
        return f"window: all records (through {w.until})"
    return f"window: {w.label} ({w.since} .. {w.until})"


def _certificate_status(use_status: str | None, superseded_by: int | None) -> str:
    status = use_status or "file not found"
    if superseded_by is not None:
        status += f", superseded by v{superseded_by}"
    return status


def render_text(report: LedgerReport) -> str:
    f = _Figures.of(report)
    unaudited = (
        f"; {report.unaudited_cleared} CLEARed action(s) not yet audited"
        if report.unaudited_cleared
        else ""
    )
    lines = [
        f"clearance report — {report.ledger_path}",
        _window_line(report),
        (
            f"records: {report.records_in_window} of {report.records_total}  "
            f"captures={report.captures}  labels={report.labels}  "
            f"verdicts={report.decided + report.refused}"
        ),
        "",
        f"automation rate at certified budgets:  {f.automation}",
        f"human-review load:                     {f.review_load}",
        f"realized error among CLEARed actions:  {f.realized_error}{unaudited}",
        f"refusals (configuration or integrity): {report.refused}",
    ]
    if report.held_by_rule:
        rules = "  |  ".join(f"{rule} {n}" for rule, n in report.held_by_rule.items())
        lines.append(f"held, by rule:  {rules}")
    if report.held_by_role:
        roles = "  |  ".join(f"{role} {n}" for role, n in report.held_by_role.items())
        lines.append(f"held below threshold, by role:  {roles}")
    elif report.held_by_role is None:
        lines.append("held below threshold, by role:  unavailable (see notes)")
    lines += [
        "",
        'baseline "review everything":        automation 0.0%, realized error 0.0% (by definition)',
        f'baseline "auto-approve everything":  automation 100.0%, realized error {f.base_error}',
        "",
    ]
    if report.certificates:
        lines.append("certificates that decided:")
        for use in report.certificates:
            roles = ""
            if use.on_disk:
                roles = (
                    f"  certified {', '.join(use.certified_roles) or 'none'}; "
                    f"uncertifiable {', '.join(use.uncertified_roles) or 'none'}"
                )
            lines.append(
                f"  {use.label}  {use.verdicts} verdict(s)  "
                f"status={_certificate_status(use.status, use.superseded_by)}  "
                f"hash={use.content_hash[:12]}…{roles}"
            )
    if report.certifications:
        lines.append("certifications in window:")
        for cert in report.certifications:
            sup = f" supersedes v{cert.supersedes_version};" if cert.supersedes_version else ""
            lines.append(
                f"  {cert.ts}  {cert.cert_id} v{cert.version}:{sup} {cert.reason}  "
                f"(certified: {cert.certified_roles or 'none'}; uncertifiable: "
                f"{cert.uncertified_roles or 'none'})"
            )
    lines.extend(f"PROBLEM: {problem}" for problem in report.problems)
    lines.extend(f"note: {note}" for note in report.notes)
    return "\n".join(lines).rstrip("\n")


def render_markdown(report: LedgerReport) -> str:
    """A PR comment: a summary table, the holds, the certificates, the problems."""
    f = _Figures.of(report)
    lines = [
        "## Clearance report",
        "",
        f"`{report.ledger_path}` — {_window_line(report)}",
        "",
        "| metric | value |",
        "|---|---|",
        f"| automation rate at certified budgets | {f.automation} |",
        f"| human-review load | {f.review_load} |",
        f"| realized error among CLEARed actions | {f.realized_error} |",
        f"| CLEARed actions not yet audited | {report.unaudited_cleared} |",
        f"| refusals (configuration or integrity) | {report.refused} |",
        f"| records in window | {report.records_in_window} of {report.records_total} |",
        "",
    ]
    if report.held_by_rule:
        lines += ["| held, by rule | count |", "|---|---|"]
        lines += [f"| {rule} | {n} |" for rule, n in report.held_by_rule.items()]
        lines.append("")
    if report.held_by_role:
        lines += ["| held below threshold, by role | count |", "|---|---|"]
        lines += [f"| {role} | {n} |" for role, n in report.held_by_role.items()]
        lines.append("")
    if report.certificates:
        lines += [
            "| certificate | verdicts | status | certified roles | uncertifiable roles |",
            "|---|---|---|---|---|",
        ]
        for use in report.certificates:
            lines.append(
                f"| `{use.label}` | {use.verdicts} | "
                f"{_certificate_status(use.status, use.superseded_by)} | "
                f"{', '.join(use.certified_roles) or '—'} | "
                f"{', '.join(use.uncertified_roles) or '—'} |"
            )
        lines.append("")
    if report.certifications:
        lines += ["Certifications in window:", ""]
        for cert in report.certifications:
            sup = f" (supersedes v{cert.supersedes_version})" if cert.supersedes_version else ""
            lines.append(f"- {cert.ts} — `{cert.cert_id}` v{cert.version}{sup}: {cert.reason}")
        lines.append("")
    if report.problems:
        lines += ["**Problems**", ""]
        lines += [f"- {problem}" for problem in report.problems]
        lines.append("")
    if report.notes:
        lines += [f"> {note}" for note in report.notes]
        lines.append("")
    lines.append(
        "Baselines: review everything — automation 0.0%; auto-approve everything — realized "
        f"error {f.base_error}. Every figure is a count over ledger records; nothing is estimated."
    )
    return "\n".join(lines).rstrip("\n")


def render_results_fragment(report: LedgerReport) -> str:
    """The compact block RESULTS.md includes: one table, no prose."""
    automation = _pct(report.automation_rate, report.cleared, report.decided, "CLEAR")
    realized = _pct(report.realized_error, report.cleared_wrong, report.audited_cleared, "audited")
    header = (
        "| ledger | window | decided | CLEAR | HOLD | UNCERTIFIABLE | refused | automation | "
        "realized error (audited) |"
    )
    row = (
        f"| `{report.ledger_path}` | {report.window.label} | {report.decided} | "
        f"{report.cleared} | {report.held} | {report.uncertifiable} | {report.refused} | "
        f"{automation} | {realized} |"
    )
    return "\n".join([header, "|---|---|---|---|---|---|---|---|---|", row])

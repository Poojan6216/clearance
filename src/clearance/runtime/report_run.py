"""``clearance report``: what the ledger says happened, over a window, with nothing added.

Every number here is a count over ledger records: verdicts by kind, the automation rate at the
certified budgets (CLEAR over decided), the human-review load (HOLD + UNCERTIFIABLE over
decided), holds by rule and by the role that fell below its threshold, the realized error among
CLEARed actions whose every argument was later labelled (the audited ones; the unaudited are
counted, not assumed), the certificates that decided and whether a later version superseded
them, and the certifications in the window with their reasons.

Refusals (a rule that raised) are counted but are not decisions: they are configuration or
integrity problems and sit outside the automation rate. The window is relative to the newest
record in the ledger, not the wall clock, so a report over the same ledger renders the same.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from clearance.errors import ClearanceError
from clearance.gate.engine import assemble
from clearance.ledger.log import Ledger, LedgerRecord, RecordKind
from clearance.ledger.replay import CertificateStore, ReplayError, gate_config_for, recorded_paths
from clearance.logs import get_logger
from clearance.model.certificate import DEFAULT_CERTS_DIR, Certificate
from clearance.model.verdict import Verdict
from clearance.runtime.certify import latest_labels
from clearance.runtime.gate_run import REFUSED

log = get_logger("report")

_WINDOW = re.compile(r"^(\d+)([hdw])$")
_UNITS = {"h": "hours", "d": "days", "w": "weeks"}


class ReportError(ClearanceError):
    """The report cannot be computed as asked."""


def parse_window(text: str) -> timedelta | None:
    """``all`` or ``<n>h`` / ``<n>d`` / ``<n>w``."""
    if text.strip().lower() == "all":
        return None
    match = _WINDOW.match(text.strip().lower())
    if match is None:
        raise ReportError(
            f"--window must be 'all' or a count with h, d or w (e.g. 30d), got {text!r}"
        )
    count, unit = int(match.group(1)), match.group(2)
    if count <= 0:
        raise ReportError("--window must be positive")
    return timedelta(**{_UNITS[unit]: count})


@dataclass(frozen=True, slots=True)
class Window:
    label: str
    since: str | None
    """ISO timestamp; records at or after it are in. ``None`` means everything."""
    until: str
    """The newest record's timestamp: the report's 'now'."""


@dataclass(frozen=True, slots=True)
class CertificateUse:
    cert_id: str
    version: int
    content_hash: str
    verdicts: int
    status: str | None
    certified_roles: tuple[str, ...]
    uncertified_roles: tuple[str, ...]
    superseded_by: int | None
    on_disk: bool

    @property
    def label(self) -> str:
        return f"{self.cert_id} v{self.version}"


@dataclass(frozen=True, slots=True)
class Certification:
    ts: str
    cert_id: str
    version: int
    reason: str
    supersedes_version: int | None
    certified_roles: str
    uncertified_roles: str


@dataclass(frozen=True, slots=True)
class LedgerReport:
    ledger_path: str
    window: Window
    records_total: int
    records_in_window: int
    captures: int
    labels: int
    verdicts: Mapping[str, int]
    held_by_rule: Mapping[str, int]
    held_by_role: Mapping[str, int] | None
    """Below-threshold holds by role; ``None`` when a certificate file was not available."""
    audited_cleared: int
    cleared_wrong: int
    unaudited_cleared: int
    audited_decided: int
    decided_wrong: int
    certificates: tuple[CertificateUse, ...]
    certifications: tuple[Certification, ...]
    notes: tuple[str, ...] = field(default=())

    @property
    def cleared(self) -> int:
        return self.verdicts.get(Verdict.CLEAR.value, 0)

    @property
    def held(self) -> int:
        return self.verdicts.get(Verdict.HOLD.value, 0)

    @property
    def uncertifiable(self) -> int:
        return self.verdicts.get(Verdict.UNCERTIFIABLE.value, 0)

    @property
    def refused(self) -> int:
        return self.verdicts.get(REFUSED, 0)

    @property
    def decided(self) -> int:
        return self.cleared + self.held + self.uncertifiable

    @property
    def automation_rate(self) -> float | None:
        return self.cleared / self.decided if self.decided else None

    @property
    def review_load(self) -> float | None:
        return (self.held + self.uncertifiable) / self.decided if self.decided else None

    @property
    def realized_error(self) -> float | None:
        return self.cleared_wrong / self.audited_cleared if self.audited_cleared else None

    @property
    def base_error_among_audited(self) -> float | None:
        """What auto-approving everything would have realized, on the audited decisions."""
        return self.decided_wrong / self.audited_decided if self.audited_decided else None

    @property
    def problems(self) -> tuple[str, ...]:
        """What a CI gate would fail on: a deciding certificate not in force, or superseded."""
        out: list[str] = []
        for use in self.certificates:
            if use.status is not None and use.status != "certified":
                out.append(f"certificate {use.label} is {use.status}")
            if use.superseded_by is not None:
                out.append(f"certificate {use.label} was superseded by v{use.superseded_by}")
        return tuple(out)


def _ts(record: LedgerRecord) -> datetime:
    return datetime.fromisoformat(record.ts)


def summarize_ledger(
    ledger: Ledger,
    *,
    window: str = "all",
    certs_dir: Path = DEFAULT_CERTS_DIR,
    store: CertificateStore | None = None,
) -> LedgerReport:
    """Count what the ledger records inside the window. Reads everything, writes nothing."""
    span = parse_window(window)
    ledger.verify()
    records = list(ledger)
    if not records:
        raise ReportError(
            f"{ledger.path} is empty: nothing to report. `clearance capture` records calls and "
            "`clearance gate` records verdicts; pass --ledger PATH if the ledger is elsewhere"
        )
    until = records[-1].ts
    since = (_ts(records[-1]) - span).isoformat(timespec="milliseconds") if span else None
    in_window = [r for r in records if since is None or _ts(r) >= datetime.fromisoformat(since)]
    labels = latest_labels(ledger)
    paths = recorded_paths(ledger)
    if store is None:
        store = CertificateStore(certs_dir, paths)

    verdicts: dict[str, int] = {}
    held_by_rule: dict[str, int] = {}
    held_by_role: dict[str, int] = {}
    role_breakdown_ok = True
    audited_cleared = cleared_wrong = unaudited_cleared = 0
    audited_decided = decided_wrong = 0
    uses: dict[tuple[str, int], tuple[str, int]] = {}
    certifications: list[Certification] = []
    latest_version: dict[str, int] = {}
    captures = n_labels = 0
    notes: list[str] = []
    if not any(r.kind is RecordKind.VERDICT for r in in_window):
        notes.append(
            "no verdicts in this window: nothing has been gated yet. `clearance gate "
            "--certificate CERT --trace TRACE` records one verdict per call"
        )

    for record in records:
        if record.kind is RecordKind.CERTIFICATE and record.certificate_id is not None:
            version = record.meta.get("version")
            if isinstance(version, int):
                latest_version[record.certificate_id] = max(
                    latest_version.get(record.certificate_id, 0), version
                )

    for record in in_window:
        if record.kind is RecordKind.CAPTURE:
            captures += 1
        elif record.kind is RecordKind.LABEL:
            n_labels += 1
        elif record.kind is RecordKind.CERTIFICATE and record.certificate_id is not None:
            version = record.meta.get("version")
            supersedes = record.meta.get("supersedes_version")
            certifications.append(
                Certification(
                    ts=record.ts,
                    cert_id=record.certificate_id,
                    version=version if isinstance(version, int) else 0,
                    reason=str(record.meta.get("reason") or ""),
                    supersedes_version=supersedes if isinstance(supersedes, int) else None,
                    certified_roles=str(record.meta.get("certified_roles") or ""),
                    uncertified_roles=str(record.meta.get("uncertified_roles") or ""),
                )
            )
        elif record.kind is RecordKind.VERDICT and record.verdict is not None:
            verdict = record.verdict
            verdicts[verdict] = verdicts.get(verdict, 0) + 1
            call = record.call
            cert_id = record.certificate_id
            version = record.meta.get("certificate_version")
            expected = record.meta.get("certificate_hash")
            if cert_id is not None and isinstance(version, int) and isinstance(expected, str):
                key = (cert_id, version)
                count = uses.get(key, (expected, 0))[1]
                uses[key] = (expected, count + 1)
            if verdict in (Verdict.HOLD.value, Verdict.UNCERTIFIABLE.value, REFUSED):
                rule = record.rule_id or "unknown"
                held_by_rule[rule] = held_by_rule.get(rule, 0) + 1
            if (
                verdict == Verdict.HOLD.value
                and record.rule_id == "role_below_threshold"
                and role_breakdown_ok
                and call is not None
                and cert_id is not None
                and isinstance(version, int)
                and isinstance(expected, str)
            ):
                try:
                    certificate = store.get(cert_id, version, expected, seq=record.seq)
                except ReplayError as exc:
                    role_breakdown_ok = False
                    notes.append(f"holds by role unavailable: {exc}")
                else:
                    gate, _ = gate_config_for(record, certificate)
                    evidence = assemble(call, certificate, gate)
                    for role in evidence.below_threshold_roles:
                        held_by_role[role.value] = held_by_role.get(role.value, 0) + 1
            if call is not None and verdict != REFUSED:
                outcome = _audit(call.call_id, [a.name for a in call.arguments], labels)
                if outcome is None:
                    if verdict == Verdict.CLEAR.value:
                        unaudited_cleared += 1
                else:
                    audited_decided += 1
                    decided_wrong += int(outcome)
                    if verdict == Verdict.CLEAR.value:
                        audited_cleared += 1
                        cleared_wrong += int(outcome)

    certificate_uses: list[CertificateUse] = []
    for (cert_id, version), (content_hash, count) in sorted(uses.items()):
        loaded: Certificate | None = None
        try:
            loaded = store.get(cert_id, version, content_hash, seq=-1)
        except ReplayError as exc:
            notes.append(f"certificate {cert_id} v{version}: {exc}")
        newest = latest_version.get(cert_id, version)
        certificate_uses.append(
            CertificateUse(
                cert_id=cert_id,
                version=version,
                content_hash=content_hash,
                verdicts=count,
                status=loaded.status.value if loaded is not None else None,
                certified_roles=(
                    tuple(r.value for r in loaded.certified_roles) if loaded is not None else ()
                ),
                uncertified_roles=(
                    tuple(r.value for r in loaded.uncertified_roles) if loaded is not None else ()
                ),
                superseded_by=newest if newest > version else None,
                on_disk=loaded is not None,
            )
        )

    report = LedgerReport(
        ledger_path=str(ledger.path),
        window=Window(window, since, until),
        records_total=len(records),
        records_in_window=len(in_window),
        captures=captures,
        labels=n_labels,
        verdicts=dict(sorted(verdicts.items())),
        held_by_rule=dict(sorted(held_by_rule.items(), key=lambda kv: (-kv[1], kv[0]))),
        held_by_role=(
            dict(sorted(held_by_role.items(), key=lambda kv: (-kv[1], kv[0])))
            if role_breakdown_ok
            else None
        ),
        audited_cleared=audited_cleared,
        cleared_wrong=cleared_wrong,
        unaudited_cleared=unaudited_cleared,
        audited_decided=audited_decided,
        decided_wrong=decided_wrong,
        certificates=tuple(certificate_uses),
        certifications=tuple(certifications),
        notes=tuple(notes),
    )
    log.info(
        "report computed",
        extra={
            "event": "report.done",
            "window": window,
            "records": len(in_window),
            "verdicts": report.verdicts,
        },
    )
    return report


def _audit(
    call_id: str, arguments: list[str], labels: Mapping[tuple[str, str], bool]
) -> bool | None:
    """``True`` if any labelled argument of a fully labelled call is wrong, ``False`` if none is,
    ``None`` when some argument has no label (the call is not audited)."""
    verdicts: list[bool] = []
    for name in arguments:
        correct = labels.get((call_id, name))
        if correct is None:
            return None
        verdicts.append(not correct)
    return any(verdicts)

"""``clearance certify``: Learn-Then-Test over the labelled ledger, a sealed certificate out.

The ledger is the only input. Every call it carries with scores, joined to the latest label for
each of its arguments, gives one (score, wrong) pair to that argument's role; the Mondrian
calibration (Phase 1.3) then certifies a threshold per role at its share of δ, or says why not.
The certificate is written, and a CERTIFICATE record with its id, version and content hash goes
into the ledger so the supersession chain starts here.

Refusals, all before anything is written: no labels; a labelled call that carries no scores
(scores are computed at capture, so the call must be captured again with scoring on); a labelled
call scored under a different channel configuration than the one certifying (its scores mean
something else); a label for a call the ledger does not have; and a ledger that already holds a
certificate, because recalibration is ``clearance recertify --reason``: it keeps the certificate
id, writes the next version, and records what superseded what and why (Hard Rule 8). Certificate
files are never rewritten: a verdict recorded under v1 replays under the v1 file forever.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from clearance.config import ClearanceConfig
from clearance.errors import ClearanceError
from clearance.gate.lattice import describe_uncertifiable
from clearance.ledger.log import Ledger, LedgerRecord, MetaValue, RecordKind
from clearance.logs import get_logger
from clearance.model.calls import ArgumentRole
from clearance.model.certificate import (
    DEFAULT_CERTS_DIR,
    Certificate,
    CertificateError,
    build_certificate,
    new_cert_id,
)
from clearance.roles.coverage import CoverageReport, coverage
from clearance.runtime.label import IndexedCall, index_calls
from clearance.stats.ltt import DEFAULT_STARTS
from clearance.stats.mondrian import MondrianResult, calibrate_roles

log = get_logger("certify")

type Pairs = tuple[list[float], list[int]]


class CertifyError(ClearanceError):
    """The ledger cannot calibrate a certificate as it stands."""


@dataclass(frozen=True, slots=True)
class LabeledData:
    """What the ledger yields for calibration: pairs per role, the optional action stratum."""

    data: Mapping[ArgumentRole, Pairs]
    action: Pairs | None
    window: tuple[str, str]
    """ISO timestamps of the earliest and latest labelled capture."""
    n_calls: int
    n_labels: int
    fully_labelled_calls: int
    """Calls where every argument is labelled: the only ones the action stratum can use."""


def latest_labels(ledger: Ledger) -> dict[tuple[str, str], bool]:
    """(call id, argument) -> correct, the most recent LABEL record winning."""
    out: dict[tuple[str, str], bool] = {}
    for record in ledger:
        if record.kind is not RecordKind.LABEL:
            continue
        call_id, argument, correct = (
            record.meta.get("call_id"),
            record.meta.get("argument"),
            record.meta.get("correct"),
        )
        if not isinstance(call_id, str) or not isinstance(argument, str):
            raise CertifyError(f"ledger record {record.seq}: a label needs call_id and argument")
        if not isinstance(correct, bool):
            raise CertifyError(f"ledger record {record.seq}: label.correct must be true or false")
        out[(call_id, argument)] = correct
    return out


def labeled_data(ledger: Ledger, config: ClearanceConfig) -> LabeledData:
    """Join scores to labels. Refuses, naming the problem, when the join cannot be trusted."""
    calls = index_calls(ledger)
    if not calls:
        raise CertifyError(
            f"the ledger {ledger.path} holds no captured calls, so there is nothing to calibrate "
            "on; run `clearance capture TRACE.jsonl` (or `clearance capture --mcp-upstream ...`) "
            "first, then `clearance label LABELS.jsonl`"
        )
    labels = latest_labels(ledger)
    if not labels:
        raise CertifyError(
            f"the ledger {ledger.path} has {len(calls)} captured call(s) but no labels; run "
            "`clearance label LABELS.jsonl` with the ground truth (call_id, argument, correct) "
            "for those calls first"
        )
    by_call: dict[str, dict[str, bool]] = {}
    for (call_id, argument), correct in labels.items():
        by_call.setdefault(call_id, {})[argument] = correct
    missing = sorted(call_id for call_id in by_call if call_id not in calls)
    if missing:
        raise CertifyError(
            f"{len(missing)} labelled call(s) are not in the ledger (first: {missing[0]}); "
            "labels refer to captured calls"
        )
    unscored = sorted(call_id for call_id in by_call if not calls[call_id].scored)
    if unscored:
        raise CertifyError(
            f"{len(unscored)} labelled call(s) carry no scores (first: {unscored[0]}). Scores are "
            "computed at capture, so capture those calls again with scoring on (without "
            "--no-score) and label them again"
        )
    expected = config.channel_config_hash()
    drifted = sorted(
        call_id for call_id in by_call if calls[call_id].channel_config_hash != expected
    )
    if drifted:
        theirs = calls[drifted[0]].channel_config_hash
        raise CertifyError(
            f"{len(drifted)} labelled call(s) were scored under a different channel configuration "
            f"(first: {drifted[0]}, captured under {(theirs or 'unknown')[:12]}…, this config is "
            f"{expected[:12]}…). Their scores mean something else now (Hard Rule 8): capture them "
            "again under this configuration, or certify with the configuration they were captured "
            "under"
        )

    data: dict[ArgumentRole, tuple[list[float], list[int]]] = {}
    action_scores: list[float] = []
    action_wrong: list[int] = []
    fully = 0
    stamps: list[str] = []
    for call_id, argument_labels in by_call.items():
        indexed: IndexedCall = calls[call_id]
        stamps.append(indexed.ts)
        for name, correct in argument_labels.items():
            arg = indexed.call.argument(name)
            score = arg.score
            if score is None:  # pragma: no cover - `scored` above rules this out
                raise CertifyError(f"call {call_id} argument {name} has no score")
            scores, wrong = data.setdefault(arg.role, ([], []))
            scores.append(score)
            wrong.append(0 if correct else 1)
        names = {a.name for a in indexed.call.arguments}
        if names == set(argument_labels):
            fully += 1
            action_scores.append(
                min(a.score for a in indexed.call.arguments if a.score is not None)
            )
            action_wrong.append(0 if all(argument_labels.values()) else 1)
    action: Pairs | None = None
    if config.action_level is not None:
        if not action_scores:
            raise CertifyError(
                "action_level is configured but no labelled call has every argument labelled; "
                "the action stratum needs whole calls"
            )
        action = (action_scores, action_wrong)
    return LabeledData(
        data={role: data[role] for role in ArgumentRole if role in data},
        action=action,
        window=(min(stamps), max(stamps)),
        n_calls=len(by_call),
        n_labels=len(labels),
        fully_labelled_calls=fully,
    )


@dataclass(frozen=True, slots=True)
class Certified:
    certificate: Certificate
    path: Path
    result: MondrianResult
    coverage: CoverageReport
    data: LabeledData
    record: LedgerRecord

    @property
    def any_certified(self) -> bool:
        return any(rc.certified for rc in self.certificate.roles.values())


def latest_certificate_record(ledger: Ledger) -> LedgerRecord | None:
    """The most recent CERTIFICATE record, i.e. the certificate currently in force."""
    latest: LedgerRecord | None = None
    for record in ledger:
        if record.kind is RecordKind.CERTIFICATE:
            latest = record
    return latest


def load_recorded_certificate(
    record: LedgerRecord, *, certs_dir: Path = DEFAULT_CERTS_DIR
) -> Certificate:
    """The certificate a CERTIFICATE record refers to, from the path it recorded or the certs
    directory, checked against the content hash it recorded."""
    if record.certificate_id is None:
        raise CertifyError(f"ledger record {record.seq} is a certificate record without an id")
    version = record.meta.get("version")
    recorded_hash = record.meta.get("content_hash")
    recorded_path = record.meta.get("path")
    if not isinstance(version, int) or not isinstance(recorded_hash, str):
        raise CertifyError(f"ledger record {record.seq} names no certificate version and hash")
    candidates: list[Path] = []
    if isinstance(recorded_path, str):
        candidates.append(Path(recorded_path))
    default = Path(certs_dir) / f"{record.certificate_id}.v{version}.json"
    if default not in candidates:
        candidates.append(default)
    for path in candidates:
        if not path.is_file():
            continue
        try:
            certificate = Certificate.load(path)
        except CertificateError as exc:
            raise CertifyError(f"certificate at {path} cannot be read: {exc}") from exc
        if certificate.content_hash != recorded_hash:
            raise CertifyError(
                f"certificate {record.certificate_id} v{version} at {path} hashes to "
                f"{certificate.content_hash[:12]}…, not the {recorded_hash[:12]}… the ledger "
                "recorded; the file is not the one that was certified (Hard Rule 8)"
            )
        return certificate
    raise CertifyError(
        f"certificate {record.certificate_id} v{version} is not on disk (looked for "
        f"{', '.join(str(p) for p in candidates)}); restore it or pass --certificate"
    )


def certify_ledger(
    ledger: Ledger,
    config: ClearanceConfig,
    *,
    out: Path | None = None,
    cert_id: str | None = None,
    version: int = 1,
    reason: str = "initial certification",
    certs_dir: Path = DEFAULT_CERTS_DIR,
    clock: Callable[[], datetime] | None = None,
) -> Certified:
    """First certification: calibrate, seal, write, record.

    ``out`` defaults to ``<certs_dir>/<id>.v<n>.json``. A ledger that already holds a
    certificate is refused: that is ``recertify_ledger``, which needs a reason.
    """
    del clock  # the certificate carries the calibration window, not a wall clock
    existing = latest_certificate_record(ledger)
    if existing is not None:
        raise CertifyError(
            f"the ledger already holds certificate {existing.certificate_id} "
            f"v{existing.meta.get('version')} ({existing.meta.get('path')}). Recalibration is "
            "`clearance recertify --reason '...'`: it writes the next version under the same id "
            "and records why (Hard Rule 8). To start over, use a fresh ledger"
        )
    return _calibrate_and_write(
        ledger,
        config,
        out=out,
        cert_id=cert_id,
        version=version,
        reason=reason,
        supersedes=None,
        certs_dir=certs_dir,
    )


def recertify_ledger(
    ledger: Ledger,
    config: ClearanceConfig,
    *,
    reason: str,
    out: Path | None = None,
    previous: Certificate | None = None,
    certs_dir: Path = DEFAULT_CERTS_DIR,
) -> Certified:
    """Recalibrate over the ledger as it stands now: same certificate id, next version, the
    supersession recorded with its reason. The previous file is left exactly as it was."""
    if not reason.strip():
        raise CertifyError(
            "recertify needs --reason: a certificate is never recalibrated silently (Hard Rule 8). "
            "Say what changed: new labels, a shift the monitor flagged, a configuration change"
        )
    if previous is None:
        record = latest_certificate_record(ledger)
        if record is None:
            raise CertifyError(
                "nothing to recertify: the ledger holds no certificate yet; run `clearance certify`"
            )
        previous = load_recorded_certificate(record, certs_dir=certs_dir)
    return _calibrate_and_write(
        ledger,
        config,
        out=out,
        cert_id=previous.cert_id,
        version=previous.version + 1,
        reason=reason.strip(),
        supersedes=previous,
        certs_dir=certs_dir,
    )


def _calibrate_and_write(
    ledger: Ledger,
    config: ClearanceConfig,
    *,
    out: Path | None,
    cert_id: str | None,
    version: int,
    reason: str,
    supersedes: Certificate | None,
    certs_dir: Path,
) -> Certified:
    data = labeled_data(ledger, config)
    budgets = config.roles.as_mapping()
    action_alpha = config.action_level.alpha if config.action_level is not None else None
    action_weight = config.action_level.weight if config.action_level is not None else 1.0
    result = calibrate_roles(
        data.data,
        budgets,
        config.delta,
        allocation=config.delta_allocation,
        risk=config.risk,
        starts=DEFAULT_STARTS,
        action=data.action,
        action_alpha=action_alpha,
        action_weight=action_weight,
    )
    certificate = build_certificate(
        result,
        config,
        calibration_window=data.window,
        cert_id=cert_id or new_cert_id(),
        version=version,
    )
    target = out if out is not None else certificate.default_path(certs_dir)
    if target.exists():
        raise CertifyError(
            f"{target} already exists; a certificate file is never overwritten (Hard Rule 8). "
            "Pass --out for a different path"
        )
    path = certificate.save(target)
    report = coverage(
        data.data, budgets, config.delta, allocation=config.delta_allocation, starts=DEFAULT_STARTS
    )
    meta: dict[str, MetaValue] = {
        "source": "certify",
        "version": version,
        "content_hash": certificate.content_hash,
        "path": str(path),
        "reason": reason,
        "n_calls": data.n_calls,
        "n_labels": data.n_labels,
        "certified_roles": ",".join(r.value for r in result.certified_roles),
        "uncertified_roles": ",".join(r.value for r in result.uncertified_roles),
    }
    if supersedes is not None:
        meta["supersedes_version"] = supersedes.version
        meta["supersedes_hash"] = supersedes.content_hash
    record = ledger.append(RecordKind.CERTIFICATE, certificate_id=certificate.cert_id, meta=meta)
    log.info(
        "certificate written",
        extra={
            "event": "certify.done",
            "certificate_id": certificate.cert_id,
            "version": version,
            "path": str(path),
            "certified": [r.value for r in result.certified_roles],
            "uncertified": [r.value for r in result.uncertified_roles],
            "supersedes": supersedes.version if supersedes is not None else None,
        },
    )
    return Certified(certificate, path, result, report, data, record)


def render_certify_table(certified: Certified) -> str:
    """The per-role table: certified rows with their threshold and counts, UNCERTIFIABLE rows
    with the certificate's own reason, roles without data with what capturing them would need."""
    cert = certified.certificate
    header = (
        f"certificate {cert.cert_id} v{cert.version}  status={cert.status.value}  "
        f"δ={cert.delta:g}  calls={certified.data.n_calls}  labels={certified.data.n_labels}"
    )
    superseded = certified.record.meta.get("supersedes_version")
    if isinstance(superseded, int):
        header += f"  supersedes v{superseded}"
    columns = (
        f"{'role':<11}{'status':<36}{'threshold':<11}{'n':>6}{'cleared':>9}{'errors':>8}"
        f"{'alpha':>8}{'delta_r':>10}"
    )
    lines = [header, f"written to {certified.path}", "", columns]
    for role in ArgumentRole:
        rc = cert.roles.get(role)
        if rc is None:
            lines.append(f"{role.value:<11}no calibration data")
            cov = certified.coverage.roles.get(role)
            if cov is not None:
                lines.append(f"    {cov.describe()}")
            continue
        status = "certified" if rc.certified else f"UNCERTIFIABLE ({rc.status.value})"
        threshold = f"{rc.threshold:.2f}" if rc.threshold is not None else "-"
        lines.append(
            f"{role.value:<11}{status:<36}{threshold:<11}{rc.n_cal:>6}"
            f"{rc.n_cleared_at_threshold:>9}{rc.errors_at_threshold:>8}{rc.alpha:>8g}"
            f"{rc.delta_share:>10.4g}"
        )
        if not rc.certified:
            lines.append(f"    {describe_uncertifiable(rc)}")
    if cert.action is not None:
        act = cert.action
        status = "certified" if act.certified else f"UNCERTIFIABLE ({act.status.value})"
        threshold = f"{act.threshold:.2f}" if act.threshold is not None else "-"
        lines.append(
            f"{'action':<11}{status:<36}{threshold:<11}{act.n_cal:>6}"
            f"{act.n_cleared_at_threshold:>9}{act.errors_at_threshold:>8}{act.alpha:>8g}"
            f"{act.delta_share:>10.4g}"
        )
    lines.append("")
    lines.append(
        f"action-level bound (union over certified roles): {cert.action_level_bound:g}; "
        f"roles with no calibration data are refused as unknown_role at the gate"
    )
    return "\n".join(lines)

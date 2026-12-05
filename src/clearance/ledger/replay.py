"""``clearance replay``: re-derive every recorded verdict and fail on the first that differs.

Hard Rule 7: same scores, same certificate, same verdict, forever. Every VERDICT record carries
the ``ScoredCall`` that was decided (hashes, roles, scores; no values), the id, version and
content hash of the certificate that decided it, and the two configuration hashes the gate ran
under. Replay loads that certificate from disk, checks its hash is the one recorded, rebuilds the
``GateConfig`` the decision saw, runs ``decide()`` again and compares verdict, rule and exit
code. The first divergence stops the run and names the call: a decision path that changed since
the verdict was recorded is a bug or a tampering, never something to average over.

Nothing is written. The ledger is verified as it is read.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from clearance.errors import ClearanceError, LatticeError
from clearance.exit_codes import ExitCode
from clearance.gate.engine import GateConfig, decide
from clearance.ledger.log import Ledger, LedgerRecord, RecordKind
from clearance.logs import get_logger
from clearance.model.certificate import DEFAULT_CERTS_DIR, Certificate, CertificateError
from clearance.model.verdict import Verdict
from clearance.runtime.gate_run import EXIT_FOR_VERDICT, REFUSED

log = get_logger("replay")


class ReplayError(ClearanceError):
    """Replay could not run to the end: a certificate is missing, altered or unreadable."""


class ReplayDivergenceError(ClearanceError):
    """A re-derived verdict differs from the recorded one (Hard Rule 7)."""

    def __init__(
        self,
        *,
        seq: int,
        call_id: str,
        tool_name: str,
        certificate_id: str,
        certificate_version: int,
        recorded: tuple[str, str, int],
        derived: tuple[str, str, int],
    ) -> None:
        self.seq = seq
        self.call_id = call_id
        self.tool_name = tool_name
        self.certificate_id = certificate_id
        self.certificate_version = certificate_version
        self.recorded = recorded
        self.derived = derived
        super().__init__(
            f"replay diverged at ledger record {seq}, call {call_id} (tool {tool_name!r}): "
            f"recorded {recorded[0]}/{recorded[1]} (exit {recorded[2]}), re-derived "
            f"{derived[0]}/{derived[1]} (exit {derived[2]}) under certificate {certificate_id} "
            f"v{certificate_version}. The decision path changed since this verdict was recorded "
            "(Hard Rule 7): the lattice, the engine or the certificate file is not what decided it"
        )


@dataclass
class CertificateStore:
    """Certificates by (id, version), loaded once, each checked against the hash that decided."""

    certs_dir: Path = DEFAULT_CERTS_DIR
    recorded_paths: Mapping[tuple[str, int], Path] = field(default_factory=dict)
    """Where CERTIFICATE records say each version was written; tried after ``certs_dir``."""
    _loaded: dict[tuple[str, int], Certificate] = field(default_factory=dict, init=False)

    def candidates(self, cert_id: str, version: int) -> list[Path]:
        paths = [Path(self.certs_dir) / f"{cert_id}.v{version}.json"]
        recorded = self.recorded_paths.get((cert_id, version))
        if recorded is not None and recorded not in paths:
            paths.append(recorded)
        return paths

    def get(self, cert_id: str, version: int, expected_hash: str, *, seq: int) -> Certificate:
        key = (cert_id, version)
        certificate = self._loaded.get(key)
        if certificate is None:
            certificate = self._load(cert_id, version, seq=seq)
            self._loaded[key] = certificate
        if certificate.content_hash != expected_hash:
            raise ReplayError(
                f"ledger record {seq} was decided under certificate {cert_id} v{version} with "
                f"content_hash {expected_hash[:12]}…, but the file on disk hashes to "
                f"{certificate.content_hash[:12]}…. A certificate is immutable once it has "
                "decided anything (Hard Rule 8); the file is not the one that decided"
            )
        return certificate

    def _load(self, cert_id: str, version: int, *, seq: int) -> Certificate:
        tried = self.candidates(cert_id, version)
        for path in tried:
            if path.is_file():
                try:
                    return Certificate.load(path)
                except CertificateError as exc:
                    raise ReplayError(
                        f"certificate {cert_id} v{version} at {path} cannot be read: {exc}"
                    ) from exc
        raise ReplayError(
            f"ledger record {seq} was decided under certificate {cert_id} v{version}, which is "
            f"not on disk (looked for {', '.join(str(p) for p in tried)}). Replay needs every "
            "certificate that ever decided a call; pass --certs-dir or restore the file"
        )


@dataclass(frozen=True, slots=True)
class ReplaySummary:
    records: int
    verdicts: int
    by_verdict: Mapping[str, int]
    certificates: tuple[tuple[str, int], ...]
    rebuilt_from_certificate: int
    """Verdict records without the configuration hashes (older shape): the certificate's own
    binding stood in for them, which reproduces every verdict but a drift refusal."""

    def describe(self) -> str:
        counts = ", ".join(f"{k}={v}" for k, v in sorted(self.by_verdict.items())) or "none"
        certs = ", ".join(f"{cid} v{v}" for cid, v in self.certificates) or "none"
        text = (
            f"replayed {self.verdicts} verdict(s) over {self.records} ledger record(s): {counts}; "
            f"every verdict re-derived identically; certificate(s): {certs}"
        )
        if self.rebuilt_from_certificate:
            text += (
                f"; {self.rebuilt_from_certificate} record(s) carried no configuration hashes and "
                "were replayed under the certificate's own binding"
            )
        return text


def recorded_paths(ledger: Ledger) -> dict[tuple[str, int], Path]:
    """Where each CERTIFICATE record says its version was written."""
    out: dict[tuple[str, int], Path] = {}
    for record in ledger:
        if record.kind is not RecordKind.CERTIFICATE or record.certificate_id is None:
            continue
        version = record.meta.get("version")
        path = record.meta.get("path")
        if isinstance(version, int) and isinstance(path, str):
            out[(record.certificate_id, version)] = Path(path)
    return out


def gate_config_for(record: LedgerRecord, certificate: Certificate) -> tuple[GateConfig, bool]:
    """The configuration binding the decision saw. ``True`` when it came from the record."""
    channel = record.meta.get("channel_config_hash")
    roles = record.meta.get("role_assignment_hash")
    if isinstance(channel, str) and isinstance(roles, str):
        snapshot = (
            certificate.channel_config if channel == certificate.channel_config_hash else None
        )
        return GateConfig(channel, roles, snapshot), True
    return (
        GateConfig(
            certificate.channel_config_hash,
            certificate.role_assignment_hash,
            certificate.channel_config,
        ),
        False,
    )


def rederive(
    record: LedgerRecord, certificate: Certificate, gate: GateConfig
) -> tuple[str, str, int]:
    """(verdict, rule_id, exit_code) as ``gate_one`` would produce them, without rendering."""
    if record.call is None:  # pragma: no cover - _check_shape forbids it
        raise ReplayError(f"ledger record {record.seq} is a verdict without a call")
    try:
        decision = decide(record.call, certificate, gate)
    except LatticeError as exc:
        return REFUSED, exc.rule_id, int(ExitCode.ERROR)
    verdict: Verdict = decision.verdict
    return verdict.value, decision.rule_id, int(EXIT_FOR_VERDICT[verdict])


def replay_ledger(
    ledger: Ledger,
    *,
    certs_dir: Path = DEFAULT_CERTS_DIR,
    store: CertificateStore | None = None,
) -> ReplaySummary:
    """Re-derive every VERDICT record in order. Raises on the first divergence."""
    ledger.verify()
    if store is None:
        store = CertificateStore(certs_dir, recorded_paths(ledger))
    by_verdict: dict[str, int] = {}
    seen: list[tuple[str, int]] = []
    records = 0
    verdicts = 0
    rebuilt = 0
    for record in ledger:
        records += 1
        if record.kind is not RecordKind.VERDICT:
            continue
        if record.call is None or record.certificate_id is None or record.verdict is None:
            raise ReplayError(
                f"ledger record {record.seq} is a verdict missing its call or certificate"
            )
        version = record.meta.get("certificate_version")
        expected = record.meta.get("certificate_hash")
        exit_code = record.meta.get("exit_code")
        if not isinstance(version, int) or not isinstance(expected, str):
            raise ReplayError(
                f"ledger record {record.seq} names no certificate version and hash; it cannot be "
                "replayed"
            )
        certificate = store.get(record.certificate_id, version, expected, seq=record.seq)
        key = (record.certificate_id, version)
        if key not in seen:
            seen.append(key)
        gate, from_record = gate_config_for(record, certificate)
        if not from_record:
            rebuilt += 1
        derived = rederive(record, certificate, gate)
        recorded = (
            record.verdict,
            record.rule_id or "",
            exit_code if isinstance(exit_code, int) else derived[2],
        )
        if derived != recorded:
            raise ReplayDivergenceError(
                seq=record.seq,
                call_id=record.call.call_id,
                tool_name=record.call.tool_name,
                certificate_id=record.certificate_id,
                certificate_version=version,
                recorded=recorded,
                derived=derived,
            )
        verdicts += 1
        by_verdict[record.verdict] = by_verdict.get(record.verdict, 0) + 1
    summary = ReplaySummary(records, verdicts, by_verdict, tuple(seen), rebuilt)
    log.info(
        "replay complete",
        extra={
            "event": "replay.done",
            "records": records,
            "verdicts": verdicts,
            "certificates": [f"{c} v{v}" for c, v in seen],
        },
    )
    return summary

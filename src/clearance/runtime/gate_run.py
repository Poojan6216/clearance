"""``clearance gate``: decide scored calls under a certificate, print the block, record the verdict.

The decision itself is ``gate.engine.decide`` and is pure; this module is the I/O around it: it
reads a scored trace (one ``ScoredCall`` JSON object per line, the ledger-safe form with hashes
and scores and no values), loads and checks the certificate, prints one §2 verdict block per
call to the caller's writer, appends one VERDICT record per call to the ledger, and maps the
verdicts to the process exit codes of BUILD_SPEC Phase 2.6:

    0 CLEAR, 1 HOLD, 2 UNCERTIFIABLE, 3 a lattice rule raised (or any other error).

Over several calls the exit code is the worst one seen. A refusal (rules 1-3) is recorded in the
ledger too, as verdict ``refused`` with the rule id, so ``clearance replay`` can re-derive it.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from clearance.config import ClearanceConfig, HoldMode
from clearance.errors import AssumptionViolationError, ClearanceError, LatticeError
from clearance.exit_codes import ExitCode
from clearance.gate.engine import decide
from clearance.ledger.log import Ledger, RecordKind
from clearance.logs import get_logger
from clearance.model.calls import ScoredCall
from clearance.model.certificate import Certificate
from clearance.model.verdict import Decision, Verdict
from clearance.report.human import render_error, render_verdict

log = get_logger("gate")

REFUSED = "refused"
"""The ledger verdict value for a lattice rule that raised."""

EXIT_FOR_VERDICT: dict[Verdict, ExitCode] = {
    Verdict.CLEAR: ExitCode.CLEAR,
    Verdict.HOLD: ExitCode.HOLD,
    Verdict.UNCERTIFIABLE: ExitCode.UNCERTIFIABLE,
}


class ScoredTraceError(ClearanceError):
    """A scored trace could not be read."""


def read_scored_jsonl(path: Path) -> list[ScoredCall]:
    """One ``ScoredCall`` JSON object per line; every argument must carry a combined score."""
    if str(path) == "-":
        text = sys.stdin.read()
        where = "<stdin>"
    else:
        if not path.is_file():
            raise ScoredTraceError(f"{path}: no such file")
        text = path.read_text(encoding="utf-8")
        where = str(path)
    calls: list[ScoredCall] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            obj: object = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ScoredTraceError(f"{where}:{number}: not valid JSON ({exc.msg})") from exc
        try:
            call = ScoredCall.from_json(obj, where=f"{where}:{number}")
        except (ValueError, AssumptionViolationError) as exc:
            raise ScoredTraceError(f"{where}:{number}: {exc}") from exc
        unscored = [a.name for a in call.arguments if a.score is None]
        if unscored:
            raise ScoredTraceError(
                f"{where}:{number}: call {call.call_id} has unscored argument(s) "
                f"{', '.join(unscored)}; `clearance gate` needs scored calls. Score the ledger "
                "first (Phase 3) or give a trace with a combined score per argument"
            )
        calls.append(call)
    if not calls:
        raise ScoredTraceError(f"{where}: no calls found")
    return calls


@dataclass(frozen=True, slots=True)
class GateOutcome:
    """What happened to one call."""

    call_id: str
    tool_name: str
    verdict: str
    rule_id: str
    exit_code: ExitCode
    block: str


@dataclass(frozen=True, slots=True)
class GateRunSummary:
    outcomes: tuple[GateOutcome, ...]
    exit_code: ExitCode
    ledger_records: int

    @property
    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for outcome in self.outcomes:
            out[outcome.verdict] = out.get(outcome.verdict, 0) + 1
        return out


def gate_one(
    call: ScoredCall, certificate: Certificate, config: ClearanceConfig
) -> tuple[Decision | LatticeError, GateOutcome]:
    """Decide one call and render its block. Pure apart from rendering text."""
    try:
        decision = decide(call, certificate, config)
    except LatticeError as exc:
        block = render_error(exc, tool_name=call.tool_name)
        return exc, GateOutcome(
            call.call_id, call.tool_name, REFUSED, exc.rule_id, ExitCode.ERROR, block
        )
    block = render_verdict(decision, certificate, tool_name=call.tool_name)
    return decision, GateOutcome(
        call.call_id,
        call.tool_name,
        decision.verdict.value,
        decision.rule_id,
        EXIT_FOR_VERDICT[decision.verdict],
        block,
    )


def gate_calls(
    calls: Iterable[ScoredCall],
    certificate: Certificate,
    config: ClearanceConfig,
    *,
    ledger: Ledger,
    source: str,
    write: Callable[[str], None],
) -> GateRunSummary:
    """Gate every call, print every block, record every verdict; exit code is the worst seen."""
    if config.hold.mode is not HoldMode.EXIT_CODE:
        log.warning(
            "hold.mode is not exit_code; `clearance gate` reports HOLD through its exit code "
            "only, the callback and queue-file modes arrive with the runtime in Phase 4",
            extra={"event": "gate.hold_mode", "mode": config.hold.mode.value},
        )
    ledger.verify()
    outcomes: list[GateOutcome] = []
    worst = ExitCode.CLEAR
    for index, call in enumerate(calls):
        if index:
            write("")
        result, outcome = gate_one(call, certificate, config)
        write(outcome.block)
        meta: dict[str, str | int | float | bool | None] = {
            "source": source,
            "certificate_hash": certificate.content_hash,
            "certificate_version": certificate.version,
            "exit_code": int(outcome.exit_code),
        }
        if isinstance(result, Decision):
            meta["action_level_bound"] = result.evidence.action_level_bound
            meta["action_level_source"] = result.evidence.action_level_source
        ledger.append(
            RecordKind.VERDICT,
            call=call,
            certificate_id=certificate.cert_id,
            verdict=outcome.verdict,
            rule_id=outcome.rule_id,
            meta=meta,
        )
        outcomes.append(outcome)
        worst = max(worst, outcome.exit_code)
        log.info(
            "verdict",
            extra={
                "event": "gate.verdict",
                "call_id": call.call_id,
                "tool": call.tool_name,
                "verdict": outcome.verdict,
                "rule_id": outcome.rule_id,
                "certificate_id": certificate.cert_id,
            },
        )
    summary = ledger.verify()
    return GateRunSummary(tuple(outcomes), worst, summary.records)


def gate_trace(
    trace: Path,
    certificate_path: Path,
    config: ClearanceConfig,
    *,
    ledger: Ledger,
    write: Callable[[str], None],
) -> GateRunSummary:
    """Load the certificate and the scored trace, then ``gate_calls``."""
    certificate = Certificate.load(certificate_path)
    calls: Sequence[ScoredCall] = read_scored_jsonl(trace)
    source = "<stdin>" if str(trace) == "-" else trace.name
    return gate_calls(calls, certificate, config, ledger=ledger, source=source, write=write)

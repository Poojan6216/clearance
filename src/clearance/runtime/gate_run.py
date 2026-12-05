"""``clearance gate``: decide scored calls under a certificate, print the block, record the verdict.

The decision itself is ``gate.engine.decide`` and is pure; this module is the I/O around it: it
reads a scored trace (one ``ScoredCall`` JSON object per line, the ledger-safe form with hashes
and scores and no values), loads and checks the certificate, prints one §2 verdict block per
call to the caller's writer, appends one VERDICT record per call to the ledger, and maps the
verdicts to the process exit codes of BUILD_SPEC Phase 2.6:

    0 CLEAR, 1 HOLD, 2 UNCERTIFIABLE, 3 a lattice rule raised (or any other error).

Over several calls the exit code is the worst one seen. A refusal (rules 1-3) is recorded in the
ledger too, as verdict ``refused`` with the rule id, so ``clearance replay`` can re-derive it.

Every verdict other than CLEAR also goes to the configured HOLD handler (``runtime.hold``): the
exit code alone, an in-process callback, or a value-free JSONL queue file for a human tool.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from clearance.adapters.jsonl import read_jsonl_calls
from clearance.channels.base import Channel
from clearance.channels.combine import score_call
from clearance.config import ChannelId, ClearanceConfig
from clearance.errors import AssumptionViolationError, ClearanceError, LatticeError
from clearance.exit_codes import ExitCode
from clearance.gate.engine import decide
from clearance.ledger.log import Ledger, RecordKind
from clearance.logs import get_logger
from clearance.model.calls import ScoredCall
from clearance.model.certificate import Certificate
from clearance.model.verdict import Decision, Verdict
from clearance.report.human import render_error, render_verdict
from clearance.roles.assign import RoleAssigner
from clearance.runtime.hold import (
    HoldCallback,
    HoldConfigError,
    HoldHandler,
    HoldNotice,
    handler_for,
    notice_for,
)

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


def is_raw_trace(path: Path) -> bool:
    """A universal trace (``{tool, arguments, context}`` per line) rather than a scored one."""
    if str(path) == "-" or not path.is_file():
        return False
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        try:
            obj: object = json.loads(raw)
        except json.JSONDecodeError:
            return False
        return isinstance(obj, Mapping) and "tool" in obj and "tool_name" not in obj
    return False


def score_raw_trace(
    path: Path,
    config: ClearanceConfig,
    channels: Mapping[ChannelId, Channel],
    *,
    assigner: RoleAssigner | None = None,
) -> list[ScoredCall]:
    """Read a universal trace and score every call with the configured channels, as capture does."""
    assigner = assigner if assigner is not None else RoleAssigner(config.role_assignment)
    calls = read_jsonl_calls(path)
    return [
        score_call(call, assigner.assign_call(call), channels, config.channels) for call in calls
    ]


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
    held: tuple[HoldNotice, ...] = ()
    """One notice per call that did not CLEAR, in call order, as the HOLD handler received it."""
    hold_summary: str = ""
    """The handler's one-clause account of where the holds went."""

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
    on_hold: HoldCallback | None = None,
    holds: HoldHandler | None = None,
    caller: str = "this caller",
) -> GateRunSummary:
    """Gate every call, print every block, record every verdict; exit code is the worst seen.

    Holds go to ``holds`` when given (it must serve ``config.hold.mode``), otherwise to the
    handler ``hold.mode`` asks for, built with ``on_hold`` as the callback. A mode the caller
    cannot serve is refused before any call is read.
    """
    if holds is None:
        holds = handler_for(config.hold, on_hold=on_hold, caller=caller)
    elif holds.mode is not config.hold.mode:
        raise HoldConfigError(
            f"hold.mode is '{config.hold.mode.value}' but the handler given serves "
            f"'{holds.mode.value}'"
        )
    ledger.verify()
    outcomes: list[GateOutcome] = []
    held: list[HoldNotice] = []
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
            "channel_config_hash": config.channel_config_hash(),
            "role_assignment_hash": config.role_assignment_hash(),
            "exit_code": int(outcome.exit_code),
        }
        if isinstance(result, Decision):
            meta["action_level_bound"] = result.evidence.action_level_bound
            meta["action_level_source"] = result.evidence.action_level_source
        record = ledger.append(
            RecordKind.VERDICT,
            call=call,
            certificate_id=certificate.cert_id,
            verdict=outcome.verdict,
            rule_id=outcome.rule_id,
            meta=meta,
        )
        outcomes.append(outcome)
        worst = max(worst, outcome.exit_code)
        notice = notice_for(
            result,
            call_id=call.call_id,
            tool_name=call.tool_name,
            exit_code=outcome.exit_code,
            source=source,
            record=record,
        )
        if notice is not None:
            holds.handle(notice)
            held.append(notice)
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
    return GateRunSummary(tuple(outcomes), worst, summary.records, tuple(held), holds.describe())


def gate_trace(
    trace: Path,
    certificate_path: Path,
    config: ClearanceConfig,
    *,
    ledger: Ledger,
    write: Callable[[str], None],
    on_hold: HoldCallback | None = None,
    holds: HoldHandler | None = None,
    caller: str = "this caller",
    channels: Callable[[], Mapping[ChannelId, Channel]] | None = None,
) -> GateRunSummary:
    """Load the certificate and the trace, then ``gate_calls``.

    A scored trace (ledger-safe ``ScoredCall`` lines) is gated as is. A universal trace with
    values and context is scored first with the channels ``channels()`` returns, built from the
    configuration by default and only when needed. The hold handler is resolved first: a mode
    this caller cannot serve is refused before the certificate or the trace is opened.
    """
    if holds is None:
        holds = handler_for(config.hold, on_hold=on_hold, caller=caller)
    certificate = Certificate.load(certificate_path)
    calls: Sequence[ScoredCall]
    if is_raw_trace(trace):
        from clearance.channels.build import build_channels

        instances = channels() if channels is not None else build_channels(config)
        calls = score_raw_trace(trace, config, instances)
    else:
        calls = read_scored_jsonl(trace)
    source = "<stdin>" if str(trace) == "-" else trace.name
    return gate_calls(
        calls, certificate, config, ledger=ledger, source=source, write=write, holds=holds
    )

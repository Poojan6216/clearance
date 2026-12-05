"""In-process gating (Phase 4.3): the one path from a proposed tool call to a recorded verdict.

The MCP proxy, the framework adapters and any host that embeds Clearance share this module. A
``Gatekeeper`` holds the certificate, the configuration it was calibrated against, one channel
instance per configured channel, the ledger, the role assigner and the HOLD handler. Its one
method, ``gate()``, takes a tool name and its arguments and returns a ``Gated``: the scored call
(hashes and scores, no values), the decision or the raising rule, the VERDICT record it wrote,
and the ``HoldNotice`` when the call did not CLEAR. The caller then runs the tool or does not.

Hard Rules kept here: the decision is ``gate.engine.decide``, pure; every verdict is in the
ledger before the caller learns it; a call the channels cannot score raises ``UnscorableCallError``
and nothing is recorded or run (Hard Rule 11); the hold payload a host relays to its agent is the
value-free ``HoldNotice`` plus the §2 block and one sentence (Hard Rule 9).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field

from clearance.channels.base import Channel
from clearance.channels.build import build_channels
from clearance.channels.combine import score_call
from clearance.config import ChannelId, ClearanceConfig
from clearance.errors import ClearanceError, LatticeError
from clearance.ledger.log import Ledger, LedgerRecord, MetaValue, RecordKind
from clearance.logs import get_logger
from clearance.model.calls import ScoredCall, ToolCall, new_call_id
from clearance.model.certificate import Certificate
from clearance.model.verdict import Decision
from clearance.roles.assign import RoleAssigner
from clearance.runtime.gate_run import GateOutcome, gate_one
from clearance.runtime.hold import HoldCallback, HoldHandler, HoldNotice, handler_for, notice_for

log = get_logger("runtime.middleware")

HOLD_MESSAGES: Mapping[str, str] = {
    "hold": (
        "Clearance held this call: it was NOT forwarded to the tool. A person must review it in "
        "the system of record by call id. Do not retry with the same arguments."
    ),
    "uncertifiable": (
        "Clearance cannot certify this call under the current certificate: it was NOT forwarded "
        "to the tool. A person must perform this action. Do not retry."
    ),
    "refused": (
        "Clearance refused to decide this call and did NOT forward it to the tool: a precondition "
        "of the certificate failed. Tell the user; a person must act."
    ),
}


def hold_payload(notice: HoldNotice, block: str, *, ts: str) -> dict[str, object]:
    """What an agent gets back instead of the tool's result. Value-free: the notice's own keys,
    the §2 block, and one sentence saying what to do."""
    payload: dict[str, object] = dict(notice.to_json(ts=ts))
    payload["clearance"] = notice.verdict
    payload["message"] = HOLD_MESSAGES[notice.verdict]
    payload["block"] = block
    return payload


class UnscorableCallError(ClearanceError):
    """The channels could not score a call. Nothing was recorded and the tool must not run."""

    def __init__(self, call_id: str, tool_name: str, cause: ClearanceError) -> None:
        self.call_id = call_id
        self.tool_name = tool_name
        self.cause = cause
        super().__init__(
            f"Clearance could not score this call and did NOT forward it to the tool: {cause}"
        )


@dataclass(frozen=True, slots=True)
class Gated:
    """One gated call: what was decided, where it was recorded, and what to tell the agent."""

    call: ScoredCall
    outcome: GateOutcome
    result: Decision | LatticeError
    record: LedgerRecord
    notice: HoldNotice | None
    """``None`` exactly when the call CLEARed."""

    @property
    def cleared(self) -> bool:
        return self.notice is None

    @property
    def verdict(self) -> str:
        return self.outcome.verdict

    @property
    def call_id(self) -> str:
        return self.call.call_id

    def payload(self) -> dict[str, object]:
        """The hold payload. Only for a call that did not CLEAR."""
        if self.notice is None:
            raise ClearanceError(f"call {self.call_id} CLEARed; there is no hold payload")
        return hold_payload(self.notice, self.outcome.block, ts=self.record.ts)

    def payload_text(self) -> str:
        return json.dumps(self.payload(), ensure_ascii=False, indent=2)

    @property
    def message(self) -> str:
        """The one-sentence instruction for the agent; empty for CLEAR."""
        return "" if self.notice is None else HOLD_MESSAGES[self.notice.verdict]


@dataclass
class GateCounters:
    cleared: int = 0
    held: int = 0
    unscorable: int = 0
    verdicts: dict[str, int] = field(default_factory=dict)

    def to_json(self) -> dict[str, object]:
        return {
            "cleared": self.cleared,
            "held": self.held,
            "unscorable": self.unscorable,
            "verdicts": dict(sorted(self.verdicts.items())),
        }


class Gatekeeper:
    """Score, decide, record, notify. Construction checks the certificate against the config."""

    def __init__(
        self,
        certificate: Certificate,
        config: ClearanceConfig,
        *,
        ledger: Ledger,
        channels: Mapping[ChannelId, Channel] | None = None,
        holds: HoldHandler | None = None,
        on_hold: HoldCallback | None = None,
        assigner: RoleAssigner | None = None,
        source: str = "middleware",
        caller: str = "the middleware",
    ) -> None:
        certificate.check_hash()
        certificate.check_config(config)
        self.certificate = certificate
        self.config = config
        self.ledger = ledger
        self.holds = (
            holds if holds is not None else handler_for(config.hold, on_hold=on_hold, caller=caller)
        )
        self.channels = channels if channels is not None else build_channels(config)
        self.assigner = assigner if assigner is not None else RoleAssigner(config.role_assignment)
        self.source = source
        self.counters = GateCounters()
        self._context = ""

    @property
    def context(self) -> str:
        return self._context

    def set_context(self, text: str) -> None:
        """The user turn and retrieved context for the calls that follow. Held in memory only."""
        self._context = text

    def gate(
        self,
        tool_name: str,
        arguments: Mapping[str, object],
        *,
        context: str | None = None,
        tool_schema: Mapping[str, object] | None = None,
        call_id: str | None = None,
        origin: str | None = None,
        meta: Mapping[str, MetaValue] | None = None,
    ) -> Gated:
        """Decide one proposed call. ``origin`` names where it came from in the hold notice
        (an upstream, an agent); ``meta`` adds value-free keys to the VERDICT record."""
        call = ToolCall(
            call_id=call_id or new_call_id(),
            tool_name=tool_name,
            arguments=arguments,
            context=self._context if context is None else context,
            tool_schema=tool_schema,
        )
        assigned = self.assigner.assign_call(call)
        try:
            scored = score_call(call, assigned, self.channels, self.config.channels)
        except ClearanceError as exc:
            self.counters.unscorable += 1
            log.error(
                "call could not be scored; not run",
                extra={
                    "event": "middleware.unscorable",
                    "call_id": call.call_id,
                    "tool": tool_name,
                    "error": type(exc).__name__,
                },
            )
            raise UnscorableCallError(call.call_id, tool_name, exc) from exc

        result, outcome = gate_one(scored, self.certificate, self.config)
        record_meta: dict[str, MetaValue] = {"source": self.source, **(meta or {})}
        record_meta["certificate_hash"] = self.certificate.content_hash
        record_meta["certificate_version"] = self.certificate.version
        record_meta["channel_config_hash"] = self.config.channel_config_hash()
        record_meta["role_assignment_hash"] = self.config.role_assignment_hash()
        record_meta["exit_code"] = int(outcome.exit_code)
        if isinstance(result, Decision):
            record_meta["action_level_bound"] = result.evidence.action_level_bound
            record_meta["action_level_source"] = result.evidence.action_level_source
        record = self.ledger.append(
            RecordKind.VERDICT,
            call=scored,
            certificate_id=self.certificate.cert_id,
            verdict=outcome.verdict,
            rule_id=outcome.rule_id,
            meta=record_meta,
        )
        self.counters.verdicts[outcome.verdict] = self.counters.verdicts.get(outcome.verdict, 0) + 1
        log.info(
            "verdict",
            extra={
                "event": "middleware.verdict",
                "call_id": call.call_id,
                "tool": tool_name,
                "verdict": outcome.verdict,
                "rule_id": outcome.rule_id,
                "certificate_id": self.certificate.cert_id,
            },
        )
        notice = notice_for(
            result,
            call_id=call.call_id,
            tool_name=tool_name,
            exit_code=outcome.exit_code,
            source=origin if origin is not None else self.source,
            record=record,
        )
        if notice is None:
            self.counters.cleared += 1
        else:
            self.counters.held += 1
            self.holds.handle(notice)
        return Gated(scored, outcome, result, record, notice)

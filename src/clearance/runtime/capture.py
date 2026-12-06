"""``clearance capture``: ingest tool calls, assign roles, score them, write them to the ledger.

Values never leave the ``ToolCall`` objects this module reads; the ledger receives ``ScoredCall``
records with hashes, roles and scores. Scoring happens here, while the values and the context
are in memory, because the ledger keeps neither: a call captured without scores cannot be scored
later and cannot calibrate a certificate (``clearance certify`` says so). Scoring is skipped only
when the caller passes no channels (``--no-score``).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from clearance.adapters.jsonl import read_jsonl_calls
from clearance.adapters.otel import read_otel_calls
from clearance.channels.base import Channel
from clearance.channels.combine import score_call
from clearance.config import ChannelId, ClearanceConfig
from clearance.errors import ClearanceError
from clearance.ledger.log import Ledger, LedgerEntry, MetaValue, RecordKind
from clearance.logs import get_logger
from clearance.model.calls import ScoredCall, ToolCall
from clearance.roles.assign import RoleAssigner

log = get_logger("capture")


class CaptureFormat(StrEnum):
    AUTO = "auto"
    JSONL = "jsonl"
    OTEL = "otel"


class CaptureError(ClearanceError):
    """The capture could not proceed."""


@dataclass(frozen=True, slots=True)
class CaptureSummary:
    source: str
    adapter: str
    calls: int
    arguments: int
    defaulted: tuple[tuple[str, str], ...]
    """(tool, argument) pairs that fell to the default role during this capture."""
    ledger_records: int
    head_hash: str
    scored: bool = False
    """Every captured argument carries a combined score."""


def detect_format(path: Path) -> CaptureFormat:
    """Universal JSONL if the first object has a ``tool`` key; OTel if it looks like spans."""
    text = path.read_text(encoding="utf-8")
    first = next((line for line in text.splitlines() if line.strip()), "")
    try:
        obj: object = json.loads(first)
    except json.JSONDecodeError:
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            raise CaptureError(f"{path}: not JSON or JSONL ({exc.msg})") from exc
    if isinstance(obj, dict) and "tool" in obj and "arguments" in obj:
        return CaptureFormat.JSONL
    if isinstance(obj, dict) and (
        "resourceSpans" in obj or "resource_spans" in obj or "spanId" in obj or "context" in obj
    ):
        return CaptureFormat.OTEL
    if isinstance(obj, list):
        return CaptureFormat.OTEL
    raise CaptureError(
        f"{path}: cannot tell the format. Pass --format jsonl for the universal shape "
        '({"tool", "arguments", "context"} per line) or --format otel for a span export'
    )


def read_calls(path: Path, fmt: CaptureFormat = CaptureFormat.AUTO) -> tuple[str, list[ToolCall]]:
    """(adapter name, calls) for a trace file."""
    if not path.is_file():
        raise CaptureError(
            f"{path}: no such file; `clearance capture` takes a universal JSONL trace (one "
            "{tool, arguments, context} object per line) or an OpenTelemetry GenAI span export"
        )
    resolved = detect_format(path) if fmt is CaptureFormat.AUTO else fmt
    if resolved is CaptureFormat.JSONL:
        return "jsonl", list(read_jsonl_calls(path))
    return "otel", read_otel_calls(path)


def capture_calls(
    calls: Iterable[ToolCall],
    *,
    ledger: Ledger,
    assigner: RoleAssigner,
    source: str,
    adapter: str,
    channels: Mapping[ChannelId, Channel] | None = None,
    config: ClearanceConfig | None = None,
) -> CaptureSummary:
    """Assign roles, score when channels are given, append one CAPTURE record per call.

    Call ids must be unique per capture. With ``channels`` and ``config`` every argument is
    scored and the record carries ``channel_config_hash``, the configuration the scores belong
    to. All records are appended together: a scoring fault leaves the ledger untouched.
    """
    if (channels is None) != (config is None):
        raise CaptureError("scoring needs both the channel instances and the configuration")
    # Verify the chain before touching it: appending to a tampered ledger is never acceptable.
    ledger.verify()
    seen: set[str] = set()
    schema_of_tool: dict[str, tuple[str, str]] = {}
    n_arguments = 0
    before = assigner.defaulted
    entries: list[LedgerEntry] = []
    for call in calls:
        if call.call_id in seen:
            raise CaptureError(
                f"call_id {call.call_id!r} appears more than once in {source}; "
                "call ids must be unique within a capture so labels can refer to them"
            )
        seen.add(call.call_id)
        if call.tool_schema is not None:
            # A trace may carry the schema on some calls and omit it on others; only two
            # *declared* schemas can disagree.
            schema_hash = call.tool_schema_hash
            known = schema_of_tool.setdefault(call.tool_name, (schema_hash, call.call_id))
            if known[0] != schema_hash:
                raise CaptureError(
                    f"tool {call.tool_name!r} changed its schema within {source}: call "
                    f"{known[1]} declares schema {known[0][:12]}… and call {call.call_id} "
                    f"declares {schema_hash[:12]}…. Roles and format checks follow the "
                    "schema, so one capture binds one schema per tool; capture the sessions "
                    "separately and recertify after a tool changes (Hard Rule 11)"
                )
        arguments = assigner.assign_call(call)
        meta: dict[str, MetaValue] = {"source": source, "adapter": adapter}
        if channels is not None and config is not None:
            scored = score_call(call, arguments, channels, config.channels)
            meta["scored"] = True
            meta["channel_config_hash"] = config.channel_config_hash()
        else:
            scored = ScoredCall.unscored(call, arguments)
        entries.append(LedgerEntry(RecordKind.CAPTURE, call=scored, meta=meta))
        n_arguments += len(arguments)
    ledger.append_many(entries)
    n_calls = len(entries)
    summary = ledger.verify()
    defaulted = tuple(sorted(assigner.defaulted - before))
    log.info(
        "capture complete",
        extra={
            "event": "capture.done",
            "source": source,
            "adapter": adapter,
            "calls": n_calls,
            "arguments": n_arguments,
            "defaulted": len(defaulted),
            "ledger_records": summary.records,
        },
    )
    return CaptureSummary(
        source=source,
        adapter=adapter,
        calls=n_calls,
        arguments=n_arguments,
        defaulted=defaulted,
        ledger_records=summary.records,
        head_hash=summary.last_hash,
        scored=channels is not None,
    )


def capture_file(
    path: Path,
    *,
    ledger: Ledger,
    assigner: RoleAssigner,
    fmt: CaptureFormat = CaptureFormat.AUTO,
    channels: Mapping[ChannelId, Channel] | None = None,
    config: ClearanceConfig | None = None,
) -> CaptureSummary:
    """Read a trace file and capture every call in it. ``meta.source`` is the file's basename."""
    adapter, calls = read_calls(path, fmt)
    return capture_calls(
        calls,
        ledger=ledger,
        assigner=assigner,
        source=path.name,
        adapter=adapter,
        channels=channels,
        config=config,
    )

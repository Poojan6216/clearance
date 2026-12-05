"""``clearance capture``: ingest tool calls, assign roles, write unscored records to the ledger.

Values never leave the ``ToolCall`` objects this module reads; the ledger receives ``ScoredCall``
records with hashes, roles, and empty channel scores. Scoring is a separate pass (Phase 3).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from clearance.adapters.jsonl import read_jsonl_calls
from clearance.adapters.otel import read_otel_calls
from clearance.errors import ClearanceError
from clearance.ledger.log import Ledger, RecordKind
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
        raise CaptureError(f"{path}: no such file")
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
) -> CaptureSummary:
    """Assign roles and append one CAPTURE record per call. Call ids must be unique per capture."""
    # Verify the chain before touching it: appending to a tampered ledger is never acceptable.
    ledger.verify()
    seen: set[str] = set()
    n_calls = 0
    n_arguments = 0
    before = assigner.defaulted
    for call in calls:
        if call.call_id in seen:
            raise CaptureError(
                f"call_id {call.call_id!r} appears more than once in {source}; "
                "call ids must be unique within a capture so labels can refer to them"
            )
        seen.add(call.call_id)
        arguments = assigner.assign_call(call)
        scored = ScoredCall.unscored(call, arguments)
        ledger.append(RecordKind.CAPTURE, call=scored, meta={"source": source, "adapter": adapter})
        n_calls += 1
        n_arguments += len(arguments)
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
    )


def capture_file(
    path: Path, *, ledger: Ledger, assigner: RoleAssigner, fmt: CaptureFormat = CaptureFormat.AUTO
) -> CaptureSummary:
    """Read a trace file and capture every call in it. ``meta.source`` is the file's basename."""
    adapter, calls = read_calls(path, fmt)
    return capture_calls(calls, ledger=ledger, assigner=assigner, source=path.name, adapter=adapter)

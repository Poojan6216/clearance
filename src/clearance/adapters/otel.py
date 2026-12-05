"""Ingest OpenTelemetry GenAI span exports and recover the tool calls in them.

Two export shapes are read:

- **OTLP/JSON**: a document, or JSONL of documents, with ``resourceSpans[].scopeSpans[].spans[]``
  and attributes as ``[{"key", "value": {"stringValue": ...}}]`` lists;
- **flat spans**: a JSON array, or JSONL, of span objects with ``attributes`` as a plain object,
  the shape the OpenTelemetry SDK console exporter writes.

Two tool-call conventions are recognised, following the OpenTelemetry GenAI semantic conventions:

1. spans with ``gen_ai.operation.name = "execute_tool"``: tool name from ``gen_ai.tool.name``,
   id from ``gen_ai.tool.call.id``, arguments from ``gen_ai.tool.call.arguments`` (a JSON string;
   opt-in in the conventions, so an execute_tool span without it fails loudly);
2. ``gen_ai.choice`` span events whose content carries ``message.tool_calls[]`` with
   ``function.name`` and ``function.arguments``.

Context for a call is every ``gen_ai.user.message`` / ``gen_ai.system.message`` event content and
every ``gen_ai.input.messages`` / ``gen_ai.prompt`` attribute in the same trace on spans that
start no later than the call's span. An export with no tool calls raises ``NoToolCallsError``,
which says exactly what was looked for.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from clearance.errors import ClearanceError
from clearance.model.calls import ToolCall

OPERATION_KEY = "gen_ai.operation.name"
EXECUTE_TOOL = "execute_tool"
TOOL_NAME_KEY = "gen_ai.tool.name"
TOOL_CALL_ID_KEY = "gen_ai.tool.call.id"
TOOL_ARGUMENTS_KEY = "gen_ai.tool.call.arguments"
CHOICE_EVENT = "gen_ai.choice"
EVENT_CONTENT_KEYS = ("gen_ai.event.content", "content", "body")
CONTEXT_EVENTS = ("gen_ai.user.message", "gen_ai.system.message")
CONTEXT_ATTRIBUTES = ("gen_ai.input.messages", "gen_ai.prompt")

LOOKED_FOR = (
    f"spans with {OPERATION_KEY}={EXECUTE_TOOL!r} carrying {TOOL_NAME_KEY} and "
    f"{TOOL_ARGUMENTS_KEY}, and {CHOICE_EVENT!r} span events whose content has "
    "message.tool_calls[].function.{name,arguments}"
)


class OTelFormatError(ClearanceError):
    """The export is not a span export this adapter can read."""


class NoToolCallsError(OTelFormatError):
    """The export parsed but contains no tool calls."""


@dataclass(frozen=True, slots=True)
class SpanEvent:
    name: str
    attributes: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class Span:
    trace_id: str
    span_id: str
    parent_id: str | None
    name: str
    order: str
    """Sortable start time: zero-padded Unix nanos (OTLP) or the ISO string (flat)."""
    attributes: Mapping[str, object]
    events: tuple[SpanEvent, ...]


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------


def _any_value(raw: object) -> object:
    """Decode an OTLP ``AnyValue``; pass plain values through."""
    if not isinstance(raw, Mapping):
        return raw
    if "stringValue" in raw:
        return raw["stringValue"]
    if "intValue" in raw:
        value = raw["intValue"]
        return int(value) if isinstance(value, str) else value
    if "doubleValue" in raw:
        return raw["doubleValue"]
    if "boolValue" in raw:
        return raw["boolValue"]
    if "arrayValue" in raw:
        inner = raw["arrayValue"]
        values = inner.get("values", []) if isinstance(inner, Mapping) else []
        return [_any_value(v) for v in values] if isinstance(values, list) else []
    if "kvlistValue" in raw:
        inner = raw["kvlistValue"]
        values = inner.get("values", []) if isinstance(inner, Mapping) else []
        return _attributes(values)
    if "bytesValue" in raw:
        return raw["bytesValue"]
    return raw


def _attributes(raw: object) -> dict[str, object]:
    if isinstance(raw, Mapping):
        return {str(k): v for k, v in raw.items()}
    out: dict[str, object] = {}
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, Mapping) and "key" in item:
                out[str(item["key"])] = _any_value(item.get("value"))
    return out


def _events(raw: object) -> tuple[SpanEvent, ...]:
    if not isinstance(raw, list):
        return ()
    return tuple(
        SpanEvent(str(item.get("name", "")), _attributes(item.get("attributes")))
        for item in raw
        if isinstance(item, Mapping)
    )


def _otlp_span(raw: Mapping[str, object]) -> Span:
    start = raw.get("startTimeUnixNano", raw.get("start_time_unix_nano", "0"))
    return Span(
        trace_id=str(raw.get("traceId", raw.get("trace_id", ""))),
        span_id=str(raw.get("spanId", raw.get("span_id", ""))),
        parent_id=_opt_str(raw.get("parentSpanId", raw.get("parent_span_id"))),
        name=str(raw.get("name", "")),
        order=str(start).zfill(20),
        attributes=_attributes(raw.get("attributes")),
        events=_events(raw.get("events")),
    )


def _flat_span(raw: Mapping[str, object]) -> Span:
    context = raw.get("context")
    trace_id = span_id = ""
    if isinstance(context, Mapping):
        trace_id = str(context.get("trace_id", ""))
        span_id = str(context.get("span_id", ""))
    return Span(
        trace_id=trace_id or str(raw.get("trace_id", "")),
        span_id=span_id or str(raw.get("span_id", "")),
        parent_id=_opt_str(raw.get("parent_id")),
        name=str(raw.get("name", "")),
        order=str(raw.get("start_time", "")),
        attributes=_attributes(raw.get("attributes")),
        events=_events(raw.get("events")),
    )


def _opt_str(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _spans_in_document(doc: object) -> list[Span]:
    spans: list[Span] = []
    if isinstance(doc, Mapping):
        resource_spans = doc.get("resourceSpans", doc.get("resource_spans"))
        if isinstance(resource_spans, list):
            for resource in resource_spans:
                if not isinstance(resource, Mapping):
                    continue
                scopes = resource.get("scopeSpans", resource.get("scope_spans", []))
                if not isinstance(scopes, list):
                    continue
                for scope in scopes:
                    if not isinstance(scope, Mapping):
                        continue
                    raw_spans = scope.get("spans", [])
                    if isinstance(raw_spans, list):
                        spans.extend(_otlp_span(s) for s in raw_spans if isinstance(s, Mapping))
            return spans
        if "name" in doc and ("attributes" in doc or "context" in doc):
            return [_flat_span(doc)]
        return spans
    if isinstance(doc, list):
        for item in doc:
            spans.extend(_spans_in_document(item))
    return spans


def load_spans(path: Path) -> list[Span]:
    """Read every span in an OTLP/JSON or flat-span export (single document or JSONL)."""
    text = path.read_text(encoding="utf-8")
    documents: list[object] = []
    try:
        documents.append(json.loads(text))
    except json.JSONDecodeError:
        for number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                documents.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise OTelFormatError(f"{path}:{number}: not valid JSON ({exc.msg})") from exc
    spans: list[Span] = []
    for doc in documents:
        spans.extend(_spans_in_document(doc))
    if not spans:
        raise OTelFormatError(
            f"{path}: no spans found. Expected OTLP/JSON (resourceSpans[].scopeSpans[].spans[]) "
            "or flat span objects with name and attributes"
        )
    return spans


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


def _text_of(value: object) -> str | None:
    if isinstance(value, str):
        return value or None
    if isinstance(value, list | Mapping):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return None


def _event_content(event: SpanEvent) -> object:
    for key in EVENT_CONTENT_KEYS:
        if key in event.attributes:
            return event.attributes[key]
    return None


def _context_parts(span: Span) -> list[str]:
    parts: list[str] = []
    for key in CONTEXT_ATTRIBUTES:
        text = _text_of(span.attributes.get(key))
        if text:
            parts.append(text)
    for event in span.events:
        if event.name in CONTEXT_EVENTS:
            text = _text_of(_event_content(event))
            if text:
                parts.append(text)
    return parts


def _parse_arguments(raw: object, where: str) -> dict[str, object]:
    if isinstance(raw, str):
        try:
            parsed: object = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise OTelFormatError(
                f"{where}: tool arguments are not valid JSON ({exc.msg})"
            ) from exc
    else:
        parsed = raw
    if not isinstance(parsed, Mapping):
        raise OTelFormatError(f"{where}: tool arguments must decode to a JSON object")
    return {str(k): v for k, v in parsed.items()}


def _from_execute_tool_span(span: Span, context: str) -> ToolCall:
    where = f"span {span.span_id} ({span.name!r})"
    name = span.attributes.get(TOOL_NAME_KEY)
    if not isinstance(name, str) or not name:
        name = span.name.removeprefix(EXECUTE_TOOL).strip()
    if not name:
        raise OTelFormatError(f"{where}: execute_tool span without {TOOL_NAME_KEY}")
    if TOOL_ARGUMENTS_KEY not in span.attributes:
        raise OTelFormatError(
            f"{where}: execute_tool span without {TOOL_ARGUMENTS_KEY}. Tool arguments are opt-in "
            "in the OpenTelemetry GenAI conventions; enable their capture in your instrumentation, "
            "or export the universal JSONL shape instead"
        )
    call_id = span.attributes.get(TOOL_CALL_ID_KEY)
    return ToolCall(
        call_id=call_id if isinstance(call_id, str) and call_id else span.span_id,
        tool_name=name,
        arguments=_parse_arguments(span.attributes[TOOL_ARGUMENTS_KEY], where),
        context=context,
    )


def _from_choice_event(span: Span, event: SpanEvent, context: str) -> list[ToolCall]:
    where = f"span {span.span_id} event {CHOICE_EVENT}"
    content = _event_content(event)
    if isinstance(content, str):
        try:
            content = json.loads(content)
        except json.JSONDecodeError:
            return []
    if not isinstance(content, Mapping):
        return []
    message = content.get("message", content)
    tool_calls = message.get("tool_calls") if isinstance(message, Mapping) else None
    if not isinstance(tool_calls, list):
        return []
    calls: list[ToolCall] = []
    for i, raw in enumerate(tool_calls):
        if not isinstance(raw, Mapping):
            continue
        function = raw.get("function", raw)
        if not isinstance(function, Mapping):
            continue
        name = function.get("name")
        if not isinstance(name, str) or not name:
            raise OTelFormatError(f"{where}: tool_calls[{i}] has no function.name")
        call_id = raw.get("id")
        calls.append(
            ToolCall(
                call_id=call_id if isinstance(call_id, str) and call_id else f"{span.span_id}-{i}",
                tool_name=name,
                arguments=_parse_arguments(
                    function.get("arguments", {}), f"{where} tool_calls[{i}]"
                ),
                context=context,
            )
        )
    return calls


def extract_tool_calls(spans: Iterable[Span]) -> list[ToolCall]:
    """Recover tool calls from spans, trace by trace, in start order."""
    by_trace: defaultdict[str, list[Span]] = defaultdict(list)
    for span in spans:
        by_trace[span.trace_id].append(span)

    calls: list[ToolCall] = []
    for trace_spans in by_trace.values():
        ordered = sorted(trace_spans, key=lambda s: (s.order, s.span_id))
        for index, span in enumerate(ordered):
            visible: Sequence[Span] = ordered[: index + 1]
            context = "\n".join(part for s in visible for part in _context_parts(s))
            if span.attributes.get(OPERATION_KEY) == EXECUTE_TOOL:
                calls.append(_from_execute_tool_span(span, context))
            for event in span.events:
                if event.name == CHOICE_EVENT:
                    calls.extend(_from_choice_event(span, event, context))
    return calls


def read_otel_calls(path: Path) -> list[ToolCall]:
    """Load an export and return its tool calls, or raise ``NoToolCallsError`` naming the search."""
    spans = load_spans(path)
    calls = extract_tool_calls(spans)
    if not calls:
        raise NoToolCallsError(
            f"{path}: {len(spans)} span(s) parsed but no tool calls found. Looked for {LOOKED_FOR}."
        )
    return calls

"""The universal adapter: one JSON object per line, ``{"tool", "arguments", "context"}``.

Optional keys: ``call_id`` (a ULID is generated when absent), ``tool_schema`` (the tool's JSON
Schema, used for role hints and declared types), ``result`` (accepted and discarded: tool results
never enter Clearance). Any other key is an error naming it, so a trace written by the wrong
exporter fails on its first line instead of silently capturing the wrong fields.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path

from clearance.errors import ClearanceError
from clearance.model.calls import ToolCall, new_call_id

ACCEPTED_KEYS: frozenset[str] = frozenset(
    {"tool", "arguments", "context", "call_id", "tool_schema", "result"}
)


class TraceFormatError(ClearanceError):
    """A trace line does not have the universal shape."""

    def __init__(self, where: str, problem: str) -> None:
        self.where = where
        self.problem = problem
        super().__init__(
            f"{where}: {problem}. Expected one JSON object per line with keys "
            '"tool" (string), "arguments" (object), "context" (string or list of strings); '
            'optional "call_id", "tool_schema", "result".'
        )


def parse_call(obj: object, where: str, new_id: Callable[[], str] = new_call_id) -> ToolCall:
    """Turn one parsed JSON object into a ``ToolCall``."""
    if not isinstance(obj, Mapping):
        raise TraceFormatError(where, f"each line must be a JSON object, got {type(obj).__name__}")
    unknown = sorted(set(obj) - ACCEPTED_KEYS)
    if unknown:
        raise TraceFormatError(where, f"unknown key(s) {', '.join(unknown)}")

    tool = obj.get("tool")
    if not isinstance(tool, str) or not tool:
        raise TraceFormatError(where, '"tool" must be a non-empty string')

    arguments = obj.get("arguments")
    if not isinstance(arguments, Mapping):
        raise TraceFormatError(where, '"arguments" must be a JSON object')
    if not all(isinstance(k, str) for k in arguments):
        raise TraceFormatError(where, '"arguments" keys must be strings')

    raw_context = obj.get("context", "")
    if isinstance(raw_context, str):
        context = raw_context
    elif isinstance(raw_context, list) and all(isinstance(part, str) for part in raw_context):
        context = "\n".join(str(part) for part in raw_context)
    else:
        raise TraceFormatError(where, '"context" must be a string or a list of strings')

    call_id = obj.get("call_id")
    if call_id is None:
        call_id = new_id()
    elif not isinstance(call_id, str) or not call_id:
        raise TraceFormatError(where, '"call_id" must be a non-empty string when present')

    tool_schema = obj.get("tool_schema")
    if tool_schema is not None and not isinstance(tool_schema, Mapping):
        raise TraceFormatError(where, '"tool_schema" must be a JSON object when present')

    return ToolCall(
        call_id=call_id,
        tool_name=tool,
        arguments=dict(arguments),
        context=context,
        tool_schema=dict(tool_schema) if tool_schema is not None else None,
    )


def read_jsonl_calls(path: Path, new_id: Callable[[], str] = new_call_id) -> Iterator[ToolCall]:
    """Yield the calls in a universal-shape JSONL file. Blank lines are skipped."""
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            where = f"{path}:{number}"
            try:
                obj: object = json.loads(line)
            except json.JSONDecodeError as exc:
                raise TraceFormatError(where, f"not valid JSON ({exc.msg})") from exc
            yield parse_call(obj, where, new_id)

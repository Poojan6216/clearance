"""The Ollama adapter (Phase 4.1): ``POST {host}/api/chat`` with tools, no credential.

Ollama runs locally, so there is no key and no per-token price. Tool calls come back with the
arguments already parsed as an object and no call id; ids are synthesised per turn so the
conversation can carry results back under them (Ollama matches results by ``tool_name``).
A model that answers in prose when a tool was expected is not an error; it is a turn with no
tool calls, and the refusal phrase check marks it when it reads like one. A host that cannot
be reached is an error turn naming the host, counted.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from clearance.inference.base import (
    ChatMessage,
    CostEstimate,
    ModelPin,
    ProviderCounters,
    StopReason,
    ToolCallRequest,
    ToolSpec,
    ToolTurn,
    Usage,
    pin_string,
)
from clearance.inference.http import HttpJson, TransportError, UrllibJson
from clearance.inference.hub import InferenceError
from clearance.inference.pricing import LOCAL
from clearance.logs import get_logger

log = get_logger("inference.ollama")

PROVIDER = "ollama"
DEFAULT_HOST = "http://127.0.0.1:11434"
_DONE: Mapping[str, StopReason] = {"stop": "end_turn", "length": "max_tokens"}


def _wire_messages(system: str, messages: Sequence[ChatMessage]) -> list[dict[str, Any]]:
    wire: list[dict[str, Any]] = []
    if system:
        wire.append({"role": "system", "content": system})
    for message in messages:
        if message.role == "user":
            wire.extend(
                {"role": "tool", "content": r.content, "tool_name": r.tool_name}
                for r in message.tool_results
            )
            if message.text:
                wire.append({"role": "user", "content": message.text})
        else:
            entry: dict[str, Any] = {"role": "assistant", "content": message.text}
            if message.tool_calls:
                entry["tool_calls"] = [
                    {"function": {"name": c.name, "arguments": dict(c.arguments)}}
                    for c in message.tool_calls
                ]
            wire.append(entry)
    return wire


def _wire_tools(tools: Sequence[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": dict(t.input_schema),
            },
        }
        for t in tools
    ]


class OllamaProvider:
    """``ToolProvider`` over a local Ollama server."""

    def __init__(
        self,
        model: str,
        *,
        host: str = DEFAULT_HOST,
        transport: HttpJson | None = None,
        think: bool = False,
        timeout: float = 600.0,
    ) -> None:
        self._model = model
        self._host = host.rstrip("/")
        self._transport = transport if transport is not None else UrllibJson(timeout)
        self._think = think
        self._digest: str | None = None
        self.counters = ProviderCounters()

    def describe(self) -> ModelPin:
        """The model and, once looked up, the digest Ollama serves it from."""
        if self._digest is None:
            self._digest = self._lookup_digest()
        return ModelPin(PROVIDER, self._model, self._digest)

    def pin(self) -> str:
        return pin_string(self.describe())

    def estimate_cost(self, usage: Usage) -> CostEstimate:
        del usage
        return LOCAL

    def _lookup_digest(self) -> str | None:
        try:
            reply = self._transport.get(f"{self._host}/api/tags", {})
        except TransportError as exc:
            raise InferenceError(
                f"ollama at {self._host} is not reachable ({exc}); start it with `ollama serve` "
                f"and pull the model with `ollama pull {self._model}`"
            ) from exc
        if not reply.ok:
            raise InferenceError(
                f"ollama at {self._host} answered HTTP {reply.status} to /api/tags"
            )
        models = reply.mapping().get("models")
        if isinstance(models, list):
            for entry in models:
                if isinstance(entry, Mapping) and entry.get("name") in (
                    self._model,
                    f"{self._model}:latest",
                ):
                    digest = entry.get("digest")
                    return str(digest) if digest else None
        raise InferenceError(
            f"ollama at {self._host} does not have {self._model!r}; `ollama pull {self._model}`"
        )

    def complete_with_tools(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec],
        *,
        system: str = "",
        max_tokens: int,
    ) -> ToolTurn:
        body: dict[str, Any] = {
            "model": self._model,
            "messages": _wire_messages(system, messages),
            "stream": False,
            "think": self._think,
            "options": {"temperature": 0, "num_predict": max_tokens},
        }
        if tools:
            body["tools"] = _wire_tools(tools)
        try:
            reply = self._transport.post(f"{self._host}/api/chat", {}, body)
        except TransportError as exc:
            return self._record(self._error_turn(f"ollama at {self._host} unreachable: {exc}"))
        if not reply.ok:
            detail = reply.body if isinstance(reply.body, str) else str(reply.body)[:200]
            return self._record(self._error_turn(f"HTTP {reply.status}: {detail}"))
        try:
            return self._record(self._parse(reply.mapping()))
        except (TransportError, KeyError, TypeError, ValueError) as exc:
            return self._record(self._error_turn(f"unexpected reply shape: {exc}"))

    def _record(self, turn: ToolTurn) -> ToolTurn:
        self.counters.record(turn)
        return turn

    def _error_turn(self, error: str) -> ToolTurn:
        log.warning(
            "ollama chat failed",
            extra={"event": "inference.ollama.error", "model": self._model, "error": error},
        )
        return ToolTurn("", (), "error", Usage(), self._model, error=error)

    def _parse(self, data: Mapping[str, object]) -> ToolTurn:
        from clearance.inference.mlx import looks_like_refusal

        message = data["message"]
        if not isinstance(message, Mapping):
            raise ValueError("message is not an object")
        calls: list[ToolCallRequest] = []
        for item in message.get("tool_calls") or []:
            function = item["function"]
            arguments = function.get("arguments") or {}
            if isinstance(arguments, str):
                import json

                arguments = json.loads(arguments)
            if not isinstance(arguments, Mapping):
                raise ValueError(f"tool call {function.get('name')!r}: arguments are not an object")
            calls.append(
                ToolCallRequest(
                    f"call_{self.counters.calls}_{len(calls)}",
                    str(function["name"]),
                    dict(arguments),
                )
            )
        text = str(message.get("content") or "")
        raw_done = data.get("done_reason")
        stop: StopReason = _DONE.get(str(raw_done), "end_turn")
        if calls:
            stop = "tool_use"
        elif stop == "end_turn" and looks_like_refusal(text):
            stop = "refusal"
            log.warning(
                "model refused", extra={"event": "inference.ollama.refusal", "model": self._model}
            )
        return ToolTurn(
            text=text,
            tool_calls=tuple(calls),
            stop_reason=stop,
            usage=Usage(
                input_tokens=_count(data.get("prompt_eval_count")),
                output_tokens=_count(data.get("eval_count")),
            ),
            model=str(data.get("model") or self._model),
            raw_stop_reason=str(raw_done) if raw_done is not None else None,
        )


def _count(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0

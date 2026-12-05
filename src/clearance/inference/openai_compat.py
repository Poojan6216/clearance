"""The OpenAI-compatible adapter (Phase 4.1): ``POST {base_url}/chat/completions`` with tools.

Works against api.openai.com and against anything that speaks the same dialect (vLLM, LM Studio,
Ollama's compatibility endpoint, gateways). The key comes from the environment variable named
in ``credential_env`` (``OPENAI_API_KEY`` by default); a server that needs none can be told so.
A 401 or 403 is a ``MissingCredentialsError`` naming the variable; any other failure is an
error turn, counted. Tool-call arguments arrive as a JSON string and are parsed, never matched
as text; arguments that do not parse are an error turn too.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from clearance.inference.base import (
    ChatMessage,
    CostEstimate,
    MissingCredentialsError,
    ModelPin,
    ProviderCounters,
    StopReason,
    ToolCallRequest,
    ToolSpec,
    ToolTurn,
    Usage,
    credential_from_env,
    pin_string,
)
from clearance.inference.http import HttpJson, TransportError, UrllibJson
from clearance.inference.pricing import priced
from clearance.logs import get_logger

log = get_logger("inference.openai_compat")

PROVIDER = "openai_compat"
DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_CREDENTIAL_ENV = "OPENAI_API_KEY"
_FINISH: Mapping[str, StopReason] = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "length": "max_tokens",
    "content_filter": "refusal",
}


def _wire_messages(system: str, messages: Sequence[ChatMessage]) -> list[dict[str, Any]]:
    wire: list[dict[str, Any]] = []
    if system:
        wire.append({"role": "system", "content": system})
    for message in messages:
        if message.role == "user":
            wire.extend(
                {"role": "tool", "tool_call_id": r.tool_call_id, "content": r.content}
                for r in message.tool_results
            )
            if message.text:
                wire.append({"role": "user", "content": message.text})
        else:
            entry: dict[str, Any] = {"role": "assistant", "content": message.text or None}
            if message.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": json.dumps(dict(c.arguments))},
                    }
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


class OpenAICompatProvider:
    """``ToolProvider`` over the chat-completions dialect."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        credential_env: str | None = DEFAULT_CREDENTIAL_ENV,
        transport: HttpJson | None = None,
        prices: Mapping[str, tuple[float, float]] | None = None,
        prices_dated: str = "",
        max_tokens_field: str = "max_tokens",
        timeout: float = 120.0,
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._credential_env = credential_env
        self._transport = transport if transport is not None else UrllibJson(timeout)
        self._prices = prices or {}
        self._prices_dated = prices_dated
        self._max_tokens_field = max_tokens_field
        self.counters = ProviderCounters()

    def describe(self) -> ModelPin:
        return ModelPin(PROVIDER, self._model, None)

    def pin(self) -> str:
        return pin_string(self.describe())

    def estimate_cost(self, usage: Usage) -> CostEstimate:
        if not self._prices:
            return CostEstimate(None, f"no price table given for {self._base_url}")
        return priced(PROVIDER, self._model, usage, self._prices, self._prices_dated)

    def _headers(self) -> dict[str, str]:
        if self._credential_env is None:
            return {}
        key = credential_from_env(
            PROVIDER, self._credential_env, f"The server at {self._base_url} expects a key."
        )
        return {"Authorization": f"Bearer {key}"}

    def complete_with_tools(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec],
        *,
        system: str = "",
        max_tokens: int,
    ) -> ToolTurn:
        headers = self._headers()  # raises before any request when the key is missing
        body: dict[str, Any] = {
            "model": self._model,
            "messages": _wire_messages(system, messages),
            self._max_tokens_field: max_tokens,
            "temperature": 0,
        }
        if tools:
            body["tools"] = _wire_tools(tools)
        try:
            reply = self._transport.post(f"{self._base_url}/chat/completions", headers, body)
        except TransportError as exc:
            return self._record(self._error_turn(str(exc)))
        if reply.status in (401, 403):
            raise MissingCredentialsError(
                PROVIDER,
                self._credential_env or "(no variable configured)",
                f"{self._base_url} answered HTTP {reply.status} to the credential it was given.",
            )
        if not reply.ok:
            return self._record(self._error_turn(f"HTTP {reply.status}: {_brief(reply.body)}"))
        try:
            return self._record(self._parse(reply.mapping()))
        except (TransportError, KeyError, TypeError, ValueError) as exc:
            return self._record(self._error_turn(f"unexpected reply shape: {exc}"))

    def _record(self, turn: ToolTurn) -> ToolTurn:
        self.counters.record(turn)
        return turn

    def _error_turn(self, error: str) -> ToolTurn:
        log.warning(
            "chat completion failed",
            extra={"event": "inference.openai_compat.error", "model": self._model, "error": error},
        )
        return ToolTurn("", (), "error", Usage(), self._model, error=error)

    def _parse(self, data: Mapping[str, object]) -> ToolTurn:
        choices = data["choices"]
        if not isinstance(choices, list) or not choices:
            raise ValueError("no choices")
        choice = choices[0]
        message = choice["message"]
        raw_finish = choice.get("finish_reason")
        stop: StopReason = _FINISH.get(str(raw_finish), "end_turn")
        calls: list[ToolCallRequest] = []
        for item in message.get("tool_calls") or []:
            function = item["function"]
            raw_args = function.get("arguments", "{}")
            parsed: object = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            if not isinstance(parsed, Mapping):
                raise ValueError(f"tool call {function.get('name')!r}: arguments are not an object")
            calls.append(
                ToolCallRequest(
                    str(item.get("id") or f"call_{len(calls)}"), str(function["name"]), dict(parsed)
                )
            )
        if calls and stop == "end_turn":
            stop = "tool_use"
        usage_raw = data.get("usage") or {}
        if not isinstance(usage_raw, Mapping):
            usage_raw = {}
        text = message.get("content") or ""
        if stop == "refusal":
            log.warning(
                "model refused",
                extra={"event": "inference.openai_compat.refusal", "model": self._model},
            )
        return ToolTurn(
            text=str(text),
            tool_calls=tuple(calls),
            stop_reason=stop,
            usage=Usage(
                input_tokens=_count(usage_raw.get("prompt_tokens")),
                output_tokens=_count(usage_raw.get("completion_tokens")),
            ),
            model=str(data.get("model") or self._model),
            raw_stop_reason=str(raw_finish) if raw_finish is not None else None,
        )


def _brief(body: object) -> str:
    text = body if isinstance(body, str) else json.dumps(body)
    return text[:200]


def _count(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0

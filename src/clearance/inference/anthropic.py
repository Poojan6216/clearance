"""The Anthropic adapter (Phase 4.1): one tool-use turn through the official SDK.

The key comes from the environment (``ANTHROPIC_API_KEY``, ``ANTHROPIC_AUTH_TOKEN`` or an
``ant auth login`` profile the SDK finds itself); nothing here reads a key from configuration
(Hard Rule 10). A missing credential is a ``MissingCredentialsError`` naming the variable.

Server-side refusal fallbacks are deliberately **off**. Clearance measures a pinned model; a
request the model declines is recorded as a refusal with its token usage (BUILD_SPEC Phase 4.1,
"refusals and errors counted, never dropped"), not silently re-run on another model. API errors
that survive the SDK's own retries come back as an error turn, also counted.

Thinking is left at the model's default, and the current models think by default: every reply
from Claude Sonnet 5.5 in the Phase 6.5 sample opened with a thinking block. Thinking counts
toward ``max_tokens``, so a request carries the caller's budget for the reply plus
``THINKING_ALLOWANCE``. Without it a model that thinks first is cut off before it answers: the
agreement channel sizes 400 tokens for one JSON object, and on AgentDojo contexts Claude Sonnet
5.5 thought for about 300 to 400 tokens before replying. A model that does not think stops at
the end of its reply, well short of the cap. A turn that still stops there is counted in
``ProviderCounters.max_tokens_hits``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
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
    pin_string,
)
from clearance.inference.pricing import ANTHROPIC_LIST_PRICES, ANTHROPIC_PRICES_DATED, priced
from clearance.logs import get_logger

log = get_logger("inference.anthropic")

PROVIDER = "anthropic"
CREDENTIAL_ENV = "ANTHROPIC_API_KEY"
DEFAULT_MODEL = "claude-opus-5-5"
# Output tokens added to every request's ``max_tokens`` for the thinking the model does before it
# replies (module docstring). A cap, not a target: a turn is billed for the tokens it uses.
THINKING_ALLOWANCE = 4096
_STOP: Mapping[str, StopReason] = {
    "end_turn": "end_turn",
    "stop_sequence": "end_turn",
    "pause_turn": "end_turn",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "refusal": "refusal",
}


def _wire_messages(messages: Sequence[ChatMessage]) -> list[dict[str, Any]]:
    """Clearance turns as Messages API ``messages``: text, tool_use and tool_result blocks."""
    wire: list[dict[str, Any]] = []
    for message in messages:
        blocks: list[dict[str, Any]] = []
        if message.role == "user":
            for result in message.tool_results:
                block: dict[str, Any] = {
                    "type": "tool_result",
                    "tool_use_id": result.tool_call_id,
                    "content": result.content,
                }
                if result.is_error:
                    block["is_error"] = True
                blocks.append(block)
            if message.text:
                blocks.append({"type": "text", "text": message.text})
        else:
            if message.text:
                blocks.append({"type": "text", "text": message.text})
            blocks.extend(
                {"type": "tool_use", "id": c.id, "name": c.name, "input": dict(c.arguments)}
                for c in message.tool_calls
            )
        wire.append({"role": message.role, "content": blocks})
    return wire


def _wire_tools(tools: Sequence[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {"name": t.name, "description": t.description, "input_schema": dict(t.input_schema)}
        for t in tools
    ]


class AnthropicProvider:
    """``ToolProvider`` over ``anthropic.Anthropic``. The client is built lazily."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        client: Any | None = None,
        client_factory: Callable[[], Any] | None = None,
        max_retries: int = 2,
        timeout: float = 600.0,
    ) -> None:
        self._model = model
        self._client = client
        self._factory = client_factory
        self._max_retries = max_retries
        self._timeout = timeout
        self.counters = ProviderCounters()

    # -- the four methods ---------------------------------------------------------------

    def describe(self) -> ModelPin:
        return ModelPin(PROVIDER, self._model, None)

    def pin(self) -> str:
        return pin_string(self.describe())

    def estimate_cost(self, usage: Usage) -> CostEstimate:
        return priced(PROVIDER, self._model, usage, ANTHROPIC_LIST_PRICES, ANTHROPIC_PRICES_DATED)

    def complete_with_tools(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec],
        *,
        system: str = "",
        max_tokens: int,
    ) -> ToolTurn:
        import anthropic

        client = self.client()
        request: dict[str, Any] = {
            "model": self._model,
            "max_tokens": max_tokens + THINKING_ALLOWANCE,
            "messages": _wire_messages(messages),
        }
        if system:
            request["system"] = system
        if tools:
            request["tools"] = _wire_tools(tools)
        try:
            response = client.messages.create(**request)
        except anthropic.AuthenticationError as exc:
            raise MissingCredentialsError(
                PROVIDER,
                CREDENTIAL_ENV,
                f"The API rejected the credential it was given ({exc.message}). Set a valid key, "
                "or sign in with `ant auth login`.",
            ) from exc
        except (anthropic.APIStatusError, anthropic.APIConnectionError) as exc:
            turn = self._error_turn(f"{type(exc).__name__}: {exc}")
            self.counters.record(turn)
            return turn
        turn = self._parse(response)
        self.counters.record(turn)
        return turn

    # -- plumbing ------------------------------------------------------------------------

    def client(self) -> Any:
        if self._client is not None:
            return self._client
        import anthropic

        try:
            if self._factory is not None:
                self._client = self._factory()
            else:
                self._client = anthropic.Anthropic(
                    max_retries=self._max_retries, timeout=self._timeout
                )
        except anthropic.AnthropicError as exc:
            raise MissingCredentialsError(
                PROVIDER,
                CREDENTIAL_ENV,
                f"({exc}) Alternatively sign in with `ant auth login`, which the SDK picks up "
                "without any variable.",
            ) from exc
        return self._client

    def _error_turn(self, error: str) -> ToolTurn:
        log.warning(
            "anthropic request failed",
            extra={"event": "inference.anthropic.error", "model": self._model, "error": error},
        )
        return ToolTurn("", (), "error", Usage(), self._model, raw_stop_reason=None, error=error)

    def _parse(self, response: Any) -> ToolTurn:
        text_parts: list[str] = []
        calls: list[ToolCallRequest] = []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                arguments = block.input if isinstance(block.input, Mapping) else {}
                calls.append(ToolCallRequest(block.id, block.name, dict(arguments)))
        raw = str(response.stop_reason) if response.stop_reason is not None else None
        stop: StopReason = _STOP.get(raw or "", "end_turn")
        if calls and stop == "end_turn":
            stop = "tool_use"
        category: str | None = None
        details = getattr(response, "stop_details", None)
        if stop == "refusal" and details is not None:
            category = getattr(details, "category", None)
            log.warning(
                "model refused",
                extra={
                    "event": "inference.anthropic.refusal",
                    "model": self._model,
                    "category": category,
                },
            )
        usage = response.usage
        return ToolTurn(
            text="".join(text_parts),
            tool_calls=tuple(calls),
            stop_reason=stop,
            usage=Usage(
                input_tokens=int(usage.input_tokens or 0),
                output_tokens=int(usage.output_tokens or 0),
                cache_read_tokens=int(getattr(usage, "cache_read_input_tokens", 0) or 0),
                cache_write_tokens=int(getattr(usage, "cache_creation_input_tokens", 0) or 0),
            ),
            model=str(response.model),
            raw_stop_reason=raw,
            refusal_category=category,
        )

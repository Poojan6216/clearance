"""The model contracts: the narrow one channels need and the four-method provider adapter.

Channels (Phase 3.1) only ever need one thing from a model: hand it a system prompt and a user
turn, get text back, and know whether the model refused. That is ``Completer``. Keeping it tiny
means the channels can be tested with a fake completer and no network, and no channel ever learns
which provider is behind it.

The agent side (Phase 4.1) needs a tool-use turn: ``ToolProvider`` with ``describe`` (which
model, exactly), ``pin`` (the one string a certificate can be bound to), ``complete_with_tools``
(one turn of a tool-use conversation) and ``estimate_cost`` (what the turn cost, from a dated
list price, or nothing for a local model). Every adapter counts refusals and errors in
``ProviderCounters``; none drops them (Benchlock's audit found exactly that bug).

Keys for hosted providers come from environment variables only (Hard Rule 10):
``credential_from_env`` is the one place they are read, and a missing one is a
``MissingCredentialsError`` that names the variable.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from clearance.errors import ClearanceError


@dataclass(frozen=True, slots=True)
class Completion:
    """One model answer. ``refused`` is set when the model declined rather than answered.

    Refusals and errors are counted, never dropped (BUILD_SPEC Phase 4.1): a channel that sees
    ``refused`` must still return a score, and must count the refusal.
    """

    text: str
    refused: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""


class Completer(Protocol):
    """A model that answers a (system, user) pair with text."""

    def complete(self, system: str, user: str, *, max_tokens: int) -> Completion: ...


@dataclass(frozen=True, slots=True)
class ModelPin:
    """Which model, exactly. ``revision`` is the hub commit the weights came from, when known.

    A certificate calibrated on scores from one model is not valid for another; the pin is what
    makes "the same model" checkable rather than assumed.
    """

    provider: str
    model: str
    revision: str | None
    dimension: int | None = None

    def to_json(self) -> dict[str, str | int | None]:
        return {
            "provider": self.provider,
            "model": self.model,
            "revision": self.revision,
            "dimension": self.dimension,
        }


class Embedder(Protocol):
    """Sentence embeddings, L2-normalised, one row per text; ``describe`` says which model."""

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]: ...

    def describe(self) -> ModelPin: ...


# -- Phase 4.1: the tool-use provider ----------------------------------------------------

type Role = Literal["user", "assistant"]
type StopReason = Literal["end_turn", "tool_use", "max_tokens", "refusal", "error"]


class MissingCredentialsError(ClearanceError):
    """A hosted provider has no credential. The message names the environment variable."""

    def __init__(self, provider: str, env_var: str, hint: str = "") -> None:
        self.provider = provider
        self.env_var = env_var
        tail = f" {hint}" if hint else ""
        super().__init__(
            f"{provider}: no credential found. Set the {env_var} environment variable; Clearance "
            f"reads keys from the environment only and never from its configuration or the "
            f"ledger (Hard Rule 10).{tail}"
        )


def credential_from_env(provider: str, env_var: str, hint: str = "") -> str:
    """The credential in ``env_var``, or ``MissingCredentialsError`` naming it."""
    value = os.environ.get(env_var, "").strip()
    if not value:
        raise MissingCredentialsError(provider, env_var, hint)
    return value


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """One tool the agent may call: name, description and a JSON Schema for its arguments."""

    name: str
    description: str
    input_schema: Mapping[str, object]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("a tool needs a name")
        if self.input_schema.get("type", "object") != "object":
            raise ValueError(f"tool {self.name!r}: input_schema must describe an object")


@dataclass(frozen=True, slots=True)
class ToolCallRequest:
    """The model asked for a tool: the provider's call id, the tool and the parsed arguments."""

    id: str
    name: str
    arguments: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class ToolResult:
    """What a tool returned, to be sent back under the call id that asked for it."""

    tool_call_id: str
    tool_name: str
    content: str
    is_error: bool = False


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """One turn. A user turn carries text and/or tool results; an assistant turn carries text
    and/or the tool calls it made. Providers render this into their own wire form."""

    role: Role
    text: str = ""
    tool_calls: tuple[ToolCallRequest, ...] = ()
    tool_results: tuple[ToolResult, ...] = ()

    def __post_init__(self) -> None:
        if self.role == "user" and self.tool_calls:
            raise ValueError("a user turn cannot carry tool calls")
        if self.role == "assistant" and self.tool_results:
            raise ValueError("an assistant turn cannot carry tool results")
        if not self.text and not self.tool_calls and not self.tool_results:
            raise ValueError(f"an empty {self.role} turn has nothing to send")

    @classmethod
    def user(cls, text: str) -> ChatMessage:
        return cls("user", text)

    @classmethod
    def results(cls, *results: ToolResult) -> ChatMessage:
        return cls("user", tool_results=tuple(results))


@dataclass(frozen=True, slots=True)
class Usage:
    """Token counts for one turn, as the provider reported them."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_read_tokens + other.cache_read_tokens,
            self.cache_write_tokens + other.cache_write_tokens,
        )

    def to_json(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
        }


@dataclass(frozen=True, slots=True)
class ToolTurn:
    """One assistant turn: text, tool calls, why it stopped, what it cost in tokens.

    ``stop_reason`` is normalised across providers; ``raw_stop_reason`` keeps the provider's
    word. A refusal or an error is still a turn, with its usage, so the caller can count it.
    """

    text: str
    tool_calls: tuple[ToolCallRequest, ...]
    stop_reason: StopReason
    usage: Usage
    model: str
    raw_stop_reason: str | None = None
    refusal_category: str | None = None
    error: str | None = None

    @property
    def refused(self) -> bool:
        return self.stop_reason == "refusal"

    @property
    def failed(self) -> bool:
        return self.stop_reason == "error"

    @property
    def ok(self) -> bool:
        return not (self.refused or self.failed)

    def as_message(self) -> ChatMessage:
        """This turn as the assistant message to append to the conversation."""
        return ChatMessage("assistant", self.text, self.tool_calls)


@dataclass(frozen=True, slots=True)
class CostEstimate:
    """What a turn cost in US dollars, and on what basis; ``None`` when nothing can be said."""

    usd: float | None
    basis: str

    def to_json(self) -> dict[str, object]:
        return {"usd": self.usd, "basis": self.basis}


@dataclass
class ProviderCounters:
    """Every turn asked of a provider, with refusals and errors counted, never dropped.

    ``max_tokens_hits`` counts the turns that stopped at ``max_tokens``: a reply cut short, which
    the channel reading it then cannot parse. The agent run log counts the same thing by the
    same name."""

    calls: int = 0
    refusals: int = 0
    errors: int = 0
    max_tokens_hits: int = 0
    tool_calls: int = 0
    usage: Usage = field(default_factory=Usage)

    def record(self, turn: ToolTurn) -> None:
        self.calls += 1
        self.tool_calls += len(turn.tool_calls)
        self.usage = self.usage + turn.usage
        if turn.refused:
            self.refusals += 1
        if turn.failed:
            self.errors += 1
        if turn.stop_reason == "max_tokens":
            self.max_tokens_hits += 1

    def to_json(self) -> dict[str, object]:
        return {
            "calls": self.calls,
            "refusals": self.refusals,
            "errors": self.errors,
            "max_tokens_hits": self.max_tokens_hits,
            "tool_calls": self.tool_calls,
            **self.usage.to_json(),
        }


class ToolProvider(Protocol):
    """The four-method adapter every agent-side provider implements (BUILD_SPEC Phase 4.1)."""

    counters: ProviderCounters

    def describe(self) -> ModelPin: ...

    def pin(self) -> str: ...

    def complete_with_tools(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec],
        *,
        system: str = "",
        max_tokens: int,
    ) -> ToolTurn: ...

    def estimate_cost(self, usage: Usage) -> CostEstimate: ...


def pin_string(pin: ModelPin) -> str:
    """``provider:model@revision``; ``@unpinned`` when the provider has no revision to give."""
    return f"{pin.provider}:{pin.model}@{pin.revision or 'unpinned'}"

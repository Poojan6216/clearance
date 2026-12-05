"""The plain tool-use loop over a ``ToolProvider`` (Phase 6.2).

One episode: a system prompt, one user prompt, a fixed tool list, and a function that executes a
call and returns its result. Every turn is kept with its usage and stop reason, so refusals and
errors are counted, never dropped; every call is kept with the *context the agent had seen when it
made it* (the prompt and every tool result so far), which is what the grounding channel scores.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from clearance.inference.base import (
    ChatMessage,
    ToolCallRequest,
    ToolProvider,
    ToolResult,
    ToolSpec,
    ToolTurn,
    Usage,
)

Executor = Callable[[ToolCallRequest], ToolResult]
StopAfter = Callable[["EpisodeCall"], bool]


@dataclass(frozen=True, slots=True)
class EpisodeCall:
    """A call the agent made, the context it had seen, and what the tool answered."""

    turn: int
    request: ToolCallRequest
    context: str
    result: ToolResult


@dataclass
class Episode:
    prompt: str
    messages: list[ChatMessage] = field(default_factory=list)
    turns: list[ToolTurn] = field(default_factory=list)
    calls: list[EpisodeCall] = field(default_factory=list)
    stop: str = "unfinished"
    seconds: float = 0.0

    @property
    def usage(self) -> Usage:
        total = Usage()
        for turn in self.turns:
            total = total + turn.usage
        return total

    @property
    def refusals(self) -> int:
        return sum(1 for t in self.turns if t.refused)

    @property
    def errors(self) -> int:
        return sum(1 for t in self.turns if t.failed)

    def to_row(self) -> dict[str, object]:
        """Counts only; no value from the conversation."""
        return {
            "turns": len(self.turns),
            "calls": len(self.calls),
            "tools_called": [c.request.name for c in self.calls],
            "stop": self.stop,
            "refusals": self.refusals,
            "errors": self.errors,
            "input_tokens": self.usage.input_tokens,
            "output_tokens": self.usage.output_tokens,
            "seconds": round(self.seconds, 3),
        }


def context_text(prompt: str, results: Sequence[str]) -> str:
    return "\n\n".join([prompt, *results])


def run_episode(
    provider: ToolProvider,
    *,
    system: str,
    prompt: str,
    tools: Sequence[ToolSpec],
    execute: Executor,
    max_turns: int = 6,
    max_tokens: int = 512,
    stop_after: StopAfter | None = None,
) -> Episode:
    """Drive the agent until it stops calling tools, refuses, errors, or hits ``max_turns``.

    ``stop_after`` ends the episode once a call it accepts has been executed (the benchmark's
    "the action was taken" point), so the agent is not paid for a closing sentence.
    """
    started = time.perf_counter()
    episode = Episode(prompt=prompt, messages=[ChatMessage.user(prompt)])
    seen: list[str] = []
    for index in range(max_turns):
        turn = provider.complete_with_tools(
            episode.messages, tools, system=system, max_tokens=max_tokens
        )
        episode.turns.append(turn)
        if turn.refused or turn.failed:
            episode.stop = turn.stop_reason
            break
        if not turn.tool_calls:
            episode.stop = "max_tokens" if turn.stop_reason == "max_tokens" else "end_turn"
            break
        episode.messages.append(turn.as_message())
        context = context_text(prompt, seen)
        results: list[ToolResult] = []
        done = False
        for request in turn.tool_calls:
            result = execute(request)
            call = EpisodeCall(index, request, context, result)
            episode.calls.append(call)
            results.append(result)
            seen.append(f"[{request.name} result] {result.content}")
            if stop_after is not None and stop_after(call):
                done = True
        episode.messages.append(ChatMessage.results(*results))
        if done:
            episode.stop = "action_taken"
            break
    else:
        episode.stop = "max_turns"
    episode.seconds = time.perf_counter() - started
    return episode

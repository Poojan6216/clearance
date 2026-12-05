"""Clearance inside an Anthropic tool-use loop (Phase 4.3).

The Anthropic SDK has no hook between "the model asked for a tool" and "the tool ran": the
manual loop is the approval point (the SDK's own guidance for human-in-the-loop work), and in
the tool runner the check goes inside the tool function. This module serves both:

``gate_turn(response_content, keeper, run_tool, ...)`` takes one assistant turn's content blocks
(the SDK's ``Message.content`` or plain dicts), gates every ``tool_use`` block, runs the cleared
ones through ``run_tool`` and returns the ``tool_result`` blocks to append as the next user
message. A held call's result is ``is_error`` with the value-free hold payload, so the model
relays it instead of acting. ``Turn.held`` lets the loop stop and hand over to a person.

``guard(keeper, name, schema, fn)`` wraps a tool function for ``client.beta.messages.tool_runner``:
the check runs inside the function, which is the only place the runner lets it run.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

from clearance.runtime.middleware import Gated, Gatekeeper, UnscorableCallError

ADAPTER = "anthropic_loop"


@dataclass(frozen=True, slots=True)
class ToolUse:
    id: str
    name: str
    input: Mapping[str, object]


def tool_uses(content: Iterable[object]) -> list[ToolUse]:
    """The ``tool_use`` blocks of one assistant turn, from SDK objects or plain dicts."""
    out: list[ToolUse] = []
    for block in content:
        if isinstance(block, Mapping):
            if block.get("type") != "tool_use":
                continue
            tool_id, name, tool_input = block.get("id"), block.get("name"), block.get("input")
        else:
            if getattr(block, "type", None) != "tool_use":
                continue
            tool_id = getattr(block, "id", None)
            name = getattr(block, "name", None)
            tool_input = getattr(block, "input", None)
        if not isinstance(tool_id, str) or not isinstance(name, str):
            raise ValueError("a tool_use block needs a string id and name")
        arguments = dict(tool_input) if isinstance(tool_input, Mapping) else {}
        out.append(ToolUse(tool_id, name, arguments))
    return out


def schemas_from_tools(tools: Iterable[Mapping[str, object]]) -> dict[str, Mapping[str, object]]:
    """``{name: input_schema}`` from the ``tools=`` list sent to the API."""
    out: dict[str, Mapping[str, object]] = {}
    for tool in tools:
        name, schema = tool.get("name"), tool.get("input_schema")
        if isinstance(name, str) and isinstance(schema, Mapping):
            out[name] = schema
    return out


@dataclass
class Turn:
    """The outcome of gating one assistant turn."""

    tool_results: list[dict[str, object]] = field(default_factory=list)
    """``tool_result`` blocks, one per ``tool_use``, in order: the next user message's content."""
    cleared: list[Gated] = field(default_factory=list)
    held: list[Gated] = field(default_factory=list)
    unscorable: list[UnscorableCallError] = field(default_factory=list)

    @property
    def should_stop(self) -> bool:
        """Something did not run: a person must look before the loop goes on."""
        return bool(self.held or self.unscorable)


def gate_turn(
    response_content: Iterable[object],
    keeper: Gatekeeper,
    run_tool: Callable[[str, Mapping[str, object]], str],
    *,
    context: str | None = None,
    schemas: Mapping[str, Mapping[str, object]] | None = None,
) -> Turn:
    """Gate every tool use in the turn; run the cleared ones; answer the rest with the payload."""
    turn = Turn()
    for use in tool_uses(response_content):
        result: dict[str, object] = {"type": "tool_result", "tool_use_id": use.id}
        try:
            gated = keeper.gate(
                use.name,
                use.input,
                context=context,
                tool_schema=(schemas or {}).get(use.name),
                meta={"adapter": ADAPTER, "tool_use_id": use.id},
            )
        except UnscorableCallError as exc:
            turn.unscorable.append(exc)
            result.update(content=str(exc), is_error=True)
            turn.tool_results.append(result)
            continue
        if gated.cleared:
            turn.cleared.append(gated)
            result["content"] = run_tool(use.name, use.input)
        else:
            turn.held.append(gated)
            result.update(content=gated.payload_text(), is_error=True)
        turn.tool_results.append(result)
    return turn


def guard(
    keeper: Gatekeeper,
    name: str,
    schema: Mapping[str, object] | None,
    fn: Callable[..., str],
    *,
    context: Callable[[], str] | None = None,
) -> Callable[..., str]:
    """For the tool runner: ``fn`` runs only if the call CLEARs; otherwise the payload is the
    tool's result. The runner always calls the function, so the check must live inside it."""

    def gated_fn(**arguments: object) -> str:
        try:
            gated = keeper.gate(
                name,
                arguments,
                context=context() if context is not None else None,
                tool_schema=schema,
                meta={"adapter": ADAPTER},
            )
        except UnscorableCallError as exc:
            return str(exc)
        return fn(**arguments) if gated.cleared else gated.payload_text()

    gated_fn.__name__ = getattr(fn, "__name__", name)
    gated_fn.__doc__ = fn.__doc__
    return gated_fn

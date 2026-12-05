"""Clearance inside the OpenAI Agents SDK (Phase 4.3).

The SDK's own interception point for a tool call before it runs is a *tool input guardrail*: a
function attached to a ``function_tool`` that sees the tool's arguments and either allows the
call, rejects it with a message the model reads instead of a result, or trips an exception that
ends the run. This adapter is that guardrail. CLEAR allows; HOLD, UNCERTIFIABLE and a refusal
reject with the value-free hold payload (``on_hold="reject"``, the default) or raise
``ToolInputGuardrailTripwireTriggered`` (``on_hold="raise"``) so the host's loop stops and a
person is brought in. A call the channels cannot score is rejected with the fault named; it
never runs.

Requires the ``adapters`` extra (``openai-agents``).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any, Literal

from agents.tool import FunctionTool
from agents.tool_guardrails import (
    ToolGuardrailFunctionOutput,
    ToolInputGuardrail,
    ToolInputGuardrailData,
)

from clearance.runtime.middleware import Gatekeeper, UnscorableCallError

ADAPTER = "openai_agents"


def arguments_of(data: ToolInputGuardrailData) -> dict[str, object]:
    """The tool's arguments as the model produced them (a JSON string on the context)."""
    raw = data.context.tool_arguments or "{}"
    parsed: object = json.loads(raw)
    return dict(parsed) if isinstance(parsed, Mapping) else {}


def schema_of(data: ToolInputGuardrailData) -> Mapping[str, object] | None:
    """The agent's own JSON Schema for the tool being called, for the schema channel."""
    for tool in data.agent.tools:
        if isinstance(tool, FunctionTool) and tool.name == data.context.tool_name:
            return tool.params_json_schema
    return None


def clearance_guardrail(
    keeper: Gatekeeper,
    *,
    context: Callable[[], str] | None = None,
    on_hold: Literal["reject", "raise"] = "reject",
    name: str = "clearance",
) -> ToolInputGuardrail[Any]:
    """The guardrail to list in ``function_tool(tool_input_guardrails=[...])``."""

    def guard(data: ToolInputGuardrailData) -> ToolGuardrailFunctionOutput:
        ctx = data.context
        try:
            gated = keeper.gate(
                ctx.tool_name,
                arguments_of(data),
                context=context() if context is not None else None,
                tool_schema=schema_of(data),
                meta={"adapter": ADAPTER, "tool_call_id": ctx.tool_call_id},
            )
        except UnscorableCallError as exc:
            return ToolGuardrailFunctionOutput.reject_content(
                str(exc), output_info={"call_id": exc.call_id, "unscorable": True}
            )
        if gated.cleared:
            return ToolGuardrailFunctionOutput.allow(
                output_info={"call_id": gated.call_id, "verdict": gated.verdict}
            )
        payload = gated.payload()
        if on_hold == "raise":
            return ToolGuardrailFunctionOutput.raise_exception(output_info=payload)
        return ToolGuardrailFunctionOutput.reject_content(gated.payload_text(), output_info=payload)

    return ToolInputGuardrail(guardrail_function=guard, name=name)

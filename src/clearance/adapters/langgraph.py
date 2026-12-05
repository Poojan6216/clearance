"""Clearance inside a LangGraph graph (Phase 4.3).

LangGraph's own pause is ``interrupt()``: called inside a node or a tool, it suspends the graph,
persists its state through the checkpointer and surfaces a value to the caller; the caller
resumes with ``Command(resume=...)`` and that value becomes ``interrupt()``'s return. This adapter
wraps a tool so that a call which does not CLEAR raises that interrupt with the value-free hold
payload. A resume of ``{"action": "approve"}`` runs the tool, which is the person's review
happening; anything else makes the hold message the tool's result.

LangGraph restarts the node from the top on resume, so the wrapped tool gates the call again
before ``interrupt()`` returns the resume value. Both verdicts are recorded; they are the same
decision on the same arguments under the same certificate, and the second is what the person
approved or declined.

Requires the ``adapters`` extra (``langgraph``, which brings ``langchain-core``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from langgraph.types import interrupt

from clearance.errors import ClearanceError
from clearance.runtime.middleware import Gatekeeper, UnscorableCallError

ADAPTER = "langgraph"
APPROVE = "approve"


def tool_schema(tool: BaseTool) -> Mapping[str, object]:
    """The tool's argument schema as JSON Schema, for the schema channel."""
    schema = tool.tool_call_schema
    if isinstance(schema, Mapping):
        return dict(schema)
    builder = getattr(schema, "model_json_schema", None)
    if builder is None:
        raise ClearanceError(
            f"tool {tool.name!r} declares a pydantic v1 args_schema; Clearance needs pydantic v2 "
            "(BaseModel.model_json_schema) to read the argument schema"
        )
    produced: object = builder()
    return dict(produced) if isinstance(produced, Mapping) else {}


def approved(answer: object) -> bool:
    """The person's resume value means "run it"."""
    if answer is True:
        return True
    return isinstance(answer, Mapping) and answer.get("action") == APPROVE


def gated_tool(
    tool: BaseTool,
    keeper: Gatekeeper,
    *,
    context: Callable[[], str] | None = None,
) -> StructuredTool:
    """``tool`` behind the gate: same name, description and arguments; runs only on CLEAR or on
    a person's approval through the graph's interrupt."""
    schema = tool_schema(tool)

    def run(**arguments: Any) -> Any:
        try:
            gated = keeper.gate(
                tool.name,
                arguments,
                context=context() if context is not None else None,
                tool_schema=schema,
                meta={"adapter": ADAPTER},
            )
        except UnscorableCallError as exc:
            return str(exc)
        if gated.cleared:
            return tool.invoke(arguments)
        answer = interrupt(gated.payload())
        if approved(answer):
            return tool.invoke(arguments)
        return gated.message

    return StructuredTool.from_function(
        func=run,
        name=tool.name,
        description=tool.description,
        args_schema=tool.tool_call_schema,
        infer_schema=False,
    )

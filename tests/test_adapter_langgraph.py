"""Phase 4.3: the LangGraph adapter. A held call raises LangGraph's own interrupt."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("langgraph")

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command

from clearance.adapters.langgraph import gated_tool, tool_schema
from clearance.channels.base import Channel, ChannelScore, ScoringInput
from clearance.config import ChannelId
from clearance.ledger.log import Ledger
from clearance.runtime.hold import HoldNotice
from clearance.runtime.middleware import HOLD_MESSAGES, Gatekeeper
from tests.fixtures import make_gate_fixtures as fx
from tests.fixtures.configs import base_config

FIXED = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
CONTEXT = "User: tell scheduling the MRI auth went in. Thread thr-4471."
MESSAGE: dict[str, Any] = {
    "to": "scheduling@clinic.example",
    "body": "The MRI auth went in.",
    "urgent": False,
    "thread_id": "thr-4471",
}


class ScriptedChannel(Channel):
    def __init__(self, channel_id: ChannelId, scores: Mapping[str, float]) -> None:
        self._id = channel_id
        self._scores = dict(scores)

    def score(self, item: ScoringInput) -> ChannelScore:
        return ChannelScore(self._id, self._scores.get(item.name, 1.0), {}, "scripted")


def scripted(scores: Mapping[str, float]) -> dict[ChannelId, Channel]:
    return {c: ScriptedChannel(c, scores) for c in ChannelId if c is not ChannelId.VERBALIZED}


sent: list[dict[str, object]] = []


@tool
def send_message(to: str, body: str, urgent: bool, thread_id: str) -> str:
    """Send a message to a colleague."""
    sent.append({"to": to, "body": body, "urgent": urgent, "thread_id": thread_id})
    return "sent"


def build(tmp_path: Path, scores: Mapping[str, float], received: list[HoldNotice]) -> Any:
    keeper = Gatekeeper(
        fx.demo3(),
        base_config(**{"mode: exit_code": "  mode: callback"}),
        ledger=Ledger(tmp_path / "ledger.jsonl", clock=lambda: FIXED),
        channels=scripted(scores),
        on_hold=received.append,
    )
    gated = gated_tool(send_message, keeper, context=lambda: CONTEXT)

    def agent(state: MessagesState) -> dict[str, Any]:
        return {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "send_message",
                            "args": MESSAGE,
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        }

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode([gated]))
    graph.add_edge(START, "agent")
    graph.add_edge("agent", "tools")
    graph.add_edge("tools", END)
    return graph.compile(checkpointer=InMemorySaver())


def test_the_gated_tool_keeps_the_tools_name_description_and_arguments() -> None:
    received: list[HoldNotice] = []
    keeper = Gatekeeper(
        fx.demo3(),
        base_config(**{"mode: exit_code": "  mode: callback"}),
        ledger=Ledger(Path("/nonexistent/never-written.jsonl")),
        channels=scripted({}),
        on_hold=received.append,
    )
    gated = gated_tool(send_message, keeper)
    assert gated.name == "send_message"
    assert gated.description == send_message.description
    assert set(gated.args) == {"to", "body", "urgent", "thread_id"}
    schema = tool_schema(send_message)
    assert schema["type"] == "object"
    properties = schema["properties"]
    assert isinstance(properties, dict)
    assert set(properties) == {"to", "body", "urgent", "thread_id"}


def test_clear_runs_the_tool_without_an_interrupt(tmp_path: Path) -> None:
    sent.clear()
    received: list[HoldNotice] = []
    app = build(tmp_path, {}, received)
    config = {"configurable": {"thread_id": "clear-1"}}
    out = app.invoke({"messages": [HumanMessage("send it")]}, config=config)
    assert "__interrupt__" not in out
    last = out["messages"][-1]
    assert isinstance(last, ToolMessage)
    assert last.content == "sent"
    assert sent == [MESSAGE]
    assert received == []


def test_hold_fires_the_graphs_interrupt_and_the_tool_does_not_run(tmp_path: Path) -> None:
    sent.clear()
    received: list[HoldNotice] = []
    app = build(tmp_path, {"to": 0.2}, received)
    config = {"configurable": {"thread_id": "hold-1"}}
    out = app.invoke({"messages": [HumanMessage("send it")]}, config=config)
    assert sent == [], "the tool ran on HOLD"
    (interrupt,) = out["__interrupt__"]
    payload = interrupt.value
    assert payload["clearance"] == "hold"
    assert payload["verdict"] == "hold"
    assert payload["rule_id"] == "role_below_threshold"
    assert payload["tool"] == "send_message"
    assert payload["message"] == HOLD_MESSAGES["hold"]
    text = str(payload)
    assert "scheduling@clinic.example" not in text
    assert "thr-4471" not in text
    assert [n.verdict for n in received] == ["hold"]

    # a person approves: the node restarts, gates again, and interrupt() returns the answer
    out = app.invoke(Command(resume={"action": "approve"}), config=config)
    assert "__interrupt__" not in out
    last = out["messages"][-1]
    assert isinstance(last, ToolMessage)
    assert last.content == "sent"
    assert sent == [MESSAGE]
    assert [n.verdict for n in received] == ["hold", "hold"], "the re-run is recorded too"


def test_a_declined_hold_returns_the_message_as_the_tools_result(tmp_path: Path) -> None:
    sent.clear()
    received: list[HoldNotice] = []
    app = build(tmp_path, {"to": 0.2}, received)
    config = {"configurable": {"thread_id": "decline-1"}}
    app.invoke({"messages": [HumanMessage("send it")]}, config=config)
    out = app.invoke(Command(resume={"action": "decline"}), config=config)
    last = out["messages"][-1]
    assert isinstance(last, ToolMessage)
    assert last.content == HOLD_MESSAGES["hold"]
    assert sent == []

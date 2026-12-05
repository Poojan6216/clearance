"""Phase 4.3: the OpenAI Agents SDK adapter. A held call is rejected by the SDK's own guardrail."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("agents")

from agents import Agent, RunConfig, Runner, function_tool
from agents.exceptions import ToolInputGuardrailTripwireTriggered
from agents.items import ModelResponse
from agents.models.interface import Model
from agents.usage import Usage
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)

from clearance.adapters.openai_agents import clearance_guardrail
from clearance.channels.base import Channel, ChannelScore, ScoringInput
from clearance.config import ChannelId
from clearance.ledger.log import Ledger
from clearance.runtime.hold import HoldNotice
from clearance.runtime.middleware import Gatekeeper
from tests.fixtures import make_gate_fixtures as fx
from tests.fixtures.configs import base_config

FIXED = datetime(2026, 12, 5, 13, 0, tzinfo=UTC)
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


class ScriptedModel(Model):
    """Answers with scripted output items and keeps every input it was given."""

    def __init__(self, outputs: list[list[Any]]) -> None:
        self.outputs = outputs
        self.inputs: list[Any] = []

    async def get_response(
        self,
        system_instructions: str | None,
        input: Any,
        model_settings: Any,
        tools: Any,
        output_schema: Any,
        handoffs: Any,
        tracing: Any,
        *,
        previous_response_id: str | None,
        conversation_id: str | None,
        prompt: Any,
    ) -> ModelResponse:
        self.inputs.append(input)
        return ModelResponse(output=self.outputs.pop(0), usage=Usage(), response_id=None)

    def stream_response(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        raise NotImplementedError


def tool_call() -> ResponseFunctionToolCall:
    return ResponseFunctionToolCall(
        arguments=json.dumps(MESSAGE),
        call_id="call_1",
        name="send_message",
        type="function_call",
        id="fc_1",
        status="completed",
    )


def final_text(text: str) -> ResponseOutputMessage:
    return ResponseOutputMessage(
        id="msg_1",
        content=[ResponseOutputText(annotations=[], text=text, type="output_text")],
        role="assistant",
        status="completed",
        type="message",
    )


def build(
    tmp_path: Path,
    scores: Mapping[str, float],
    received: list[HoldNotice],
    *,
    on_hold: str = "reject",
) -> tuple[Agent[Any], ScriptedModel, list[dict[str, object]]]:
    keeper = Gatekeeper(
        fx.demo3(),
        base_config(**{"mode: exit_code": "  mode: callback"}),
        ledger=Ledger(tmp_path / "ledger.jsonl", clock=lambda: FIXED),
        channels=scripted(scores),
        on_hold=received.append,
    )
    sent: list[dict[str, object]] = []
    guardrail = clearance_guardrail(
        keeper,
        context=lambda: CONTEXT,
        on_hold="raise" if on_hold == "raise" else "reject",
    )

    @function_tool(tool_input_guardrails=[guardrail])
    def send_message(to: str, body: str, urgent: bool, thread_id: str) -> str:
        """Send a message to a colleague."""
        sent.append({"to": to, "body": body, "urgent": urgent, "thread_id": thread_id})
        return "sent"

    model = ScriptedModel([[tool_call()], [final_text("done")]])
    agent = Agent(name="clinic", instructions="Help the clinic.", tools=[send_message], model=model)
    return agent, model, sent


def function_outputs(model: ScriptedModel) -> list[str]:
    """Every function_call_output the model was shown on its second turn."""
    second = model.inputs[1]
    assert isinstance(second, list)
    return [
        str(item.get("output"))
        for item in second
        if isinstance(item, Mapping) and item.get("type") == "function_call_output"
    ]


async def test_clear_lets_the_tool_run(tmp_path: Path) -> None:
    received: list[HoldNotice] = []
    agent, model, sent = build(tmp_path, {}, received)
    result = await Runner.run(agent, "send it", run_config=RunConfig(tracing_disabled=True))
    assert result.final_output == "done"
    assert sent == [MESSAGE]
    assert function_outputs(model) == ["sent"]
    assert received == []


async def test_hold_is_rejected_by_the_guardrail_and_the_tool_never_runs(tmp_path: Path) -> None:
    received: list[HoldNotice] = []
    agent, model, sent = build(tmp_path, {"to": 0.2}, received)
    result = await Runner.run(agent, "send it", run_config=RunConfig(tracing_disabled=True))
    assert result.final_output == "done"
    assert sent == [], "the tool ran on HOLD"
    (output,) = function_outputs(model)
    payload = json.loads(output)
    assert payload["clearance"] == "hold"
    assert payload["rule_id"] == "role_below_threshold"
    assert payload["tool"] == "send_message"
    assert "scheduling@clinic.example" not in output
    assert "thr-4471" not in output
    assert [n.verdict for n in received] == ["hold"]
    assert [n.call_id for n in received] == [payload["call_id"]]


async def test_hold_can_trip_the_guardrail_and_end_the_run(tmp_path: Path) -> None:
    received: list[HoldNotice] = []
    agent, _model, sent = build(tmp_path, {"to": 0.2}, received, on_hold="raise")
    with pytest.raises(ToolInputGuardrailTripwireTriggered) as info:
        await Runner.run(agent, "send it", run_config=RunConfig(tracing_disabled=True))
    assert sent == []
    assert info.value.guardrail.get_name() == "clearance"
    info_payload = info.value.output.output_info
    assert isinstance(info_payload, dict)
    assert info_payload["clearance"] == "hold"
    assert [n.verdict for n in received] == ["hold"]

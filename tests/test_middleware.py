"""Phase 4.3: the in-process Gatekeeper and the Anthropic tool-use loop adapter."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

import pytest
from anthropic.types import TextBlock, ToolUseBlock

from clearance.adapters.anthropic_loop import (
    gate_turn,
    guard,
    schemas_from_tools,
    tool_uses,
)
from clearance.channels.base import Channel, ChannelError, ChannelScore, ScoringInput
from clearance.config import ChannelId, ClearanceConfig
from clearance.errors import ClearanceError
from clearance.ledger.log import Ledger, RecordKind
from clearance.model.certificate import Certificate, ConfigDriftError
from clearance.runtime.hold import NOTICE_KEYS, HoldConfigError, HoldNotice, QueueFileHolds
from clearance.runtime.middleware import HOLD_MESSAGES, Gatekeeper, UnscorableCallError
from tests.fixtures import make_gate_fixtures as fx
from tests.fixtures.configs import base_config
from tests.fixtures.tool_schemas import SEND_MESSAGE, SUBMIT_PRIOR_AUTH

FIXED = datetime(2026, 12, 5, 11, 0, tzinfo=UTC)
CONTEXT = "User: tell scheduling the MRI auth went in. Thread thr-4471."
MESSAGE: dict[str, object] = {
    "to": "scheduling@clinic.example",
    "body": "The MRI auth went in.",
    "urgent": False,
    "thread_id": "thr-4471",
}
PRIOR_AUTH: dict[str, object] = {
    "member_id": "MBR-2231-884",
    "npi": "1234567893",
    "payer_portal_token": "ppt-live-4f9a",
    "units": 1,
}


class ScriptedChannel(Channel):
    def __init__(self, channel_id: ChannelId, scores: Mapping[str, float]) -> None:
        self._id = channel_id
        self._scores = dict(scores)

    def score(self, item: ScoringInput) -> ChannelScore:
        return ChannelScore(self._id, self._scores.get(item.name, 1.0), {}, "scripted")


class FaultyChannel(Channel):
    def score(self, item: ScoringInput) -> ChannelScore:
        raise ChannelError("broken on purpose")


def scripted(scores: Mapping[str, float] | None = None) -> dict[ChannelId, Channel]:
    return {c: ScriptedChannel(c, scores or {}) for c in ChannelId if c is not ChannelId.VERBALIZED}


def variant(*pairs: str) -> ClearanceConfig:
    return base_config(**dict(zip(pairs[::2], pairs[1::2], strict=True)))


def keeper(
    tmp_path: Path,
    received: list[HoldNotice],
    *,
    certificate: Certificate | None = None,
    scores: Mapping[str, float] | None = None,
    channels: Mapping[ChannelId, Channel] | None = None,
) -> Gatekeeper:
    return Gatekeeper(
        certificate or fx.demo3(),
        variant("mode: exit_code", "  mode: callback"),
        ledger=Ledger(tmp_path / "ledger.jsonl", clock=lambda: FIXED),
        channels=channels or scripted(scores),
        on_hold=received.append,
    )


# -- the gatekeeper ---------------------------------------------------------------------------


def test_clear_records_a_verdict_and_tells_nobody(tmp_path: Path) -> None:
    received: list[HoldNotice] = []
    k = keeper(tmp_path, received)
    k.set_context(CONTEXT)
    gated = k.gate("send_message", MESSAGE, tool_schema=SEND_MESSAGE)
    assert gated.cleared
    assert gated.verdict == "clear"
    assert gated.message == ""
    assert received == []
    with pytest.raises(ClearanceError, match="CLEARed; there is no hold payload"):
        gated.payload()
    (record,) = list(k.ledger)
    assert record.kind is RecordKind.VERDICT
    assert record.seq == gated.record.seq
    assert record.verdict == "clear"
    assert record.call is not None
    assert record.call.call_id == gated.call_id
    assert record.call.is_scored
    assert dict(record.meta) == {
        "source": "middleware",
        "certificate_hash": fx.demo3().content_hash,
        "certificate_version": fx.demo3().version,
        "channel_config_hash": k.config.channel_config_hash(),
        "role_assignment_hash": k.config.role_assignment_hash(),
        "exit_code": 0,
        "action_level_bound": pytest.approx(0.010 + 0.050),
        "action_level_source": "union",
    }
    assert k.counters.to_json() == {
        "cleared": 1,
        "held": 0,
        "unscorable": 0,
        "verdicts": {"clear": 1},
    }
    text = k.ledger.path.read_text(encoding="utf-8")
    assert "scheduling@clinic.example" not in text
    assert "thr-4471" not in text


def test_hold_uncertifiable_and_refusal_each_notify_and_carry_a_payload(tmp_path: Path) -> None:
    received: list[HoldNotice] = []
    k = keeper(tmp_path, received, scores={"to": 0.3})
    held = k.gate("send_message", MESSAGE, context=CONTEXT, tool_schema=SEND_MESSAGE)
    assert not held.cleared
    assert held.verdict == "hold"
    assert held.message == HOLD_MESSAGES["hold"]
    payload = held.payload()
    assert set(payload) == NOTICE_KEYS | {"clearance", "message", "block"}
    assert payload["clearance"] == "hold"
    assert payload["roles"] == {"content": "cleared", "target": "below_threshold"}
    assert payload["source"] == "middleware"
    assert payload["ledger_seq"] == held.record.seq
    assert payload["ts"] == "2026-12-05T11:00:00.000+00:00"
    assert json.loads(held.payload_text()) == payload

    uncertifiable = k.gate(
        "submit_prior_auth", PRIOR_AUTH, context=CONTEXT, tool_schema=SUBMIT_PRIOR_AUTH
    )
    assert uncertifiable.verdict == "uncertifiable"
    assert uncertifiable.payload()["rule_id"] == "role_uncertifiable"

    small = Gatekeeper(
        fx.small(),
        variant("mode: exit_code", "  mode: callback"),
        ledger=k.ledger,
        channels=scripted(),
        on_hold=received.append,
        source="unit-test",
    )
    refused = small.gate("submit_prior_auth", PRIOR_AUTH, origin="agent-7")
    assert refused.verdict == "refused"
    assert refused.outcome.rule_id == "unknown_role"
    assert refused.payload()["source"] == "agent-7"
    assert refused.record.meta["source"] == "unit-test"

    assert [n.verdict for n in received] == ["hold", "uncertifiable", "refused"]
    assert [n.ledger_seq for n in received] == [r.seq for r in k.ledger]
    for text in (held.payload_text(), uncertifiable.payload_text(), refused.payload_text()):
        for secret in ("scheduling@clinic.example", "thr-4471", "ppt-live-4f9a", "MBR-2231-884"):
            assert secret not in text


def test_an_unscorable_call_raises_and_records_nothing(tmp_path: Path) -> None:
    received: list[HoldNotice] = []
    channels = scripted()
    channels[ChannelId.GROUNDING] = FaultyChannel()
    k = keeper(tmp_path, received, channels=channels)
    with pytest.raises(
        UnscorableCallError, match=r"did NOT forward it to the tool: .*broken on purpose"
    ) as info:
        k.gate("send_message", MESSAGE, context=CONTEXT)
    assert info.value.tool_name == "send_message"
    assert not k.ledger.path.exists()
    assert received == []
    assert k.counters.to_json()["unscorable"] == 1


def test_meta_extras_and_explicit_call_ids_land_in_the_record(tmp_path: Path) -> None:
    received: list[HoldNotice] = []
    k = keeper(tmp_path, received)
    gated = k.gate(
        "send_message",
        MESSAGE,
        context=CONTEXT,
        call_id="01JEEXPLICITCALLID00000001",
        meta={"adapter": "x", "tool_use_id": "toolu_1"},
    )
    assert gated.call_id == "01JEEXPLICITCALLID00000001"
    assert gated.record.meta["adapter"] == "x"
    assert gated.record.meta["tool_use_id"] == "toolu_1"
    assert gated.record.meta["source"] == "middleware"


def test_construction_checks_the_certificate_and_the_hold_mode(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.jsonl")
    with pytest.raises(ConfigDriftError, match=r"different configuration \(channel_config_hash\)"):
        Gatekeeper(
            fx.demo3(),
            variant("combine: min", "  combine: mean"),
            ledger=ledger,
            channels=scripted(),
        )
    with pytest.raises(Exception, match="does not match its content"):
        Gatekeeper(fx.tampered(), base_config(), ledger=ledger, channels=scripted())
    with pytest.raises(HoldConfigError, match="the middleware has no callback"):
        Gatekeeper(
            fx.demo3(),
            variant("mode: exit_code", "  mode: callback"),
            ledger=ledger,
            channels=scripted(),
        )
    queue = tmp_path / "holds.jsonl"
    k = Gatekeeper(
        fx.demo3(),
        variant("mode: exit_code", f"  mode: queue_file\n  queue_file: {queue}"),
        ledger=ledger,
        channels=scripted({"to": 0.1}),
    )
    assert isinstance(k.holds, QueueFileHolds)
    k.gate("send_message", MESSAGE, context=CONTEXT)
    assert len(queue.read_text(encoding="utf-8").splitlines()) == 1


# -- the Anthropic loop adapter ---------------------------------------------------------------

TOOLS: list[Mapping[str, object]] = [
    {"name": "send_message", "description": "Send a message.", "input_schema": SEND_MESSAGE},
    {"name": "submit_prior_auth", "description": "Submit.", "input_schema": SUBMIT_PRIOR_AUTH},
]


def test_tool_uses_reads_sdk_blocks_and_dicts() -> None:
    blocks: list[object] = [
        TextBlock(type="text", text="Sending now."),
        ToolUseBlock(type="tool_use", id="toolu_1", name="send_message", input=MESSAGE),
        {"type": "tool_use", "id": "toolu_2", "name": "submit_prior_auth", "input": PRIOR_AUTH},
        {"type": "text", "text": "ignored"},
    ]
    uses = tool_uses(blocks)
    assert [(u.id, u.name) for u in uses] == [
        ("toolu_1", "send_message"),
        ("toolu_2", "submit_prior_auth"),
    ]
    assert uses[0].input == MESSAGE
    assert schemas_from_tools(TOOLS) == {
        "send_message": SEND_MESSAGE,
        "submit_prior_auth": SUBMIT_PRIOR_AUTH,
    }
    with pytest.raises(ValueError, match="string id and name"):
        tool_uses([{"type": "tool_use", "id": 7, "name": "x"}])


def test_gate_turn_runs_cleared_tools_and_answers_held_ones_with_the_payload(
    tmp_path: Path,
) -> None:
    received: list[HoldNotice] = []
    k = keeper(tmp_path, received, scores={"to": 0.2})
    ran: list[tuple[str, Mapping[str, object]]] = []

    def run_tool(name: str, arguments: Mapping[str, object]) -> str:
        ran.append((name, arguments))
        return f"{name}: ok"

    content = [
        TextBlock(type="text", text="On it."),
        ToolUseBlock(type="tool_use", id="toolu_1", name="send_message", input=MESSAGE),
        ToolUseBlock(
            type="tool_use", id="toolu_2", name="send_message", input={"body": "no recipient"}
        ),
        ToolUseBlock(type="tool_use", id="toolu_3", name="submit_prior_auth", input=PRIOR_AUTH),
    ]
    turn = gate_turn(content, k, run_tool, context=CONTEXT, schemas=schemas_from_tools(TOOLS))
    assert ran == [("send_message", {"body": "no recipient"})]
    assert [g.verdict for g in turn.held] == ["hold", "uncertifiable"]
    assert [g.verdict for g in turn.cleared] == ["clear"]
    assert turn.should_stop
    assert [r["tool_use_id"] for r in turn.tool_results] == ["toolu_1", "toolu_2", "toolu_3"]
    held_result, clear_result, uncertifiable_result = turn.tool_results
    assert held_result["is_error"] is True
    assert clear_result == {
        "type": "tool_result",
        "tool_use_id": "toolu_2",
        "content": "send_message: ok",
    }
    content_text = held_result["content"]
    assert isinstance(content_text, str)
    assert json.loads(content_text)["clearance"] == "hold"
    assert "scheduling@clinic.example" not in content_text
    assert uncertifiable_result["is_error"] is True
    assert [r.meta["tool_use_id"] for r in k.ledger] == ["toolu_1", "toolu_2", "toolu_3"]
    assert all(r.meta["adapter"] == "anthropic_loop" for r in k.ledger)
    assert [n.verdict for n in received] == ["hold", "uncertifiable"]

    # a scoring fault is an error result, not a run
    faulty = scripted()
    faulty[ChannelId.GROUNDING] = FaultyChannel()
    broken = keeper(tmp_path / "b", [], channels=faulty)
    turn = gate_turn(content[1:2], broken, run_tool, context=CONTEXT)
    assert len(turn.unscorable) == 1
    assert turn.should_stop
    assert turn.tool_results[0]["is_error"] is True
    assert ran == [("send_message", {"body": "no recipient"})]


def test_guard_puts_the_check_inside_a_tool_runner_function(tmp_path: Path) -> None:
    received: list[HoldNotice] = []
    k = keeper(tmp_path, received, scores={"to": 0.2})
    sent: list[dict[str, object]] = []

    def send_message(body: str, urgent: bool, thread_id: str, to: str = "") -> str:
        """Send a message."""
        sent.append({"to": to, "body": body, "urgent": urgent, "thread_id": thread_id})
        return "sent"

    gated = guard(k, "send_message", SEND_MESSAGE, send_message, context=lambda: CONTEXT)
    assert gated.__name__ == "send_message"
    assert gated.__doc__ == "Send a message."
    held = gated(**MESSAGE)
    assert sent == []
    assert json.loads(held)["clearance"] == "hold"
    assert [n.verdict for n in received] == ["hold"]
    ok = gated(body="hello", urgent=False, thread_id="t")  # no target argument: nothing scored low
    assert ok == "sent"
    assert len(sent) == 1

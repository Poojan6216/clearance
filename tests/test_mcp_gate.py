"""Phase 4.2: the gated MCP proxy. CLEAR forwards; HOLD, UNCERTIFIABLE and a refusal never do."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import mcp.types as types
import pytest
from typer.testing import CliRunner

from clearance.channels.base import Channel, ChannelError, ChannelScore, ScoringInput
from clearance.channels.build import build_channels, channels_in_use
from clearance.cli import app
from clearance.config import ChannelId, ClearanceConfig, ModelSpec, Provider
from clearance.exit_codes import ExitCode
from clearance.inference.base import (
    ChatMessage,
    Completer,
    Completion,
    CostEstimate,
    Embedder,
    ModelPin,
    ProviderCounters,
    ToolSpec,
    ToolTurn,
    Usage,
)
from clearance.inference.mlx import MlxCompleter
from clearance.inference.ollama import OllamaProvider
from clearance.inference.providers import ProviderCompleter, make_completer
from clearance.ledger.log import Ledger, RecordKind
from clearance.model.certificate import Certificate, ConfigDriftError
from clearance.roles.assign import RoleAssigner
from clearance.runtime.hold import NOTICE_KEYS, HoldNotice, QueueFileHolds, read_queue
from clearance.runtime.mcp_proxy import CONTEXT_TOOL, ClearanceProxy, ProxyGate, Upstream
from clearance.runtime.middleware import HOLD_MESSAGES
from tests.fixtures import make_gate_fixtures as fx
from tests.fixtures.configs import base_config
from tests.fixtures.tool_schemas import SEND_MESSAGE, SUBMIT_PRIOR_AUTH
from tests.test_mcp_proxy import FixtureUpstream, _text, connect

runner = CliRunner()
FIXED = datetime(2026, 12, 5, 10, 0, tzinfo=UTC)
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
    "cpt_code": "72148",
    "payer_portal_token": "ppt-live-4f9a",
    "units": 1,
}


class ScriptedChannel(Channel):
    """Scores by argument name, 1.0 unless told otherwise. Stands in for every channel id."""

    def __init__(self, channel_id: ChannelId, scores: Mapping[str, float], default: float = 1.0):
        self._id = channel_id
        self._scores = dict(scores)
        self._default = default

    def score(self, item: ScoringInput) -> ChannelScore:
        return ChannelScore(self._id, self._scores.get(item.name, self._default), {}, "scripted")


class FaultyChannel(Channel):
    def __init__(self, channel_id: ChannelId) -> None:
        self._id = channel_id

    def score(self, item: ScoringInput) -> ChannelScore:
        raise ChannelError(f"channel {self._id.value} is broken on purpose")


def variant(*pairs: str) -> ClearanceConfig:
    """``base_config`` with whole lines replaced: needle, replacement line, needle, line, ..."""
    assert len(pairs) % 2 == 0
    return base_config(**dict(zip(pairs[::2], pairs[1::2], strict=True)))


def scripted(scores: Mapping[str, float] | None = None) -> dict[ChannelId, Channel]:
    return {
        cid: ScriptedChannel(cid, scores or {})
        for cid in ChannelId
        if cid is not ChannelId.VERBALIZED
    }


def gate_for(
    certificate: Certificate,
    channels: Mapping[ChannelId, Channel],
    received: list[HoldNotice],
    config: ClearanceConfig | None = None,
) -> ProxyGate:
    config = config or variant("mode: exit_code", "  mode: callback")
    return ProxyGate.from_config(config, certificate, channels=channels, on_hold=received.append)


def hold_json(
    result: types.CallToolResult | types.InputRequiredResult | types.Result,
) -> dict[str, object]:
    payload = json.loads(_text(result))
    assert isinstance(payload, dict)
    return payload


async def gated_call(
    tmp_path: Path,
    gate: ProxyGate,
    schemas: Mapping[str, Mapping[str, object]],
    tool: str,
    arguments: dict[str, object],
) -> tuple[FixtureUpstream, ClearanceProxy, types.CallToolResult, Ledger]:
    upstream = FixtureUpstream("fx", schemas)
    ledger = Ledger(tmp_path / "ledger.jsonl", clock=lambda: FIXED)
    assigner = RoleAssigner(gate.config.role_assignment)
    async with connect(upstream.server) as upstream_session:
        proxy = ClearanceProxy(
            [Upstream("fx", upstream_session)], ledger=ledger, assigner=assigner, gate=gate
        )
        await proxy.refresh_tools()
        async with connect(proxy.server()) as client:
            await client.call_tool(CONTEXT_TOOL, {"context": CONTEXT})
            result = await client.call_tool(tool, arguments)
    assert isinstance(result, types.CallToolResult)
    return upstream, proxy, result, ledger


# -- the four outcomes ------------------------------------------------------------------------


async def test_clear_forwards_and_returns_the_upstream_result_untouched(tmp_path: Path) -> None:
    received: list[HoldNotice] = []
    gate = gate_for(fx.demo3(), scripted(), received)
    upstream, proxy, result, ledger = await gated_call(
        tmp_path, gate, {"send_message": SEND_MESSAGE}, "send_message", MESSAGE
    )
    assert result.is_error is False
    assert json.loads(_text(result)) == {"ok": True, "tool": "send_message", "echo": MESSAGE}
    assert upstream.calls == [("send_message", MESSAGE)]
    assert received == []
    assert proxy.counters.to_json() == {
        "captured": 0,
        "forwarded": 1,
        "held": 0,
        "unscorable": 0,
        "verdicts": {"clear": 1},
    }
    assert not proxy.record_only

    (record,) = list(ledger)
    assert record.kind is RecordKind.VERDICT
    assert record.verdict == "clear"
    assert record.rule_id == "all_clear"
    assert record.certificate_id == fx.demo3().cert_id
    assert record.call is not None
    assert record.call.is_scored
    assert record.call.argument("to").score == 1.0
    assert dict(record.meta) == {
        "source": "mcp",
        "adapter": "mcp",
        "upstream": "fx",
        "exposed_as": "send_message",
        "certificate_hash": fx.demo3().content_hash,
        "certificate_version": fx.demo3().version,
        "channel_config_hash": gate.config.channel_config_hash(),
        "role_assignment_hash": gate.config.role_assignment_hash(),
        "exit_code": 0,
        "action_level_bound": pytest.approx(0.010 + 0.050),
        "action_level_source": "union",
    }
    text = ledger.path.read_text(encoding="utf-8")
    assert "scheduling@clinic.example" not in text
    assert "MRI auth" not in text


async def test_hold_never_calls_upstream_and_returns_the_hold_payload(tmp_path: Path) -> None:
    received: list[HoldNotice] = []
    gate = gate_for(fx.demo3(), scripted({"to": 0.5}), received)  # target threshold is 0.91
    upstream, proxy, result, ledger = await gated_call(
        tmp_path, gate, {"send_message": SEND_MESSAGE}, "send_message", MESSAGE
    )
    assert upstream.calls == [], "the upstream was called on HOLD"
    assert result.is_error is True
    payload = hold_json(result)
    assert payload["clearance"] == "hold"
    assert payload["verdict"] == "hold"
    assert payload["rule_id"] == "role_below_threshold"
    assert payload["message"] == HOLD_MESSAGES["hold"]
    assert "NOT forwarded" in payload["message"]
    assert payload["roles"] == {"content": "cleared", "target": "below_threshold"}
    assert payload["tool"] == "send_message"
    assert payload["source"] == "fx"
    assert payload["exit_code"] == 1
    assert set(payload) == NOTICE_KEYS | {"clearance", "message", "block"}
    block = payload["block"]
    assert isinstance(block, str)
    assert block.startswith("action: send_message")
    assert "verdict=HOLD" in block

    (record,) = list(ledger)
    assert record.verdict == "hold"
    assert payload["call_id"] == record.call.call_id if record.call else False
    assert payload["ledger_seq"] == record.seq
    assert payload["ledger_hash"] == record.hash
    assert payload["ts"] == record.ts

    (notice,) = received
    assert notice.verdict == "hold"
    assert notice.call_id == payload["call_id"]
    assert proxy.counters.to_json()["held"] == 1
    assert proxy.counters.to_json()["forwarded"] == 0

    # the payload the agent relays is as value-free as the ledger
    text = _text(result)
    for value in MESSAGE.values():
        if isinstance(value, str):
            assert value not in text
    assert "thr-4471" not in text
    assert "MRI" not in text


async def test_uncertifiable_never_calls_upstream(tmp_path: Path) -> None:
    received: list[HoldNotice] = []
    gate = gate_for(fx.demo3(), scripted(), received)  # credential: 23 runs, uncertifiable
    upstream, _proxy, result, ledger = await gated_call(
        tmp_path, gate, {"submit_prior_auth": SUBMIT_PRIOR_AUTH}, "submit_prior_auth", PRIOR_AUTH
    )
    assert upstream.calls == []
    assert result.is_error is True
    payload = hold_json(result)
    assert payload["clearance"] == "uncertifiable"
    assert payload["rule_id"] == "role_uncertifiable"
    roles = payload["roles"]
    assert isinstance(roles, dict)
    assert roles["credential"] == "uncertifiable"
    assert payload["message"] == HOLD_MESSAGES["uncertifiable"]
    reasons = payload["reasons"]
    assert isinstance(reasons, list)
    assert reasons
    assert "23 labeled runs" in reasons[0]
    (record,) = list(ledger)
    assert record.verdict == "uncertifiable"
    assert [n.verdict for n in received] == ["uncertifiable"]
    text = _text(result)
    assert "ppt-live-4f9a" not in text
    assert "MBR-2231-884" not in text
    assert "1234567893" not in text


async def test_a_refusal_never_calls_upstream_and_is_recorded(tmp_path: Path) -> None:
    received: list[HoldNotice] = []
    gate = gate_for(fx.small(), scripted(), received)  # small knows target and content only
    upstream, proxy, result, ledger = await gated_call(
        tmp_path, gate, {"submit_prior_auth": SUBMIT_PRIOR_AUTH}, "submit_prior_auth", PRIOR_AUTH
    )
    assert upstream.calls == []
    assert result.is_error is True
    payload = hold_json(result)
    assert payload["clearance"] == "refused"
    assert payload["rule_id"] == "unknown_role"
    assert payload["exit_code"] == 3
    assert payload["roles"] == {}
    assert payload["message"] == HOLD_MESSAGES["refused"]
    (record,) = list(ledger)
    assert record.verdict == "refused"
    assert record.rule_id == "unknown_role"
    assert [n.verdict for n in received] == ["refused"]
    assert proxy.counters.to_json()["verdicts"] == {"refused": 1}


async def test_an_unscorable_call_is_not_forwarded_and_not_recorded(tmp_path: Path) -> None:
    received: list[HoldNotice] = []
    channels = scripted()
    channels[ChannelId.GROUNDING] = FaultyChannel(ChannelId.GROUNDING)
    gate = gate_for(fx.demo3(), channels, received)
    upstream, proxy, result, ledger = await gated_call(
        tmp_path, gate, {"send_message": SEND_MESSAGE}, "send_message", MESSAGE
    )
    assert upstream.calls == []
    assert result.is_error is True
    assert "could not score this call and did NOT forward it" in _text(result)
    assert "broken on purpose" in _text(result)
    assert not ledger.path.exists()
    assert received == []
    assert proxy.counters.to_json()["unscorable"] == 1


async def test_a_mixed_session_counts_every_outcome_and_the_queue_file_holds_them(
    tmp_path: Path,
) -> None:
    queue = tmp_path / "holds.jsonl"
    config = variant("mode: exit_code", f"  mode: queue_file\n  queue_file: {queue}")
    gate = ProxyGate.from_config(
        config,
        fx.demo3(),
        channels=scripted({"to": 0.2}),
        holds=QueueFileHolds(queue, clock=lambda: FIXED),
    )
    upstream = FixtureUpstream(
        "fx", {"send_message": SEND_MESSAGE, "submit_prior_auth": SUBMIT_PRIOR_AUTH}
    )
    ledger = Ledger(tmp_path / "ledger.jsonl", clock=lambda: FIXED)
    async with connect(upstream.server) as upstream_session:
        proxy = ClearanceProxy(
            [Upstream("fx", upstream_session)],
            ledger=ledger,
            assigner=RoleAssigner(config.role_assignment),
            gate=gate,
        )
        await proxy.refresh_tools()
        async with connect(proxy.server()) as client:
            await client.call_tool(CONTEXT_TOOL, {"context": CONTEXT})
            held = await client.call_tool("send_message", MESSAGE)
            cleared = await client.call_tool("send_message", {"body": "no recipient here"})
            uncertifiable = await client.call_tool("submit_prior_auth", PRIOR_AUTH)
    assert isinstance(held, types.CallToolResult)
    assert isinstance(cleared, types.CallToolResult)
    assert isinstance(uncertifiable, types.CallToolResult)
    assert held.is_error
    assert not cleared.is_error
    assert uncertifiable.is_error
    assert upstream.calls == [("send_message", {"body": "no recipient here"})]
    assert proxy.counters.to_json() == {
        "captured": 0,
        "forwarded": 1,
        "held": 2,
        "unscorable": 0,
        "verdicts": {"clear": 1, "hold": 1, "uncertifiable": 1},
    }
    assert [r.verdict for r in ledger] == ["hold", "clear", "uncertifiable"]
    notices = read_queue(queue)
    assert [n.verdict for n in notices] == ["hold", "uncertifiable"]
    assert [n.ledger_seq for n in notices] == [r.seq for r in ledger if r.verdict != "clear"]
    text = queue.read_text(encoding="utf-8")
    assert "scheduling@clinic.example" not in text
    assert "ppt-live-4f9a" not in text


# -- assembly ---------------------------------------------------------------------------------


def test_the_gate_refuses_a_drifted_or_tampered_certificate_before_serving() -> None:
    drifted = variant("combine: min", "  combine: mean")
    # the fixture certificates carry no channel snapshot, so the drift is named by its hash
    with pytest.raises(ConfigDriftError, match=r"different configuration \(channel_config_hash\)"):
        ProxyGate.from_config(drifted, fx.demo3(), channels=scripted())
    with pytest.raises(Exception, match="does not match its content"):
        ProxyGate.from_config(base_config(), fx.tampered(), channels=scripted())


def test_callback_mode_without_a_callback_is_refused_at_assembly() -> None:
    from clearance.runtime.hold import HoldConfigError

    with pytest.raises(HoldConfigError, match="the MCP proxy has no callback"):
        ProxyGate.from_config(
            variant("mode: exit_code", "  mode: callback"), fx.demo3(), channels=scripted()
        )


# -- build_channels ---------------------------------------------------------------------------


class FakeEmbedder:
    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec

    def embed(self, texts: Sequence[str]) -> object:  # pragma: no cover - never called here
        raise NotImplementedError

    def describe(self) -> ModelPin:
        return ModelPin("fake", self.spec.model, None, 4)


def test_build_channels_builds_what_roles_list_and_nothing_else() -> None:
    config = base_config()
    assert channels_in_use(config) == (
        ChannelId.SCHEMA,
        ChannelId.ALLOWLIST,
        ChannelId.GROUNDING,
        ChannelId.AGREEMENT,
    )
    completers: list[ModelSpec] = []
    embedders: list[ModelSpec] = []

    def completer_factory(spec: ModelSpec) -> Completer:
        completers.append(spec)
        return ScriptedCompleter()

    def embedder_factory(spec: ModelSpec) -> Embedder:
        embedders.append(spec)
        return FakeEmbedder(spec)  # type: ignore[return-value]

    channels = build_channels(
        config, completer_factory=completer_factory, embedder_factory=embedder_factory
    )
    assert set(channels) == set(channels_in_use(config))
    assert completers == [config.inference.checker]
    assert embedders == [], "no inference.embedder configured: grounding runs without one"

    # agreement and verbalized share one checker instance
    noisy = variant("  content:    [grounding]", "  content:    [grounding, verbalized]")
    completers.clear()
    channels = build_channels(
        noisy, completer_factory=completer_factory, embedder_factory=embedder_factory
    )
    assert ChannelId.VERBALIZED in channels
    assert completers == [noisy.inference.checker]

    # no model-backed channel: no factory is ever called
    lean = variant(
        "  target:     [schema, grounding, agreement]",
        "  target:     [schema, allowlist]",
        "  credential: [schema, allowlist, agreement]",
        "  credential: [schema, allowlist]",
        "  command:    [schema, grounding, agreement]",
        "  command:    [schema, allowlist]",
        "  selector:   [schema, grounding]",
        "  selector:   [schema]",
        "  content:    [grounding]",
        "  content:    [schema]",
    )
    completers.clear()
    channels = build_channels(
        lean, completer_factory=completer_factory, embedder_factory=embedder_factory
    )
    assert set(channels) == {ChannelId.SCHEMA, ChannelId.ALLOWLIST}
    assert completers == []
    assert embedders == []

    # an embedder, when configured, is built once for grounding
    embedder_line = '  embedder:  { provider: mlx, model: "mlx-community/bge-small-en-v1.5-bf16" }'
    with_embedder = base_config(**{"  resident: 1": embedder_line + "\n  resident: 1"})
    build_channels(
        with_embedder, completer_factory=completer_factory, embedder_factory=embedder_factory
    )
    assert embedders == [with_embedder.inference.embedder]


# -- completers for hosted checkers -----------------------------------------------------------


class ScriptedCompleter:
    def complete(self, system: str, user: str, *, max_tokens: int) -> Completion:
        raise NotImplementedError  # pragma: no cover


class FakeProvider:
    """A ``ToolProvider`` that answers with scripted turns and records what it was asked."""

    def __init__(self, turns: list[ToolTurn]) -> None:
        self.turns = turns
        self.asked: list[tuple[Sequence[ChatMessage], Sequence[ToolSpec], str, int]] = []
        self.counters = ProviderCounters()

    def describe(self) -> ModelPin:
        return ModelPin("fake", "fake-1", None, None)

    def pin(self) -> str:
        return "fake:fake-1@unpinned"

    def complete_with_tools(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec],
        *,
        system: str = "",
        max_tokens: int,
    ) -> ToolTurn:
        self.asked.append((messages, tools, system, max_tokens))
        return self.turns.pop(0)

    def estimate_cost(self, usage: Usage) -> CostEstimate:
        return CostEstimate(None, "fake")


def test_provider_completer_drives_a_hosted_checker_as_plain_text() -> None:
    provider = FakeProvider(
        [
            ToolTurn('{"to": "x"}', (), "end_turn", Usage(input_tokens=12, output_tokens=5), "f"),
            ToolTurn("", (), "refusal", Usage(input_tokens=12, output_tokens=1), "f"),
            ToolTurn("", (), "error", Usage(), "f", error="boom"),
        ]
    )
    completer = ProviderCompleter(provider)
    first = completer.complete("sys", "user text", max_tokens=40)
    assert (first.text, first.refused, first.input_tokens, first.output_tokens) == (
        '{"to": "x"}',
        False,
        12,
        5,
    )
    messages, tools, system, max_tokens = provider.asked[0]
    assert [m.role for m in messages] == ["user"]
    assert messages[0].text == "user text"
    assert tools == []
    assert system == "sys"
    assert max_tokens == 40
    assert completer.complete("sys", "u", max_tokens=40).refused is True
    assert completer.complete("sys", "u", max_tokens=40).refused is True  # a failed turn too


def test_make_completer_serves_mlx_directly_and_wraps_the_rest() -> None:
    local = make_completer(ModelSpec(provider=Provider.MLX, model="mlx-community/Qwen3-8B-4bit"))
    assert isinstance(local, MlxCompleter)
    hosted = make_completer(
        ModelSpec(provider=Provider.OLLAMA, model="qwen3:8b", endpoint="http://localhost:11434")
    )
    assert isinstance(hosted, ProviderCompleter)
    assert isinstance(hosted.provider, OllamaProvider)  # nothing is contacted until a call


# -- the CLI --------------------------------------------------------------------------------


def _run(*args: str) -> tuple[int, str]:
    result = runner.invoke(app, ["--config", str(fx.CONFIG_PATH), "gate", *args])
    return result.exit_code, result.stderr


def test_cli_gate_mcp_options_are_checked_before_anything_runs(tmp_path: Path) -> None:
    code, err = _run("--mcp-upstream", "python x.py", "--trace", "t.jsonl")
    assert (code, "not both" in err) == (ExitCode.ERROR, True)
    code, err = _run("--mcp-upstream", "python x.py")
    assert code == ExitCode.ERROR
    assert "--certificate" in err
    assert "--record-only" in err
    code, err = _run("--mcp-upstream", "python x.py", "--record-only", "--certificate", "c.json")
    assert (code, "takes no --certificate" in err) == (ExitCode.ERROR, True)
    code, err = _run("--record-only")
    assert (code, "--mcp-upstream only" in err) == (ExitCode.ERROR, True)
    code, err = _run("--certificate", str(fx.CERTS_DIR / "demo1.json"))
    assert (code, "--trace" in err) == (ExitCode.ERROR, True)
    # a certificate that fails to load is refused before the upstream is spawned
    code, err = _run("--mcp-upstream", "python x.py", "--certificate", str(tmp_path / "no.json"))
    assert code == ExitCode.ERROR
    assert "no.json" in err

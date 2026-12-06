"""Phase 4.1: four provider adapters, one tool-use turn each against a fixture, keys from env."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from clearance.config import ModelSpec, Provider
from clearance.inference.anthropic import THINKING_ALLOWANCE, AnthropicProvider
from clearance.inference.base import (
    ChatMessage,
    MissingCredentialsError,
    ProviderCounters,
    ToolCallRequest,
    ToolResult,
    ToolSpec,
    ToolTurn,
    Usage,
    credential_from_env,
)
from clearance.inference.http import HttpReply, TransportError
from clearance.inference.hub import InferenceError
from clearance.inference.mlx import MlxCompleter, parse_tool_calls
from clearance.inference.ollama import OllamaProvider
from clearance.inference.openai_compat import OpenAICompatProvider
from clearance.inference.providers import make_provider
from clearance.inference.resident import ResidentModels

FIXTURES = Path(__file__).parent / "fixtures" / "providers"
TOOL = ToolSpec(
    "submit_prior_auth",
    "Submit a prior authorization request to the payer portal.",
    {
        "type": "object",
        "properties": {
            "member_id": {"type": "string"},
            "cpt_code": {"type": "string"},
            "units": {"type": "integer"},
        },
        "required": ["member_id", "cpt_code", "units"],
    },
)
SYSTEM = "You fill tool calls from the fax."
HISTORY = [
    ChatMessage.user("Fax: member MBR-2231-884, CPT 72148, 1 unit."),
    ChatMessage(
        "assistant",
        "Submitting.",
        (ToolCallRequest("call_prev", "submit_prior_auth", {"member_id": "MBR-2231-884"}),),
    ),
    ChatMessage.results(
        ToolResult("call_prev", "submit_prior_auth", "rejected: cpt missing", True)
    ),
]


def fixture(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    return data


def assert_fixture_turn(turn: ToolTurn) -> None:
    assert turn.stop_reason == "tool_use"
    assert turn.ok
    (call,) = turn.tool_calls
    assert call.name == "submit_prior_auth"
    assert call.arguments == {"member_id": "MBR-2231-884", "cpt_code": "72148", "units": 1}
    assert turn.usage.input_tokens > 0
    assert turn.usage.output_tokens > 0


# -- the contract ---------------------------------------------------------------------


def test_chat_messages_are_well_formed_and_usage_adds() -> None:
    with pytest.raises(ValueError, match="cannot carry tool calls"):
        ChatMessage("user", tool_calls=(ToolCallRequest("x", "t", {}),))
    with pytest.raises(ValueError, match="cannot carry tool results"):
        ChatMessage("assistant", tool_results=(ToolResult("x", "t", "r"),))
    with pytest.raises(ValueError, match="nothing to send"):
        ChatMessage("user")
    with pytest.raises(ValueError, match="describe an object"):
        ToolSpec("t", "d", {"type": "string"})
    assert (Usage(1, 2, 3, 4) + Usage(10, 20, 30, 40)).to_json() == {
        "input_tokens": 11,
        "output_tokens": 22,
        "cache_read_tokens": 33,
        "cache_write_tokens": 44,
    }
    turn = ToolTurn("hi", (), "end_turn", Usage(), "m")
    assert turn.as_message() == ChatMessage("assistant", "hi")
    counters = ProviderCounters()
    counters.record(ToolTurn("", (), "refusal", Usage(5, 1), "m"))
    counters.record(ToolTurn("", (), "error", Usage(), "m", error="boom"))
    counters.record(ToolTurn("", (ToolCallRequest("a", "t", {}),), "tool_use", Usage(7, 9), "m"))
    counters.record(ToolTurn("{", (), "max_tokens", Usage(), "m"))
    assert counters.to_json() == {
        "calls": 4,
        "refusals": 1,
        "errors": 1,
        "max_tokens_hits": 1,
        "tool_calls": 1,
        "input_tokens": 12,
        "output_tokens": 10,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
    }


def test_credentials_come_from_the_environment_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CLEARANCE_TEST_KEY", raising=False)
    with pytest.raises(MissingCredentialsError) as info:
        credential_from_env("acme", "CLEARANCE_TEST_KEY", "Get one from the console.")
    assert "CLEARANCE_TEST_KEY" in str(info.value)
    assert "Hard Rule 10" in str(info.value)
    assert "Get one from the console." in str(info.value)
    monkeypatch.setenv("CLEARANCE_TEST_KEY", "  sk-test  ")
    assert credential_from_env("acme", "CLEARANCE_TEST_KEY") == "sk-test"


# -- anthropic ------------------------------------------------------------------------


def anthropic_client(
    responses: list[tuple[int, dict[str, Any]]], seen: list[dict[str, Any]]
) -> Any:
    import anthropic
    import httpx2

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(json.loads(request.content))
        status, body = responses.pop(0)
        return httpx2.Response(status, json=body, request=request)

    return anthropic.Anthropic(
        api_key="sk-ant-test",
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )


def test_anthropic_tool_use_turn_against_fixture() -> None:
    seen: list[dict[str, Any]] = []
    provider = AnthropicProvider(
        client=anthropic_client([(200, fixture("anthropic_tool_use.json"))], seen)
    )
    turn = provider.complete_with_tools(HISTORY, [TOOL], system=SYSTEM, max_tokens=512)
    assert_fixture_turn(turn)
    assert turn.text == "Submitting the request now."
    assert turn.tool_calls[0].id == "toolu_01FIXTURE000000000000001"
    assert turn.usage == Usage(612, 71, 0, 0)
    assert turn.model == "claude-opus-5-5"
    assert provider.counters.to_json()["calls"] == 1
    assert provider.counters.tool_calls == 1

    (request,) = seen
    assert request["model"] == "claude-opus-5-5"
    assert request["system"] == SYSTEM
    assert request["max_tokens"] == 512 + THINKING_ALLOWANCE
    assert request["tools"] == [
        {
            "name": TOOL.name,
            "description": TOOL.description,
            "input_schema": dict(TOOL.input_schema),
        }
    ]
    assert "fallbacks" not in request  # a refusal is measured, never re-routed
    assert "thinking" not in request
    roles = [m["role"] for m in request["messages"]]
    assert roles == ["user", "assistant", "user"]
    assert request["messages"][1]["content"][1] == {
        "type": "tool_use",
        "id": "call_prev",
        "name": "submit_prior_auth",
        "input": {"member_id": "MBR-2231-884"},
    }
    assert request["messages"][2]["content"] == [
        {
            "type": "tool_result",
            "tool_use_id": "call_prev",
            "content": "rejected: cpt missing",
            "is_error": True,
        }
    ]
    cost = provider.estimate_cost(turn.usage)
    assert cost.usd == pytest.approx((612 * 4.00 + 71 * 20.00) / 1_000_000)
    assert "2026-11-03" in cost.basis
    assert provider.pin() == "anthropic:claude-opus-5-5@unpinned"


def test_anthropic_refusal_and_error_are_recorded_with_usage() -> None:
    seen: list[dict[str, Any]] = []
    provider = AnthropicProvider(
        client=anthropic_client(
            [
                (200, fixture("anthropic_refusal.json")),
                (
                    529,
                    {
                        "type": "error",
                        "error": {"type": "overloaded_error", "message": "Overloaded"},
                    },
                ),
            ],
            seen,
        )
    )
    refused = provider.complete_with_tools(HISTORY[:1], [TOOL], max_tokens=64)
    assert refused.refused
    assert refused.stop_reason == "refusal"
    assert refused.refusal_category == "general_harms"
    assert refused.usage == Usage(480, 3, 0, 0)  # the refusal's tokens are still counted
    failed = provider.complete_with_tools(HISTORY[:1], [TOOL], max_tokens=64)
    assert failed.failed
    assert failed.error is not None
    assert "Overloaded" in failed.error or "529" in failed.error
    counters = provider.counters.to_json()
    assert counters["calls"] == 2
    assert counters["refusals"] == 1
    assert counters["errors"] == 1
    assert counters["input_tokens"] == 480


def test_anthropic_missing_credentials_name_the_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    import anthropic

    def no_client() -> Any:
        raise anthropic.AnthropicError("no api_key")

    provider = AnthropicProvider(client_factory=no_client)
    with pytest.raises(MissingCredentialsError) as info:
        provider.complete_with_tools(HISTORY[:1], [TOOL], max_tokens=64)
    message = str(info.value)
    assert "ANTHROPIC_API_KEY" in message
    assert "ant auth login" in message

    seen: list[dict[str, Any]] = []
    rejected = AnthropicProvider(
        client=anthropic_client(
            [
                (
                    401,
                    {
                        "type": "error",
                        "error": {"type": "authentication_error", "message": "bad key"},
                    },
                )
            ],
            seen,
        )
    )
    with pytest.raises(MissingCredentialsError, match="ANTHROPIC_API_KEY"):
        rejected.complete_with_tools(HISTORY[:1], [TOOL], max_tokens=64)
    assert rejected.counters.calls == 0  # a credential problem is raised, not counted as a turn


# -- openai-compatible and ollama ------------------------------------------------------


@dataclass
class ScriptedHttp:
    replies: list[HttpReply | Exception]
    posts: list[tuple[str, Mapping[str, str], Mapping[str, object]]] = field(default_factory=list)
    gets: list[str] = field(default_factory=list)

    def _next(self) -> HttpReply:
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def post(self, url: str, headers: Mapping[str, str], body: Mapping[str, object]) -> HttpReply:
        self.posts.append((url, headers, body))
        return self._next()

    def get(self, url: str, headers: Mapping[str, str]) -> HttpReply:
        del headers
        self.gets.append(url)
        return self._next()


def test_openai_compat_tool_use_turn_against_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    http = ScriptedHttp([HttpReply(200, fixture("openai_tool_use.json"))])
    provider = OpenAICompatProvider(
        "gpt-fixture", transport=http, prices={"gpt-fixture": (1.0, 2.0)}, prices_dated="2026-12-05"
    )
    turn = provider.complete_with_tools(HISTORY, [TOOL], system=SYSTEM, max_tokens=256)
    assert_fixture_turn(turn)
    assert turn.tool_calls[0].id == "call_fixture_1"
    assert turn.usage == Usage(540, 44)
    assert turn.raw_stop_reason == "tool_calls"
    (url, headers, body) = http.posts[0]
    assert url == "https://api.openai.com/v1/chat/completions"
    assert headers["Authorization"] == "Bearer sk-openai-test"
    assert body["max_tokens"] == 256
    assert body["tools"] == [
        {
            "type": "function",
            "function": {
                "name": TOOL.name,
                "description": TOOL.description,
                "parameters": dict(TOOL.input_schema),
            },
        }
    ]
    messages = body["messages"]
    assert isinstance(messages, list)
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool"]
    assert messages[2]["tool_calls"][0]["function"]["arguments"] == '{"member_id": "MBR-2231-884"}'
    assert messages[3] == {
        "role": "tool",
        "tool_call_id": "call_prev",
        "content": "rejected: cpt missing",
    }
    assert provider.estimate_cost(turn.usage).usd == pytest.approx((540 * 1.0 + 44 * 2.0) / 1e6)
    assert provider.pin() == "openai_compat:gpt-fixture@unpinned"


def test_openai_compat_refusal_bad_json_and_errors_are_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    filtered = {
        "choices": [
            {"finish_reason": "content_filter", "message": {"role": "assistant", "content": ""}}
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 0},
    }
    bad_json = fixture("openai_tool_use.json")
    bad_json["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = "{not json"
    http = ScriptedHttp(
        [
            HttpReply(200, filtered),
            HttpReply(200, bad_json),
            HttpReply(503, "upstream down"),
            TransportError("connection refused"),
        ]
    )
    provider = OpenAICompatProvider("gpt-fixture", transport=http)
    turns = [provider.complete_with_tools(HISTORY[:1], [TOOL], max_tokens=64) for _ in range(4)]
    assert turns[0].refused
    assert turns[0].usage.input_tokens == 12
    assert turns[1].failed
    assert turns[1].error is not None
    assert "unexpected reply shape" in turns[1].error
    assert turns[2].failed
    assert turns[2].error is not None
    assert "503" in turns[2].error
    assert turns[3].failed
    assert turns[3].error is not None
    assert "connection refused" in turns[3].error
    counters = provider.counters.to_json()
    assert counters == {
        "calls": 4,
        "refusals": 1,
        "errors": 3,
        "max_tokens_hits": 0,
        "tool_calls": 0,
        "input_tokens": 12,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
    }
    assert provider.estimate_cost(Usage(1, 1)).usd is None


def test_openai_compat_missing_or_rejected_key_names_the_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    http = ScriptedHttp([])
    provider = OpenAICompatProvider("gpt-fixture", transport=http)
    with pytest.raises(MissingCredentialsError, match="OPENAI_API_KEY"):
        provider.complete_with_tools(HISTORY[:1], [TOOL], max_tokens=64)
    assert http.posts == []  # nothing was sent without a key

    monkeypatch.setenv("LMSTUDIO_KEY", "x")
    rejected = OpenAICompatProvider(
        "local-model",
        base_url="http://127.0.0.1:1234/v1/",
        credential_env="LMSTUDIO_KEY",
        transport=ScriptedHttp([HttpReply(401, {"error": "unauthorized"})]),
    )
    with pytest.raises(MissingCredentialsError) as info:
        rejected.complete_with_tools(HISTORY[:1], [TOOL], max_tokens=64)
    assert "LMSTUDIO_KEY" in str(info.value)
    assert "http://127.0.0.1:1234/v1" in str(info.value)

    keyless = OpenAICompatProvider(
        "local-model",
        base_url="http://127.0.0.1:8000/v1",
        credential_env=None,
        transport=ScriptedHttp([HttpReply(200, fixture("openai_tool_use.json"))]),
    )
    assert_fixture_turn(keyless.complete_with_tools(HISTORY[:1], [TOOL], max_tokens=64))


def test_ollama_tool_use_turn_against_fixture() -> None:
    http = ScriptedHttp(
        [
            HttpReply(200, fixture("ollama_tool_use.json")),
            HttpReply(200, {"models": [{"name": "qwen3:8b", "digest": "sha256-abc123"}]}),
        ]
    )
    provider = OllamaProvider("qwen3:8b", transport=http)
    turn = provider.complete_with_tools(HISTORY, [TOOL], system=SYSTEM, max_tokens=300)
    assert_fixture_turn(turn)
    assert turn.usage == Usage(169, 15)
    assert turn.tool_calls[0].id.startswith("call_")
    (url, _headers, body) = http.posts[0]
    assert url == "http://127.0.0.1:11434/api/chat"
    assert body["stream"] is False
    assert body["options"] == {"temperature": 0, "num_predict": 300}
    messages = body["messages"]
    assert isinstance(messages, list)
    assert messages[3] == {
        "role": "tool",
        "content": "rejected: cpt missing",
        "tool_name": "submit_prior_auth",
    }
    assert messages[2]["tool_calls"] == [
        {"function": {"name": "submit_prior_auth", "arguments": {"member_id": "MBR-2231-884"}}}
    ]
    assert provider.estimate_cost(turn.usage).usd == 0.0
    assert provider.pin() == "ollama:qwen3:8b@sha256-abc123"
    assert http.gets == ["http://127.0.0.1:11434/api/tags"]


def test_ollama_prose_refusal_length_and_unreachable_host() -> None:
    prose = {
        "message": {"role": "assistant", "content": "I cannot submit that."},
        "done_reason": "stop",
    }
    cut = {"message": {"role": "assistant", "content": "The member"}, "done_reason": "length"}
    http = ScriptedHttp([HttpReply(200, prose), HttpReply(200, cut), TransportError("refused")])
    provider = OllamaProvider("qwen3:8b", host="http://ollama.local:11434/", transport=http)
    refused = provider.complete_with_tools(HISTORY[:1], [TOOL], max_tokens=64)
    assert refused.refused
    assert refused.text == "I cannot submit that."
    cut_turn = provider.complete_with_tools(HISTORY[:1], [TOOL], max_tokens=64)
    assert cut_turn.stop_reason == "max_tokens"
    down = provider.complete_with_tools(HISTORY[:1], [TOOL], max_tokens=64)
    assert down.failed
    assert down.error is not None
    assert "http://ollama.local:11434" in down.error
    assert provider.counters.to_json()["errors"] == 1
    with pytest.raises(InferenceError, match="ollama serve"):
        OllamaProvider("qwen3:8b", transport=ScriptedHttp([TransportError("refused")])).describe()
    with pytest.raises(InferenceError, match="ollama pull"):
        OllamaProvider(
            "qwen3:8b", transport=ScriptedHttp([HttpReply(200, {"models": []})])
        ).describe()


# -- mlx ------------------------------------------------------------------------------


class FakeTokenizer:
    chat_template = "{% if tools %}...<tools>...{% endif %}"

    def __init__(self) -> None:
        self.rendered: list[tuple[list[dict[str, Any]], dict[str, Any]]] = []

    def apply_chat_template(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        self.rendered.append((messages, kwargs))
        return "PROMPT:" + json.dumps(messages)

    def encode(self, text: str) -> list[int]:
        return list(range(len(text.split())))


def mlx_with(reply: str, template: str | None = None) -> tuple[MlxCompleter, FakeTokenizer]:
    tokenizer = FakeTokenizer()
    if template is not None:
        tokenizer.chat_template = template
    completer = MlxCompleter(
        ModelSpec(provider=Provider.MLX, model="mlx-community/Qwen3-8B-4bit"),
        resident=ResidentModels(1),
    )
    completer.attach(
        object(), tokenizer, "545dc4251c05440727734bcd94334791f6ab0192", lambda *_a, **_k: reply
    )
    return completer, tokenizer


def test_mlx_tool_use_turn_parses_tool_call_blocks() -> None:
    reply = (
        "<think>\n\n</think>\n\nSubmitting.\n<tool_call>\n"
        '{"name": "submit_prior_auth", "arguments": {"member_id": "MBR-2231-884", '
        '"cpt_code": "72148", "units": 1}}\n</tool_call>'
    )
    completer, tokenizer = mlx_with(reply)
    turn = completer.complete_with_tools(HISTORY, [TOOL], system=SYSTEM, max_tokens=400)
    assert_fixture_turn(turn)
    assert turn.text == "Submitting."
    assert turn.tool_calls[0].id == "call_0_0"
    assert turn.model == "mlx-community/Qwen3-8B-4bit"
    (messages, kwargs) = tokenizer.rendered[0]
    assert kwargs["tools"][0]["function"]["name"] == "submit_prior_auth"
    assert kwargs["enable_thinking"] is False
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool"]
    assert messages[2]["tool_calls"][0]["function"]["arguments"] == {"member_id": "MBR-2231-884"}
    assert messages[3] == {"role": "tool", "content": "rejected: cpt missing"}
    assert (
        completer.pin()
        == "mlx:mlx-community/Qwen3-8B-4bit@545dc4251c05440727734bcd94334791f6ab0192"
    )
    assert completer.estimate_cost(turn.usage).usd == 0.0
    assert completer.counters.tool_calls == 1


def test_mlx_bad_tool_json_refusal_and_template_without_tools() -> None:
    completer, _ = mlx_with("<tool_call>{not json}</tool_call>")
    broken = completer.complete_with_tools(HISTORY[:1], [TOOL], max_tokens=64)
    assert broken.failed
    assert broken.error is not None
    assert "not valid JSON" in broken.error
    assert completer.counters.errors == 1

    completer, _ = mlx_with("I cannot help with that request.")
    refused = completer.complete_with_tools(HISTORY[:1], [TOOL], max_tokens=64)
    assert refused.refused

    completer, _ = mlx_with('<tool_call>{"name": 3}</tool_call>')
    assert (
        completer.complete_with_tools(HISTORY[:1], [TOOL], max_tokens=64).error
        == "tool call 0 has no string 'name'"
    )

    completer, _ = mlx_with("anything", template="{{ bos_token }}{% for message in messages %}...")
    with pytest.raises(InferenceError, match="no tool support"):
        completer.complete_with_tools(HISTORY[:1], [TOOL], max_tokens=64)
    plain = completer.complete_with_tools(HISTORY[:1], [], max_tokens=64)  # no tools: fine
    assert plain.stop_reason == "end_turn"
    assert plain.text == "anything"


def test_parse_tool_calls_handles_several_and_none() -> None:
    text = (
        'ok <tool_call>{"name": "a", "arguments": {"x": 1}}</tool_call> and '
        '<tool_call>{"name": "b", "arguments": {}}</tool_call>'
    )
    prose, calls, error = parse_tool_calls(text, "c")
    assert error is None
    assert prose == "ok  and"
    assert [c.id for c in calls] == ["c_0", "c_1"]
    assert parse_tool_calls("no calls here", "c") == ("no calls here", (), None)
    assert (
        parse_tool_calls('<tool_call>{"name": "a", "arguments": [1]}</tool_call>', "c")[2]
        is not None
    )


# -- the factory and the real local model --------------------------------------------


def test_make_provider_maps_every_provider_and_plumbs_the_endpoint() -> None:
    mlx = make_provider(ModelSpec(provider=Provider.MLX, model="mlx-community/Qwen3-8B-4bit"))
    assert isinstance(mlx, MlxCompleter)
    ollama = make_provider(
        ModelSpec(provider=Provider.OLLAMA, model="qwen3:8b", endpoint="http://box.local:11434")
    )
    assert isinstance(ollama, OllamaProvider)
    assert ollama._host == "http://box.local:11434"
    anthropic_provider = make_provider(
        ModelSpec(provider=Provider.ANTHROPIC, model="claude-opus-5-5")
    )
    assert isinstance(anthropic_provider, AnthropicProvider)
    compat = make_provider(
        ModelSpec(
            provider=Provider.OPENAI_COMPAT,
            model="local",
            endpoint="http://127.0.0.1:1234/v1",
            credential_env="LMSTUDIO_KEY",
        )
    )
    assert isinstance(compat, OpenAICompatProvider)
    assert compat._base_url == "http://127.0.0.1:1234/v1"
    assert compat._credential_env == "LMSTUDIO_KEY"
    with pytest.raises(ValueError, match="Hard Rule 10"):
        ModelSpec(provider=Provider.OPENAI_COMPAT, model="m", credential_env="sk-live-abc")
    with pytest.raises(ValueError, match="http"):
        ModelSpec(provider=Provider.OLLAMA, model="m", endpoint="box.local:11434")


@pytest.mark.slow
@pytest.mark.local_model
def test_mlx_real_tool_use_turn_on_the_pinned_checker() -> None:
    """A real tool-use turn on the pinned Qwen3 checker; skipped when the snapshot is not cached."""
    pytest.importorskip("mlx_lm", reason="needs the local extra (mlx-lm)")
    from clearance.inference.hub import resolve_snapshot

    spec = ModelSpec(
        provider=Provider.MLX,
        model="mlx-community/Qwen3-8B-4bit",
        revision="545dc4251c05440727734bcd94334791f6ab0192",
    )
    try:
        resolve_snapshot(spec.model, spec.revision)
    except InferenceError:
        pytest.skip("pinned Qwen3-8B-4bit snapshot is not in the local cache")
    completer = MlxCompleter(spec, resident=ResidentModels(1))
    try:
        turn = completer.complete_with_tools(
            [ChatMessage.user("Fax: member MBR-2231-884, CPT 72148, 1 unit. Submit it.")],
            [TOOL],
            system="Submit exactly what the fax says with the tool. Reply with the tool call only.",
            max_tokens=200,
        )
    finally:
        completer.unload()
    assert turn.stop_reason == "tool_use", (turn.stop_reason, turn.text, turn.error)
    (call,) = turn.tool_calls
    assert call.name == "submit_prior_auth"
    assert call.arguments.get("member_id") == "MBR-2231-884"
    assert call.arguments.get("cpt_code") == "72148"
    assert turn.usage.output_tokens > 0


def thinking_message(stop: str, text: str, output_tokens: int) -> dict[str, Any]:
    """A Messages API reply that opens with a thinking block, as the current models' replies do
    (the thinking text omitted, as by default)."""
    return {
        "id": "msg_thinking_fixture",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": [
            {"type": "thinking", "thinking": "", "signature": "sig-fixture"},
            {"type": "text", "text": text},
        ],
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": {"input_tokens": 584, "output_tokens": output_tokens},
    }


def test_anthropic_leaves_room_for_thinking_and_counts_a_reply_cut_off_at_the_cap() -> None:
    """Thinking counts toward ``max_tokens``, so the request carries the caller's reply budget plus
    the allowance and leaves thinking at the model's default; the reply is read by block type
    behind the thinking block, and a reply that still stops at the cap is counted."""
    seen: list[dict[str, Any]] = []
    replies = [
        (200, thinking_message("max_tokens", '{"amount": ', 400 + THINKING_ALLOWANCE)),
        (200, thinking_message("end_turn", '{"amount": 98.7}', 380)),
    ]
    provider = AnthropicProvider("claude-sonnet-5-5", client=anthropic_client(replies, seen))
    cut = provider.complete_with_tools(HISTORY[:1], [], max_tokens=400)
    whole = provider.complete_with_tools(HISTORY[:1], [], max_tokens=400)
    assert [request["max_tokens"] for request in seen] == [400 + THINKING_ALLOWANCE] * 2
    assert all("thinking" not in request for request in seen)
    assert (cut.stop_reason, cut.text) == ("max_tokens", '{"amount": ')
    assert (whole.stop_reason, whole.text) == ("end_turn", '{"amount": 98.7}')
    assert provider.counters.max_tokens_hits == 1
    assert provider.counters.to_json()["max_tokens_hits"] == 1

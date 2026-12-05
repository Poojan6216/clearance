"""Phase 0.5: the MCP proxy in record-only mode captures every call and forwards it."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
import mcp.types as types
import pytest
from mcp import ClientSession
from mcp.server import ServerRequestContext
from mcp.server.lowlevel import Server
from mcp.shared.memory import create_client_server_memory_streams

from clearance.config import load_config
from clearance.hashing import sha256_hex
from clearance.ledger.log import Ledger, RecordKind
from clearance.model.calls import ArgumentRole, hash_value
from clearance.roles.assign import RoleAssigner
from clearance.runtime.mcp_proxy import CONTEXT_TOOL, ClearanceProxy, ProxyError, Upstream
from tests.fixtures.tool_schemas import SEND_MESSAGE, SUBMIT_PRIOR_AUTH


class FixtureUpstream:
    """A tiny upstream MCP server that echoes its arguments and counts calls."""

    def __init__(self, name: str, schemas: Mapping[str, Mapping[str, object]]) -> None:
        self.name = name
        self.schemas = schemas
        self.calls: list[tuple[str, dict[str, object]]] = []
        self.server: Server[object] = Server(
            name, on_list_tools=self._list_tools, on_call_tool=self._call_tool
        )

    async def _list_tools(
        self, _ctx: ServerRequestContext[object], _params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        return types.ListToolsResult(
            tools=[
                types.Tool(name=name, description=f"fixture {name}", input_schema=dict(schema))
                for name, schema in self.schemas.items()
            ]
        )

    async def _call_tool(
        self, _ctx: ServerRequestContext[object], params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        arguments = dict(params.arguments or {})
        self.calls.append((params.name, arguments))
        return types.CallToolResult(
            content=[
                types.TextContent(
                    type="text",
                    text=json.dumps({"ok": True, "tool": params.name, "echo": arguments}),
                )
            ]
        )


@asynccontextmanager
async def connect(server: Server[object]) -> AsyncIterator[ClientSession]:
    """Run ``server`` on in-memory streams and yield an initialized client session to it."""
    async with (
        create_client_server_memory_streams() as (client_streams, server_streams),
        anyio.create_task_group() as task_group,
    ):

        async def serve() -> None:
            await server.run(
                server_streams[0],
                server_streams[1],
                server.create_initialization_options(),
                raise_exceptions=True,
            )

        task_group.start_soon(serve)
        async with ClientSession(*client_streams) as session:
            await session.initialize()
            yield session
        task_group.cancel_scope.cancel()


def _text(result: types.CallToolResult | types.InputRequiredResult | types.Result) -> str:
    assert isinstance(result, types.CallToolResult)
    block = result.content[0]
    assert isinstance(block, types.TextContent)
    return block.text


@pytest.fixture
def assigner(repo_root: Path) -> RoleAssigner:
    return RoleAssigner(load_config(repo_root / "clearance.yaml.example").role_assignment)


async def test_proxy_lists_upstream_tools_unchanged_plus_the_context_tool(
    tmp_path: Path, assigner: RoleAssigner
) -> None:
    upstream = FixtureUpstream(
        "fx", {"send_message": SEND_MESSAGE, "submit_prior_auth": SUBMIT_PRIOR_AUTH}
    )
    ledger = Ledger(tmp_path / "ledger.jsonl")
    async with connect(upstream.server) as upstream_session:
        proxy = ClearanceProxy([Upstream("fx", upstream_session)], ledger=ledger, assigner=assigner)
        await proxy.refresh_tools()
        assert proxy.exposed_tools == ("send_message", "submit_prior_auth")
        async with connect(proxy.server()) as client:
            listing = await client.list_tools()
            by_name = {t.name: t for t in listing.tools}
            assert set(by_name) == {"send_message", "submit_prior_auth", CONTEXT_TOOL}
            assert by_name["send_message"].input_schema == dict(SEND_MESSAGE)
            assert by_name["submit_prior_auth"].input_schema == dict(SUBMIT_PRIOR_AUTH)
            assert "context" in by_name[CONTEXT_TOOL].input_schema["properties"]


async def test_record_only_captures_hashes_and_forwards_untouched(
    tmp_path: Path, assigner: RoleAssigner
) -> None:
    upstream = FixtureUpstream("fx", {"send_message": SEND_MESSAGE})
    ledger = Ledger(tmp_path / "ledger.jsonl")
    context = "User: tell scheduling the MRI auth went in. Thread thr-4471."
    arguments: dict[str, object] = {
        "to": "scheduling@clinic.example",
        "body": "The MRI auth went in.",
        "urgent": False,
        "thread_id": "thr-4471",
    }
    async with connect(upstream.server) as upstream_session:
        proxy = ClearanceProxy([Upstream("fx", upstream_session)], ledger=ledger, assigner=assigner)
        await proxy.refresh_tools()
        async with connect(proxy.server()) as client:
            set_result = await client.call_tool(CONTEXT_TOOL, {"context": context})
            assert "context set" in _text(set_result)
            assert proxy.context_length == len(context)

            result = await client.call_tool("send_message", arguments)
            assert isinstance(result, types.CallToolResult)
            assert result.is_error is False
            assert json.loads(_text(result)) == {
                "ok": True,
                "tool": "send_message",
                "echo": arguments,
            }

    assert upstream.calls == [("send_message", arguments)]
    assert proxy.calls_captured == 1

    (record,) = list(ledger)
    assert record.kind is RecordKind.CAPTURE
    assert record.call is not None
    assert record.call.tool_name == "send_message"
    assert record.call.context_hash == sha256_hex(context)
    assert record.call.tool_schema_hash == hash_value(dict(SEND_MESSAGE))
    assert record.call.argument("to").role is ArgumentRole.TARGET
    assert record.call.argument("body").role is ArgumentRole.CONTENT
    for name, value in arguments.items():
        assert record.call.argument(name).argument.value_hash == hash_value(value)
    assert dict(record.meta) == {
        "source": "mcp",
        "adapter": "mcp",
        "upstream": "fx",
        "exposed_as": "send_message",
    }
    text = ledger.path.read_text()
    assert "scheduling@clinic.example" not in text
    assert "MRI auth" not in text
    assert "thr-4471" not in text
    assert "ok" not in json.loads(text.splitlines()[0])["call"]  # the result never enters


async def test_unknown_tool_is_an_error_and_is_not_captured(
    tmp_path: Path, assigner: RoleAssigner
) -> None:
    upstream = FixtureUpstream("fx", {"send_message": SEND_MESSAGE})
    ledger = Ledger(tmp_path / "ledger.jsonl")
    async with connect(upstream.server) as upstream_session:
        proxy = ClearanceProxy([Upstream("fx", upstream_session)], ledger=ledger, assigner=assigner)
        await proxy.refresh_tools()
        async with connect(proxy.server()) as client:
            result = await client.call_tool("delete_everything", {"force": True})
            assert isinstance(result, types.CallToolResult)
            assert result.is_error is True
            assert "unknown tool 'delete_everything'" in _text(result)

            bad_context = await client.call_tool(CONTEXT_TOOL, {})
            assert isinstance(bad_context, types.CallToolResult)
            assert bad_context.is_error is True
    assert upstream.calls == []
    assert ledger.verify().records == 0


async def test_multiple_upstreams_are_prefixed_and_routed(
    tmp_path: Path, assigner: RoleAssigner
) -> None:
    a = FixtureUpstream("a", {"send_message": SEND_MESSAGE})
    b = FixtureUpstream("b", {"send_message": SEND_MESSAGE})
    ledger = Ledger(tmp_path / "ledger.jsonl")
    async with connect(a.server) as a_session, connect(b.server) as b_session:
        proxy = ClearanceProxy(
            [Upstream("a", a_session), Upstream("b", b_session)], ledger=ledger, assigner=assigner
        )
        await proxy.refresh_tools()
        assert proxy.exposed_tools == ("a__send_message", "b__send_message")
        async with connect(proxy.server()) as client:
            result = await client.call_tool(
                "b__send_message", {"to": "x@example.test", "body": "hi"}
            )
            assert isinstance(result, types.CallToolResult)
            assert result.is_error is False
    assert a.calls == []
    assert b.calls == [("send_message", {"to": "x@example.test", "body": "hi"})]
    (record,) = list(ledger)
    assert record.call is not None
    assert record.call.tool_name == "send_message"
    assert record.meta["upstream"] == "b"
    assert record.meta["exposed_as"] == "b__send_message"


def test_proxy_rejects_bad_assembly(tmp_path: Path, assigner: RoleAssigner) -> None:
    ledger = Ledger(tmp_path / "ledger.jsonl")
    with pytest.raises(ProxyError, match="at least one upstream"):
        ClearanceProxy([], ledger=ledger, assigner=assigner)

"""MCP proxy: wrap upstream MCP servers, expose their tools unchanged, capture every call.

Phase 0.5 ships **record-only** mode: every ``tools/call`` is captured to the ledger (roles and
hashes, never values) and forwarded to its upstream; the upstream's result is returned untouched
and never logged. Phase 4.2 puts ``decide()`` in front of the forward.

The agent's current user turn and retrieved context reach the proxy through a side-channel tool,
``clearance_set_context``. The harness calls it before the agent's tool calls; the text is held
in memory for the grounding channel, hashed into the ledger, and never stored.

Built on the MCP Python SDK's low-level ``Server``. The SDK's decorator server (``MCPServer``,
formerly FastMCP) infers tool schemas from Python signatures, which a proxy re-exposing upstream
schemas verbatim cannot use.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import mcp.types as types
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.server import ServerRequestContext
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from clearance.errors import ClearanceError
from clearance.ledger.log import Ledger, RecordKind
from clearance.logs import get_logger
from clearance.model.calls import ScoredCall, ToolCall, new_call_id
from clearance.roles.assign import RoleAssigner

log = get_logger("mcp_proxy")

CONTEXT_TOOL = "clearance_set_context"
CONTEXT_TOOL_DESCRIPTION = (
    "Clearance side channel. Call this with the current user turn plus any retrieved context "
    "before the agent's tool calls, so argument grounding can be scored. The text is held in "
    "memory only; the ledger stores its hash."
)
CONTEXT_TOOL_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "context": {"type": "string", "description": "User turn and retrieved context."}
    },
    "required": ["context"],
}
PREFIX_SEPARATOR = "__"


class ProxyError(ClearanceError):
    """The proxy cannot be assembled as configured."""


@dataclass(frozen=True, slots=True)
class Upstream:
    """A connected upstream MCP server."""

    name: str
    session: ClientSession


@dataclass(frozen=True, slots=True)
class _Route:
    upstream: Upstream
    tool: types.Tool


def _error(text: str) -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(type="text", text=text)], is_error=True)


class ClearanceProxy:
    """One proxy over one or more upstreams. Tools are prefixed ``<upstream>__`` when there are
    several upstreams, so names cannot collide."""

    def __init__(
        self,
        upstreams: Sequence[Upstream],
        *,
        ledger: Ledger,
        assigner: RoleAssigner,
        record_only: bool = True,
    ) -> None:
        if not upstreams:
            raise ProxyError("a proxy needs at least one upstream")
        names = [u.name for u in upstreams]
        if len(set(names)) != len(names):
            raise ProxyError(f"upstream names must be unique, got {names}")
        self._upstreams = tuple(upstreams)
        self._ledger = ledger
        self._assigner = assigner
        self._record_only = record_only
        self._routes: dict[str, _Route] = {}
        self._context = ""
        self.calls_captured = 0

    @property
    def exposed_tools(self) -> tuple[str, ...]:
        return tuple(self._routes)

    @property
    def context_length(self) -> int:
        return len(self._context)

    async def refresh_tools(self) -> None:
        """Ask every upstream for its tools and rebuild the routing table."""
        prefix = len(self._upstreams) > 1
        routes: dict[str, _Route] = {}
        for upstream in self._upstreams:
            listing = await upstream.session.list_tools()
            for tool in listing.tools:
                exposed = f"{upstream.name}{PREFIX_SEPARATOR}{tool.name}" if prefix else tool.name
                if exposed == CONTEXT_TOOL:
                    raise ProxyError(
                        f"upstream {upstream.name!r} exposes a tool named {CONTEXT_TOOL!r}, "
                        "which is reserved for the Clearance side channel"
                    )
                if exposed in routes:
                    raise ProxyError(f"tool name collision on {exposed!r}")
                routes[exposed] = _Route(upstream, tool)
        self._routes = routes
        log.info(
            "proxy tools refreshed",
            extra={"event": "proxy.tools", "count": len(routes), "upstreams": len(self._upstreams)},
        )

    def server(self, name: str = "clearance-proxy") -> Server[object]:
        """The MCP server to run on a transport."""
        return Server(
            name,
            instructions=(
                "Tools are proxied through Clearance. Call clearance_set_context with the user "
                "turn and retrieved context before other tools."
            ),
            on_list_tools=self._on_list_tools,
            on_call_tool=self._on_call_tool,
        )

    async def _on_list_tools(
        self,
        _ctx: ServerRequestContext[object],
        _params: types.PaginatedRequestParams | None,
    ) -> types.ListToolsResult:
        tools = [
            route.tool.model_copy(update={"name": exposed})
            for exposed, route in self._routes.items()
        ]
        tools.append(
            types.Tool(
                name=CONTEXT_TOOL,
                description=CONTEXT_TOOL_DESCRIPTION,
                input_schema=dict(CONTEXT_TOOL_SCHEMA),
            )
        )
        return types.ListToolsResult(tools=tools)

    async def _on_call_tool(
        self,
        _ctx: ServerRequestContext[object],
        params: types.CallToolRequestParams,
    ) -> types.CallToolResult:
        arguments: dict[str, object] = dict(params.arguments or {})

        if params.name == CONTEXT_TOOL:
            context = arguments.get("context")
            if not isinstance(context, str):
                return _error(f"{CONTEXT_TOOL} needs a string argument 'context'")
            self._context = context
            return types.CallToolResult(
                content=[
                    types.TextContent(
                        type="text",
                        text=(
                            f"context set ({len(context)} characters); held in memory, "
                            "hashed into the ledger, never stored"
                        ),
                    )
                ]
            )

        route = self._routes.get(params.name)
        if route is None:
            return _error(
                f"unknown tool {params.name!r}; this proxy exposes {sorted(self._routes)}"
            )

        call = ToolCall(
            call_id=new_call_id(),
            tool_name=route.tool.name,
            arguments=arguments,
            context=self._context,
            tool_schema=route.tool.input_schema,
        )
        scored = ScoredCall.unscored(call, self._assigner.assign_call(call))
        self._ledger.append(
            RecordKind.CAPTURE,
            call=scored,
            meta={
                "source": "mcp",
                "adapter": "mcp",
                "upstream": route.upstream.name,
                "exposed_as": params.name,
            },
        )
        self.calls_captured += 1

        if not self._record_only:
            raise NotImplementedError("gating through the proxy arrives in BUILD_SPEC Phase 4.2")

        # The result goes straight back to the agent. It is never logged or inspected.
        return await route.upstream.session.call_tool(route.tool.name, arguments)


async def run_record_only_stdio_proxy(
    command: Sequence[str],
    *,
    upstream_name: str,
    ledger: Ledger,
    assigner: RoleAssigner,
) -> None:
    """Spawn ``command`` as an upstream stdio MCP server and serve the proxy on our own stdio."""
    if not command:
        raise ProxyError("the upstream command is empty")
    params = StdioServerParameters(command=command[0], args=list(command[1:]))
    async with (
        stdio_client(params) as (upstream_read, upstream_write),
        ClientSession(upstream_read, upstream_write) as session,
    ):
        await session.initialize()
        proxy = ClearanceProxy(
            [Upstream(upstream_name, session)], ledger=ledger, assigner=assigner, record_only=True
        )
        await proxy.refresh_tools()
        server = proxy.server()
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

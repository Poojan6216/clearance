"""MCP proxy: wrap upstream MCP servers, expose their tools unchanged, gate every call.

Two modes. **Record-only** (Phase 0.5, ``clearance capture --mcp-upstream``): every
``tools/call`` is captured to the ledger (roles and hashes, never values) and forwarded to its
upstream; the upstream's result is returned untouched and never logged. **Gated** (Phase 4.2,
``clearance gate --mcp-upstream``): every call is scored by the configured channels, decided by
``decide()`` under the certificate, recorded as a VERDICT, and then forwarded on CLEAR. On HOLD,
UNCERTIFIABLE or a refusal the upstream is **not called**: the agent receives a structured,
value-free hold result it can relay (the same ``HoldNotice`` the queue file holds, plus the §2
verdict block), and the configured HOLD handler (``runtime.hold``) is told.

A call the channels cannot score (a channel fault, a model that will not load) is not forwarded
either: the agent receives an error naming the fault, nothing is written to the ledger, and the
proxy counts it. Hard Rule 11: an ungateable call never proceeds as if it had cleared.

The agent's current user turn and retrieved context reach the proxy through a side-channel tool,
``clearance_set_context``. The harness calls it before the agent's tool calls; the text is held
in memory for the grounding channel, hashed into the ledger, and never stored.

Built on the MCP Python SDK's low-level ``Server``. The SDK's decorator server (``MCPServer``,
formerly FastMCP) infers tool schemas from Python signatures, which a proxy re-exposing upstream
schemas verbatim cannot use.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import mcp.types as types
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.server import ServerRequestContext
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from clearance.channels.base import Channel
from clearance.channels.build import build_channels
from clearance.channels.combine import score_call
from clearance.config import ChannelId, ClearanceConfig
from clearance.errors import ClearanceError
from clearance.ledger.log import Ledger, MetaValue, RecordKind
from clearance.logs import get_logger
from clearance.model.calls import ScoredCall, ToolCall, new_call_id
from clearance.model.certificate import Certificate
from clearance.model.verdict import Decision
from clearance.roles.assign import RoleAssigner
from clearance.runtime.gate_run import gate_one
from clearance.runtime.hold import HoldCallback, HoldHandler, HoldNotice, handler_for, notice_for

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


HOLD_MESSAGES: Mapping[str, str] = {
    "hold": (
        "Clearance held this call: it was NOT forwarded to the tool. A person must review it in "
        "the system of record by call id. Do not retry with the same arguments."
    ),
    "uncertifiable": (
        "Clearance cannot certify this call under the current certificate: it was NOT forwarded "
        "to the tool. A person must perform this action. Do not retry."
    ),
    "refused": (
        "Clearance refused to decide this call and did NOT forward it to the tool: a precondition "
        "of the certificate failed. Tell the user; a person must act."
    ),
}


def hold_payload(notice: HoldNotice, block: str, *, ts: str) -> dict[str, object]:
    """What the agent gets back instead of the tool's result. Value-free: the notice's own
    keys, the §2 block, and one sentence saying what to do."""
    payload: dict[str, object] = dict(notice.to_json(ts=ts))
    payload["clearance"] = notice.verdict
    payload["message"] = HOLD_MESSAGES[notice.verdict]
    payload["block"] = block
    return payload


def hold_result(notice: HoldNotice, block: str, *, ts: str) -> types.CallToolResult:
    text = json.dumps(hold_payload(notice, block, ts=ts), ensure_ascii=False, indent=2)
    return types.CallToolResult(content=[types.TextContent(type="text", text=text)], is_error=True)


@dataclass(frozen=True, slots=True)
class ProxyGate:
    """Everything the gated proxy needs beyond the upstreams: the certificate it decides under,
    the configuration it was calibrated against, one channel instance per configured channel,
    and where holds go. Assembled once; the certificate is checked against the configuration
    here, so drift is refused before the first call rather than on it."""

    certificate: Certificate
    config: ClearanceConfig
    channels: Mapping[ChannelId, Channel]
    holds: HoldHandler

    def __post_init__(self) -> None:
        self.certificate.check_hash()
        self.certificate.check_config(self.config)

    @classmethod
    def from_config(
        cls,
        config: ClearanceConfig,
        certificate: Certificate,
        *,
        channels: Mapping[ChannelId, Channel] | None = None,
        holds: HoldHandler | None = None,
        on_hold: HoldCallback | None = None,
    ) -> ProxyGate:
        """Channels from ``build_channels`` and the hold handler from ``hold.mode`` unless given."""
        if holds is None:
            holds = handler_for(config.hold, on_hold=on_hold, caller="the MCP proxy")
        if channels is None:
            channels = build_channels(config)
        return cls(certificate, config, channels, holds)


@dataclass
class ProxyCounters:
    captured: int = 0
    """Record-only calls captured and forwarded."""
    forwarded: int = 0
    """Gated calls that CLEARed and reached the upstream."""
    held: int = 0
    """Gated calls that did not CLEAR: HOLD, UNCERTIFIABLE or refused. None reached the upstream."""
    unscorable: int = 0
    """Calls the channels could not score. None reached the upstream."""
    verdicts: dict[str, int] = field(default_factory=dict)

    def to_json(self) -> dict[str, object]:
        return {
            "captured": self.captured,
            "forwarded": self.forwarded,
            "held": self.held,
            "unscorable": self.unscorable,
            "verdicts": dict(sorted(self.verdicts.items())),
        }


class ClearanceProxy:
    """One proxy over one or more upstreams. Tools are prefixed ``<upstream>__`` when there are
    several upstreams, so names cannot collide."""

    def __init__(
        self,
        upstreams: Sequence[Upstream],
        *,
        ledger: Ledger,
        assigner: RoleAssigner,
        gate: ProxyGate | None = None,
    ) -> None:
        if not upstreams:
            raise ProxyError("a proxy needs at least one upstream")
        names = [u.name for u in upstreams]
        if len(set(names)) != len(names):
            raise ProxyError(f"upstream names must be unique, got {names}")
        self._upstreams = tuple(upstreams)
        self._ledger = ledger
        self._assigner = assigner
        self._gate = gate
        self._routes: dict[str, _Route] = {}
        self._context = ""
        self.counters = ProxyCounters()

    @property
    def record_only(self) -> bool:
        return self._gate is None

    @property
    def calls_captured(self) -> int:
        return self.counters.captured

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
        assigned = self._assigner.assign_call(call)
        meta: dict[str, MetaValue] = {
            "source": "mcp",
            "adapter": "mcp",
            "upstream": route.upstream.name,
            "exposed_as": params.name,
        }

        if self._gate is None:
            self._ledger.append(
                RecordKind.CAPTURE, call=ScoredCall.unscored(call, assigned), meta=meta
            )
            self.counters.captured += 1
            # The result goes straight back to the agent. It is never logged or inspected.
            return await route.upstream.session.call_tool(route.tool.name, arguments)

        gate = self._gate
        try:
            scored = score_call(call, assigned, gate.channels, gate.config.channels)
        except ClearanceError as exc:
            self.counters.unscorable += 1
            log.error(
                "call could not be scored; not forwarded",
                extra={
                    "event": "proxy.unscorable",
                    "call_id": call.call_id,
                    "tool": route.tool.name,
                    "error": type(exc).__name__,
                },
            )
            return _error(
                f"Clearance could not score this call and did NOT forward it to the tool: {exc}"
            )

        result, outcome = gate_one(scored, gate.certificate, gate.config)
        meta["certificate_hash"] = gate.certificate.content_hash
        meta["certificate_version"] = gate.certificate.version
        meta["exit_code"] = int(outcome.exit_code)
        if isinstance(result, Decision):
            meta["action_level_bound"] = result.evidence.action_level_bound
            meta["action_level_source"] = result.evidence.action_level_source
        record = self._ledger.append(
            RecordKind.VERDICT,
            call=scored,
            certificate_id=gate.certificate.cert_id,
            verdict=outcome.verdict,
            rule_id=outcome.rule_id,
            meta=meta,
        )
        self.counters.verdicts[outcome.verdict] = self.counters.verdicts.get(outcome.verdict, 0) + 1
        log.info(
            "verdict",
            extra={
                "event": "proxy.verdict",
                "call_id": call.call_id,
                "tool": route.tool.name,
                "verdict": outcome.verdict,
                "rule_id": outcome.rule_id,
                "certificate_id": gate.certificate.cert_id,
            },
        )
        notice = notice_for(
            result,
            call_id=call.call_id,
            tool_name=route.tool.name,
            exit_code=outcome.exit_code,
            source=route.upstream.name,
            record=record,
        )
        if notice is None:
            self.counters.forwarded += 1
            # CLEAR: the result goes straight back to the agent, never logged or inspected.
            return await route.upstream.session.call_tool(route.tool.name, arguments)

        # Not CLEAR: the upstream is not called. The handler is told, the agent gets the notice.
        self.counters.held += 1
        gate.holds.handle(notice)
        return hold_result(notice, outcome.block, ts=record.ts)


async def run_stdio_proxy(
    command: Sequence[str],
    *,
    upstream_name: str,
    ledger: Ledger,
    assigner: RoleAssigner,
    gate: ProxyGate | None,
) -> None:
    """Spawn ``command`` as an upstream stdio MCP server and serve the proxy on our own stdio.

    ``gate=None`` is record-only. Nothing may be printed to stdout here: it is the MCP channel.
    """
    if not command:
        raise ProxyError("the upstream command is empty")
    params = StdioServerParameters(command=command[0], args=list(command[1:]))
    async with (
        stdio_client(params) as (upstream_read, upstream_write),
        ClientSession(upstream_read, upstream_write) as session,
    ):
        await session.initialize()
        proxy = ClearanceProxy(
            [Upstream(upstream_name, session)], ledger=ledger, assigner=assigner, gate=gate
        )
        await proxy.refresh_tools()
        log.info(
            "proxy serving",
            extra={
                "event": "proxy.serving",
                "mode": "record_only" if gate is None else "gated",
                "upstream": upstream_name,
                "tools": len(proxy.exposed_tools),
                "certificate_id": gate.certificate.cert_id if gate is not None else None,
            },
        )
        server = proxy.server()
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())


async def run_record_only_stdio_proxy(
    command: Sequence[str],
    *,
    upstream_name: str,
    ledger: Ledger,
    assigner: RoleAssigner,
) -> None:
    """``run_stdio_proxy`` without a gate: capture and forward everything."""
    await run_stdio_proxy(
        command, upstream_name=upstream_name, ledger=ledger, assigner=assigner, gate=None
    )

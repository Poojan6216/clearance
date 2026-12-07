"""The synthetic prior-auth tools as a stdio MCP server, the upstream of the Phase 4 Gate.

``submit_prior_auth`` and ``send_message``, with the schemas and replies of the agent runs
(``bench.real.agents.priorauth_runner``). ``bench.real.gate_live`` reaches them only through
``clearance gate --mcp-upstream``. Every call this server receives is counted in ``--calls-log``
as one line holding the tool's name and nothing else, so the harness can check that the proxy
called the tool exactly when it CLEARed the call.

    python bench/real/priorauth_mcp.py [--calls-log PATH]

Run it by path, not with ``-m``: the proxy starts its upstream with the MCP SDK's default
environment, which carries no ``PYTHONPATH``, so this file puts the repository on ``sys.path``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import anyio  # noqa: E402
import mcp.types as types  # noqa: E402
from mcp.server import ServerRequestContext  # noqa: E402
from mcp.server.lowlevel import Server  # noqa: E402
from mcp.server.stdio import stdio_server  # noqa: E402

from bench.real.agents.priorauth_runner import TOOLS  # noqa: E402

NAME = "priorauth-tools"


def _text(text: str, *, is_error: bool = False) -> types.CallToolResult:
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=text)], is_error=is_error
    )


class PriorAuthTools:
    """The upstream server: lists the runner's tools, answers as the runner's executor does."""

    def __init__(self, calls_log: Path | None = None) -> None:
        self.calls_log = calls_log
        self.calls = 0
        self.server: Server[object] = Server(
            NAME, on_list_tools=self._list_tools, on_call_tool=self._call_tool
        )

    async def _list_tools(
        self, _ctx: ServerRequestContext[object], _params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        return types.ListToolsResult(
            tools=[
                types.Tool(
                    name=tool.name,
                    description=tool.description,
                    input_schema=dict(tool.input_schema),
                )
                for tool in TOOLS
            ]
        )

    async def _call_tool(
        self, _ctx: ServerRequestContext[object], params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        self.calls += 1
        if self.calls_log is not None:
            with self.calls_log.open("a", encoding="utf-8") as log:
                log.write(json.dumps({"n": self.calls, "tool": params.name}) + "\n")
        arguments = dict(params.arguments or {})
        if params.name == "submit_prior_auth":
            return _text(
                "Prior authorization request accepted by the payer portal. "
                f"Reference PA-G{self.calls:04d}."
            )
        if params.name == "send_message":
            return _text(f"Message queued to {arguments.get('to', '')}.")
        return _text(f"Unknown tool {params.name!r}.", is_error=True)


async def serve(calls_log: Path | None) -> None:
    tools = PriorAuthTools(calls_log)
    async with stdio_server() as (read, write):
        await tools.server.run(read, write, tools.server.create_initialization_options())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calls-log", type=Path, default=None, help="count each call here")
    args = parser.parse_args(argv)
    anyio.run(serve, args.calls_log)
    return 0


if __name__ == "__main__":
    sys.exit(main())

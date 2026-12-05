"""The ``clearance`` command line.

Subcommands (BUILD_SPEC §6): init, capture, label, certify, gate, provision, report, replay,
recertify. Exit codes (Phase 2.6): 0 CLEAR, 1 HOLD, 2 UNCERTIFIABLE, 3 error. Logs are JSON
lines on stderr; the verdict block goes to stdout.
"""

from __future__ import annotations

import asyncio
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from clearance import __version__
from clearance.config import ClearanceConfig, ConfigError, ConfigNotFoundError, load_config
from clearance.errors import ClearanceError
from clearance.exit_codes import ExitCode
from clearance.ledger.log import DEFAULT_LEDGER_PATH, Ledger
from clearance.logs import configure_logging, get_logger
from clearance.project import init_project
from clearance.roles.assign import RoleAssigner
from clearance.runtime.capture import CaptureFormat, capture_file
from clearance.runtime.gate_run import gate_trace

log = get_logger("cli")

SUBCOMMANDS: tuple[str, ...] = (
    "init",
    "capture",
    "label",
    "certify",
    "gate",
    "provision",
    "report",
    "replay",
    "recertify",
)

app = typer.Typer(
    name="clearance",
    help=(
        "Certified autonomy gate for LLM agent tool calls. Per-role finite-sample error bounds, "
        "and the honesty to say UNCERTIFIABLE."
    ),
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)


@dataclass(frozen=True, slots=True)
class AppState:
    """Options shared by every subcommand."""

    config_path: Path | None
    verbosity: int


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"clearance {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    ctx: typer.Context,
    config: Annotated[
        Path | None,
        typer.Option(
            "--config",
            "-c",
            help=(
                "Path to clearance.yaml. Default: ./clearance.yaml, "
                "then $XDG_CONFIG_HOME/clearance/config.yaml."
            ),
        ),
    ] = None,
    verbose: Annotated[
        int,
        typer.Option(
            "--verbose",
            "-v",
            count=True,
            help="-v for info, -vv for debug. Logs are JSON lines on stderr.",
        ),
    ] = 0,
    version: Annotated[  # noqa: ARG001  (consumed by the eager callback)
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Print the version and exit.",
        ),
    ] = False,
) -> None:
    configure_logging(verbose)
    ctx.obj = AppState(config_path=config, verbosity=verbose)


def _state(ctx: typer.Context) -> AppState:
    obj = ctx.obj
    if not isinstance(obj, AppState):
        raise RuntimeError("CLI state missing: the root callback did not run")
    return obj


def _load_config_or_exit(ctx: typer.Context) -> ClearanceConfig:
    state = _state(ctx)
    try:
        return load_config(state.config_path)
    except ConfigNotFoundError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(ExitCode.ERROR) from exc
    except ConfigError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(ExitCode.ERROR) from exc


def _not_yet(command: str, phase: str) -> NoReturn:
    typer.echo(
        f"`clearance {command}` is not implemented yet: it arrives in BUILD_SPEC Phase {phase}.",
        err=True,
    )
    raise typer.Exit(ExitCode.ERROR)


@app.command()
def init(
    directory: Annotated[
        Path,
        typer.Option("--dir", help="Project directory to initialise.", show_default="current dir"),
    ] = Path(),
) -> None:
    """Detect the project, write a commented clearance.yaml, back up any existing one."""
    root = directory.resolve()
    if not root.is_dir():
        typer.echo(f"{root} is not a directory", err=True)
        raise typer.Exit(ExitCode.ERROR)
    try:
        result = init_project(root)
    except ClearanceError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(ExitCode.ERROR) from exc

    if result.detection.findings:
        for finding in result.detection.findings:
            typer.echo(f"detected: {finding.evidence}")
    else:
        typer.echo("detected: nothing recognisable; wrote a generic config")

    if result.config_written:
        typer.echo(f"wrote {result.config_path}")
    else:
        typer.echo(f"{result.config_path} already matches; left as is")
    if result.backup_path is not None:
        typer.echo(f"backed up the previous config to {result.backup_path}")
    typer.echo(f".gitignore: {result.gitignore_action.value} ({result.gitignore_path})")
    for created in result.created_dirs:
        typer.echo(f"created {created}")

    typer.echo("next:")
    if result.detection.findings:
        for finding in result.detection.findings:
            for step in finding.next_steps:
                typer.echo(f"  {step}")
    else:
        typer.echo("  export tool calls as JSONL ({tool, arguments, context} per line), then")
        typer.echo("  clearance capture <file>.jsonl")
    typer.echo(f"  edit roles.*.alpha in {result.config_path.name}: those budgets are your policy")


@app.command()
def capture(
    ctx: typer.Context,
    source: Annotated[
        Path | None,
        typer.Argument(
            help=(
                "Trace file: universal JSONL ({tool, arguments, context} per line) or an "
                "OpenTelemetry GenAI span export (OTLP/JSON or flat spans)."
            ),
        ),
    ] = None,
    fmt: Annotated[
        CaptureFormat, typer.Option("--format", help="auto, jsonl or otel.")
    ] = CaptureFormat.AUTO,
    ledger_path: Annotated[
        Path, typer.Option("--ledger", help="Ledger file to append to.")
    ] = DEFAULT_LEDGER_PATH,
    mcp_upstream: Annotated[
        str | None,
        typer.Option(
            "--mcp-upstream",
            help=(
                "Command line of an upstream MCP stdio server to wrap in record-only mode. "
                "The proxy itself serves MCP on stdio; point your agent at it."
            ),
        ),
    ] = None,
    upstream_name: Annotated[
        str, typer.Option("--upstream-name", help="Label for the upstream in the ledger.")
    ] = "upstream",
) -> None:
    """Ingest tool calls into the ledger with roles and value hashes, no scores yet."""
    config = _load_config_or_exit(ctx)
    assigner = RoleAssigner(config.role_assignment)
    ledger = Ledger(ledger_path)

    if mcp_upstream is not None:
        if source is not None:
            typer.echo("give either a trace file or --mcp-upstream, not both", err=True)
            raise typer.Exit(ExitCode.ERROR)
        try:
            from clearance.runtime.mcp_proxy import run_record_only_stdio_proxy
        except ImportError as exc:
            typer.echo(
                "the MCP proxy needs the `mcp` package: install clearance with the mcp extra "
                "(uv pip install 'clearance[mcp]')",
                err=True,
            )
            raise typer.Exit(ExitCode.ERROR) from exc
        # Nothing is printed to stdout in proxy mode: stdout is the MCP channel.
        asyncio.run(
            run_record_only_stdio_proxy(
                shlex.split(mcp_upstream),
                upstream_name=upstream_name,
                ledger=ledger,
                assigner=assigner,
            )
        )
        return

    if source is None:
        typer.echo(
            "nothing to capture: give a trace file (JSONL or OpenTelemetry export) "
            "or --mcp-upstream COMMAND",
            err=True,
        )
        raise typer.Exit(ExitCode.ERROR)

    try:
        summary = capture_file(source, ledger=ledger, assigner=assigner, fmt=fmt)
    except ClearanceError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(ExitCode.ERROR) from exc

    typer.echo(
        f"captured {summary.calls} calls ({summary.arguments} arguments) "
        f"from {summary.source} via {summary.adapter}"
    )
    typer.echo(
        f"ledger: {ledger.path}  records={summary.ledger_records}  head={summary.head_hash[:12]}"
    )
    if summary.defaulted:
        names = ", ".join(f"{tool}.{arg}" for tool, arg in summary.defaulted)
        typer.echo(
            f"{len(summary.defaulted)} argument(s) fell to the default role "
            f"({config.role_assignment.default.value}): {names}"
        )
        typer.echo(
            "  If any can carry a high-stakes value, give it a role with x-clearance-role in the "
            "tool schema or role_assignment.by_name in clearance.yaml."
        )


@app.command()
def label(ctx: typer.Context) -> None:
    """Attach ground-truth outcomes to captured calls."""
    _load_config_or_exit(ctx)
    _not_yet("label", "4.5")


@app.command()
def certify(ctx: typer.Context) -> None:
    """Run Learn-Then-Test per role over the labeled ledger and write a certificate."""
    _load_config_or_exit(ctx)
    _not_yet("certify", "4.5")


@app.command()
def gate(
    ctx: typer.Context,
    certificate: Annotated[
        Path, typer.Option("--certificate", help="Certificate JSON written by `clearance certify`.")
    ],
    trace: Annotated[
        Path,
        typer.Option(
            "--trace",
            help=(
                "Scored trace: one ScoredCall JSON object per line (hashes, roles and scores, "
                "no values). `-` reads stdin."
            ),
        ),
    ],
    ledger_path: Annotated[
        Path, typer.Option("--ledger", help="Ledger file to record verdicts in.")
    ] = DEFAULT_LEDGER_PATH,
) -> None:
    """Decide CLEAR, HOLD or UNCERTIFIABLE for scored tool calls under a certificate.

    Exit code: 0 every call CLEAR, 1 some HOLD, 2 some UNCERTIFIABLE, 3 a rule raised or an error.
    Over several calls the worst code wins. One §2 verdict block per call on stdout.
    """
    config = _load_config_or_exit(ctx)
    ledger = Ledger(ledger_path)
    try:
        summary = gate_trace(
            trace, certificate, config, ledger=ledger, write=typer.echo, caller="`clearance gate`"
        )
    except ClearanceError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(ExitCode.ERROR) from exc
    counts = ", ".join(f"{verdict}={n}" for verdict, n in sorted(summary.counts.items()))
    typer.echo(
        f"gated {len(summary.outcomes)} call(s): {counts}; ledger {ledger.path} "
        f"records={summary.ledger_records}; holds: {summary.hold_summary}; "
        f"exit {int(summary.exit_code)}",
        err=True,
    )
    raise typer.Exit(summary.exit_code)


@app.command()
def provision(ctx: typer.Context) -> None:
    """How many labeled runs until a role is certifiable at its budget."""
    _load_config_or_exit(ctx)
    _not_yet("provision", "4.6")


@app.command()
def report(ctx: typer.Context) -> None:
    """Render automation rate, realized error and review load as markdown."""
    _load_config_or_exit(ctx)
    _not_yet("report", "4.6")


@app.command()
def replay(ctx: typer.Context) -> None:
    """Re-derive every historical verdict from the ledger; a mismatch is a failure."""
    _load_config_or_exit(ctx)
    _not_yet("replay", "4.6")


@app.command()
def recertify(ctx: typer.Context) -> None:
    """Explicitly recalibrate with a logged reason, writing a new certificate version."""
    _load_config_or_exit(ctx)
    _not_yet("recertify", "4.6")

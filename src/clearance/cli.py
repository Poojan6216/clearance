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
from clearance.channels.base import Channel
from clearance.config import (
    ChannelId,
    ClearanceConfig,
    ConfigError,
    ConfigNotFoundError,
    load_config,
)
from clearance.errors import ClearanceError
from clearance.exit_codes import ExitCode
from clearance.ledger.log import DEFAULT_LEDGER_PATH, Ledger
from clearance.logs import configure_logging, get_logger
from clearance.model.certificate import Certificate
from clearance.project import init_project
from clearance.roles.assign import RoleAssigner
from clearance.runtime.capture import CaptureFormat, capture_file
from clearance.runtime.certify import certify_ledger, render_certify_table
from clearance.runtime.gate_run import gate_trace
from clearance.runtime.label import label_ledger, read_labels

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


def _channels_or_exit(config: ClearanceConfig) -> dict[ChannelId, Channel]:
    """The configured channel instances, or exit 3 naming what is missing."""
    from clearance.channels.build import build_channels

    try:
        return build_channels(config)
    except ImportError as exc:
        typer.echo(
            f"a configured channel needs a package that is not installed ({exc}); install the "
            "matching extra (local, providers) or pass --no-score to capture without scores",
            err=True,
        )
        raise typer.Exit(ExitCode.ERROR) from exc
    except ClearanceError as exc:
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
    no_score: Annotated[
        bool,
        typer.Option(
            "--no-score",
            help=(
                "Record roles and value hashes only. Scores are computed at capture because the "
                "ledger keeps no values, so calls captured this way cannot calibrate a "
                "certificate."
            ),
        ),
    ] = False,
) -> None:
    """Ingest tool calls into the ledger: roles, value hashes and the configured channels' scores.

    Scoring happens here, while the values are in memory; the ledger never holds them.
    """
    config = _load_config_or_exit(ctx)
    assigner = RoleAssigner(config.role_assignment)
    ledger = Ledger(ledger_path)
    channels = None if no_score else _channels_or_exit(config)
    channels_config = None if no_score else config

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
                channels=channels,
                config=channels_config,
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
        summary = capture_file(
            source,
            ledger=ledger,
            assigner=assigner,
            fmt=fmt,
            channels=channels,
            config=channels_config,
        )
    except ClearanceError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(ExitCode.ERROR) from exc

    if channels is not None:
        scoring = "scored by " + ", ".join(c.value for c in channels)
    else:
        scoring = "unscored (--no-score): these calls cannot calibrate a certificate"
    typer.echo(
        f"captured {summary.calls} calls ({summary.arguments} arguments) "
        f"from {summary.source} via {summary.adapter}; {scoring}"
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
def label(
    ctx: typer.Context,
    labels: Annotated[
        Path,
        typer.Argument(
            help=(
                "JSONL of ground truth, one {call_id, argument, correct} per line, for calls "
                "already captured. `role`, `error_mode` and `note` are accepted; only the "
                "verdict and the names reach the ledger."
            ),
        ),
    ],
    ledger_path: Annotated[
        Path, typer.Option("--ledger", help="Ledger holding the captured calls.")
    ] = DEFAULT_LEDGER_PATH,
) -> None:
    """Attach ground-truth outcomes to captured calls, one LABEL record per argument."""
    _load_config_or_exit(ctx)
    ledger = Ledger(ledger_path)
    try:
        summary = label_ledger(read_labels(labels), ledger, source=labels.name)
    except ClearanceError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(ExitCode.ERROR) from exc
    for line in summary.describe():
        typer.echo(line)
    typer.echo(f"ledger: {ledger.path}  records={summary.ledger_records}")


@app.command()
def certify(
    ctx: typer.Context,
    ledger_path: Annotated[
        Path, typer.Option("--ledger", help="Ledger holding the scored, labelled calls.")
    ] = DEFAULT_LEDGER_PATH,
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            help="Where to write the certificate.",
            show_default=".clearance/certs/<id>.v1.json",
        ),
    ] = None,
    reason: Annotated[
        str, typer.Option("--reason", help="Recorded in the ledger with the certificate.")
    ] = "initial certification",
) -> None:
    """Run Learn-Then-Test per role over the labelled ledger and write a certificate.

    Prints the per-role table, UNCERTIFIABLE rows included, with what each would need. Exit 0
    when some role certified, 2 when none did (the certificate is still written: nothing would
    CLEAR under it, and it says why), 3 when the ledger cannot calibrate at all.
    """
    config = _load_config_or_exit(ctx)
    ledger = Ledger(ledger_path)
    try:
        certified = certify_ledger(ledger, config, out=out, reason=reason)
    except ClearanceError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(ExitCode.ERROR) from exc
    typer.echo(render_certify_table(certified))
    if not certified.any_certified:
        typer.echo("no role certified: nothing would CLEAR under this certificate", err=True)
        raise typer.Exit(ExitCode.UNCERTIFIABLE)


@app.command()
def gate(
    ctx: typer.Context,
    certificate: Annotated[
        Path | None,
        typer.Option("--certificate", help="Certificate JSON written by `clearance certify`."),
    ] = None,
    trace: Annotated[
        Path | None,
        typer.Option(
            "--trace",
            help=(
                "Trace to decide: a universal JSONL trace ({tool, arguments, context} per line), "
                "scored on the way in with the configured channels, or a scored trace (one "
                "ScoredCall JSON object per line: hashes, roles and scores, no values). "
                "`-` reads stdin as a scored trace."
            ),
        ),
    ] = None,
    ledger_path: Annotated[
        Path, typer.Option("--ledger", help="Ledger file to record verdicts in.")
    ] = DEFAULT_LEDGER_PATH,
    mcp_upstream: Annotated[
        str | None,
        typer.Option(
            "--mcp-upstream",
            help=(
                "Command line of an upstream MCP stdio server to gate. The proxy serves MCP on "
                "stdio; point your agent at it. Every call is scored, decided under the "
                "certificate and forwarded only on CLEAR."
            ),
        ),
    ] = None,
    upstream_name: Annotated[
        str, typer.Option("--upstream-name", help="Label for the upstream in the ledger.")
    ] = "upstream",
    record_only: Annotated[
        bool,
        typer.Option(
            "--record-only",
            help=(
                "With --mcp-upstream: capture and forward every call without deciding, for "
                "calibration. Same as `clearance capture --mcp-upstream`. No certificate."
            ),
        ),
    ] = False,
) -> None:
    """Decide CLEAR, HOLD or UNCERTIFIABLE for tool calls under a certificate.

    Over a trace (--trace): one §2 verdict block per call on stdout, exit code 0 every call
    CLEAR, 1 some HOLD, 2 some UNCERTIFIABLE, 3 a rule raised or an error; the worst wins.
    In front of an MCP server (--mcp-upstream): the proxy runs until the agent disconnects, and
    holds go where hold.mode says (exit_code holds are logged; use queue_file for a human tool).
    """
    config = _load_config_or_exit(ctx)
    ledger = Ledger(ledger_path)

    if mcp_upstream is not None:
        _gate_mcp(config, ledger, mcp_upstream, upstream_name, certificate, trace, record_only)
        return
    if record_only:
        typer.echo("--record-only applies to --mcp-upstream only", err=True)
        raise typer.Exit(ExitCode.ERROR)
    if certificate is None or trace is None:
        typer.echo(
            "gate needs --certificate and --trace (a scored trace), or --mcp-upstream COMMAND "
            "to gate a live MCP server",
            err=True,
        )
        raise typer.Exit(ExitCode.ERROR)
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


def _gate_mcp(
    config: ClearanceConfig,
    ledger: Ledger,
    mcp_upstream: str,
    upstream_name: str,
    certificate: Path | None,
    trace: Path | None,
    record_only: bool,
) -> None:
    """Serve the proxy on stdio. Nothing goes to stdout here: stdout is the MCP channel."""
    if trace is not None:
        typer.echo("give either --trace or --mcp-upstream, not both", err=True)
        raise typer.Exit(ExitCode.ERROR)
    if record_only and certificate is not None:
        typer.echo(
            "--record-only decides nothing, so it takes no --certificate; drop one or the other",
            err=True,
        )
        raise typer.Exit(ExitCode.ERROR)
    if not record_only and certificate is None:
        typer.echo(
            "gating an MCP server needs --certificate (or --record-only to capture without "
            "deciding)",
            err=True,
        )
        raise typer.Exit(ExitCode.ERROR)
    try:
        from clearance.runtime.mcp_proxy import ProxyGate, run_stdio_proxy
    except ImportError as exc:
        typer.echo(
            "the MCP proxy needs the `mcp` package: install clearance with the mcp extra "
            "(uv pip install 'clearance[mcp]')",
            err=True,
        )
        raise typer.Exit(ExitCode.ERROR) from exc
    assigner = RoleAssigner(config.role_assignment)
    gate: ProxyGate | None = None
    if certificate is not None:
        try:
            gate = ProxyGate.from_config(config, Certificate.load(certificate))
        except ClearanceError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(ExitCode.ERROR) from exc
    asyncio.run(
        run_stdio_proxy(
            shlex.split(mcp_upstream),
            upstream_name=upstream_name,
            ledger=ledger,
            assigner=assigner,
            gate=gate,
        )
    )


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

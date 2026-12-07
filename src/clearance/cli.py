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
from clearance.model.calls import ArgumentRole
from clearance.model.certificate import DEFAULT_CERTS_DIR, Certificate
from clearance.project import init_project
from clearance.roles.assign import RoleAssigner
from clearance.runtime.capture import CaptureFormat, capture_file
from clearance.runtime.certify import certify_ledger, recertify_ledger, render_certify_table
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


def _fail(message: str) -> NoReturn:
    typer.echo(message, err=True)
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
                "(uv pip install 'clearance-gate[mcp]')",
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
            show_default="<certs-dir>/<id>.v1.json",
        ),
    ] = None,
    certs_dir: Annotated[
        Path, typer.Option("--certs-dir", help="Where certificates are kept.")
    ] = DEFAULT_CERTS_DIR,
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
        certified = certify_ledger(ledger, config, out=out, reason=reason, certs_dir=certs_dir)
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
            "gate needs --certificate (the file `clearance certify` writes under .clearance/certs) "
            "and --trace (a trace to decide), or --mcp-upstream COMMAND to gate a live MCP server. "
            "No certificate yet? capture, label, then `clearance certify`",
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
            "(uv pip install 'clearance-gate[mcp]')",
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
def provision(
    ctx: typer.Context,
    role: Annotated[
        list[ArgumentRole] | None,
        typer.Option("--role", help="Role(s) to answer for. Default: all six."),
    ] = None,
    alpha: Annotated[
        float | None,
        typer.Option("--alpha", help="Budget to answer for. Default: the role's configured alpha."),
    ] = None,
    delta: Annotated[
        float | None,
        typer.Option(
            "--delta",
            help=(
                "The role's own δ share. Default: the configured δ split by the configured "
                "allocation over the roles with data plus this one."
            ),
        ),
    ] = None,
    base_rate: Annotated[
        float | None,
        typer.Option(
            "--base-rate", help="Assumed base error rate, for a role with no labelled data."
        ),
    ] = None,
    auroc: Annotated[
        float | None,
        typer.Option("--auroc", help="Assumed scorer AUROC, with --base-rate."),
    ] = None,
    ledger_path: Annotated[
        Path, typer.Option("--ledger", help="Ledger whose labelled, scored calls are the data.")
    ] = DEFAULT_LEDGER_PATH,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """How many labelled runs each role needs before a certificate is possible (Phase 1.5).

    Three parts per role, always all reported: the floor (unconditional), the frontier (what the
    observed base error rate caps automation at) and the expected sample size under a named
    resampling source: the ledger's own pairs when the role has any, an assumed scorer when
    --base-rate and --auroc are given, otherwise the floor alone.
    """
    from clearance.runtime.provisioning import provision_json, provision_roles, render_provision

    config = _load_config_or_exit(ctx)
    ledger = Ledger(ledger_path) if ledger_path.exists() else None
    try:
        items, ignored = provision_roles(
            config,
            ledger=ledger,
            roles=role,
            alpha=alpha,
            delta=delta,
            base_rate=base_rate,
            auroc=auroc,
        )
    except ClearanceError as exc:
        _fail(str(exc))
    if ledger is None:
        typer.echo(f"no ledger at {ledger_path}: answering from the budgets alone", err=True)
    typer.echo(provision_json(items, ignored) if as_json else render_provision(items, ignored))


@app.command()
def report(
    ctx: typer.Context,
    ledger_path: Annotated[
        Path, typer.Option("--ledger", help="Ledger to report on.")
    ] = DEFAULT_LEDGER_PATH,
    window: Annotated[
        str,
        typer.Option("--window", help="all, or a span back from the newest record: 24h, 30d, 2w."),
    ] = "all",
    certs_dir: Annotated[
        Path, typer.Option("--certs-dir", help="Where the deciding certificates are kept.")
    ] = DEFAULT_CERTS_DIR,
    fmt: Annotated[
        str,
        typer.Option(
            "--format", help="text, markdown (a PR comment) or fragment (for RESULTS.md)."
        ),
    ] = "text",
    out: Annotated[
        Path | None, typer.Option("--out", help="Write the report here instead of stdout.")
    ] = None,
) -> None:
    """What the ledger says happened over a window: automation, review load, realized error,
    holds by rule and role, the certificates that decided. Counts only; nothing estimated."""
    from clearance.report.markdown import render_markdown, render_results_fragment, render_text
    from clearance.runtime.report_run import summarize_ledger

    _load_config_or_exit(ctx)
    renderers = {
        "text": render_text,
        "markdown": render_markdown,
        "fragment": render_results_fragment,
    }
    renderer = renderers.get(fmt)
    if renderer is None:
        _fail(f"--format must be one of {', '.join(renderers)}, got {fmt!r}")
    try:
        summary = summarize_ledger(Ledger(ledger_path), window=window, certs_dir=certs_dir)
    except ClearanceError as exc:
        _fail(str(exc))
    text = renderer(summary)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        typer.echo(f"wrote {out}", err=True)
    else:
        typer.echo(text)
    for problem in summary.problems:
        typer.echo(f"PROBLEM: {problem}", err=True)


@app.command()
def replay(
    ctx: typer.Context,
    ledger_path: Annotated[
        Path, typer.Option("--ledger", help="Ledger whose verdicts to re-derive.")
    ] = DEFAULT_LEDGER_PATH,
    certs_dir: Annotated[
        Path, typer.Option("--certs-dir", help="Where the deciding certificates are kept.")
    ] = DEFAULT_CERTS_DIR,
) -> None:
    """Re-derive every recorded verdict from its call and certificate; fail on the first that
    differs (Hard Rule 7). Exit 0 when every verdict reproduces, 3 otherwise."""
    from clearance.ledger.replay import replay_ledger

    _load_config_or_exit(ctx)
    try:
        summary = replay_ledger(Ledger(ledger_path), certs_dir=certs_dir)
    except ClearanceError as exc:
        _fail(str(exc))
    typer.echo(summary.describe())


@app.command()
def recertify(
    ctx: typer.Context,
    reason: Annotated[
        str | None,
        typer.Option(
            "--reason",
            help="Why the certificate is being recalibrated. Required and recorded in the ledger.",
        ),
    ] = None,
    ledger_path: Annotated[
        Path, typer.Option("--ledger", help="Ledger holding the scored, labelled calls.")
    ] = DEFAULT_LEDGER_PATH,
    certificate: Annotated[
        Path | None,
        typer.Option(
            "--certificate",
            help="The certificate to supersede. Default: the latest one the ledger recorded.",
        ),
    ] = None,
    certs_dir: Annotated[
        Path, typer.Option("--certs-dir", help="Where certificates are kept.")
    ] = DEFAULT_CERTS_DIR,
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            help="Where to write the new version.",
            show_default="<certs-dir>/<id>.v<n+1>.json",
        ),
    ] = None,
) -> None:
    """Recalibrate over the ledger as it stands: same certificate id, next version, and a
    CERTIFICATE record saying what it supersedes and why. The previous file is left as it was."""
    if reason is None or not reason.strip():
        _fail(
            "recertify needs --reason: a certificate is never recalibrated silently (Hard Rule 8). "
            "Say what changed: new labels, a shift the monitor flagged, a configuration change"
        )
    config = _load_config_or_exit(ctx)
    ledger = Ledger(ledger_path)
    previous: Certificate | None = None
    if certificate is not None:
        try:
            previous = Certificate.load(certificate)
        except ClearanceError as exc:
            _fail(str(exc))
    try:
        certified = recertify_ledger(
            ledger, config, reason=reason, out=out, previous=previous, certs_dir=certs_dir
        )
    except ClearanceError as exc:
        _fail(str(exc))
    typer.echo(render_certify_table(certified))
    if not certified.any_certified:
        typer.echo("no role certified: nothing would CLEAR under this certificate", err=True)
        raise typer.Exit(ExitCode.UNCERTIFIABLE)

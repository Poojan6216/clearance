"""The ``clearance`` command line.

Subcommands (BUILD_SPEC §6): init, capture, label, certify, gate, provision, report, replay,
recertify. Exit codes (Phase 2.6): 0 CLEAR, 1 HOLD, 2 UNCERTIFIABLE, 3 error. Logs are JSON
lines on stderr; the verdict block goes to stdout.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from clearance import __version__
from clearance.config import ClearanceConfig, ConfigError, ConfigNotFoundError, load_config
from clearance.exit_codes import ExitCode
from clearance.logs import configure_logging, get_logger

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
def init() -> None:
    """Detect the project shape and write a commented clearance.yaml."""
    _not_yet("init", "0.6")


@app.command()
def capture(ctx: typer.Context) -> None:
    """Ingest tool calls (JSONL, OpenTelemetry export, or MCP proxy record-only) into the ledger."""
    _load_config_or_exit(ctx)
    _not_yet("capture", "0.5")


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
def gate(ctx: typer.Context) -> None:
    """Decide CLEAR, HOLD or UNCERTIFIABLE for tool calls under a certificate."""
    _load_config_or_exit(ctx)
    _not_yet("gate", "2.6")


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

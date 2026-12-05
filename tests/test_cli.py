"""Phase 0.2: the CLI skeleton has all nine subcommands and surfaces config errors."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from clearance import __version__
from clearance.cli import SUBCOMMANDS, app
from clearance.exit_codes import ExitCode

runner = CliRunner()

IMPLEMENTED: frozenset[str] = frozenset({"init", "capture", "label", "certify", "gate"})
GATE_ARGS = ["gate", "--certificate", "cert.json", "--trace", "scored.jsonl"]
STUBS: tuple[str, ...] = tuple(c for c in SUBCOMMANDS if c not in IMPLEMENTED)


@pytest.fixture(scope="module")
def example_config(repo_root: Path) -> Path:
    return repo_root / "clearance.yaml.example"


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_help_lists_all_nine_subcommands() -> None:
    assert len(SUBCOMMANDS) == 9
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for name in SUBCOMMANDS:
        assert name in result.output


def test_registered_commands_match_the_spec() -> None:
    registered = {
        info.name or (info.callback.__name__ if info.callback else None)
        for info in app.registered_commands
    }
    assert registered == set(SUBCOMMANDS)


@pytest.mark.parametrize("command", STUBS)
def test_stub_exits_with_error_code_and_names_its_phase(command: str, example_config: Path) -> None:
    result = runner.invoke(app, ["--config", str(example_config), command])
    assert result.exit_code == ExitCode.ERROR
    assert "not implemented yet" in result.output
    assert "Phase" in result.output


def test_config_error_surfaces_through_cli(tmp_path: Path) -> None:
    bad = tmp_path / "clearance.yaml"
    bad.write_text("version: 1\ndelta: 0\n")
    # config is loaded before the certificate or trace is opened, so the paths need not exist
    result = runner.invoke(app, ["--config", str(bad), *GATE_ARGS])
    assert result.exit_code == ExitCode.ERROR
    assert "delta" in result.output
    assert "line 2" in result.output
    assert "roles" in result.output  # the missing section is reported in the same pass


def test_missing_config_points_at_init(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    result = runner.invoke(app, GATE_ARGS)
    assert result.exit_code == ExitCode.ERROR
    assert "clearance init" in result.output

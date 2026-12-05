"""Phase 0.6: clearance init detects the project, writes a valid config, never clobbers."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from clearance.cli import app
from clearance.config import dump_config, load_config, load_config_text
from clearance.project import (
    GitignoreAction,
    ProjectShape,
    detect_project,
    init_project,
    render_config,
)

runner = CliRunner()
FIXED = datetime(2026, 12, 4, 12, 0, 0, tzinfo=UTC)


def _clock() -> datetime:
    return FIXED


def _mcp_project(root: Path) -> None:
    (root / ".mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "clinic-tools": {"command": "uv", "args": ["run", "clinic_mcp.py"]},
                    "crm": {"command": "npx", "args": ["-y", "crm-mcp"]},
                }
            }
        )
    )


def _langgraph_project(root: Path) -> None:
    (root / "langgraph.json").write_text(json.dumps({"graphs": {"agent": "./agent.py:graph"}}))
    (root / "pyproject.toml").write_text(
        '[project]\nname = "x"\ndependencies = ["langgraph>=0.2"]\n'
    )


def _jsonl_project(root: Path) -> None:
    (root / "traces.jsonl").write_text(
        '{"tool": "send_message", "arguments": {"to": "a@example.test"}, "context": "hi"}\n'
    )
    (root / "notes.jsonl").write_text('{"not": "a trace"}\n')  # must be ignored


SHAPES = {
    ProjectShape.MCP: _mcp_project,
    ProjectShape.LANGGRAPH: _langgraph_project,
    ProjectShape.JSONL: _jsonl_project,
}


@pytest.mark.parametrize("shape", list(SHAPES), ids=lambda s: s.value)
def test_init_round_trip_per_project_shape(shape: ProjectShape, tmp_path: Path) -> None:
    SHAPES[shape](tmp_path)
    result = init_project(tmp_path, clock=_clock)

    assert result.detection.primary is shape
    assert result.config_written
    assert result.backup_path is None
    assert result.gitignore_action is GitignoreAction.CREATED
    assert (tmp_path / ".clearance" / "certs").is_dir()

    # The written config is valid, and survives load -> dump -> load.
    cfg = load_config(result.config_path)
    assert cfg == load_config_text(dump_config(cfg))

    # The header names what was found and what to do next.
    header = result.config_path.read_text().split("version: 1", 1)[0]
    assert "Detected:" in header
    assert "2026-12-04" in header
    if shape is ProjectShape.MCP:
        assert "clinic-tools" in header
        assert (
            "clearance capture --mcp-upstream 'uv run clinic_mcp.py' --upstream-name clinic-tools"
            in header
        )
    if shape is ProjectShape.LANGGRAPH:
        assert "langgraph.json" in header
        assert "pyproject.toml depends on langgraph" in header
    if shape is ProjectShape.JSONL:
        assert "traces.jsonl" in header
        assert "notes.jsonl" not in header
        assert "clearance capture traces.jsonl" in header

    # Running again detects the same shape and does not touch an identical config.
    again = init_project(tmp_path, clock=_clock)
    assert again.detection.primary is shape
    assert not again.config_written
    assert again.backup_path is None
    assert again.gitignore_action is GitignoreAction.UNCHANGED


def test_mixed_project_reports_every_finding(tmp_path: Path) -> None:
    _mcp_project(tmp_path)
    _jsonl_project(tmp_path)
    detection = detect_project(tmp_path)
    assert detection.shapes == (ProjectShape.MCP, ProjectShape.JSONL)
    assert len(detection.findings) == 2


def test_unknown_project_still_writes_a_generic_config(tmp_path: Path) -> None:
    result = init_project(tmp_path, clock=_clock)
    assert result.detection.primary is None
    header = result.config_path.read_text().split("version: 1", 1)[0]
    assert "nothing recognisable" in header
    assert "clearance capture <file>.jsonl" in header
    load_config(result.config_path)


def test_existing_config_is_backed_up_byte_for_byte(tmp_path: Path) -> None:
    original = (
        b"# my config, CRLF and all\r\nversion: 1\r\ndelta: 0.5  # odd but mine\r\n\xc3\xa9\r\n"
    )
    (tmp_path / "clearance.yaml").write_bytes(original)
    result = init_project(tmp_path, clock=_clock)

    assert result.config_written
    assert result.backup_path is not None
    assert result.backup_path.name == "clearance.yaml.bak.20261204T120000Z"
    assert result.backup_path.read_bytes() == original
    assert result.config_path.read_bytes() != original
    load_config(result.config_path)

    # A second rewrite within the same second gets a distinct backup name.
    (tmp_path / "clearance.yaml").write_bytes(b"version: 1\n")
    second = init_project(tmp_path, clock=_clock)
    assert second.backup_path is not None
    assert second.backup_path.name == "clearance.yaml.bak.20261204T120000Z.1"
    assert second.backup_path.read_bytes() == b"version: 1\n"
    assert result.backup_path.read_bytes() == original, "earlier backups are never touched"


def test_gitignore_is_created_appended_or_left_alone(tmp_path: Path) -> None:
    created = init_project(tmp_path, clock=_clock)
    assert created.gitignore_action is GitignoreAction.CREATED
    assert ".clearance/" in (tmp_path / ".gitignore").read_text()

    (tmp_path / ".gitignore").write_text("*.pyc\n.venv")  # no trailing newline on purpose
    appended = init_project(tmp_path, clock=_clock)
    assert appended.gitignore_action is GitignoreAction.APPENDED
    text = (tmp_path / ".gitignore").read_text()
    assert text.startswith("*.pyc\n.venv\n")
    assert text.rstrip().endswith(".clearance/")

    unchanged = init_project(tmp_path, clock=_clock)
    assert unchanged.gitignore_action is GitignoreAction.UNCHANGED
    assert (tmp_path / ".gitignore").read_text() == text


def test_example_config_is_the_rendered_template(repo_root: Path) -> None:
    assert (repo_root / "clearance.yaml.example").read_text() == render_config(None)


def test_cli_init(tmp_path: Path) -> None:
    _jsonl_project(tmp_path)
    result = runner.invoke(app, ["init", "--dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "detected: trace file(s)" in result.output
    assert f"wrote {tmp_path / 'clearance.yaml'}" in result.output
    assert ".gitignore: created" in result.output
    assert "clearance capture traces.jsonl" in result.output
    assert "roles.*.alpha" in result.output

    (tmp_path / "clearance.yaml").write_text("version: 1\n")
    again = runner.invoke(app, ["init", "--dir", str(tmp_path)])
    assert again.exit_code == 0, again.output
    assert "backed up the previous config to" in again.output

    missing = runner.invoke(app, ["init", "--dir", str(tmp_path / "nope")])
    assert missing.exit_code == 3
    assert "not a directory" in missing.output

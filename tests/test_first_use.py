"""Phase 8.4: the eight most likely first-use mistakes each get a message that names the file,
the field or argument at fault, and the command that fixes it, with exit 3 and no traceback.

1. no ``clearance.yaml``; 2. a misspelt field in it; 3. ``gate`` with no certificate; 4. ``gate``
with a certificate path that does not exist; 5. ``certify`` before anything was captured;
6. ``certify`` before anything was labelled; 7. a label for a call that was never captured;
8. ``report`` before anything was gated (and on an empty ledger).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from clearance.cli import app
from clearance.exit_codes import ExitCode
from tests.test_first_use_path import TRACE, without_model_channels

runner = CliRunner()


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fresh directory after ``clearance init``, made model-free, as a first user has it."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    result = runner.invoke(app, ["init", "--dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    config = tmp_path / "clearance.yaml"
    config.write_text(without_model_channels(config.read_text()), encoding="utf-8")
    return tmp_path


def covered(project: Path) -> str:
    """The fixture trace's first four calls: the tools a model-free config can score."""
    path = project / "covered.jsonl"
    path.write_text("".join(TRACE.read_text(encoding="utf-8").splitlines(True)[:4]))
    return str(path)


def run(*args: str) -> tuple[int, str]:
    result = runner.invoke(app, list(args))
    return result.exit_code, result.output


def assert_clean_error(code: int, output: str, *needles: str) -> None:
    assert code == ExitCode.ERROR, output
    assert "Traceback" not in output
    for needle in needles:
        assert needle in output, f"{needle!r} missing from:\n{output}"


def test_1_no_configuration_names_init(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    code, output = run("certify")
    assert_clean_error(code, output, "clearance.yaml", "clearance init", "--config")


def test_2_misspelt_field_names_file_line_field_and_init(project: Path) -> None:
    config = project / "clearance.yaml"
    config.write_text(config.read_text().replace("\nroles:", "\nrolez:", 1), encoding="utf-8")
    code, output = run("certify")
    assert_clean_error(code, output, "clearance.yaml", "rolez", "unknown field", "clearance init")
    assert "line " in output


def test_3_gate_without_a_certificate_explains_certify(project: Path) -> None:
    del project
    code, output = run("gate", "--trace", str(TRACE))
    assert_clean_error(code, output, "--certificate", "clearance certify", ".clearance/certs")


def test_4_gate_with_a_missing_certificate_names_the_path_and_certify(project: Path) -> None:
    missing = project / ".clearance" / "certs" / "nope.v1.json"
    code, output = run("gate", "--certificate", str(missing), "--trace", str(TRACE))
    assert_clean_error(code, output, str(missing), "clearance certify")
    assert not (project / ".clearance" / "ledger.jsonl").exists()


def test_5_certify_before_capture_names_capture(project: Path) -> None:
    code, output = run("certify")
    assert_clean_error(code, output, "ledger.jsonl", "no captured calls", "clearance capture")


def test_6_certify_before_label_names_label(project: Path) -> None:
    code, output = run("capture", covered(project))
    assert code == 0, output
    code, output = run("certify")
    assert_clean_error(code, output, "ledger.jsonl", "no labels", "clearance label")
    assert "4 captured call(s)" in output


def test_7_label_for_an_uncaptured_call_names_file_line_id_and_capture(project: Path) -> None:
    code, output = run("capture", covered(project))
    assert code == 0, output
    labels = project / "labels.jsonl"
    labels.write_text(
        json.dumps(
            {"call_id": "01JE7A0000000000000000PA01", "argument": "member_id", "correct": True}
        )
        + "\n"
        + json.dumps({"call_id": "01JENEVERCAPTURED000000001", "argument": "to", "correct": True})
        + "\n",
        encoding="utf-8",
    )
    ledger = project / ".clearance" / "ledger.jsonl"
    before = ledger.read_bytes()
    code, output = run("label", str(labels))
    assert_clean_error(
        code, output, "labels.jsonl:2", "01JENEVERCAPTURED000000001", "clearance capture"
    )
    assert ledger.read_bytes() == before, "a label file with one bad line writes nothing"


def test_8_report_before_gate_names_gate_and_an_empty_ledger_names_capture(
    project: Path,
) -> None:
    code, output = run("report")
    assert_clean_error(code, output, "ledger.jsonl", "clearance capture", "clearance gate")
    code, output = run("capture", covered(project))
    assert code == 0, output
    result = runner.invoke(app, ["report"])
    assert result.exit_code == 0, result.output
    assert "no verdicts in this window" in result.output
    assert "clearance gate" in result.output


def test_the_messages_never_print_a_stack_trace_for_a_missing_trace(project: Path) -> None:
    del project
    code, output = run("capture", "nope.jsonl")
    assert_clean_error(code, output, "nope.jsonl", "no such file", "JSONL trace")

"""Phase 2.6: `clearance gate` prints the verdict block, records the verdict, and exits 0/1/2/3."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from clearance.cli import app
from clearance.exit_codes import ExitCode
from clearance.gate.engine import decide
from clearance.ledger.log import Ledger, RecordKind
from clearance.model.certificate import Certificate
from clearance.report.human import render_verdict
from clearance.runtime.gate_run import REFUSED, ScoredTraceError, read_scored_jsonl
from tests.fixtures import make_gate_fixtures as fx
from tests.fixtures.configs import base_config

runner = CliRunner()
CONFIG = str(fx.CONFIG_PATH)


def cert(name: str) -> str:
    return str(fx.CERTS_DIR / f"{name}.json")


def trace(name: str) -> str:
    return str(fx.TRACES_DIR / f"{name}.jsonl")


def run(*args: str, config: str = CONFIG) -> tuple[int, str, str]:
    result = runner.invoke(app, ["--config", config, *args])
    return result.exit_code, result.stdout, result.stderr


def test_scored_traces_are_committed_and_current() -> None:
    for name in fx.SCORED_TRACES:
        path = fx.TRACES_DIR / f"{name}.jsonl"
        assert path.exists()
        assert path.read_text(encoding="utf-8") == fx.trace_texts()[name]
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            assert set(record) == {
                "call_id",
                "tool_name",
                "tool_schema_hash",
                "context_hash",
                "arguments",
            }
            for argument in record["arguments"]:
                assert "value" not in argument
                assert argument["score"] is not None


@pytest.mark.parametrize(
    ("certificate", "scored", "expected"),
    [
        ("demo1", "demo1-scored", ExitCode.CLEAR),
        ("support", "demo2-scored", ExitCode.HOLD),
        ("demo3", "demo3-scored", ExitCode.UNCERTIFIABLE),
        ("expired", "demo1-scored", ExitCode.HOLD),
        ("tampered", "demo1-scored", ExitCode.ERROR),
        ("small", "demo1-scored", ExitCode.ERROR),
    ],
    ids=["clear", "hold", "uncertifiable", "expired", "tampered", "unknown_role"],
)
def test_exit_code_per_verdict(
    tmp_path: Path, certificate: str, scored: str, expected: ExitCode
) -> None:
    code, out, err = run(
        "gate",
        "--certificate",
        cert(certificate),
        "--trace",
        trace(scored),
        "--ledger",
        str(tmp_path / "ledger.jsonl"),
    )
    assert code == expected, (out, err)


def test_demo_blocks_match_the_renderer_byte_for_byte(tmp_path: Path) -> None:
    config = base_config()
    for certificate, scored in (
        ("demo1", "demo1-scored"),
        ("support", "demo2-scored"),
        ("demo3", "demo3-scored"),
    ):
        code, out, _ = run(
            "gate",
            "--certificate",
            cert(certificate),
            "--trace",
            trace(scored),
            "--ledger",
            str(tmp_path / f"{scored}.jsonl"),
        )
        (call,) = read_scored_jsonl(Path(trace(scored)))
        loaded = Certificate.load(Path(cert(certificate)))
        decision = decide(call, loaded, config)
        expected = render_verdict(decision, loaded, tool_name=call.tool_name)
        assert out == expected + "\n"
        assert code == {"clear": 0, "hold": 1, "uncertifiable": 2}[decision.verdict.value]


def test_the_three_section_2_demos_have_the_section_2_shape(tmp_path: Path) -> None:
    _, clear, _ = run(
        "gate",
        "--certificate",
        cert("demo1"),
        "--trace",
        trace("demo1-scored"),
        "--ledger",
        str(tmp_path / "a"),
    )
    assert clear.splitlines()[0] == f"action: {'submit_prior_auth':<28}verdict=CLEAR"
    assert clear.rstrip().endswith("CLEAR. Executing without review.")
    _, hold, _ = run(
        "gate",
        "--certificate",
        cert("support"),
        "--trace",
        trace("demo2-scored"),
        "--ledger",
        str(tmp_path / "b"),
    )
    assert hold.splitlines()[0] == f"action: {'send_message':<28}verdict=HOLD"
    assert (
        "n/a" not in hold
    )  # the support agent's certificate has exactly the three roles on the call
    assert "HOLD  ← grounding=0.31" in hold
    assert 'HOLD for human. Reason: target.grounding=0.31 on argument "to"' in hold
    _, unc, _ = run(
        "gate",
        "--certificate",
        cert("demo3"),
        "--trace",
        trace("demo3-scored"),
        "--ledger",
        str(tmp_path / "c"),
    )
    assert "verdict=UNCERTIFIABLE" in unc.splitlines()[0]
    assert "credential  0.98    (none)      0.005         23      UNCERTIFIABLE" in unc
    assert "HOLD for human (uncertifiable). To make this decidable:" in unc
    assert "clearance provision --role credential --alpha 0.005 --delta 0.05" in unc
    assert "1173 more needed" in unc


def test_mixed_trace_prints_every_block_and_exits_with_the_worst(tmp_path: Path) -> None:
    ledger_path = tmp_path / "ledger.jsonl"
    code, out, err = run(
        "gate",
        "--certificate",
        cert("demo3"),
        "--trace",
        trace("mixed-scored"),
        "--ledger",
        str(ledger_path),
    )
    assert code == ExitCode.UNCERTIFIABLE
    headers = [line for line in out.splitlines() if line.startswith("action: ")]
    assert [h.split("verdict=")[1] for h in headers] == ["UNCERTIFIABLE", "HOLD", "CLEAR"]
    assert "gated 3 call(s): clear=1, hold=1, uncertifiable=1" in err
    records = list(Ledger(ledger_path))
    assert [r.kind for r in records] == [RecordKind.VERDICT] * 3
    assert [r.verdict for r in records] == ["uncertifiable", "hold", "clear"]
    assert [r.rule_id for r in records] == [
        "role_uncertifiable",
        "role_below_threshold",
        "all_clear",
    ]
    assert {r.certificate_id for r in records} == {"01JEDEMO3NEWPAYER000000001"}
    assert all(r.meta["certificate_hash"] == fx.demo3().content_hash for r in records)
    assert records[2].meta["action_level_bound"] == pytest.approx(0.010 + 0.020)
    assert records[0].meta["action_level_bound"] is None
    assert [r.meta["exit_code"] for r in records] == [2, 1, 0]
    for record in records:
        assert record.call is not None
        line = record.to_line()
        assert "MBR-" not in line
        assert "ext-4471" not in line


def test_refusals_are_recorded_and_exit_three(tmp_path: Path) -> None:
    ledger_path = tmp_path / "ledger.jsonl"
    code, out, err = run(
        "gate",
        "--certificate",
        cert("small"),
        "--trace",
        trace("demo1-scored"),
        "--ledger",
        str(ledger_path),
    )
    assert code == ExitCode.ERROR
    assert "verdict=REFUSED (unknown_role)" in out
    assert "No verdict." in out
    (record,) = list(Ledger(ledger_path))
    assert record.verdict == REFUSED
    assert record.rule_id == "unknown_role"
    assert record.meta["exit_code"] == 3
    # a tampered certificate is refused at load, before any call is read
    code, out, err = run(
        "gate",
        "--certificate",
        cert("tampered"),
        "--trace",
        trace("demo1-scored"),
        "--ledger",
        str(tmp_path / "t"),
    )
    assert code == ExitCode.ERROR
    assert "does not match the content" in err
    assert not (tmp_path / "t").exists()


def test_config_drift_is_refused_naming_the_field(tmp_path: Path) -> None:
    drifted = tmp_path / "clearance.yaml"
    drifted.write_text(
        fx.CONFIG_PATH.read_text(encoding="utf-8").replace("combine: min", "combine: mean")
    )
    code, out, _ = run(
        "gate",
        "--certificate",
        cert("demo1"),
        "--trace",
        trace("demo1-scored"),
        "--ledger",
        str(tmp_path / "l"),
        config=str(drifted),
    )
    assert code == ExitCode.ERROR
    assert "verdict=REFUSED (config_drift)" in out
    assert "channel_config_hash" in out
    assert "role_assignment_hash" not in out


def test_trace_errors_name_the_line(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    good_line = (fx.TRACES_DIR / "demo1-scored.jsonl").read_text(encoding="utf-8").strip()
    bad.write_text(good_line + "\n{not json\n")
    code, _, err = run(
        "gate", "--certificate", cert("demo1"), "--trace", str(bad), "--ledger", str(tmp_path / "l")
    )
    assert code == ExitCode.ERROR
    assert "bad.jsonl:2: not valid JSON" in err
    unscored = tmp_path / "unscored.jsonl"
    record = json.loads(good_line)
    record["arguments"][0]["score"] = None
    unscored.write_text(json.dumps(record) + "\n")
    with pytest.raises(ScoredTraceError, match="unscored argument"):
        read_scored_jsonl(unscored)
    with pytest.raises(ScoredTraceError, match="no such file"):
        read_scored_jsonl(tmp_path / "missing.jsonl")
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n\n")
    with pytest.raises(ScoredTraceError, match="no calls found"):
        read_scored_jsonl(empty)
    code, _, err = run(
        "gate",
        "--certificate",
        cert("demo1"),
        "--trace",
        str(tmp_path / "missing.jsonl"),
        "--ledger",
        str(tmp_path / "l"),
    )
    assert code == ExitCode.ERROR
    assert "no such file" in err


def test_stdin_trace(tmp_path: Path) -> None:
    text = (fx.TRACES_DIR / "demo1-scored.jsonl").read_text(encoding="utf-8")
    result = runner.invoke(
        app,
        [
            "--config",
            CONFIG,
            "gate",
            "--certificate",
            cert("demo1"),
            "--trace",
            "-",
            "--ledger",
            str(tmp_path / "l"),
        ],
        input=text,
    )
    assert result.exit_code == ExitCode.CLEAR
    assert result.stdout.startswith("action: submit_prior_auth")
    (record,) = list(Ledger(tmp_path / "l"))
    assert record.meta["source"] == "<stdin>"


def test_gate_requires_certificate_and_trace() -> None:
    code, _, err = run("gate")
    assert code != 0
    assert "--certificate" in err or "Missing option" in err

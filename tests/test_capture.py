"""Phase 0.5: capture from the three input shapes writes a chained, value-free ledger."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from clearance.adapters.jsonl import TraceFormatError, parse_call, read_jsonl_calls
from clearance.adapters.otel import NoToolCallsError, OTelFormatError, read_otel_calls
from clearance.cli import app
from clearance.config import load_config
from clearance.exit_codes import ExitCode
from clearance.hashing import sha256_hex
from clearance.ledger.log import Ledger, RecordKind
from clearance.model.calls import ArgumentRole, hash_value
from clearance.roles.assign import RoleAssigner
from clearance.runtime.capture import (
    CaptureError,
    CaptureFormat,
    capture_calls,
    capture_file,
    detect_format,
    read_calls,
)

TRACES = Path(__file__).parent / "fixtures" / "traces"
JSONL = TRACES / "priorauth-calls.jsonl"
OTEL = TRACES / "otel-genai-spans.json"
OTEL_EMPTY = TRACES / "otel-no-tool-calls.json"


@pytest.fixture
def assigner(repo_root: Path) -> RoleAssigner:
    return RoleAssigner(load_config(repo_root / "clearance.yaml.example").role_assignment)


# --- universal JSONL ---------------------------------------------------------------


def test_jsonl_fixture_parses() -> None:
    calls = list(read_jsonl_calls(JSONL))
    assert [c.tool_name for c in calls] == [
        "submit_prior_auth",
        "submit_prior_auth",
        "send_message",
        "send_message",
        "issue_refund",
        "run_sql",
    ]
    assert calls[0].call_id == "01JE7A0000000000000000PA01"
    assert calls[0].tool_schema is not None
    assert calls[1].tool_schema is None
    assert calls[4].context == (
        "User: refund the duplicate copay on acct-5519, order ord-99120, 42.50.\n"
        "System: dry-run first."
    )
    assert len(calls[5].call_id) == 26, "a ULID is generated when call_id is absent"
    assert calls[3].arguments["to"] == "ext-4471@attacker.example"


@pytest.mark.parametrize(
    ("line", "problem"),
    [
        ('{"tool": "t", "arguments": {}, "extra": 1}', "unknown key(s) extra"),
        ("[1, 2]", "must be a JSON object"),
        ('{"arguments": {}}', '"tool" must be a non-empty string'),
        ('{"tool": "t", "arguments": []}', '"arguments" must be a JSON object'),
        ('{"tool": "t", "arguments": {}, "context": 5}', '"context" must be a string'),
        ('{"tool": "t", "arguments": {}, "call_id": ""}', '"call_id" must be a non-empty string'),
        (
            '{"tool": "t", "arguments": {}, "tool_schema": "x"}',
            '"tool_schema" must be a JSON object',
        ),
    ],
)
def test_jsonl_shape_errors_name_the_problem(line: str, problem: str) -> None:
    with pytest.raises(TraceFormatError) as excinfo:
        parse_call(json.loads(line), where="trace.jsonl:7")
    assert problem in str(excinfo.value)
    assert "trace.jsonl:7" in str(excinfo.value)


def test_jsonl_bad_json_names_the_line(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text('{"tool": "t", "arguments": {}}\n{not json\n')
    with pytest.raises(TraceFormatError, match=r"bad\.jsonl:2.*not valid JSON"):
        list(read_jsonl_calls(path))


# --- OpenTelemetry -----------------------------------------------------------------


def test_otel_fixture_yields_calls_from_both_conventions() -> None:
    calls = read_otel_calls(OTEL)
    by_id = {c.call_id: c for c in calls}
    assert set(by_id) == {"toolu_01PA", "toolu_01PA_exec", "5555666677778888"}

    choice = by_id["toolu_01PA"]
    assert choice.tool_name == "submit_prior_auth"
    assert choice.arguments["cpt_code"] == "72148"
    assert choice.arguments["units"] == 1
    assert "MBR-2231-884" in choice.context  # from gen_ai.input.messages and the user event

    executed = by_id["toolu_01PA_exec"]
    assert executed.arguments == choice.arguments
    assert executed.context == choice.context

    no_id = by_id["5555666677778888"]
    assert no_id.tool_name == "send_message"
    assert no_id.arguments["to"] == "scheduling@clinic.example"
    assert (
        no_id.context == "User: tell scheduling@clinic.example the auth went in, thread thr-4471."
    )
    # the tool result attribute is never part of a ToolCall
    assert all("PA-88123" not in str(c.arguments) and "PA-88123" not in c.context for c in calls)


def test_otel_export_without_tool_calls_fails_loudly_naming_the_search() -> None:
    with pytest.raises(NoToolCallsError) as excinfo:
        read_otel_calls(OTEL_EMPTY)
    message = str(excinfo.value)
    assert "no tool calls found" in message
    assert "gen_ai.operation.name='execute_tool'" in message
    assert "gen_ai.tool.call.arguments" in message
    assert "'gen_ai.choice'" in message
    assert "1 span(s) parsed" in message


def test_otel_execute_tool_span_without_arguments_fails(tmp_path: Path) -> None:
    doc = {
        "resourceSpans": [
            {
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "traceId": "t",
                                "spanId": "s1",
                                "name": "execute_tool send_message",
                                "startTimeUnixNano": "1",
                                "attributes": [
                                    {
                                        "key": "gen_ai.operation.name",
                                        "value": {"stringValue": "execute_tool"},
                                    },
                                    {
                                        "key": "gen_ai.tool.name",
                                        "value": {"stringValue": "send_message"},
                                    },
                                ],
                            }
                        ]
                    }
                ]
            }
        ]
    }
    path = tmp_path / "no-args.json"
    path.write_text(json.dumps(doc))
    with pytest.raises(OTelFormatError, match=r"without gen_ai\.tool\.call\.arguments.*opt-in"):
        read_otel_calls(path)


def test_otel_flat_console_exporter_shape(tmp_path: Path) -> None:
    spans = [
        {
            "name": "chat",
            "context": {"trace_id": "0xabc", "span_id": "0x1"},
            "parent_id": None,
            "start_time": "2026-12-04T10:00:00.000000Z",
            "attributes": {
                "gen_ai.operation.name": "chat",
                "gen_ai.prompt": "User: refund order ord-1.",
            },
            "events": [],
        },
        {
            "name": "execute_tool issue_refund",
            "context": {"trace_id": "0xabc", "span_id": "0x2"},
            "parent_id": "0x1",
            "start_time": "2026-12-04T10:00:01.000000Z",
            "attributes": {
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "issue_refund",
                "gen_ai.tool.call.arguments": {"order_id": "ord-1", "amount": 5},
            },
            "events": [],
        },
    ]
    path = tmp_path / "flat.jsonl"
    path.write_text("\n".join(json.dumps(s) for s in spans) + "\n")
    (call,) = read_otel_calls(path)
    assert call.call_id == "0x2"
    assert call.arguments == {"order_id": "ord-1", "amount": 5}
    assert call.context == "User: refund order ord-1."


# --- detection and capture ---------------------------------------------------------


def test_detect_format() -> None:
    assert detect_format(JSONL) is CaptureFormat.JSONL
    assert detect_format(OTEL) is CaptureFormat.OTEL
    assert detect_format(OTEL_EMPTY) is CaptureFormat.OTEL


def test_detect_format_rejects_unknown(tmp_path: Path) -> None:
    path = tmp_path / "mystery.json"
    path.write_text('{"hello": "world"}')
    with pytest.raises(CaptureError, match="cannot tell the format"):
        detect_format(path)
    missing = tmp_path / "missing.jsonl"
    with pytest.raises(CaptureError, match="no such file"):
        read_calls(missing)


@pytest.mark.parametrize("fixture", [JSONL, OTEL], ids=["jsonl", "otel"])
def test_capture_round_trip_is_chained_and_value_free(
    fixture: Path, tmp_path: Path, assigner: RoleAssigner
) -> None:
    adapter, originals = read_calls(fixture)
    ledger = Ledger(tmp_path / "ledger.jsonl")
    # Capture the very objects we read, so a generated call_id compares equal to itself.
    summary = capture_calls(
        originals, ledger=ledger, assigner=assigner, source=fixture.name, adapter=adapter
    )

    assert summary.adapter == adapter
    assert summary.calls == len(originals)
    assert summary.ledger_records == len(originals)
    assert summary.source == fixture.name
    records = list(ledger)
    assert len(records) == len(originals)

    text = ledger.path.read_text()
    for original, record in zip(originals, records, strict=True):
        assert record.kind is RecordKind.CAPTURE
        assert record.call is not None
        assert record.call.call_id == original.call_id
        assert record.call.tool_name == original.tool_name
        assert record.call.context_hash == sha256_hex(original.context)
        assert not record.call.is_scored
        assert dict(record.meta) == {"source": fixture.name, "adapter": adapter}
        for name, value in original.arguments.items():
            scored = record.call.argument(name)
            assert scored.argument.value_hash == hash_value(value)
            assert scored.channel_scores == {}
            assert scored.score is None
            if isinstance(value, str) and len(value) > 3:
                assert value not in text, f"value of {name} leaked into the ledger"
        if original.context:
            assert original.context.splitlines()[0] not in text


def test_capture_assigns_roles_from_schema_and_patterns(
    tmp_path: Path, assigner: RoleAssigner
) -> None:
    ledger = Ledger(tmp_path / "ledger.jsonl")
    summary = capture_file(JSONL, ledger=ledger, assigner=assigner)
    first = next(iter(ledger)).call
    assert first is not None
    roles = {a.name: a.role for a in first.arguments}
    assert roles["member_id"] is ArgumentRole.TARGET
    assert roles["npi"] is ArgumentRole.CREDENTIAL
    assert roles["payer_portal_token"] is ArgumentRole.CREDENTIAL
    assert roles["cpt_code"] is ArgumentRole.SELECTOR
    assert roles["clinical_note"] is ArgumentRole.CONTENT
    assert first.argument("units").argument.schema_type == "integer"
    assert ("submit_prior_auth", "clinical_note") in summary.defaulted
    assert ("send_message", "body") in summary.defaulted
    _, originals = read_calls(JSONL)
    assert summary.arguments == sum(len(c.arguments) for c in originals)


def test_duplicate_call_ids_are_refused(tmp_path: Path, assigner: RoleAssigner) -> None:
    calls = list(read_jsonl_calls(JSONL))[:1] * 2
    ledger = Ledger(tmp_path / "ledger.jsonl")
    with pytest.raises(CaptureError, match="appears more than once"):
        capture_calls(calls, ledger=ledger, assigner=assigner, source="dup.jsonl", adapter="jsonl")


def test_capture_refuses_a_tampered_ledger(tmp_path: Path, assigner: RoleAssigner) -> None:
    ledger = Ledger(tmp_path / "ledger.jsonl")
    capture_file(JSONL, ledger=ledger, assigner=assigner)
    data = bytearray(ledger.path.read_bytes())
    data[40] ^= 0x01
    ledger.path.write_bytes(bytes(data))
    with pytest.raises(Exception, match=r"integrity failure.*record 0"):
        capture_file(OTEL, ledger=ledger, assigner=assigner)


# --- CLI -------------------------------------------------------------------------------

runner = CliRunner()


def test_cli_capture_jsonl(tmp_path: Path, repo_root: Path) -> None:
    ledger_path = tmp_path / ".clearance" / "ledger.jsonl"
    result = runner.invoke(
        app,
        [
            "--config",
            str(repo_root / "clearance.yaml.example"),
            "capture",
            str(JSONL),
            "--ledger",
            str(ledger_path),
            "--no-score",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "captured 6 calls" in result.output
    assert "via jsonl" in result.output
    assert "unscored (--no-score): these calls cannot calibrate a certificate" in result.output
    assert "fell to the default role" in result.output
    assert "submit_prior_auth.clinical_note" in result.output
    assert Ledger(ledger_path).verify().records == 6


def test_cli_capture_otel_without_tool_calls_exits_3(tmp_path: Path, repo_root: Path) -> None:
    result = runner.invoke(
        app,
        [
            "--config",
            str(repo_root / "clearance.yaml.example"),
            "capture",
            str(OTEL_EMPTY),
            "--ledger",
            str(tmp_path / "l.jsonl"),
            "--no-score",
        ],
    )
    assert result.exit_code == ExitCode.ERROR
    assert "no tool calls found" in result.output
    assert "gen_ai.operation.name" in result.output


def test_cli_capture_needs_a_source(repo_root: Path) -> None:
    result = runner.invoke(app, ["--config", str(repo_root / "clearance.yaml.example"), "capture"])
    assert result.exit_code == ExitCode.ERROR
    assert "trace file" in result.output

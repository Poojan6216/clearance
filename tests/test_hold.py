"""Phase 4.4: HOLD handling. Exit code, callback, queue file; the queue file is value-free."""

from __future__ import annotations

import json
import re
import stat
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from clearance.cli import app
from clearance.config import ClearanceConfig, ConfigError, HoldMode, load_config_text
from clearance.errors import ClearanceError
from clearance.exit_codes import ExitCode
from clearance.ledger.log import Ledger
from clearance.model.calls import ScoredArgument, ScoredCall, ToolCall
from clearance.roles.assign import RoleAssigner
from clearance.runtime.gate_run import gate_calls, read_scored_jsonl
from clearance.runtime.hold import (
    NOTICE_KEYS,
    NOTICE_VERSION,
    CallbackHolds,
    ExitCodeHolds,
    HoldConfigError,
    HoldNotice,
    QueueFileHolds,
    check_notice_payload,
    handler_for,
    read_queue,
)
from tests.fixtures import make_gate_fixtures as fx
from tests.fixtures.tool_schemas import SCHEMAS

runner = CliRunner()
SEEDED = Path(__file__).parent / "fixtures" / "secrets" / "seeded.json"
FIXED = datetime(2026, 12, 5, 9, 30, tzinfo=UTC)


def config_with(mode: str, queue_file: Path | None = None) -> ClearanceConfig:
    return load_config_text(_config_text(mode, queue_file), source="<hold-test>")


def _config_text(mode: str, queue_file: Path | None) -> str:
    text = fx.CONFIG_PATH.read_text(encoding="utf-8")
    replacement = f"mode: {mode}"
    if queue_file is not None:
        replacement += f"\n  queue_file: {queue_file}"
    assert text.count("mode: exit_code") == 1
    return text.replace("mode: exit_code", replacement)


def mixed_calls() -> list[ScoredCall]:
    return read_scored_jsonl(fx.TRACES_DIR / "mixed-scored.jsonl")


def quiet(_: str) -> None:
    pass


# -- exit code --------------------------------------------------------------------------------


def test_exit_code_mode_counts_and_writes_nothing(tmp_path: Path) -> None:
    config = config_with("exit_code")
    summary = gate_calls(
        mixed_calls(),
        fx.demo3(),
        config,
        ledger=Ledger(tmp_path / "ledger.jsonl"),
        source="mixed",
        write=quiet,
    )
    assert summary.exit_code is ExitCode.UNCERTIFIABLE
    assert [n.verdict for n in summary.held] == ["uncertifiable", "hold"]
    assert summary.hold_summary == "2 held; reported through the exit code"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ledger.jsonl", "ledger.jsonl.lock"]


# -- callback ---------------------------------------------------------------------------------


def test_callback_mode_delivers_one_notice_per_held_call_in_order(tmp_path: Path) -> None:
    config = config_with("callback")
    received: list[HoldNotice] = []
    ledger = Ledger(tmp_path / "ledger.jsonl")
    summary = gate_calls(
        mixed_calls(),
        fx.demo3(),
        config,
        ledger=ledger,
        source="mixed-scored.jsonl",
        write=quiet,
        on_hold=received.append,
    )
    assert received == list(summary.held)
    assert [n.verdict for n in received] == ["uncertifiable", "hold"]
    assert [n.rule_id for n in received] == ["role_uncertifiable", "role_below_threshold"]
    assert [n.exit_code for n in received] == [ExitCode.UNCERTIFIABLE, ExitCode.HOLD]
    uncertifiable, hold = received
    assert "uncertifiable" in uncertifiable.roles.values()
    assert "below_threshold" in hold.roles.values()
    assert all(n.reasons for n in received), "the lattice's reasons travel with the notice"
    assert all(n.certificate_id == fx.demo3().cert_id for n in received)
    assert all(n.certificate_version == fx.demo3().version for n in received)
    assert all(n.source == "mixed-scored.jsonl" for n in received)
    records = list(ledger)
    assert [n.ledger_seq for n in received] == [records[0].seq, records[1].seq]
    assert [n.ledger_hash for n in received] == [records[0].hash, records[1].hash]
    assert summary.hold_summary == "2 held; delivered to the callback"


def test_a_raising_callback_propagates_after_the_verdict_is_recorded(tmp_path: Path) -> None:
    class HostFullError(RuntimeError):
        pass

    def refuse(_: HoldNotice) -> None:
        raise HostFullError("no room")

    ledger = Ledger(tmp_path / "ledger.jsonl")
    with pytest.raises(HostFullError):
        gate_calls(
            mixed_calls(),
            fx.demo3(),
            config_with("callback"),
            ledger=ledger,
            source="mixed",
            write=quiet,
            on_hold=refuse,
        )
    (record,) = list(ledger)  # the first call's verdict was in the ledger before the host raised
    assert record.verdict == "uncertifiable"


def test_callback_mode_is_refused_from_the_cli_before_anything_is_read(tmp_path: Path) -> None:
    config_path = tmp_path / "clearance.yaml"
    config_path.write_text(_config_text("callback", None), encoding="utf-8")
    ledger_path = tmp_path / "ledger.jsonl"
    result = runner.invoke(
        app,
        [
            "--config",
            str(config_path),
            "gate",
            "--certificate",
            str(fx.CERTS_DIR / "demo3.json"),
            "--trace",
            str(fx.TRACES_DIR / "mixed-scored.jsonl"),
            "--ledger",
            str(ledger_path),
        ],
    )
    assert result.exit_code == ExitCode.ERROR
    assert "hold.mode is 'callback'" in result.stderr
    assert "`clearance gate`" in result.stderr
    assert "on_hold=" in result.stderr
    assert result.stdout == ""
    assert not ledger_path.exists()


# -- queue file -------------------------------------------------------------------------------


def test_queue_file_mode_appends_value_free_jsonl_from_the_cli(tmp_path: Path) -> None:
    queue = tmp_path / "holds" / "holds.jsonl"
    config_path = tmp_path / "clearance.yaml"
    config_path.write_text(_config_text("queue_file", queue), encoding="utf-8")
    args = [
        "--config",
        str(config_path),
        "gate",
        "--certificate",
        str(fx.CERTS_DIR / "demo3.json"),
        "--trace",
        str(fx.TRACES_DIR / "mixed-scored.jsonl"),
        "--ledger",
        str(tmp_path / "ledger.jsonl"),
    ]
    result = runner.invoke(app, args)
    assert result.exit_code == ExitCode.UNCERTIFIABLE
    assert f"holds: 2 held; appended to {queue}" in result.stderr
    lines = queue.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    for line in lines:
        payload = json.loads(line)
        assert set(payload) == NOTICE_KEYS
        assert payload["v"] == NOTICE_VERSION
        datetime.fromisoformat(payload["ts"])
    assert [json.loads(line)["verdict"] for line in lines] == ["uncertifiable", "hold"]
    assert stat.S_IMODE(queue.stat().st_mode) == 0o600

    # append-only: a second run adds to the queue, it never rewrites it
    result = runner.invoke(app, args)
    assert result.exit_code == ExitCode.UNCERTIFIABLE
    later = queue.read_text(encoding="utf-8").splitlines()
    assert later[:2] == lines
    assert len(later) == 4
    notices = read_queue(queue)
    assert [n.verdict for n in notices] == ["uncertifiable", "hold"] * 2
    assert [n.ledger_seq for n in notices] == [n.ledger_seq for n in notices]  # ints, in order
    assert notices[2].ledger_seq is not None
    assert notices[0].ledger_seq is not None
    assert notices[2].ledger_seq > notices[0].ledger_seq


def test_queue_file_lines_round_trip_and_are_deterministic_under_a_fixed_clock(
    tmp_path: Path,
) -> None:
    queue = tmp_path / "holds.jsonl"
    config = config_with("queue_file", queue)
    holds = QueueFileHolds(queue, clock=lambda: FIXED)
    ledger = Ledger(tmp_path / "ledger.jsonl", clock=lambda: FIXED)
    summary = gate_calls(
        mixed_calls(), fx.demo3(), config, ledger=ledger, source="mixed", write=quiet, holds=holds
    )
    assert holds.held == 2
    assert read_queue(queue) == list(summary.held)
    first = json.loads(queue.read_text(encoding="utf-8").splitlines()[0])
    assert first["ts"] == "2026-12-05T09:30:00.000+00:00"
    assert first["tool"] == summary.held[0].tool_name
    assert first["roles"] == dict(summary.held[0].roles)
    # the same inputs give the same bytes
    again = tmp_path / "again.jsonl"
    gate_calls(
        mixed_calls(),
        fx.demo3(),
        config_with("queue_file", again),
        ledger=Ledger(tmp_path / "ledger2.jsonl", clock=lambda: FIXED),
        source="mixed",
        write=quiet,
        holds=QueueFileHolds(again, clock=lambda: FIXED),
    )
    assert again.read_bytes() == queue.read_bytes()


def test_a_refusal_is_a_notice_too(tmp_path: Path) -> None:
    received: list[HoldNotice] = []
    summary = gate_calls(
        read_scored_jsonl(fx.TRACES_DIR / "demo1-scored.jsonl"),
        fx.small(),  # knows two roles; the demo1 call carries more
        config_with("callback"),
        ledger=Ledger(tmp_path / "ledger.jsonl"),
        source="demo1",
        write=quiet,
        on_hold=received.append,
    )
    assert summary.exit_code is ExitCode.ERROR
    (notice,) = received
    assert notice.verdict == "refused"
    assert notice.rule_id == "unknown_role"
    assert notice.exit_code is ExitCode.ERROR
    assert notice.roles == {}
    assert len(notice.reasons) == 1
    assert "absent when certificate" in notice.reasons[0]
    assert "will not guess (Hard Rule 11)" in notice.reasons[0]
    assert notice.certificate_id == fx.small().cert_id
    assert notice.ledger_seq is not None


# -- the handler factory ----------------------------------------------------------------------


def test_handler_for_serves_each_mode_and_refuses_mismatches(tmp_path: Path) -> None:
    assert isinstance(handler_for(config_with("exit_code").hold), ExitCodeHolds)
    assert isinstance(
        handler_for(config_with("callback").hold, on_hold=quiet_notice), CallbackHolds
    )
    queue = handler_for(config_with("queue_file", tmp_path / "q.jsonl").hold)
    assert isinstance(queue, QueueFileHolds)
    assert queue.path == tmp_path / "q.jsonl"
    assert queue.mode is HoldMode.QUEUE_FILE

    with pytest.raises(HoldConfigError, match="no callback"):
        handler_for(config_with("callback").hold, caller="the test")
    with pytest.raises(HoldConfigError, match="callback would never fire"):
        handler_for(config_with("exit_code").hold, on_hold=quiet_notice)
    with pytest.raises(HoldConfigError, match="the exit code"):
        handler_for(config_with("exit_code").hold, on_hold=quiet_notice)
    with pytest.raises(HoldConfigError, match="the queue file"):
        handler_for(config_with("queue_file", tmp_path / "q.jsonl").hold, on_hold=quiet_notice)
    with pytest.raises(HoldConfigError, match="serves 'exit_code'"):
        gate_calls(
            mixed_calls(),
            fx.demo3(),
            config_with("callback"),
            ledger=Ledger(tmp_path / "ledger.jsonl"),
            source="mixed",
            write=quiet,
            holds=ExitCodeHolds(),
        )
    assert not (tmp_path / "ledger.jsonl").exists()


def quiet_notice(_: HoldNotice) -> None:
    pass


def test_queue_file_needs_a_path_in_the_config() -> None:
    with pytest.raises(ConfigError, match=r"hold\.queue_file is not set"):
        config_with("queue_file")


# -- the notice shape is closed ---------------------------------------------------------------


def test_notice_shape_is_closed(tmp_path: Path) -> None:
    with pytest.raises(ClearanceError, match="outside the documented shape: value"):
        check_notice_payload({"call_id": "x", "value": "MBR-1"})
    with pytest.raises(ClearanceError, match="outside the documented shape: context, result"):
        check_notice_payload({"context": "...", "result": "..."})
    with pytest.raises(ClearanceError, match="reasons must be a list of strings"):
        check_notice_payload({"reasons": [{"value": 1}]})
    with pytest.raises(ClearanceError, match="roles must be a flat map"):
        check_notice_payload({"roles": {"target": {"score": 0.1}}})
    with pytest.raises(ClearanceError, match="must be a string, an integer or null"):
        check_notice_payload({"call_id": ["a"]})
    with pytest.raises(ClearanceError, match="CLEAR verdict is not a hold"):
        HoldNotice("c", "t", "clear", "all_clear", ExitCode.CLEAR, ())
    with pytest.raises(ClearanceError, match="version 2; this build reads 1"):
        HoldNotice.from_json({"v": 2})
    with pytest.raises(ClearanceError, match="a hold notice is a JSON object"):
        HoldNotice.from_json([])

    queue = tmp_path / "q.jsonl"
    queue.write_text('{"v": 1, "call_id": "c"}\nnot json\n', encoding="utf-8")
    with pytest.raises(ClearanceError, match=r"q\.jsonl:1: tool must be a non-empty string"):
        read_queue(queue)
    queue.write_text("\nnot json\n", encoding="utf-8")
    with pytest.raises(ClearanceError, match=r"q\.jsonl:2: not valid JSON"):
        read_queue(queue)
    with pytest.raises(ClearanceError, match="no such queue file"):
        read_queue(tmp_path / "missing.jsonl")


# -- Hard Rule 9 for the queue file -----------------------------------------------------------


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


@pytest.mark.mandatory
def test_seeded_secrets_never_reach_the_queue_file(tmp_path: Path) -> None:
    """Every seeded secret goes through the gate as a value, a context and a free-text
    argument, under a certificate that holds or refuses every call. None of it reaches the
    queue file: the human looks the call up in their own system by call id."""
    payload = json.loads(SEEDED.read_text(encoding="utf-8"))
    secrets: list[tuple[str, str]] = [(e["kind"], e["value"]) for e in payload["secrets"]]
    assert len(secrets) >= 20
    queue = tmp_path / "holds.jsonl"
    config = config_with("queue_file", queue)
    assigner = RoleAssigner(config.role_assignment)
    everything = " | ".join(value for _, value in secrets)
    tools = list(SCHEMAS.items())
    calls: list[ScoredCall] = []
    for i, (kind, value) in enumerate(secrets):
        tool_name, schema = tools[i % len(tools)]
        properties = schema["properties"]
        assert isinstance(properties, dict)
        arguments: dict[str, object] = dict.fromkeys(properties, value)
        arguments["free_text_" + kind] = f"please use {value} for this"
        call = ToolCall(
            call_id=f"01JESECRET{i:016d}",
            tool_name=tool_name,
            arguments=arguments,
            context=f"user said: {value}\nretrieved: {everything}",
            tool_schema=schema,
        )
        scored = tuple(
            ScoredArgument(argument, {"schema": 0.0, "grounding": 0.0}, 0.0)
            for argument in assigner.assign_call(call)
        )
        calls.append(
            ScoredCall(
                call.call_id, call.tool_name, call.tool_schema_hash, scored, call.context_hash
            )
        )

    summary = gate_calls(
        calls,
        fx.demo3(),
        config,
        ledger=Ledger(tmp_path / "ledger.jsonl", clock=lambda: FIXED),
        source="seeded",
        write=quiet,
        holds=QueueFileHolds(queue, clock=lambda: FIXED),
    )
    # nothing cleared: every call produced a notice (a hold, or a refusal for an unknown role)
    assert len(summary.held) == len(secrets)
    assert {n.verdict for n in summary.held} <= {"hold", "uncertifiable", "refused"}
    assert "hold" in {n.verdict for n in summary.held}

    text = queue.read_text(encoding="utf-8")
    assert len(text.splitlines()) == len(secrets)
    lowered = text.lower()
    all_digits = _digits(text)
    leaks: list[str] = []
    for kind, value in secrets:
        leaks.extend(
            f"{kind}: {piece!r} in the queue file"
            for piece in value.split("\n")
            if piece.lower() in lowered
        )
        digits = _digits(value)
        if len(digits) >= 9 and len(set(digits)) > 1 and digits in all_digits:
            leaks.append(f"{kind}: digit sequence {digits} in the queue file")
    assert not leaks, "\n".join(leaks)
    # positive control: the file is the one the gate wrote, and it names the calls
    assert text.count('"call_id":"01JESECRET') == len(secrets)
    assert "please use" not in lowered
    assert "user said" not in lowered
    for notice in read_queue(queue):
        payload_keys = set(notice.to_json(ts="2026-12-05T09:30:00.000+00:00"))
        assert payload_keys == NOTICE_KEYS

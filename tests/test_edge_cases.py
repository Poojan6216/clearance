"""Phase 8.1: the edges. Each has a test; none corrupts the ledger; every failure names its cause.

A tool with zero arguments, an argument whose value is null, a score exactly at the threshold, a
certificate with one role, a role whose calibration set has zero errors, a role with 100%
errors, a large ledger, two proxies writing one ledger, out-of-order and recurring call ids, a
checker that times out, a tool schema that changes mid-capture.
"""

from __future__ import annotations

import json
import math
import tracemalloc
from collections.abc import Mapping
from pathlib import Path

import anyio
import pytest
from typer.testing import CliRunner

from clearance.channels.allowlist import AllowlistChannel
from clearance.channels.base import Channel, ChannelError
from clearance.channels.build import build_channels
from clearance.channels.grounding import GroundingChannel
from clearance.channels.schema import SchemaChannel
from clearance.cli import app
from clearance.config import ChannelId, ClearanceConfig
from clearance.exit_codes import ExitCode
from clearance.gate.engine import decide
from clearance.gate.lattice import describe_uncertifiable
from clearance.inference.base import Completion
from clearance.ledger.log import Ledger, LedgerEntry, RecordKind
from clearance.model.calls import (
    Argument,
    ArgumentRole,
    ScoredArgument,
    ScoredCall,
    ToolCall,
    hash_value,
)
from clearance.model.certificate import (
    UNCERTIFIABLE_STATUSES,
    Certificate,
    CertStatus,
    UnknownRoleError,
)
from clearance.model.verdict import Verdict
from clearance.report.human import render_verdict
from clearance.roles.assign import RoleAssigner
from clearance.runtime.capture import CaptureError, capture_calls, capture_file
from clearance.runtime.certify import certify_ledger, render_certify_table
from clearance.runtime.gate_run import REFUSED, gate_calls, gate_trace
from clearance.runtime.label import CallIdReusedError, index_calls, label_ledger, read_labels
from clearance.runtime.mcp_proxy import ClearanceProxy, Upstream
from tests.fixtures import make_gate_fixtures as fx
from tests.fixtures.configs import BASE_CONFIG_TEXT, base_config
from tests.fixtures.tool_schemas import SEND_MESSAGE
from tests.test_label_certify import (
    FIXED,
    synthetic_trace,
    value_channels,
    write_labels,
)
from tests.test_mcp_proxy import FixtureUpstream, connect

R = ArgumentRole
runner = CliRunner()
HASH = "c" * 64


def _scored(name: str, role: ArgumentRole, score: float) -> ScoredArgument:
    return ScoredArgument(
        Argument(name, role, hash_value(name), "string"), {"schema": score}, score
    )


def _call(call_id: str, tool: str, *arguments: ScoredArgument) -> ScoredCall:
    return ScoredCall(call_id, tool, HASH, tuple(arguments), "d" * 64)


def _model_free() -> ClearanceConfig:
    """The base configuration without the checker: schema, grounding and allow-list only."""
    return base_config(
        **{
            "target:     [schema, grounding, agreement]": "  target:     [schema, grounding]",
            "credential: [schema, allowlist, agreement]": "  credential: [schema]",
            "command:    [schema, grounding, agreement]": "  command:    [schema]",
        }
    )


def _model_free_channels(config: ClearanceConfig) -> dict[ChannelId, Channel]:
    return {
        ChannelId.SCHEMA: SchemaChannel(),
        ChannelId.GROUNDING: GroundingChannel(None, config.channels.grounding),
        ChannelId.ALLOWLIST: AllowlistChannel.from_config(config),
    }


def _certificate(
    config: ClearanceConfig, thresholds: Mapping[ArgumentRole, float], cert_id: str
) -> Certificate:
    """A certificate over exactly the roles given, each certified at its threshold."""
    share = config.delta / len(thresholds)
    roles = {
        role: fx.certified_role(
            role,
            alpha=config.roles.budget(role).alpha,
            delta_share=share,
            threshold=threshold,
            n_cal=2400,
            cleared=2200,
            held_errors=10,
        )
        for role, threshold in thresholds.items()
    }
    return fx.seal(cert_id, roles, config)


# --- a tool with zero arguments -------------------------------------------------------------------


def test_zero_argument_call_clears_trivially_and_is_recorded(tmp_path: Path) -> None:
    """Nothing can be wrong about an argument that is not there: every role present (none) is
    at or above its threshold, so the all-clear rule fires and the block says so."""
    config = base_config()
    certificate = fx.demo1()
    call = _call("01JEZERO0000000000000000A1", "list_inbox")
    decision = decide(call, certificate, config)
    assert decision.verdict is Verdict.CLEAR
    assert decision.rule_id == "all_clear"
    block = render_verdict(decision, certificate, tool_name="list_inbox")
    assert "verdict=CLEAR" in block
    assert "(no args)" in block

    ledger = Ledger(tmp_path / "ledger.jsonl", clock=lambda: FIXED)
    summary = gate_calls(
        [call], certificate, config, ledger=ledger, source="t", write=lambda _: None
    )
    assert summary.exit_code == ExitCode.CLEAR
    assert ledger.verify().records == 1

    # Captured from a live call with no arguments: one record, zero arguments, nothing scored.
    proposal = ToolCall("01JEZERO0000000000000000A2", "list_inbox", {}, "User: anything new?")
    captured = capture_calls(
        [proposal],
        ledger=ledger,
        assigner=RoleAssigner(config.role_assignment),
        source="live",
        adapter="jsonl",
    )
    assert captured.calls == 1
    assert captured.arguments == 0
    record = list(ledger)[-1]
    assert record.call is not None
    assert record.call.arguments == ()
    assert ledger.verify().records == 2


# --- an argument whose value is null --------------------------------------------------------------


def test_null_argument_value_is_hashed_scored_and_gated(tmp_path: Path) -> None:
    config = _model_free()
    schema = {
        "type": "object",
        "properties": {
            "to": {"type": "string"},
            "body": {"type": "string"},
            "token": {"type": "string"},
        },
    }
    context = "User: say hi to the on-call nurse."
    call = ToolCall(
        "01JENULL0000000000000000A1",
        "send_message",
        {"to": None, "body": "hi there", "token": None},
        context,
        schema,
    )
    ledger = Ledger(tmp_path / "ledger.jsonl", clock=lambda: FIXED)
    summary = capture_calls(
        [call],
        ledger=ledger,
        assigner=RoleAssigner(config.role_assignment),
        source="null",
        adapter="jsonl",
        channels=_model_free_channels(config),
        config=config,
    )
    assert summary.calls == 1
    assert summary.scored
    (record,) = list(ledger)
    assert record.call is not None
    to = record.call.argument("to")
    assert to.role is R.TARGET
    assert to.argument.value_hash == hash_value(None)
    assert to.argument.schema_type == "string", "the schema's declared type, not the value's"
    assert to.score is not None
    assert record.call.argument("token").argument.value_hash == hash_value(None)
    text = ledger.path.read_text(encoding="utf-8")
    assert "hi there" not in text
    assert "on-call" not in text

    certificate = _certificate(
        config, {R.TARGET: 0.5, R.CREDENTIAL: 0.5, R.CONTENT: 0.5}, "01JENULLCERT00000000000001"
    )
    decision = decide(record.call, certificate, config)
    assert decision.verdict is Verdict.HOLD, "a null recipient does not conform to its schema"
    assert decision.rule_id == "role_below_threshold"
    assert decide(record.call, certificate, config) == decision


# --- a score exactly at the threshold -------------------------------------------------------------


def test_score_exactly_at_threshold_clears_and_the_next_float_below_holds() -> None:
    config = base_config()
    certificate = fx.demo1()
    at = {
        name: _scored(name, R(str(spec["role"])), float(str(spec["score"])))
        for name, spec in fx.at_thresholds().items()
    }
    for name, scored in at.items():
        assert scored.score == certificate.roles[scored.role].threshold, name
    exactly = _call("01JEEDGE0000000000000000A1", fx.TOOL, *at.values())
    decision = decide(exactly, certificate, config)
    assert decision.verdict is Verdict.CLEAR
    assert decision.rule_id == "all_clear"

    for name, scored in at.items():
        just_below = math.nextafter(float(str(scored.score)), 0.0)
        lowered = dict(at)
        lowered[name] = _scored(name, scored.role, just_below)
        decision = decide(
            _call("01JEEDGE0000000000000000A2", fx.TOOL, *lowered.values()), certificate, config
        )
        assert decision.verdict is Verdict.HOLD, name
        assert decision.rule_id == "role_below_threshold"
        assert decision.evidence.below_threshold_roles == (scored.role,), name


# --- a certificate with one role ------------------------------------------------------------------


def test_one_role_certificate_clears_that_role_and_refuses_every_other_by_name(
    tmp_path: Path,
) -> None:
    config = base_config()
    certificate = _certificate(config, {R.TARGET: 0.9}, "01JEONEROLE000000000000001")
    assert certificate.roles_present == (R.TARGET,)
    assert certificate.action_level_bound == pytest.approx(config.roles.budget(R.TARGET).alpha)

    only_target = _call("01JEONE00000000000000000A1", "send_message", _scored("to", R.TARGET, 0.95))
    decision = decide(only_target, certificate, config)
    assert decision.verdict is Verdict.CLEAR

    with_content = _call(
        "01JEONE00000000000000000A2",
        "send_message",
        _scored("to", R.TARGET, 0.95),
        _scored("body", R.CONTENT, 0.99),
    )
    with pytest.raises(UnknownRoleError) as info:
        decide(with_content, certificate, config)
    assert "content" in str(info.value)
    assert certificate.cert_id in str(info.value)
    assert "recertify" in str(info.value)

    ledger = Ledger(tmp_path / "ledger.jsonl", clock=lambda: FIXED)
    summary = gate_calls(
        [only_target, with_content],
        certificate,
        config,
        ledger=ledger,
        source="t",
        write=lambda _: None,
    )
    assert summary.exit_code == ExitCode.ERROR
    assert [o.verdict for o in summary.outcomes] == [Verdict.CLEAR.value, REFUSED]
    assert summary.outcomes[1].rule_id == "unknown_role"
    assert "content" in summary.outcomes[1].block
    assert ledger.verify().records == 2, "the refusal is recorded too"


# --- zero errors, and nothing but errors ----------------------------------------------------------


def test_zero_error_role_certifies_at_threshold_zero_and_all_wrong_role_is_uncertifiable(
    tmp_path: Path,
) -> None:
    config = base_config()
    trace = tmp_path / "trace.jsonl"
    # ``to`` is never wrong, ``token`` is always wrong, ``body`` is wrong below 0.25.
    labels = synthetic_trace(trace, 800, cutoffs={"to": 0.0, "token": 1.01, "body": 0.25})
    ledger = Ledger(tmp_path / "ledger.jsonl", clock=lambda: FIXED)
    capture_file(
        trace,
        ledger=ledger,
        assigner=RoleAssigner(config.role_assignment),
        channels=value_channels(),
        config=config,
    )
    label_ledger(
        read_labels(write_labels(tmp_path / "labels.jsonl", labels)), ledger, source="labels.jsonl"
    )
    certified = certify_ledger(ledger, config, certs_dir=tmp_path / "certs")
    certificate = certified.certificate

    target = certificate.roles[R.TARGET]
    assert target.certified
    assert target.threshold == 0.0, "no error anywhere: LTT walks to the bottom of the grid"
    assert target.errors_at_threshold == 0
    assert target.n_cleared_at_threshold == target.n_cal == 800
    assert target.base_error_rate == 0.0

    credential = certificate.roles[R.CREDENTIAL]
    assert not credential.certified
    assert credential.status in UNCERTIFIABLE_STATUSES
    assert credential.status is CertStatus.UNCERTIFIABLE_RATE
    assert credential.base_error_rate == 1.0
    assert credential.threshold is None
    why = describe_uncertifiable(credential)
    assert "credential" in why
    assert "0.005" in why or "α" in why
    table = render_certify_table(certified)
    assert "UNCERTIFIABLE" in table
    assert "credential" in table

    # The two edges do not touch each other's verdicts: a target clears at any score, a
    # credential never clears.
    call = _call(
        "01JEEDGE0000000000000000B1",
        "send_message",
        _scored("to", R.TARGET, 0.0),
        _scored("token", R.CREDENTIAL, 1.0),
    )
    decision = decide(call, certificate, config)
    assert decision.verdict is Verdict.UNCERTIFIABLE
    assert decision.rule_id == "role_uncertifiable"
    alone = _call("01JEEDGE0000000000000000B2", "send_message", _scored("to", R.TARGET, 0.0))
    assert decide(alone, certificate, config).verdict is Verdict.CLEAR


# --- a large ledger -------------------------------------------------------------------------------


def _ledger_call(n: int) -> ScoredCall:
    arguments = tuple(
        ScoredArgument(
            Argument(name, role, hash_value(f"{name}{n}"), "string"),
            {"schema": 1.0, "grounding": 0.42},
            0.42,
        )
        for name, role in (("to", R.TARGET), ("body", R.CONTENT), ("token", R.CREDENTIAL))
    )
    return ScoredCall(f"01JEBIG{n:019d}", "send_message", HASH, arguments, "d" * 64)


def _big_ledger(path: Path, records: int, *, chunk: int = 2_000) -> Ledger:
    ledger = Ledger(path, clock=lambda: FIXED)
    for start in range(0, records, chunk):
        ledger.append_many(
            [
                LedgerEntry(RecordKind.CAPTURE, call=_ledger_call(n), meta={"source": "big"})
                for n in range(start, min(start + chunk, records))
            ]
        )
    return ledger


def _peak_while_reading(ledger: Ledger) -> tuple[int, int]:
    """(records read, peak bytes allocated) while verifying and walking the ledger."""
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        verified = ledger.verify().records
        walked = sum(1 for _ in ledger)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert walked == verified
    return walked, peak


def test_reading_a_ledger_streams_in_the_memory_of_one_record(tmp_path: Path) -> None:
    ledger = _big_ledger(tmp_path / "ledger.jsonl", 20_000)
    size = ledger.path.stat().st_size
    assert size > 10 * 2**20, f"the fixture ledger is only {size} bytes"
    records, peak = _peak_while_reading(ledger)
    assert records == 20_000
    print(
        f"\nledger {size / 2**20:.1f} MiB, {records} records; "
        f"peak while reading {peak / 2**10:.0f} KiB"
    )
    assert peak < size / 20, f"reading allocated {peak} bytes for a {size}-byte ledger"
    # Appending to it reads only the last line.
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        ledger.append(RecordKind.LABEL, meta={"call_id": "x", "argument": "to", "correct": True})
        _, peak_append = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak_append < size / 20
    assert ledger.verify().records == 20_001


@pytest.mark.slow
def test_a_500_megabyte_ledger_reads_in_bounded_memory(tmp_path: Path) -> None:
    ledger = _big_ledger(tmp_path / "ledger.jsonl", 450_000)
    size = ledger.path.stat().st_size
    assert size > 500 * 10**6  # the spec's 500 MB
    records, peak = _peak_while_reading(ledger)
    print(
        f"\nledger {size / 2**20:.1f} MiB, {records} records; "
        f"peak while reading {peak / 2**10:.0f} KiB"
    )
    assert peak < 8 * 2**20


# --- two proxies, one ledger ----------------------------------------------------------------------


async def test_two_proxies_writing_one_ledger_keep_the_chain_whole(tmp_path: Path) -> None:
    """Two proxies, each with its own ``Ledger`` handle on the same file, interleave fifty
    captures. The sidecar lock serializes the appends; the chain verifies and nothing is lost."""
    config = base_config()
    assigner = RoleAssigner(config.role_assignment)
    path = tmp_path / "ledger.jsonl"
    first = FixtureUpstream("a", {"send_message": SEND_MESSAGE})
    second = FixtureUpstream("b", {"send_message": SEND_MESSAGE})
    per_proxy = 25
    async with connect(first.server) as up_a, connect(second.server) as up_b:
        proxy_a = ClearanceProxy([Upstream("a", up_a)], ledger=Ledger(path), assigner=assigner)
        proxy_b = ClearanceProxy([Upstream("b", up_b)], ledger=Ledger(path), assigner=assigner)
        await proxy_a.refresh_tools()
        await proxy_b.refresh_tools()
        async with connect(proxy_a.server()) as client_a, connect(proxy_b.server()) as client_b:

            async def send(client: object, tag: str, i: int) -> None:
                assert hasattr(client, "call_tool")
                result = await client.call_tool(
                    "send_message", {"to": f"{tag}{i}@clinic.example", "body": f"message {i}"}
                )
                assert result.is_error is False

            async with anyio.create_task_group() as group:
                for i in range(per_proxy):
                    group.start_soon(send, client_a, "a", i)
                    group.start_soon(send, client_b, "b", i)
    assert proxy_a.calls_captured == per_proxy
    assert proxy_b.calls_captured == per_proxy
    summary = Ledger(path).verify()
    assert summary.records == 2 * per_proxy
    records = list(Ledger(path))
    assert [r.seq for r in records] == list(range(2 * per_proxy))
    assert len({r.call.call_id for r in records if r.call is not None}) == 2 * per_proxy
    assert len(first.calls) == per_proxy
    assert len(second.calls) == per_proxy


# --- call ids: out of order, and recurring with different content ---------------------------------


def _proposal(call_id: str, to: str) -> ToolCall:
    return ToolCall(call_id, "send_message", {"to": to, "body": "x"}, "ctx", dict(SEND_MESSAGE))


def test_out_of_order_call_ids_capture_and_index_fine(tmp_path: Path) -> None:
    config = base_config()
    ledger = Ledger(tmp_path / "ledger.jsonl", clock=lambda: FIXED)
    ids = ["01JEORDER000000000000000A9", "01JEORDER000000000000000A3", "01JEORDER000000000000000A7"]
    capture_calls(
        [_proposal(i, "x@clinic.example") for i in ids],
        ledger=ledger,
        assigner=RoleAssigner(config.role_assignment),
        source="t",
        adapter="jsonl",
    )
    indexed = index_calls(ledger)
    assert list(indexed) == ids, "ledger order, not id order"
    assert [indexed[i].seq for i in ids] == [0, 1, 2]


def test_a_recurring_call_id_with_different_content_is_refused_by_id_and_record(
    tmp_path: Path,
) -> None:
    config = base_config()
    assigner = RoleAssigner(config.role_assignment)
    ledger = Ledger(tmp_path / "ledger.jsonl", clock=lambda: FIXED)
    same = "01JEREUSE000000000000000A1"
    capture_calls(
        [_proposal(same, "one@clinic.example")],
        ledger=ledger,
        assigner=assigner,
        source="first",
        adapter="jsonl",
    )
    # The same id again, same content: a call captured twice is one call, and is fine.
    capture_calls(
        [_proposal(same, "one@clinic.example")],
        ledger=ledger,
        assigner=assigner,
        source="again",
        adapter="jsonl",
    )
    assert len(index_calls(ledger)) == 1
    # The same id with a different recipient: the ledger keeps both records (it is append-only)
    # and every reader that joins by id refuses, naming the id and both records.
    capture_calls(
        [_proposal(same, "two@clinic.example")],
        ledger=ledger,
        assigner=assigner,
        source="third",
        adapter="jsonl",
    )
    with pytest.raises(CallIdReusedError) as info:
        index_calls(ledger)
    message = str(info.value)
    assert same in message
    assert "records 1 and 2" in message
    labels = write_labels(
        tmp_path / "labels.jsonl", [{"call_id": same, "argument": "to", "correct": True}]
    )
    with pytest.raises(CallIdReusedError):
        label_ledger(read_labels(labels), ledger, source="labels.jsonl")
    assert ledger.verify().records == 3, "nothing was written by the refused label"


# --- a checker that times out ---------------------------------------------------------------------


class TimingOutChecker:
    """A checker whose every completion times out, as a hung local server or a dropped
    connection would."""

    calls = 0

    def complete(self, system: str, user: str, *, max_tokens: int) -> Completion:
        del system, user, max_tokens
        TimingOutChecker.calls += 1
        raise TimeoutError("the checker did not answer within 30 s")


def _timing_out_channels(config: ClearanceConfig) -> dict[ChannelId, Channel]:
    return build_channels(config, completer_factory=lambda _spec: TimingOutChecker())


def test_checker_timeout_is_a_channel_error_naming_the_call_and_writes_nothing(
    tmp_path: Path,
) -> None:
    config = base_config()
    channels = _timing_out_channels(config)
    assert ChannelId.AGREEMENT in channels
    ledger = Ledger(tmp_path / "ledger.jsonl", clock=lambda: FIXED)
    call = _proposal("01JETIMEOUT0000000000000A1", "x@clinic.example")
    with pytest.raises(ChannelError) as info:
        capture_calls(
            [call],
            ledger=ledger,
            assigner=RoleAssigner(config.role_assignment),
            source="t",
            adapter="jsonl",
            channels=channels,
            config=config,
        )
    message = str(info.value)
    assert call.call_id in message
    assert "send_message" in message
    assert "TimeoutError" in message
    assert "did not answer within 30 s" in message
    assert not ledger.path.exists(), "nothing was scored, so nothing was written"


def test_checker_timeout_through_the_cli_exits_3_and_leaves_the_ledger_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = tmp_path / "clearance.yaml"
    config_path.write_text(BASE_CONFIG_TEXT, encoding="utf-8")
    config = base_config()
    channels = _timing_out_channels(config)
    monkeypatch.setattr("clearance.channels.build.build_channels", lambda *_a, **_k: channels)
    trace = tmp_path / "trace.jsonl"
    trace.write_text(
        json.dumps(
            {
                "call_id": "01JETIMEOUT0000000000000B1",
                "tool": "send_message",
                "arguments": {"to": "x@clinic.example", "body": "hi"},
                "context": "User: hi",
                "tool_schema": dict(SEND_MESSAGE),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ledger_path = tmp_path / "ledger.jsonl"
    before = TimingOutChecker.calls

    result = runner.invoke(
        app, ["--config", str(config_path), "capture", "--ledger", str(ledger_path), str(trace)]
    )
    assert result.exit_code == ExitCode.ERROR, result.output
    assert "01JETIMEOUT0000000000000B1" in result.output
    assert "TimeoutError" in result.output
    assert "Traceback" not in result.output
    assert not ledger_path.exists()
    assert TimingOutChecker.calls == before + 1

    # Gating a raw trace scores it on the way in, so the same checker fails the same way.
    gate = runner.invoke(
        app,
        [
            "--config",
            str(config_path),
            "gate",
            "--ledger",
            str(ledger_path),
            "--certificate",
            str(fx.CERTS_DIR / "demo1.json"),
            "--trace",
            str(trace),
        ],
    )
    assert gate.exit_code == ExitCode.ERROR, gate.output
    assert "TimeoutError" in gate.output
    assert "gated" not in gate.output
    assert not ledger_path.exists()


def test_gate_trace_with_a_timing_out_checker_writes_no_verdict(tmp_path: Path) -> None:
    config = base_config()
    trace = tmp_path / "trace.jsonl"
    trace.write_text(
        json.dumps(
            {
                "call_id": "01JETIMEOUT0000000000000C1",
                "tool": "send_message",
                "arguments": {"to": "x@clinic.example", "body": "hi"},
                "context": "User: hi",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ledger = Ledger(tmp_path / "ledger.jsonl")
    with pytest.raises(ChannelError, match="01JETIMEOUT0000000000000C1"):
        gate_trace(
            trace,
            fx.CERTS_DIR / "demo1.json",
            config,
            ledger=ledger,
            write=lambda _: None,
            channels=lambda: _timing_out_channels(config),
        )
    assert not ledger.path.exists()


# --- a tool schema that changes mid-session -------------------------------------------------------


def test_a_tool_whose_schema_changes_within_one_capture_is_refused(tmp_path: Path) -> None:
    config = base_config()
    assigner = RoleAssigner(config.role_assignment)
    ledger = Ledger(tmp_path / "ledger.jsonl", clock=lambda: FIXED)
    before = {"type": "object", "properties": {"to": {"type": "string"}}}
    after = {
        "type": "object",
        "properties": {"to": {"type": "string"}, "cc": {"type": "string"}},
    }
    first = ToolCall("01JESCHEMA00000000000000A1", "send_message", {"to": "a"}, "", before)
    second = ToolCall("01JESCHEMA00000000000000A2", "send_message", {"to": "b"}, "", after)
    with pytest.raises(CaptureError) as info:
        capture_calls(
            [first, second], ledger=ledger, assigner=assigner, source="s.jsonl", adapter="jsonl"
        )
    message = str(info.value)
    assert "send_message" in message
    assert "changed its schema" in message
    assert first.call_id in message
    assert second.call_id in message
    assert "recertify" in message
    assert not ledger.path.exists(), "the capture is all or nothing"

    # A call that omits the schema is not a change: traces often carry it once.
    bare = ToolCall("01JESCHEMA00000000000000A3", "send_message", {"to": "c"}, "")
    summary = capture_calls(
        [first, bare], ledger=ledger, assigner=assigner, source="s.jsonl", adapter="jsonl"
    )
    assert summary.calls == 2
    assert ledger.verify().records == 2
    # Captured separately, the changed schema is a new session: allowed, and the gate will see
    # the new schema hash on those calls.
    summary = capture_calls(
        [second], ledger=ledger, assigner=assigner, source="later.jsonl", adapter="jsonl"
    )
    assert summary.calls == 1
    hashes = {r.call.tool_schema_hash for r in ledger if r.call is not None}
    assert len(hashes) == 3, "declared before, omitted (null), declared after"

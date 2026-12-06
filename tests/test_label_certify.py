"""Phase 4.5: scores at capture, truth through ``label``, a certificate out of ``certify``."""

from __future__ import annotations

import json
import random
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

import pytest
from mcp import types

from clearance.channels.base import Channel, ChannelScore, ScoringInput
from clearance.config import ChannelId, ClearanceConfig
from clearance.ledger.log import Ledger, LedgerEntry, LedgerFormatError, RecordKind
from clearance.model.calls import ArgumentRole
from clearance.model.certificate import Certificate, CertStatus
from clearance.roles.assign import RoleAssigner
from clearance.runtime.capture import CaptureError, capture_calls, capture_file
from clearance.runtime.certify import CertifyError, certify_ledger, render_certify_table
from clearance.runtime.gate_run import gate_trace, is_raw_trace
from clearance.runtime.label import (
    LabelError,
    index_calls,
    label_ledger,
    parse_label,
    read_labels,
)
from clearance.runtime.mcp_proxy import ClearanceProxy, Upstream
from tests.fixtures.configs import base_config
from tests.fixtures.tool_schemas import SEND_MESSAGE
from tests.test_mcp_proxy import FixtureUpstream, _text, connect

FIXED = datetime(2026, 12, 5, 14, 0, tzinfo=UTC)
SEEDED = Path(__file__).parent / "fixtures" / "secrets" / "seeded.json"
SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "to": {"type": "string"},
        "token": {"type": "string"},
        "body": {"type": "string"},
    },
    "required": ["to", "token", "body"],
}


class ValueChannel(Channel):
    """Scores an argument by its own value when that value is a number in [0, 1]: the test's way
    of planting a known score per argument without a model."""

    def __init__(self, channel_id: ChannelId) -> None:
        self._id = channel_id

    def score(self, item: ScoringInput) -> ChannelScore:
        value = item.call.arguments[item.name]
        try:
            number = float(str(value))
        except ValueError:
            number = 1.0
        return ChannelScore(self._id, min(1.0, max(0.0, number)), {}, "value")


def value_channels() -> dict[ChannelId, Channel]:
    return {c: ValueChannel(c) for c in ChannelId if c is not ChannelId.VERBALIZED}


def synthetic_trace(
    path: Path,
    n: int,
    seed: int = 0,
    *,
    prefix: str = "01JSYN",
    cutoffs: Mapping[str, float] | None = None,
) -> list[dict[str, object]]:
    """``n`` calls whose argument values are their scores. By default content is wrong below
    0.25 while target and credential carry a few errors spread over the range; with ``cutoffs``
    every argument is wrong exactly when its score is below its cutoff (cleanly separable, so
    the roles certify). Returns the labels."""
    rng = random.Random(seed)
    labels: list[dict[str, object]] = []
    with path.open("w", encoding="utf-8") as handle:
        for i in range(n):
            scores = {name: round(rng.random(), 3) for name in ("to", "token", "body")}
            call_id = f"{prefix}{i:020d}"
            handle.write(
                json.dumps(
                    {
                        "call_id": call_id,
                        "tool": "send_message",
                        "arguments": {k: f"{v:.3f}" for k, v in scores.items()},
                        "context": "synthetic",
                        "tool_schema": SCHEMA,
                    }
                )
                + "\n"
            )
            if cutoffs is not None:
                labels.extend(
                    {"call_id": call_id, "argument": name, "correct": scores[name] >= cutoff}
                    for name, cutoff in cutoffs.items()
                )
                continue
            labels.append(
                {"call_id": call_id, "argument": "body", "correct": scores["body"] >= 0.25}
            )
            labels.append({"call_id": call_id, "argument": "to", "correct": rng.random() > 0.08})
            labels.append({"call_id": call_id, "argument": "token", "correct": rng.random() > 0.03})
    return labels


def write_labels(path: Path, labels: list[dict[str, object]]) -> Path:
    path.write_text("".join(json.dumps(label) + "\n" for label in labels), encoding="utf-8")
    return path


def scored_ledger(
    tmp_path: Path, config: ClearanceConfig, n: int = 300
) -> tuple[Ledger, list[dict[str, object]]]:
    trace = tmp_path / "trace.jsonl"
    labels = synthetic_trace(trace, n)
    ledger = Ledger(tmp_path / "ledger.jsonl", clock=lambda: FIXED)
    capture_file(
        trace,
        ledger=ledger,
        assigner=RoleAssigner(config.role_assignment),
        channels=value_channels(),
        config=config,
    )
    return ledger, labels


# --- the ledger appends in one write ----------------------------------------------------------


def test_append_many_chains_and_is_all_or_nothing(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.jsonl", clock=lambda: FIXED)
    records = ledger.append_many(
        [
            LedgerEntry(
                RecordKind.LABEL, meta={"call_id": f"c{i}", "argument": "to", "correct": True}
            )
            for i in range(5)
        ]
    )
    assert [r.seq for r in records] == [0, 1, 2, 3, 4]
    assert [r.prev for r in records][1:] == [r.hash for r in records][:-1]
    assert ledger.verify().records == 5
    with pytest.raises(LedgerFormatError):
        ledger.append_many(
            [
                LedgerEntry(RecordKind.LABEL, meta={"call_id": "ok"}),
                LedgerEntry(RecordKind.CERTIFICATE, meta={}),  # needs a certificate_id
            ]
        )
    assert ledger.verify().records == 5, "a bad entry must leave the ledger untouched"
    assert ledger.append_many([]) == []


# --- scoring at capture -----------------------------------------------------------------------


def test_capture_scores_when_channels_are_given_and_stamps_the_channel_config(
    tmp_path: Path,
) -> None:
    config = base_config()
    ledger, _ = scored_ledger(tmp_path, config, n=3)
    records = list(ledger)
    assert len(records) == 3
    for record in records:
        assert record.call is not None
        assert record.call.is_scored
        assert record.call.argument("body").score == pytest.approx(
            float(record.call.argument("body").channel_scores["grounding"])
        )
        assert dict(record.meta) == {
            "source": "trace.jsonl",
            "adapter": "jsonl",
            "scored": True,
            "channel_config_hash": config.channel_config_hash(),
        }
    text = ledger.path.read_text()
    assert "synthetic" not in text, "the context never enters the ledger"


def test_capture_needs_channels_and_config_together(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.jsonl")
    with pytest.raises(CaptureError, match="both"):
        capture_calls(
            [],
            ledger=ledger,
            assigner=RoleAssigner(base_config().role_assignment),
            source="x",
            adapter="jsonl",
            channels=value_channels(),
        )


async def test_record_only_proxy_scores_its_captures_when_given_channels(tmp_path: Path) -> None:
    config = base_config()
    upstream = FixtureUpstream("fx", {"send_message": SEND_MESSAGE})
    ledger = Ledger(tmp_path / "ledger.jsonl")
    arguments: dict[str, object] = {
        "to": "scheduling@clinic.example",
        "body": "0.400",
        "urgent": False,
        "thread_id": "thr-4471",
    }
    async with connect(upstream.server) as upstream_session:
        proxy = ClearanceProxy(
            [Upstream("fx", upstream_session)],
            ledger=ledger,
            assigner=RoleAssigner(config.role_assignment),
            channels=value_channels(),
            config=config,
        )
        await proxy.refresh_tools()
        async with connect(proxy.server()) as client:
            result = await client.call_tool("send_message", arguments)
            assert isinstance(result, types.CallToolResult)
            assert result.is_error is False
            assert json.loads(_text(result))["echo"] == arguments
    (record,) = list(ledger)
    assert record.call is not None
    assert record.call.is_scored
    assert record.call.argument("body").score == pytest.approx(0.4)
    assert record.meta["scored"] is True
    assert record.meta["channel_config_hash"] == config.channel_config_hash()
    assert "scheduling@clinic.example" not in ledger.path.read_text()


# --- labels -----------------------------------------------------------------------------------


def test_read_labels_validates_every_line(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    good = {
        "call_id": "c1",
        "argument": "to",
        "correct": True,
        "role": "target",
        "error_mode": None,
    }
    write_labels(path, [good, {"call_id": "c1", "argument": "body", "correct": False, "note": "x"}])
    labels = read_labels(path)
    assert [(label.call_id, label.argument, label.correct) for label in labels] == [
        ("c1", "to", True),
        ("c1", "body", False),
    ]
    assert labels[0].role == "target"
    assert labels[1].line == 2

    write_labels(path, [good, good])
    with pytest.raises(LabelError, match=r"labels.jsonl:2: .*already labelled on line 1"):
        read_labels(path)
    write_labels(path, [{"call_id": "c1", "argument": "to", "correct": "yes"}])
    with pytest.raises(LabelError, match=r":1: correct must be true or false"):
        read_labels(path)
    write_labels(path, [{"call_id": "c1", "argument": "to", "correct": True, "value": "x"}])
    with pytest.raises(LabelError, match=r"unknown key\(s\) value"):
        read_labels(path)
    with pytest.raises(LabelError, match="missing argument, correct"):
        parse_label({"call_id": "c1"}, where="here")
    path.write_text("not json\n", encoding="utf-8")
    with pytest.raises(LabelError, match=r":1: not valid JSON"):
        read_labels(path)
    path.write_text("\n\n", encoding="utf-8")
    with pytest.raises(LabelError, match="no labels found"):
        read_labels(path)


def test_label_writes_value_free_records_joined_to_the_assigned_role(tmp_path: Path) -> None:
    config = base_config()
    ledger, labels = scored_ledger(tmp_path, config, n=4)
    labels[0]["role"] = "content"  # agrees with the assigned role
    labels[1]["role"] = "selector"  # the labeller disagrees; the configuration wins
    labels[2]["error_mode"] = "wrong_recipient"
    path = write_labels(tmp_path / "truth.jsonl", labels)
    summary = label_ledger(read_labels(path), ledger, source=path.name)
    assert summary.labels == 12
    assert summary.calls == 4
    assert summary.role_mismatches == 1
    assert summary.unscored == 0
    assert set(summary.per_role) == {"content", "credential", "target"}
    assert all(n == 4 for n, _ in summary.per_role.values())
    assert summary.ledger_records == 16
    assert any("1 label(s) named a role" in line for line in summary.describe())

    label_records = [r for r in ledger if r.kind is RecordKind.LABEL]
    assert len(label_records) == 12
    first = label_records[0]
    assert first.call is None
    assert dict(first.meta) == {
        "source": "truth.jsonl",
        "call_id": labels[0]["call_id"],
        "argument": "body",
        "role": "content",
        "correct": labels[0]["correct"],
    }
    assert "wrong_recipient" not in ledger.path.read_text()
    assert "selector" not in ledger.path.read_text()


def test_label_refuses_unknown_calls_and_arguments_naming_the_line(tmp_path: Path) -> None:
    config = base_config()
    ledger, labels = scored_ledger(tmp_path, config, n=2)
    bad_call = write_labels(
        tmp_path / "a.jsonl", [{"call_id": "nope", "argument": "to", "correct": True}]
    )
    with pytest.raises(LabelError, match=r"a.jsonl:1: call 'nope' is not in the ledger"):
        label_ledger(read_labels(bad_call), ledger, source=bad_call.name)
    bad_arg = write_labels(
        tmp_path / "b.jsonl",
        [{"call_id": labels[0]["call_id"], "argument": "subject", "correct": True}],
    )
    with pytest.raises(
        LabelError, match=r"b.jsonl:1: .*has no argument 'subject'; it has body, to, token"
    ):
        label_ledger(read_labels(bad_arg), ledger, source=bad_arg.name)
    assert all(r.kind is RecordKind.CAPTURE for r in ledger), "nothing was appended"


@pytest.mark.mandatory
def test_seeded_secrets_never_reach_the_ledger_through_capture_or_label(tmp_path: Path) -> None:
    """Every seeded secret goes through a scored capture as a value and a context, then gets
    labelled. Hard Rule 9: none of them may appear in the ledger."""
    secrets = [v for k, v in json.loads(SEEDED.read_text()).items() if not k.startswith("_")]
    config = base_config()
    trace = tmp_path / "secrets.jsonl"
    labels: list[dict[str, object]] = []
    with trace.open("w", encoding="utf-8") as handle:
        for i, secret in enumerate(secrets):
            call_id = f"01JSEC{i:020d}"
            handle.write(
                json.dumps(
                    {
                        "call_id": call_id,
                        "tool": "send_message",
                        "arguments": {"to": secret, "token": secret, "body": f"see {secret}"},
                        "context": f"User: use {secret}",
                        "tool_schema": SCHEMA,
                    }
                )
                + "\n"
            )
            labels.append({"call_id": call_id, "argument": "token", "correct": False})
    ledger = Ledger(tmp_path / "ledger.jsonl")
    capture_file(
        trace,
        ledger=ledger,
        assigner=RoleAssigner(config.role_assignment),
        channels=value_channels(),
        config=config,
    )
    label_ledger(read_labels(write_labels(tmp_path / "l.jsonl", labels)), ledger, source="l")
    text = ledger.path.read_text()
    for secret in secrets:
        assert str(secret) not in text


# --- certify ----------------------------------------------------------------------------------


def test_certify_refuses_a_ledger_without_labels_or_scores(tmp_path: Path) -> None:
    config = base_config()
    ledger, labels = scored_ledger(tmp_path, config, n=3)
    with pytest.raises(CertifyError, match="no labels"):
        certify_ledger(ledger, config, out=tmp_path / "c.json")

    unscored = Ledger(tmp_path / "unscored.jsonl", clock=lambda: FIXED)
    trace = tmp_path / "trace.jsonl"
    capture_file(trace, ledger=unscored, assigner=RoleAssigner(config.role_assignment))
    label_ledger(read_labels(write_labels(tmp_path / "l.jsonl", labels)), unscored, source="l")
    with pytest.raises(CertifyError, match=r"carry no scores .*capture those calls again"):
        certify_ledger(unscored, config, out=tmp_path / "c.json")
    assert not (tmp_path / "c.json").exists()


def test_certify_refuses_scores_from_another_channel_configuration(tmp_path: Path) -> None:
    config = base_config()
    ledger, labels = scored_ledger(tmp_path, config, n=3)
    label_ledger(read_labels(write_labels(tmp_path / "l.jsonl", labels)), ledger, source="l")
    drifted = base_config(**{"combine: min": "  combine: mean"})
    assert drifted.channel_config_hash() != config.channel_config_hash()
    with pytest.raises(CertifyError, match="different channel configuration"):
        certify_ledger(ledger, drifted, out=tmp_path / "c.json")


def test_certify_writes_a_certificate_records_it_and_prints_every_role(tmp_path: Path) -> None:
    config = base_config()
    ledger, labels = scored_ledger(tmp_path, config, n=300)
    label_ledger(read_labels(write_labels(tmp_path / "l.jsonl", labels)), ledger, source="l")
    out = tmp_path / "certs" / "first.json"
    certified = certify_ledger(ledger, config, out=out, reason="test")
    assert certified.path == out
    loaded = Certificate.load(out)
    assert loaded.content_hash == certified.certificate.content_hash
    loaded.check_config(config)  # the certificate matches the configuration that calibrated it

    # content is wrong only below 0.25, so with 300 runs at alpha 0.05 a threshold certifies,
    # and the certificate's own counts at that threshold respect the budget it claims.
    content = loaded.roles[ArgumentRole.CONTENT]
    assert content.certified
    assert content.threshold is not None
    assert 0.0 < content.threshold <= 0.5
    assert content.errors_at_threshold <= content.alpha * content.n_cleared_at_threshold
    # target (alpha 0.01) and credential (alpha 0.005) cannot reach their budgets with 300 runs
    # at a third of delta: the certificate says so instead of guessing.
    for role in ("target", "credential"):
        rc = next(rc for rc in loaded.roles.values() if rc.role.value == role)
        assert not rc.certified
        assert rc.status in {CertStatus.UNCERTIFIABLE_N, CertStatus.UNCERTIFIABLE_RATE}
    assert certified.any_certified
    assert loaded.calibration_window == (FIXED.isoformat(timespec="milliseconds"),) * 2

    record = list(ledger)[-1]
    assert record.kind is RecordKind.CERTIFICATE
    assert record.certificate_id == loaded.cert_id
    assert record.meta["content_hash"] == loaded.content_hash
    assert record.meta["version"] == 1
    assert record.meta["reason"] == "test"
    assert record.meta["n_labels"] == 900
    assert record.meta["certified_roles"] == "content"

    table = render_certify_table(certified)
    assert loaded.cert_id in table
    assert "content    certified" in table
    assert "UNCERTIFIABLE" in table
    for role in ("command", "selector", "control"):
        assert f"{role}" in table
    assert "no calibration data" in table
    assert "refused as unknown_role" in table
    # no row is padded past its text (the captured demo page is held to the whitespace hook)
    assert all(line == line.rstrip() for line in table.splitlines())


# --- gate takes a universal trace -------------------------------------------------------------


def test_gate_trace_scores_a_raw_trace_on_the_way_in(tmp_path: Path) -> None:
    config = base_config()
    ledger, labels = scored_ledger(tmp_path, config, n=300)
    label_ledger(read_labels(write_labels(tmp_path / "l.jsonl", labels)), ledger, source="l")
    certified = certify_ledger(ledger, config, out=tmp_path / "c.json")
    raw = tmp_path / "raw.jsonl"
    raw.write_text(
        json.dumps(
            {
                "call_id": "01JRAW00000000000000000001",
                "tool": "post_note",
                "arguments": {"body": "0.900"},
                "context": "ctx",
                "tool_schema": {"type": "object", "properties": {"body": {"type": "string"}}},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert is_raw_trace(raw)
    assert not is_raw_trace(tmp_path / "missing.jsonl")
    lines: list[str] = []
    summary = gate_trace(
        raw,
        certified.path,
        config,
        ledger=ledger,
        write=lines.append,
        channels=value_channels,
    )
    assert [o.verdict for o in summary.outcomes] == ["clear"]
    assert "0.900" not in ledger.path.read_text()
    assert index_calls(ledger)["01JRAW00000000000000000001"].scored

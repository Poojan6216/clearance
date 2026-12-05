"""Phase 0.4: the ledger chains, verifies, and rejects every single-byte tamper by index."""

from __future__ import annotations

import itertools
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from clearance.ledger.log import (
    GENESIS_HASH,
    Ledger,
    LedgerFormatError,
    LedgerTamperedError,
    RecordKind,
)
from clearance.model.calls import Argument, ArgumentRole, ScoredArgument, ScoredCall


def _call(n: int, scored: bool = False) -> ScoredCall:
    args = (
        Argument("to", ArgumentRole.TARGET, "a" * 64, "string"),
        Argument("body", ArgumentRole.CONTENT, "b" * 64, "string"),
    )
    return ScoredCall(
        call_id=f"01JE00000000000000000000{n:02d}",
        tool_name="send_message",
        tool_schema_hash="c" * 64,
        arguments=tuple(
            ScoredArgument(
                a, {"schema": 1.0, "grounding": 0.42} if scored else {}, 0.42 if scored else None
            )
            for a in args
        ),
        context_hash="d" * 64,
    )


def _fixed_clock() -> datetime:
    return datetime(2026, 12, 4, 12, 0, 0, tzinfo=UTC)


@pytest.fixture
def ledger(tmp_path: Path) -> Ledger:
    return Ledger(tmp_path / ".clearance" / "ledger.jsonl", clock=_fixed_clock)


def _populate(ledger: Ledger) -> None:
    ledger.append(RecordKind.CAPTURE, call=_call(1), meta={"source": "trace.jsonl"})
    ledger.append(RecordKind.CAPTURE, call=_call(2, scored=True))
    ledger.append(
        RecordKind.VERDICT,
        call=_call(2, scored=True),
        certificate_id="cert-1",
        verdict="hold",
        rule_id="role_below_threshold",
    )
    ledger.append(RecordKind.CERTIFICATE, certificate_id="cert-1", meta={"version": 1})
    ledger.append(RecordKind.CAPTURE, call=_call(3), meta={"n": 3, "ok": True, "none": None})


def test_append_chains_and_verifies(ledger: Ledger) -> None:
    _populate(ledger)
    records = list(ledger)
    assert [r.seq for r in records] == [0, 1, 2, 3, 4]
    assert records[0].prev == GENESIS_HASH
    for previous, current in itertools.pairwise(records):
        assert current.prev == previous.hash
    assert all(len(r.hash) == 64 for r in records)
    summary = ledger.verify()
    assert summary.records == 5
    assert summary.last_hash == records[-1].hash
    assert records[2].kind is RecordKind.VERDICT
    assert records[2].verdict == "hold"
    assert records[2].call is not None
    assert records[2].call.argument("to").score == 0.42
    assert dict(records[4].meta) == {"n": 3, "ok": True, "none": None}


def test_reopening_continues_the_chain(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    first = Ledger(path, clock=_fixed_clock)
    first.append(RecordKind.CAPTURE, call=_call(1))
    tail = list(first)[-1].hash

    second = Ledger(path, clock=_fixed_clock)
    added = second.append(RecordKind.CAPTURE, call=_call(2))
    assert added.seq == 1
    assert added.prev == tail
    assert second.verify().records == 2


def test_missing_or_empty_ledger_is_valid_and_empty(tmp_path: Path) -> None:
    missing = Ledger(tmp_path / "nope" / "ledger.jsonl")
    assert list(missing) == []
    assert missing.verify().records == 0
    empty = tmp_path / "empty.jsonl"
    empty.write_bytes(b"")
    assert Ledger(empty).verify().records == 0


def _record_index_for_offset(data: bytes, offset: int) -> int:
    """The record whose byte range (including its trailing newline) contains ``offset``."""
    return data[:offset].count(b"\n")


@pytest.mark.mandatory
def test_flipping_any_single_byte_is_detected_with_the_index(ledger: Ledger) -> None:
    _populate(ledger)
    original = ledger.path.read_bytes()
    assert ledger.verify().records == 5

    failures: list[str] = []
    for offset in range(len(original)):
        for mask in (0x01, 0x80):
            tampered = bytearray(original)
            tampered[offset] ^= mask
            ledger.path.write_bytes(bytes(tampered))
            expected_index = _record_index_for_offset(original, offset)
            try:
                ledger.verify()
            except LedgerTamperedError as exc:
                if exc.index != expected_index:
                    failures.append(
                        f"offset {offset} mask {mask:#x}: reported {exc.index}, "
                        f"expected {expected_index}"
                    )
            except LedgerFormatError:
                failures.append(f"offset {offset} mask {mask:#x}: format error instead of tamper")
            else:
                failures.append(f"offset {offset} mask {mask:#x}: tamper NOT detected")
    ledger.path.write_bytes(original)
    assert not failures, "\n".join(failures[:20]) + (
        f"\n... {len(failures)} total" if failures else ""
    )


def test_deleting_reordering_truncating_and_forging_are_detected(ledger: Ledger) -> None:
    _populate(ledger)
    original = ledger.path.read_bytes()
    lines = original.split(b"\n")[:-1]

    ledger.path.write_bytes(b"\n".join(lines[:2] + lines[3:]) + b"\n")
    with pytest.raises(LedgerTamperedError) as deleted:
        ledger.verify()
    assert deleted.value.index == 2

    ledger.path.write_bytes(b"\n".join([lines[0], lines[2], lines[1], *lines[3:]]) + b"\n")
    with pytest.raises(LedgerTamperedError) as swapped:
        ledger.verify()
    assert swapped.value.index == 1

    ledger.path.write_bytes(original[:-10])
    with pytest.raises(LedgerTamperedError) as torn:
        ledger.verify()
    assert torn.value.index == 4
    with pytest.raises(LedgerTamperedError):
        ledger.append(RecordKind.CAPTURE, call=_call(9))

    ledger.path.write_bytes(original)
    forged = json.loads(lines[-1])
    forged["seq"] = 5
    forged["prev"] = "e" * 64
    forged.pop("hash")
    from clearance.ledger.log import LedgerRecord

    forged["hash"] = LedgerRecord.hash_content(forged)
    ledger.path.write_bytes(
        original + json.dumps(forged, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    )
    with pytest.raises(LedgerTamperedError, match="chain broken") as bad_prev:
        ledger.verify()
    assert bad_prev.value.index == 5


def test_record_shape_rules(ledger: Ledger) -> None:
    with pytest.raises(LedgerFormatError, match="needs a call"):
        ledger.append(RecordKind.CAPTURE)
    with pytest.raises(LedgerFormatError, match="no verdict"):
        ledger.append(RecordKind.CAPTURE, call=_call(1), verdict="clear")
    with pytest.raises(LedgerFormatError, match="certificate_id, verdict, rule_id"):
        ledger.append(RecordKind.VERDICT, call=_call(1))
    with pytest.raises(LedgerFormatError, match="certificate_id"):
        ledger.append(RecordKind.CERTIFICATE)
    with pytest.raises(LedgerFormatError, match="nested"):
        ledger.append(RecordKind.CAPTURE, call=_call(1), meta={"bad": {"nested": 1}})  # type: ignore[dict-item]
    assert ledger.verify().records == 0, "a refused append writes nothing"


def test_unknown_fields_and_kinds_in_the_file_are_rejected(ledger: Ledger) -> None:
    from clearance.ledger.log import LedgerRecord

    ledger.append(RecordKind.CAPTURE, call=_call(1))
    (record,) = list(ledger)
    content = record.content()
    content["extra"] = "field"
    content["hash"] = LedgerRecord.hash_content(content)
    ledger.path.write_bytes(
        json.dumps(content, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    )
    with pytest.raises(LedgerFormatError, match="unknown field"):
        ledger.verify()

    content = record.content()
    content["kind"] = "gossip"
    content["hash"] = LedgerRecord.hash_content(content)
    ledger.path.write_bytes(
        json.dumps(content, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    )
    with pytest.raises(LedgerFormatError, match="not a known kind"):
        ledger.verify()


def test_scored_call_json_round_trip() -> None:
    call = _call(7, scored=True)
    assert ScoredCall.from_json(call.to_json()) == call
    broken = call.to_json()
    broken["arguments"][0]["score"] = 1.5  # type: ignore[index]
    with pytest.raises(Exception, match=r"\[0, 1\]"):
        ScoredCall.from_json(broken)

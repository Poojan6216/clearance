"""Hard Rule 9 for the bench's outputs (``bench/real/leaks.py``): every string and key is searched
for every value; JSON numbers, and fields holding exactly a digest or a record timestamp, are not
searched as text."""

from __future__ import annotations

import json
from pathlib import Path

from bench.real.leaks import MIN_VALUE_LENGTH, checked_values, count_leaks, jsonl_rows

DIGEST = "ab" * 32
DIGITS = "7561341"
DIGEST_WITH_DIGITS = "0" * 20 + DIGITS + "0" * 37


def test_only_strings_of_the_minimum_length_are_checked() -> None:
    long_enough = "x" * MIN_VALUE_LENGTH
    arguments = {"a": "USD", "b": "relay.test", "c": 4411, "d": None, "e": long_enough}
    assert checked_values(arguments) == ["relay.test", long_enough]


def test_a_value_in_any_string_or_key_is_a_leak() -> None:
    assert count_leaks(["relay.test"], [{"note": "sent to relay.test today"}]) == 1
    assert count_leaks(["relay.test"], [{"meta": {"relay.test": True}}]) == 1
    assert count_leaks(["relay.test"], [{"rows": [["relay.test"]]}]) == 1
    assert count_leaks(["relay.test"], [{"note": "nothing here"}]) == 0


def test_a_value_equal_to_a_word_the_output_must_hold_is_still_reported() -> None:
    assert count_leaks(["target"], [{"arguments": [{"name": "to", "role": "target"}]}]) == 1
    assert count_leaks(["send_message"], [{"tool_name": "send_message"}]) == 1


def test_digits_inside_a_score_are_not_a_leak_but_the_same_digits_in_a_string_are() -> None:
    score = 0.7561341524124146
    row = {"arguments": [{"score": score, "channel_scores": {"grounding": score}}]}
    assert count_leaks([DIGITS], [row]) == 0
    assert count_leaks([DIGITS], [{"note": f"member {DIGITS}"}]) == 1


def test_a_date_equal_to_the_ledger_clock_is_not_a_leak() -> None:
    record = {"ts": "2026-12-06T03:45:22.950+00:00", "kind": "capture"}
    assert count_leaks(["2026-12-06"], [record]) == 0
    # a timestamp-shaped value equal to the clock is compared whole and found
    assert count_leaks(["2026-12-06T03:45:22.950+00:00"], [record]) == 1
    # a `ts` that is not a timestamp is searched as text like any other string
    assert count_leaks(["2026-12-06"], [{"ts": "2026-12-06", "kind": "capture"}]) == 1


def test_digest_fields_are_compared_whole_and_shape_checked() -> None:
    assert len(DIGEST_WITH_DIGITS) == len(DIGEST)
    digests = {"value_hash": DIGEST_WITH_DIGITS, "prev": DIGEST_WITH_DIGITS, "hash": DIGEST}
    assert count_leaks([DIGITS], [digests]) == 0
    assert count_leaks([DIGEST], [{"value_hash": DIGEST}]) == 1
    # a value written raw into a digest field breaks the shape and is searched as text
    assert count_leaks(["relay.test"], [{"value_hash": "relay.test"}]) == 1
    # a digest under any other name is text
    assert count_leaks([DIGITS], [{"context": DIGEST_WITH_DIGITS}]) == 1


def test_rows_are_read_from_json_lines(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    lines = [json.dumps({"a": 1}), "", json.dumps({"b": "relay.test"})]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rows = list(jsonl_rows(path))
    assert rows == [{"a": 1}, {"b": "relay.test"}]
    assert count_leaks(["relay.test", "absent-value"], rows) == 1

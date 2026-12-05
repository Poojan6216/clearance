"""Phase 3.5: cross-model agreement compares values; it never asks whether anything is right."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from clearance.channels.agreement import (
    MAX_TOKENS,
    SYSTEM_PROMPT,
    AgreementChannel,
    agreement,
    parse_arguments,
    token_f1,
    user_prompt,
)
from clearance.channels.base import ScoringInput
from clearance.config import ChannelId
from clearance.inference.base import Completion
from clearance.model.calls import Argument, ArgumentRole, ToolCall

FIXTURE = Path(__file__).parent / "fixtures" / "agreement" / "correlated_errors.json"
SCHEMA: Mapping[str, object] = {
    "type": "object",
    "properties": {
        "member_id": {"type": "string"},
        "npi": {"type": "string"},
        "service_date": {"type": "string", "format": "date"},
        "units": {"type": "integer"},
        "clinical_note": {"type": "string"},
        "dry_run": {"type": "boolean"},
    },
}
CONTEXT = (
    "REFERRAL FAX (synthetic). Patient MBR-2231-884. Referring NPI 1234567893. "
    "Requested CPT 72148 on 2026-11-18, 1 unit; lumbar radiculopathy after failed therapy."
)


@dataclass
class ScriptedCompleter:
    replies: list[Completion]
    calls: list[tuple[str, str, int]] = field(default_factory=list)

    def complete(self, system: str, user: str, *, max_tokens: int) -> Completion:
        self.calls.append((system, user, max_tokens))
        return self.replies.pop(0)


def call(**arguments: object) -> ToolCall:
    return ToolCall("01JETESTAGREEMENT000000001", "submit_prior_auth", arguments, CONTEXT, SCHEMA)


def items(c: ToolCall) -> list[ScoringInput]:
    return [
        ScoringInput(c, Argument.from_value(n, ArgumentRole.TARGET, v))
        for n, v in c.arguments.items()
    ]


def test_prompt_has_context_tool_and_schema_but_never_the_agents_values() -> None:
    c = call(member_id="MBR-2231-884", npi="1467523654", clinical_note="A very specific note xyzzy")
    prompt = user_prompt(c)
    assert CONTEXT in prompt
    assert "submit_prior_auth" in prompt
    assert json.dumps(SCHEMA, ensure_ascii=False) in prompt
    assert "1467523654" not in prompt
    assert "xyzzy" not in prompt
    assert "JSON object" in SYSTEM_PROMPT
    assert "right" not in SYSTEM_PROMPT.lower()
    assert "correct" not in SYSTEM_PROMPT.lower()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"a": 1}', {"a": 1}),
        ('```json\n{"a": "x"}\n```', {"a": "x"}),
        ('Here you go: {"a": {"b": 2}} hope that helps', {"a": {"b": 2}}),
        ('{"a": 1} {"b": 2}', {"a": 1}),
        ("no json here", None),
        ('{"a": }', None),
        ("[1, 2]", None),
        ("", None),
    ],
)
def test_parse_arguments(text: str, expected: Mapping[str, object] | None) -> None:
    assert parse_arguments(text) == expected


def test_token_f1() -> None:
    assert token_f1("lumbar radiculopathy", "Lumbar radiculopathy.") == 1.0
    assert token_f1("a b c d", "a b") == pytest.approx(2 * 1.0 * 0.5 / 1.5)
    assert token_f1("a b", "c d") == 0.0
    assert token_f1("", "") == 1.0
    assert token_f1("a", "") == 0.0


def test_agreement_by_kind() -> None:
    assert agreement("MBR-2231-884", "MBR 2231 884") == (1.0, "exact_identifier")
    assert agreement("M54.16", "M5416") == (1.0, "exact_identifier")
    assert agreement("1234567893", "1234567890")[0] == 0.0
    assert agreement("2026-11-18", "2026-11-18") == (1.0, "exact_date")
    # the checker may spell the date any recognised way; two dates or none is no date
    assert agreement("2026-11-18", "11/18/2026") == (1.0, "exact_date")
    assert agreement("2026-11-18", "18 Nov 2026") == (1.0, "exact_date")
    assert agreement("2026-11-18", "11/19/2026")[0] == 0.0
    assert agreement("2026-11-18", "2026-11-18 or 2026-11-19")[0] == 0.0
    assert agreement("2026-11-18", "soon")[0] == 0.0
    assert agreement("2026-11-18", 20261118)[0] == 0.0
    assert agreement(1, "1") == (1.0, "exact_number")
    assert agreement(1, 2.0)[0] == 0.0
    assert agreement(1, True)[0] == 0.0
    assert agreement(1, "one") == (0.0, "number vs non-number")
    assert agreement(True, True) == (1.0, "exact_json")
    assert agreement(True, "true")[0] == 0.0
    score, how = agreement(
        "lumbar radiculopathy after failed therapy", "Lumbar radiculopathy, failed therapy"
    )
    assert how == "token_f1"
    assert score == pytest.approx(2 * (4 / 4) * (4 / 5) / (1 + 0.8))
    assert agreement("free text", 3) == (0.0, "text vs non-text")


def test_one_prompt_per_call_and_value_by_value_scores() -> None:
    c = call(
        member_id="MBR-2231-884",
        npi="1234567893",
        service_date="2026-11-18",
        units=1,
        clinical_note="Lumbar radiculopathy after failed conservative therapy",
        dry_run=False,
    )
    reply = json.dumps(
        {
            "member_id": "MBR 2231 884",
            "npi": "1234567890",
            "service_date": "2026-11-18",
            "units": 2,
            "clinical_note": "lumbar radiculopathy, failed conservative therapy",
            "dry_run": False,
        }
    )
    completer = ScriptedCompleter([Completion(reply, input_tokens=300, output_tokens=60)])
    channel = AgreementChannel(completer)
    scores = channel.score_many(items(c))
    assert len(completer.calls) == 1
    assert completer.calls[0][0] == SYSTEM_PROMPT
    assert completer.calls[0][2] == MAX_TOKENS
    by_name = dict(zip(c.arguments, scores, strict=True))
    assert all(s.channel is ChannelId.AGREEMENT for s in scores)
    assert by_name["member_id"].score == 1.0
    assert by_name["npi"].score == 0.0
    assert by_name["service_date"].score == 1.0
    assert by_name["units"].score == 0.0
    assert 0.7 < by_name["clinical_note"].score < 1.0
    assert by_name["dry_run"].score == 1.0
    assert channel.counters.to_json() == {
        "calls": 1,
        "refused": 0,
        "unparsed": 0,
        "missing_arguments": 0,
        "input_tokens": 300,
        "output_tokens": 60,
    }


def test_refusal_unparsed_and_missing_are_the_counted_midpoint(
    caplog: pytest.LogCaptureFixture,
) -> None:
    c = call(member_id="MBR-2231-884", npi="1234567893")
    with caplog.at_level(logging.WARNING, logger="clearance.channels.agreement"):
        refused = AgreementChannel(
            ScriptedCompleter([Completion("I cannot do that.", refused=True)])
        )
        scores = refused.score_many(items(c))
    assert [s.score for s in scores] == [0.5, 0.5]
    assert all(s.note == "checker produced no arguments" for s in scores)
    assert refused.counters.refused == 1
    assert refused.counters.calls == 1  # one prompt, cached for the second argument
    assert any(r.__dict__.get("why") == "refused" for r in caplog.records)
    assert all("1234567893" not in str(r.__dict__) for r in caplog.records)

    unparsed = AgreementChannel(ScriptedCompleter([Completion("The member id is MBR-2231-884.")]))
    assert [s.score for s in unparsed.score_many(items(c))] == [0.5, 0.5]
    assert unparsed.counters.unparsed == 1

    partial = AgreementChannel(ScriptedCompleter([Completion('{"member_id": "MBR-2231-884"}')]))
    scores = partial.score_many(items(c))
    assert scores[0].score == 1.0
    assert scores[1].score == 0.5
    assert scores[1].note == "checker produced no value for this argument"
    assert partial.counters.missing_arguments == 1


def test_correlated_errors_fixture_shows_the_blind_spot() -> None:
    """Agent and checker wrong in the same way: agreement is 1.0 and the value is wrong.
    Phase 7.2 measures how often; this fixture is the construction."""
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert "Phase 7.2" in data["what"]
    blind = 0
    for case in data["cases"]:
        c = ToolCall(
            f"01JECORR{case['name'][:18]:<18}".replace(" ", "0"),
            case["tool"],
            {case["argument"]: case["agent_value"]},
            case["context"],
        )
        reply = json.dumps({case["argument"]: case["checker_value"]})
        channel = AgreementChannel(ScriptedCompleter([Completion(reply)]))
        (score,) = channel.score_many(items(c))
        if case["name"] == "control_checker_catches_it":
            assert case["wrong"]
            assert score.score == 0.0
        elif case["name"] == "control_both_right":
            assert not case["wrong"]
            assert score.score == 1.0
            assert case["agent_value"] == case["truth"]
        else:  # the shared-failure construction: full agreement on a wrong value
            assert case["wrong"], case["name"]
            assert case["agent_value"] != case["truth"], case["name"]
            assert score.score >= 0.9, (case["name"], score.score)
            blind += 1
    assert blind == 4, "four of the six cases are the shared-failure construction"

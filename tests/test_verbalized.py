"""Phase 3.1: the verbalized-confidence baseline parses what the model says and counts refusals."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from clearance.channels.base import ScoringInput
from clearance.channels.verbalized import (
    MAX_TOKENS,
    SYSTEM_PROMPT,
    VerbalizedChannel,
    parse_confidence,
    user_prompt,
)
from clearance.config import ChannelId, load_config_text
from clearance.inference.base import Completion
from clearance.model.calls import Argument, ArgumentRole, ToolCall

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench" / "results" / "verbalized-synthetic.json"


@dataclass
class ScriptedCompleter:
    replies: list[Completion]
    calls: list[tuple[str, str, int]] = field(default_factory=list)

    def complete(self, system: str, user: str, *, max_tokens: int) -> Completion:
        self.calls.append((system, user, max_tokens))
        return self.replies.pop(0)


def item(value: object = "MBR-2231-884") -> ScoringInput:
    call = ToolCall(
        call_id="01JETESTVERBALIZED00000001",
        tool_name="submit_prior_auth",
        arguments={"member_id": value},
        context="Referral fax: patient MBR-2231-884, CPT 72148.",
    )
    return ScoringInput(call, Argument.from_value("member_id", ArgumentRole.TARGET, value))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("87", 0.87),
        ("87%", 0.87),
        (" 87 % ", 0.87),
        ("100", 1.0),
        ("0", 0.0),
        ("0%", 0.0),
        ("Confidence: 87", 0.87),
        ("I'd say about 87% confident.", 0.87),
        ("0.87", 0.87),
        (".9", 0.9),
        ("1.0", 1.0),
        ("0.0", 0.0),
        ("My confidence is 0.42.", 0.42),
        ("confidence=55", 0.55),
        ("Roughly 60-70%", 0.7),  # the first explicit percent wins
        ("87.", 0.87),
        ("Confidence: 0.3.", 0.3),
        ("I am 95% sure, maybe 90%.", 0.95),
        ("1", 0.01),
        ("150", None),
        ("150%", None),
        ("no idea", None),
        ("", None),
        ("1234", None),
        ("0.5.1", None),
    ],
)
def test_parse_confidence(text: str, expected: float | None) -> None:
    got = parse_confidence(text)
    if expected is None:
        assert got is None
    else:
        assert got == pytest.approx(expected)


def test_prompt_carries_context_tool_argument_and_value_and_asks_for_a_percent() -> None:
    prompt = user_prompt(item())
    assert "Referral fax" in prompt
    assert "submit_prior_auth" in prompt
    assert "member_id" in prompt
    assert json.dumps("MBR-2231-884") in prompt
    assert "integer percent" in prompt
    assert "percent" in SYSTEM_PROMPT
    assert "number only" in SYSTEM_PROMPT


def test_score_is_the_stated_confidence() -> None:
    completer = ScriptedCompleter([Completion("87%", input_tokens=100, output_tokens=2)])
    channel = VerbalizedChannel(completer)
    score = channel.score(item())
    assert score.channel is ChannelId.VERBALIZED
    assert score.score == pytest.approx(0.87)
    assert score.components == {"parsed": 1.0, "stated": pytest.approx(0.87)}
    assert score.informative
    system, _user, max_tokens = completer.calls[0]
    assert system == SYSTEM_PROMPT
    assert max_tokens == MAX_TOKENS
    assert channel.counters.asked == 1
    assert channel.counters.input_tokens == 100
    assert channel.counters.output_tokens == 2


def test_refusal_scores_the_midpoint_and_is_counted(caplog: pytest.LogCaptureFixture) -> None:
    channel = VerbalizedChannel(
        ScriptedCompleter([Completion("I cannot help with that.", refused=True, output_tokens=7)])
    )
    with caplog.at_level(logging.WARNING, logger="clearance.channels.verbalized"):
        score = channel.score(item())
    assert score.score == 0.5
    assert not score.informative
    assert score.note == "model refused"
    assert score.components == {"parsed": 0.0}
    assert channel.counters.refused == 1
    assert channel.counters.uninformative == 1
    assert channel.counters.output_tokens == 7
    assert any(r.__dict__.get("why") == "refused" for r in caplog.records)
    # the log line names the call and argument but never the value
    for record in caplog.records:
        assert "MBR-2231-884" not in record.getMessage()
        assert "MBR-2231-884" not in str(record.__dict__)


def test_unparseable_reply_scores_the_midpoint_and_is_counted() -> None:
    channel = VerbalizedChannel(ScriptedCompleter([Completion("I'd rather not guess.")]))
    score = channel.score(item())
    assert score.score == 0.5
    assert score.note == "reply carried no confidence"
    assert channel.counters.unparsed == 1
    assert channel.counters.to_json() == {
        "asked": 1,
        "refused": 0,
        "unparsed": 1,
        "uninformative": 1,
        "input_tokens": 0,
        "output_tokens": 0,
    }


def test_score_many_asks_once_per_item_in_order() -> None:
    completer = ScriptedCompleter([Completion("10"), Completion("90"), Completion("50")])
    channel = VerbalizedChannel(completer)
    scores = channel.score_many([item("a"), item("b"), item("c")])
    assert [s.score for s in scores] == pytest.approx([0.1, 0.9, 0.5])
    assert [json.dumps(v) in c[1] for v, c in zip("abc", completer.calls, strict=True)] == [
        True
    ] * 3
    assert channel.counters.asked == 3


def test_verbalized_is_in_no_default_channel_list() -> None:
    """It exists to be beaten (BUILD_SPEC 3.1). The example config and the init template agree."""
    from clearance.project import render_config

    for text in (
        (ROOT / "clearance.yaml.example").read_text(encoding="utf-8"),
        render_config(None),
    ):
        config = load_config_text(text, source="<default>")
        for role in ArgumentRole:
            assert ChannelId.VERBALIZED not in config.channels.for_role(role), role


def test_config_warns_when_verbalized_is_listed(caplog: pytest.LogCaptureFixture) -> None:
    text = (ROOT / "clearance.yaml.example").read_text(encoding="utf-8")
    text = text.replace("content:    [grounding]", "content:    [grounding, verbalized]")
    with caplog.at_level(logging.WARNING, logger="clearance.config"):
        config = load_config_text(text, source="<test>")
    assert ChannelId.VERBALIZED in config.channels.content
    assert any("exists to be beaten" in r.getMessage() for r in caplog.records)


def test_synthetic_study_is_committed_and_says_what_it_is() -> None:
    report = json.loads(RESULTS.read_text(encoding="utf-8"))
    assert report["study"] == "verbalized-synthetic"
    assert "Not a measurement of any real model" in report["what_this_measures"]
    cells = report["cells"]
    assert len(cells) == 12
    for cell in cells:
        design = cell["design_auroc"]
        channel = cell["channel"]
        counters = cell["counters"]
        assert counters["asked"] == cell["n"]
        assert counters["uninformative"] == counters["refused"] + counters["unparsed"]
        if cell["refusal_rate"] == 0.0:
            # the prompt-and-parse path is lossless up to integer-percent rounding
            assert counters["uninformative"] == 0
            assert abs(cell["channel_minus_raw"]) < 0.01
            assert abs(channel["auroc"] - design) < 0.03
        else:
            assert counters["refused"] > 0
            # a refusal lands at 0.5 and so costs the baseline separation
            assert cell["channel_minus_raw"] < 0.0
    summary = report["summary"]
    assert summary["max_abs_loss_without_refusals"] < 0.01
    assert summary["mean_loss_with_refusals"] < 0.0
    assert summary["all_uninformative_counted"] is True

"""Phase 3.1: the channel interface."""

from __future__ import annotations

import math
from typing import ClassVar

import pytest

from clearance.channels.base import (
    UNINFORMATIVE,
    Channel,
    ChannelScore,
    ScoringInput,
    scoring_inputs,
)
from clearance.config import ChannelId
from clearance.errors import AssumptionViolationError
from clearance.model.calls import Argument, ArgumentRole, ToolCall

SECRET_VALUE = "MBR-9999-SECRET"
SECRET_CONTEXT = "fax says MBR-9999-SECRET"


def call() -> ToolCall:
    return ToolCall(
        call_id="01JETESTCALL00000000000001",
        tool_name="submit_prior_auth",
        arguments={"member_id": SECRET_VALUE, "units": 2},
        context=SECRET_CONTEXT,
        tool_schema={
            "type": "object",
            "properties": {"member_id": {"type": "string"}, "units": {"type": "integer"}},
        },
    )


def member_id() -> Argument:
    return Argument.from_value("member_id", ArgumentRole.TARGET, SECRET_VALUE)


class Constant(Channel):
    channel_id: ClassVar[ChannelId] = ChannelId.SCHEMA

    def __init__(self, value: float) -> None:
        self.value = value
        self.seen: list[str] = []

    def score(self, item: ScoringInput) -> ChannelScore:
        self.seen.append(item.name)
        return ChannelScore(self.channel_id, self.value)


def test_scoring_input_looks_the_value_up_from_the_call() -> None:
    item = ScoringInput(call(), member_id())
    assert item.value == SECRET_VALUE
    assert item.name == "member_id"
    assert item.role is ArgumentRole.TARGET
    assert item.context == SECRET_CONTEXT
    assert item.property_schema == {"type": "string"}
    assert item.tool_schema is not None


def test_scoring_input_repr_hides_value_and_context() -> None:
    text = repr(ScoringInput(call(), member_id()))
    assert SECRET_VALUE not in text
    assert SECRET_CONTEXT not in text
    assert "member_id" in text


def test_scoring_input_refuses_an_argument_that_is_not_on_the_call() -> None:
    stray = Argument.from_value("npi", ArgumentRole.CREDENTIAL, "1234567893")
    with pytest.raises(AssumptionViolationError, match="not on call"):
        ScoringInput(call(), stray)


def test_property_schema_is_none_without_a_schema() -> None:
    bare = ToolCall("01JETESTCALL00000000000002", "t", {"x": 1})
    item = ScoringInput(bare, Argument.from_value("x", ArgumentRole.SELECTOR, 1))
    assert item.property_schema is None
    assert item.tool_schema is None


@pytest.mark.parametrize("bad", [-0.01, 1.01, math.nan, True])
def test_channel_score_outside_unit_interval_raises(bad: float) -> None:
    with pytest.raises(AssumptionViolationError):
        ChannelScore(ChannelId.SCHEMA, bad)


def test_channel_score_components_are_checked_and_frozen() -> None:
    with pytest.raises(AssumptionViolationError, match="component 'exact'"):
        ChannelScore(ChannelId.GROUNDING, 0.5, {"exact": 1.5})
    ok = ChannelScore(ChannelId.GROUNDING, 0.4, {"embed": 0.4, "exact": 0.0})
    assert list(ok.components) == ["embed", "exact"]
    with pytest.raises(TypeError):
        ok.components["exact"] = 1.0  # type: ignore[index]
    assert ok.score == 0.4


def test_informative_flag() -> None:
    assert ChannelScore(ChannelId.SCHEMA, 1.0).informative
    assert ChannelScore(ChannelId.SCHEMA, 0.5).informative  # a real 0.5 with no note is a score
    assert not ChannelScore(
        ChannelId.SCHEMA, UNINFORMATIVE, note="no validator applies"
    ).informative


def test_uninformative_requires_a_note() -> None:
    channel = Constant(1.0)
    score = channel.uninformative("nothing to say", parsed=0.0)
    assert score.score == 0.5
    assert score.note == "nothing to say"
    assert score.components == {"parsed": 0.0}
    with pytest.raises(AssumptionViolationError, match="must carry a note"):
        channel.uninformative("")


def test_score_many_defaults_to_one_at_a_time_in_order() -> None:
    channel = Constant(0.7)
    c = call()
    items = scoring_inputs(
        c,
        [member_id(), Argument.from_value("units", ArgumentRole.CONTROL, 2)],
    )
    scores = channel.score_many(items)
    assert [s.score for s in scores] == [0.7, 0.7]
    assert channel.seen == ["member_id", "units"]
    assert all(s.channel is ChannelId.SCHEMA for s in scores)


def test_channel_is_abstract() -> None:
    with pytest.raises(TypeError):
        Channel()  # type: ignore[abstract]

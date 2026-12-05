"""Phase 0.3: the call model enforces its invariants and never carries values."""

from __future__ import annotations

import math

import pytest

from clearance.errors import AssumptionViolationError
from clearance.model.calls import (
    Argument,
    ArgumentRole,
    ScoredArgument,
    ScoredCall,
    ToolCall,
    hash_value,
    json_type_of,
)


def _arg(name: str = "to", role: ArgumentRole = ArgumentRole.TARGET) -> Argument:
    return Argument.from_value(name, role, "value-" + name)


def test_tool_call_requires_id_and_name() -> None:
    with pytest.raises(AssumptionViolationError, match="call_id"):
        ToolCall(call_id="", tool_name="t", arguments={})
    with pytest.raises(AssumptionViolationError, match="tool_name"):
        ToolCall(call_id="x", tool_name="", arguments={})


def test_tool_call_repr_hides_arguments_and_context() -> None:
    call = ToolCall(
        call_id="01J", tool_name="send", arguments={"to": "SECRET-VALUE"}, context="SECRET-CTX"
    )
    text = repr(call)
    assert "SECRET-VALUE" not in text
    assert "SECRET-CTX" not in text
    assert "send" in text


def test_hashes_are_canonical() -> None:
    assert hash_value({"b": 1, "a": 2}) == hash_value({"a": 2, "b": 1})
    assert hash_value("x") != hash_value("y")
    assert len(hash_value(None)) == 64
    none_schema = ToolCall(call_id="1", tool_name="t", arguments={})
    assert none_schema.tool_schema_hash == hash_value(None)
    with pytest.raises(ValueError, match="JSON compliant"):
        hash_value(float("nan"))


def test_json_type_of() -> None:
    assert json_type_of(None) == "null"
    assert json_type_of(True) == "boolean"
    assert json_type_of(3) == "integer"
    assert json_type_of(3.0) == "number"
    assert json_type_of("s") == "string"
    assert json_type_of([1]) == "array"
    assert json_type_of({"a": 1}) == "object"


@pytest.mark.parametrize("bad", [-0.01, 1.01, math.nan, "0.5", True])
def test_scores_outside_unit_interval_raise(bad: object) -> None:
    with pytest.raises(AssumptionViolationError, match=r"\[0, 1\]"):
        ScoredArgument(_arg(), {"schema": bad}, 0.5)  # type: ignore[dict-item]
    with pytest.raises(AssumptionViolationError, match=r"\[0, 1\]"):
        ScoredArgument(_arg(), {}, bad)  # type: ignore[arg-type]


def test_boundary_scores_are_accepted_and_channels_are_frozen() -> None:
    scored = ScoredArgument(_arg(), {"schema": 1.0, "grounding": 0.0}, 0.0)
    assert scored.is_scored
    assert scored.score == 0.0
    assert list(scored.channel_scores) == ["grounding", "schema"]
    with pytest.raises(TypeError):
        scored.channel_scores["schema"] = 0.5  # type: ignore[index]


def test_unscored_call_from_tool_call() -> None:
    call = ToolCall(
        call_id="01J",
        tool_name="send_message",
        arguments={"to": "ops", "body": "hi"},
        context="the user asked to notify ops",
    )
    args = (_arg("body", ArgumentRole.CONTENT), _arg("to"))
    scored = ScoredCall.unscored(call, args)
    assert scored.call_id == "01J"
    assert scored.tool_name == "send_message"
    assert scored.context_hash == call.context_hash
    assert scored.tool_schema_hash == call.tool_schema_hash
    assert not scored.is_scored
    assert all(a.score is None and not a.channel_scores for a in scored.arguments)
    assert scored.roles_present == {ArgumentRole.TARGET, ArgumentRole.CONTENT}
    assert scored.argument("to").role is ArgumentRole.TARGET
    with pytest.raises(KeyError):
        scored.argument("missing")
    assert "ops" not in repr(scored)
    assert "notify" not in repr(scored)


def test_duplicate_argument_names_raise() -> None:
    with pytest.raises(AssumptionViolationError, match="duplicate"):
        ScoredCall(
            call_id="1",
            tool_name="t",
            tool_schema_hash="h",
            arguments=(ScoredArgument(_arg(), {}, None), ScoredArgument(_arg(), {}, None)),
            context_hash="c",
        )

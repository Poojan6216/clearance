"""Phase 3.3: the allow-list channel; a control role without an allow-list is a config error."""

from __future__ import annotations

import logging
from collections.abc import Mapping

import pytest

from clearance.channels.allowlist import AllowlistChannel, allowlist_key, schema_enum
from clearance.channels.base import ChannelError, ScoringInput
from clearance.config import ChannelId, ConfigError, dump_config, load_config_text
from clearance.model.calls import Argument, ArgumentRole, ToolCall
from tests.fixtures.configs import BASE_CONFIG_TEXT, base_config

SCHEMA: Mapping[str, object] = {
    "type": "object",
    "properties": {
        "priority": {"type": "string", "enum": ["routine", "urgent"]},
        "units": {"type": "integer"},
        "dry_run": {"type": "boolean"},
        "payer": {"type": "string", "const": "acme-health"},
        "note": {"type": "string"},
    },
}


def item(
    name: str,
    value: object,
    role: ArgumentRole = ArgumentRole.CONTROL,
    schema: Mapping[str, object] | None = SCHEMA,
    tool: str = "submit_prior_auth",
) -> ScoringInput:
    call = ToolCall(
        call_id="01JETESTALLOWLIST000000001",
        tool_name=tool,
        arguments={name: value},
        context="",
        tool_schema=schema,
    )
    return ScoringInput(call, Argument.from_value(name, role, value))


def test_schema_enum_and_const() -> None:
    assert schema_enum(item("priority", "routine")) == ["routine", "urgent"]
    assert schema_enum(item("payer", "acme-health")) == ["acme-health"]
    assert schema_enum(item("units", 1)) is None
    assert schema_enum(item("units", 1, schema=None)) is None


def test_enum_membership_is_exact() -> None:
    channel = AllowlistChannel()
    hit = channel.score(item("priority", "urgent"))
    assert hit.channel is ChannelId.ALLOWLIST
    assert hit.score == 1.0
    assert hit.components["in_set"] == 1.0
    assert hit.note == "in the allow-list (schema enum)"
    for wrong in ("stat", "Urgent", " urgent", "urgent ", None, 1):
        miss = channel.score(item("priority", wrong))
        assert miss.score == 0.0, wrong
        assert miss.note == "not in the allow-list (schema enum)"
    assert channel.score(item("payer", "acme-health")).score == 1.0
    assert channel.score(item("payer", "acme")).score == 0.0


def test_declared_sets_from_config_and_union_with_enum() -> None:
    channel = AllowlistChannel(
        {
            allowlist_key("submit_prior_auth", "units"): [1, 2, 3, 4],
            allowlist_key("submit_prior_auth", "dry_run"): [True, False],
            allowlist_key("submit_prior_auth", "priority"): ["stat"],
        }
    )
    assert channel.score(item("units", 2)).score == 1.0
    assert channel.score(item("units", 5)).score == 0.0
    assert channel.score(item("units", "2")).score == 0.0  # the string "2" is not the integer 2
    assert channel.score(item("units", 2.0)).score == 0.0  # nor is 2.0, canonically "2.0"
    assert channel.score(item("dry_run", True)).score == 1.0
    assert channel.score(item("dry_run", "true")).score == 0.0
    both = channel.score(item("priority", "stat"))
    assert both.score == 1.0
    assert both.note == "in the allow-list (schema enum, channels.allowlists)"
    assert channel.score(item("priority", "urgent")).score == 1.0
    # a declared set for another tool does not leak across tools
    other = item("units", 2, ArgumentRole.SELECTOR, tool="other_tool", schema=None)
    assert channel.score(other).score == 0.5


def test_control_role_without_an_allowlist_is_a_config_error() -> None:
    channel = AllowlistChannel()
    with pytest.raises(ChannelError) as info:
        channel.score(item("units", 1))
    message = str(info.value)
    assert "control" in message
    assert "channels.allowlists" in message
    assert "'submit_prior_auth.units'" in message
    assert "enum" in message
    assert "1" not in message.split("key")[0].split("role")[-1]  # the value is not quoted back


def test_other_roles_without_an_allowlist_score_the_logged_midpoint_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    channel = AllowlistChannel()
    with caplog.at_level(logging.INFO, logger="clearance.channels.allowlist"):
        first = channel.score(item("note", "Lumbar radiculopathy", ArgumentRole.CONTENT))
        second = channel.score(item("note", "Migraine", ArgumentRole.CONTENT))
    assert first.score == second.score == 0.5
    assert first.note == "no allow-list declared"
    assert not first.informative
    records = [
        r for r in caplog.records if r.__dict__.get("event") == "channels.allowlist.uninformative"
    ]
    assert len(records) == 1
    assert records[0].__dict__["argument"] == "note"
    assert "Lumbar" not in str(records[0].__dict__)


def test_from_config_reads_channels_allowlists() -> None:
    config = base_config(
        **{
            "combine: min": (
                "  combine: min\n"
                "  allowlists:\n"
                "    submit_prior_auth.units: [1, 2, 3]\n"
                "    submit_prior_auth.dry_run: [true, false]\n"
                "    send_message.channel: [email, fax]\n"
            )
        }
    )
    assert config.channels.allowlists["submit_prior_auth.units"] == (1, 2, 3)
    channel = AllowlistChannel.from_config(config)
    assert channel.score(item("units", 3, schema=None)).score == 1.0
    assert channel.score(item("units", 4, schema=None)).score == 0.0
    assert channel.score(item("dry_run", False, schema=None)).score == 1.0
    assert channel.score(item("channel", "fax", tool="send_message", schema=None)).score == 1.0
    assert channel.score(item("channel", "sms", tool="send_message", schema=None)).score == 0.0


@pytest.mark.parametrize(
    ("block", "field", "message"),
    [
        ("    units: [1, 2]\n", "channels.allowlists", "must be 'tool.argument'"),
        ("    submit_prior_auth.: [1]\n", "channels.allowlists", "must be 'tool.argument'"),
        ("    .units: [1]\n", "channels.allowlists", "must be 'tool.argument'"),
        ("    submit_prior_auth.units: []\n", "channels.allowlists", "is empty"),
        ("    submit_prior_auth.units: [1, 2, 1]\n", "channels.allowlists", "more than once"),
        ("    submit_prior_auth.units: [[1]]\n", "channels.allowlists", ""),
        ("    submit_prior_auth.units: 3\n", "channels.allowlists", ""),
    ],
)
def test_malformed_allowlists_are_config_errors(block: str, field: str, message: str) -> None:
    text = BASE_CONFIG_TEXT.replace("  combine: min\n", "  combine: min\n  allowlists:\n" + block)
    with pytest.raises(ConfigError) as info:
        load_config_text(text, source="<test>")
    assert any(issue.field.startswith(field) for issue in info.value.issues), info.value
    assert message in str(info.value)
    # the problem is located on or below the allowlists line
    allow_line = next(
        i for i, line in enumerate(text.splitlines(), start=1) if "allowlists:" in line
    )
    assert all(issue.line is None or issue.line >= allow_line for issue in info.value.issues)


def test_allowlists_are_in_the_channel_hash_but_an_empty_one_leaves_it_unchanged() -> None:
    plain = base_config()
    explicit_empty = base_config(**{"combine: min": "  combine: min\n  allowlists: {}\n"})
    declared = base_config(
        **{"combine: min": "  combine: min\n  allowlists:\n    submit_prior_auth.units: [1, 2]\n"}
    )
    changed = base_config(
        **{"combine: min": "  combine: min\n  allowlists:\n    submit_prior_auth.units: [1, 3]\n"}
    )
    assert plain.channel_config_hash() == explicit_empty.channel_config_hash()
    assert declared.channel_config_hash() != plain.channel_config_hash()
    assert changed.channel_config_hash() != declared.channel_config_hash()
    assert plain.role_assignment_hash() == declared.role_assignment_hash()


def test_allowlists_round_trip_through_dump_config() -> None:
    declared = base_config(
        **{
            "combine: min": (
                "  combine: min\n"
                "  allowlists:\n"
                "    submit_prior_auth.units: [1, 2]\n"
                "    submit_prior_auth.dry_run: [true, false]\n"
                "    send_message.channel: [email, null]\n"
            )
        }
    )
    again = load_config_text(dump_config(declared), source="<dump>")
    assert again == declared
    assert again.channel_config_hash() == declared.channel_config_hash()

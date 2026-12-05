"""Phase 3.6: per-role combination is fixed before calibration and hashed into the certificate."""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import ClassVar

import numpy as np
import pytest

from clearance.channels.base import Channel, ChannelError, ChannelScore, ScoringInput
from clearance.channels.combine import combine, combine_under, score_call
from clearance.config import ChannelId, ChannelsConfig, CombineRule, ConfigError, load_config_text
from clearance.gate.engine import decide
from clearance.model.calls import Argument, ArgumentRole, ToolCall
from clearance.model.certificate import ConfigDriftError, build_certificate
from clearance.stats.mondrian import calibrate_roles
from clearance.stats.synthetic import BinormalModel
from tests.fixtures.configs import BASE_CONFIG_TEXT, base_config

S = ChannelId.SCHEMA
G = ChannelId.GROUNDING
A = ChannelId.AGREEMENT


def test_min_mean_and_weighted() -> None:
    scores = {S: 1.0, G: 0.4, A: 0.7}
    assert combine(scores, CombineRule.MIN) == 0.4
    assert combine(scores, CombineRule.MEAN) == pytest.approx(0.7)
    weights = {S: 1.0, G: 2.0, A: 1.0}
    assert combine(scores, CombineRule.WEIGHTED, weights) == pytest.approx((1.0 + 0.8 + 0.7) / 4)
    # weights are renormalised over the channels that scored
    assert combine({G: 0.4}, CombineRule.WEIGHTED, weights) == 0.4
    assert combine({S: 0.3}, CombineRule.MIN) == 0.3


def test_combine_refuses_what_it_cannot_combine() -> None:
    with pytest.raises(ChannelError, match="no channel scores"):
        combine({}, CombineRule.MIN)
    with pytest.raises(ChannelError, match=r"outside \[0, 1\]"):
        combine({S: 1.2}, CombineRule.MIN)
    with pytest.raises(ChannelError, match=r"no channels\.weights"):
        combine({S: 0.5}, CombineRule.WEIGHTED)
    with pytest.raises(ChannelError, match="gives no weight to grounding"):
        combine({S: 0.5, G: 0.5}, CombineRule.WEIGHTED, {S: 1.0})


def test_config_requires_a_weight_for_every_listed_channel() -> None:
    text = BASE_CONFIG_TEXT.replace(
        "  combine: min\n", "  combine: weighted\n  weights: { schema: 1, grounding: 2 }\n"
    )
    with pytest.raises(ConfigError, match="gives no weight to agreement, allowlist"):
        load_config_text(text, source="<weighted>")
    text = BASE_CONFIG_TEXT.replace(
        "  combine: min\n",
        "  combine: weighted\n  weights: { schema: 1, grounding: 2, agreement: 1, allowlist: 1 }\n",
    )
    config = load_config_text(text, source="<weighted>")
    assert combine_under(config.channels, {S: 1.0, G: 0.1}) == pytest.approx((1.0 + 0.2) / 3)


class Fixed(Channel):
    """Scores every argument with one number and remembers what it was asked."""

    channel_id: ClassVar[ChannelId] = ChannelId.SCHEMA

    def __init__(self, channel_id: ChannelId, value: float) -> None:
        self.channel_id = channel_id  # type: ignore[misc]
        self.value = value
        self.asked: list[str] = []

    def score(self, item: ScoringInput) -> ChannelScore:
        self.asked.append(item.name)
        return ChannelScore(self.channel_id, self.value, {}, "")

    def score_many(self, items: Iterable[ScoringInput]) -> list[ChannelScore]:
        return [self.score(i) for i in items]


def channels_config(**overrides: str) -> ChannelsConfig:
    return base_config(**overrides).channels


CALL = ToolCall(
    "01JECOMBINE000000000000001",
    "send_message",
    {"to": "ops@relay.example", "body": "hello", "dry_run": False},
    "ticket 7 from ops@relay.example",
)
ARGUMENTS = (
    Argument.from_value("to", ArgumentRole.TARGET, "ops@relay.example"),
    Argument.from_value("body", ArgumentRole.CONTENT, "hello"),
    Argument.from_value("dry_run", ArgumentRole.CONTROL, False),
)


def test_score_call_runs_each_channel_once_per_call_and_combines_per_role() -> None:
    config = (
        channels_config()
    )  # target: schema, grounding, agreement; content: grounding; control: allowlist
    schema = Fixed(ChannelId.SCHEMA, 1.0)
    grounding = Fixed(ChannelId.GROUNDING, 0.3)
    agreement = Fixed(ChannelId.AGREEMENT, 0.9)
    allowlist = Fixed(ChannelId.ALLOWLIST, 1.0)
    scored = score_call(
        CALL,
        ARGUMENTS,
        {
            ChannelId.SCHEMA: schema,
            ChannelId.GROUNDING: grounding,
            ChannelId.AGREEMENT: agreement,
            ChannelId.ALLOWLIST: allowlist,
        },
        config,
    )
    assert scored.call_id == CALL.call_id
    assert scored.context_hash == CALL.context_hash
    assert scored.argument("to").channel_scores == {
        "agreement": 0.9,
        "grounding": 0.3,
        "schema": 1.0,
    }
    assert scored.argument("to").score == 0.3  # min
    assert scored.argument("body").channel_scores == {"grounding": 0.3}
    assert scored.argument("dry_run").channel_scores == {"allowlist": 1.0}
    assert scored.is_scored
    assert grounding.asked == ["to", "body"]  # one batch per channel over the call
    assert allowlist.asked == ["dry_run"]
    assert "ops@relay.example" not in json.dumps(scored.to_json())
    assert "hello" not in json.dumps(scored.to_json())


def test_score_call_refuses_a_missing_channel_rather_than_skipping_it() -> None:
    config = channels_config()
    with pytest.raises(ChannelError, match="agreement, allowlist, grounding"):
        score_call(CALL, ARGUMENTS, {ChannelId.SCHEMA: Fixed(ChannelId.SCHEMA, 1.0)}, config)


def test_certificate_under_min_is_refused_by_a_gate_configured_for_mean() -> None:
    """The Phase 3.6 Verify, through the gate itself: the refusal names ``channels.combine``."""
    config = base_config()
    rng = np.random.default_rng(36)
    scores, labels = BinormalModel(0.02, 0.97).sample(rng, 3000)
    result = calibrate_roles(
        {ArgumentRole.TARGET: (scores, labels)},
        config.roles.as_mapping(),
        config.delta,
        allocation=config.delta_allocation,
        risk=config.risk,
    )
    certificate = build_certificate(
        result, config, calibration_window=("2026-12-01T00:00:00Z", "2026-12-02T00:00:00Z")
    )
    assert certificate.channel_config is not None
    assert certificate.channel_config["combine"] == "min"
    call = score_call(
        ToolCall(
            "01JECOMBINE000000000000002", "send_message", {"to": "a@b.example"}, "a@b.example"
        ),
        (Argument.from_value("to", ArgumentRole.TARGET, "a@b.example"),),
        {
            ChannelId.SCHEMA: Fixed(ChannelId.SCHEMA, 1.0),
            ChannelId.GROUNDING: Fixed(ChannelId.GROUNDING, 1.0),
            ChannelId.AGREEMENT: Fixed(ChannelId.AGREEMENT, 1.0),
        },
        config.channels,
    )
    assert decide(call, certificate, config).verdict.value == "clear"
    mean = base_config(**{"combine: min": "  combine: mean"})
    with pytest.raises(ConfigDriftError) as info:
        decide(call, certificate, mean)
    assert info.value.fields == (("channels.combine", '"min"', '"mean"'),)
    assert "channels.combine" in str(info.value)
    # the serialised certificate carries the snapshot, and it must hash to channel_config_hash
    reloaded = type(certificate).loads(certificate.dumps())
    assert reloaded.channel_config == certificate.channel_config

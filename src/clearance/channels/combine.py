"""Per-role channel combination, fixed before calibration (Phase 3.6).

A role's channels each give one score in [0, 1]. ``combine`` makes them the one score the
role's threshold is compared with, by the rule in ``channels.combine``: ``min`` (a value is
only as trustworthy as its weakest evidence), ``mean``, or ``weighted`` with
``channels.weights`` renormalised over the channels that scored. The rule and the weights are
part of the channel configuration snapshot every certificate carries, so a certificate
calibrated under one rule is refused by a gate running another, naming the field. Changing the
rule after calibration is recalibration (Hard Rule 8).

``score_call`` is the scoring pass: each argument is scored by the channels its role lists,
one batch per channel over the call, and the combined scores go into a value-free
``ScoredCall`` for the ledger. No model is asked whether anything is right (Hard Rule 1).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from clearance.channels.base import Channel, ChannelError, ChannelScore, ScoringInput
from clearance.config import ChannelId, ChannelsConfig, CombineRule
from clearance.model.calls import Argument, ScoredArgument, ScoredCall, ToolCall


def combine(
    scores: Mapping[ChannelId, float],
    rule: CombineRule,
    weights: Mapping[ChannelId, float] | None = None,
) -> float:
    """One score from a role's channel scores under ``rule``. Raises on nothing to combine."""
    if not scores:
        raise ChannelError(
            "no channel scores to combine; an argument no channel scored cannot be gated"
        )
    for channel, value in scores.items():
        if not 0.0 <= value <= 1.0:
            raise ChannelError(f"channel {channel.value!r} scored {value!r}, outside [0, 1]")
    values = list(scores.values())
    if rule is CombineRule.MIN:
        return min(values)
    if rule is CombineRule.MEAN:
        return sum(values) / len(values)
    if weights is None:
        raise ChannelError("channels.combine is 'weighted' but no channels.weights were given")
    unweighted = sorted(c.value for c in scores if c not in weights)
    if unweighted:
        raise ChannelError(
            f"channels.weights gives no weight to {', '.join(unweighted)}; every channel that "
            "scores needs a positive weight under combine: weighted"
        )
    total = sum(weights[c] for c in scores)
    if total <= 0.0:
        raise ChannelError("channels.weights over the channels that scored sum to nothing")
    return min(1.0, max(0.0, sum(weights[c] * v for c, v in scores.items()) / total))


def combine_under(config: ChannelsConfig, scores: Mapping[ChannelId, float]) -> float:
    return combine(scores, config.combine, config.weights)


def score_call(
    call: ToolCall,
    arguments: Sequence[Argument],
    channels: Mapping[ChannelId, Channel],
    config: ChannelsConfig,
) -> ScoredCall:
    """Score ``arguments`` of ``call`` with their roles' channels and combine per argument.

    Every channel a role lists must be present in ``channels``; a missing one is a
    ``ChannelError`` naming it, never a silent skip, because the certificate was calibrated on
    all of them. Channels are run as one batch per channel over the call.
    """
    needed: dict[ChannelId, list[Argument]] = {}
    for argument in arguments:
        for channel_id in config.for_role(argument.role):
            needed.setdefault(channel_id, []).append(argument)
    missing = sorted(c.value for c in needed if c not in channels)
    if missing:
        raise ChannelError(
            f"channel(s) {', '.join(missing)} are configured for roles on call {call.call_id} "
            "but no channel instance was given for them; the certificate was calibrated on "
            "every configured channel, so none can be skipped"
        )
    per_argument: dict[str, dict[ChannelId, float]] = {a.name: {} for a in arguments}
    for channel_id, needing in needed.items():
        items = [ScoringInput(call, a) for a in needing]
        results: list[ChannelScore] = channels[channel_id].score_many(items)
        if len(results) != len(items):
            raise ChannelError(
                f"channel {channel_id.value!r} returned {len(results)} scores for {len(items)} "
                f"arguments on call {call.call_id}"
            )
        for argument, result in zip(needing, results, strict=True):
            per_argument[argument.name][channel_id] = result.score
    scored = tuple(
        ScoredArgument(
            argument,
            {c.value: v for c, v in per_argument[argument.name].items()},
            combine_under(config, per_argument[argument.name]),
        )
        for argument in arguments
    )
    return ScoredCall(
        call_id=call.call_id,
        tool_name=call.tool_name,
        tool_schema_hash=call.tool_schema_hash,
        arguments=scored,
        context_hash=call.context_hash,
    )

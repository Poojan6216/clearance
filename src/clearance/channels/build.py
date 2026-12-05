"""The channel instances a configuration asks for, and nothing it does not (Phase 4.2).

``clearance gate`` over a scored trace needs no channels: the trace carries the scores. The MCP
proxy and the in-process middleware score live calls, so they need one instance per channel id
that any role lists. Those are built here, from the ``channels`` and ``inference`` sections, so
the proxy, the middleware and the benchmark construct channels the same way.

A channel no role lists is not built: a configuration without ``agreement`` never loads the
checker, and one without ``grounding`` never loads the embedder. ``verbalized`` is built only if
a role lists it, which the configuration loader already warns about: it is a baseline.
"""

from __future__ import annotations

from collections.abc import Callable

from clearance.channels.agreement import AgreementChannel
from clearance.channels.allowlist import AllowlistChannel
from clearance.channels.base import Channel
from clearance.channels.grounding import GroundingChannel
from clearance.channels.schema import SchemaChannel
from clearance.channels.verbalized import VerbalizedChannel
from clearance.config import ChannelId, ClearanceConfig, ModelSpec
from clearance.inference.base import Completer, Embedder
from clearance.inference.embeddings import load_embedder
from clearance.inference.providers import make_completer
from clearance.logs import get_logger
from clearance.model.calls import ArgumentRole

log = get_logger("channels.build")


def channels_in_use(config: ClearanceConfig) -> tuple[ChannelId, ...]:
    """Every channel id some role lists, in ``ChannelId`` order."""
    used = {c for role in ArgumentRole for c in config.channels.for_role(role)}
    return tuple(c for c in ChannelId if c in used)


def build_channels(
    config: ClearanceConfig,
    *,
    completer_factory: Callable[[ModelSpec], Completer] = make_completer,
    embedder_factory: Callable[[ModelSpec], Embedder] = load_embedder,
) -> dict[ChannelId, Channel]:
    """One instance per channel id in use. Models are constructed, not loaded, here.

    The checker (``inference.checker``) backs ``agreement`` and ``verbalized`` through one shared
    completer, so the resident-model cap sees one model. The embedder (``inference.embedder``)
    backs ``grounding``; without one, grounding scores text by exact presence only and says so
    once in the log.
    """
    used = channels_in_use(config)
    channels: dict[ChannelId, Channel] = {}
    completer: Completer | None = None

    def checker() -> Completer:
        nonlocal completer
        if completer is None:
            completer = completer_factory(config.inference.checker)
        return completer

    for channel_id in used:
        if channel_id is ChannelId.SCHEMA:
            channels[channel_id] = SchemaChannel()
        elif channel_id is ChannelId.ALLOWLIST:
            channels[channel_id] = AllowlistChannel.from_config(config)
        elif channel_id is ChannelId.GROUNDING:
            spec = config.inference.embedder
            embedder = embedder_factory(spec) if spec is not None else None
            channels[channel_id] = GroundingChannel(embedder, config.channels.grounding)
        elif channel_id is ChannelId.AGREEMENT:
            channels[channel_id] = AgreementChannel(checker())
        elif channel_id is ChannelId.VERBALIZED:
            channels[channel_id] = VerbalizedChannel(checker())
    log.info(
        "channels built",
        extra={
            "event": "channels.built",
            "channels": [c.value for c in used],
            "checker": config.inference.checker.model if completer is not None else None,
            "embedder": (
                config.inference.embedder.model
                if ChannelId.GROUNDING in channels and config.inference.embedder is not None
                else None
            ),
        },
    )
    return channels

"""The allow-list channel (Phase 3.3).

Is the value one of a declared set? The set comes from the tool schema's ``enum`` for the
argument, or from ``channels.allowlists`` in ``clearance.yaml`` keyed ``tool.argument`` (a
config entry extends a schema enum; a value in either passes). 1.0 when the value is in the set,
0.0 when it is not, and 0.5, logged, when no set is declared, with one exception: an argument in
the ``control`` role with no allow-list is a configuration error, not a 0.5. A control flag is
precisely the kind of value whose legal set the team knows in advance; declining to declare it
would make the gate certify ``force: true`` as "unknown" rather than wrong.

Declared sets live in the config and so in ``channel_config_hash``: a certificate calibrated
under one allow-list is refused by a gate configured with another (Hard Rule 8).

Membership is exact on the canonical JSON of the value, so ``1`` and ``"1"`` are different
members, ``true`` and ``"true"`` likewise. Strings are compared as written; a trimmed or
case-folded match is not a match, because "almost in the set" is how a wrong flag gets through.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import ClassVar

from clearance.channels.base import Channel, ChannelError, ChannelScore, ScoringInput
from clearance.config import ChannelId, ClearanceConfig
from clearance.hashing import canonical_json
from clearance.logs import get_logger
from clearance.model.calls import ArgumentRole

log = get_logger("channels.allowlist")

type Allowlists = Mapping[str, Sequence[object]]
"""``"tool.argument" -> allowed values`` as declared under ``channels.allowlists``."""


def allowlist_key(tool_name: str, argument_name: str) -> str:
    return f"{tool_name}.{argument_name}"


def schema_enum(item: ScoringInput) -> Sequence[object] | None:
    """The property schema's ``enum`` (or ``const`` as a one-member set), when present."""
    schema = item.property_schema
    if schema is None:
        return None
    enum = schema.get("enum")
    if isinstance(enum, list):
        members: Sequence[object] = enum
        return members
    if "const" in schema:
        return [schema["const"]]
    return None


class AllowlistChannel(Channel):
    """Exact membership in the declared set for (tool, argument)."""

    channel_id: ClassVar[ChannelId] = ChannelId.ALLOWLIST

    def __init__(self, declared: Allowlists | None = None) -> None:
        self._declared: dict[str, frozenset[str]] = {
            key: frozenset(canonical_json(v) for v in values)
            for key, values in (declared or {}).items()
        }
        self._announced: set[tuple[str, str]] = set()

    @classmethod
    def from_config(cls, config: ClearanceConfig) -> AllowlistChannel:
        return cls(config.channels.allowlists)

    def declared_for(self, item: ScoringInput) -> frozenset[str] | None:
        return self._declared.get(allowlist_key(item.call.tool_name, item.name))

    def members(self, item: ScoringInput) -> tuple[frozenset[str], tuple[str, ...]]:
        """(canonical members, where they came from). Empty when nothing is declared."""
        members: set[str] = set()
        sources: list[str] = []
        enum = schema_enum(item)
        if enum is not None:
            members.update(canonical_json(v) for v in enum)
            sources.append("schema enum")
        declared = self.declared_for(item)
        if declared is not None:
            members.update(declared)
            sources.append("channels.allowlists")
        return frozenset(members), tuple(sources)

    def score(self, item: ScoringInput) -> ChannelScore:
        members, sources = self.members(item)
        if not sources:
            if item.role is ArgumentRole.CONTROL:
                key = allowlist_key(item.call.tool_name, item.name)
                raise ChannelError(
                    f"argument {item.name!r} of tool {item.call.tool_name!r} is in the control "
                    "role but has no allow-list: declare its legal values under "
                    f"`channels.allowlists` in clearance.yaml (key {key!r}) or give the property "
                    "an `enum` in the tool schema. A control flag with an unknown legal set cannot "
                    "be scored, and 0.5 would not be honest about that"
                )
            self._announce(item)
            return self.uninformative("no allow-list declared")
        hit = canonical_json(item.value) in members
        return ChannelScore(
            self.channel_id,
            1.0 if hit else 0.0,
            {"declared_members": min(1.0, len(members) / 1000.0), "in_set": 1.0 if hit else 0.0},
            f"{'in' if hit else 'not in'} the allow-list ({', '.join(sources)})",
        )

    def _announce(self, item: ScoringInput) -> None:
        key = (item.call.tool_name, item.name)
        if key in self._announced:
            return
        self._announced.add(key)
        log.info(
            "no allow-list declared; allowlist channel scores 0.5",
            extra={
                "event": "channels.allowlist.uninformative",
                "tool": item.call.tool_name,
                "argument": item.name,
                "role": item.role.value,
            },
        )

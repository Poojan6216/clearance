"""Tool-call data contracts (BUILD_SPEC §7).

``ToolCall`` is the agent's proposal as it arrives, values and all; it lives in memory only.
``Argument`` replaces the value with its SHA-256 and carries the assigned role. ``ScoredCall``
is what the ledger stores and what ``decide()`` consumes: hashes, roles and scores, never
values, context or results (Hard Rule 9).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType

from ulid import ULID

from clearance.errors import AssumptionViolationError
from clearance.hashing import hash_json, sha256_hex
from clearance.model.jsonio import StrictReader


class ArgumentRole(StrEnum):
    """The six argument roles. Each carries its own error budget (``roles.<role>.alpha``)."""

    TARGET = "target"
    """Who or what the action is directed at: recipient, account, record id, URL."""

    CREDENTIAL = "credential"
    """Tokens, member ids, NPIs, auth material."""

    COMMAND = "command"
    """The operation itself where it is an argument: SQL, shell, API verb."""

    SELECTOR = "selector"
    """Filters, codes, dates, enum choices that pick WHICH thing."""

    CONTROL = "control"
    """Flags that change behaviour: dry_run, force, amount caps."""

    CONTENT = "content"
    """Free-text payload: message body, note, description."""


ALL_ROLES: tuple[ArgumentRole, ...] = tuple(ArgumentRole)


def new_call_id() -> str:
    """A fresh ULID: time-ordered, 26 characters, safe in file names and logs."""
    return str(ULID())


def json_type_of(value: object) -> str:
    """The JSON Schema type name of a Python value, for ``Argument.schema_type`` fallback."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, Mapping):
        return "object"
    if isinstance(value, Sequence):
        return "array"
    return type(value).__name__


def hash_value(value: object) -> str:
    """SHA-256 of the canonical JSON form of an argument value. The value itself is never kept."""
    return hash_json(value)


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A tool call as the agent proposed it. In memory only; never written anywhere.

    ``arguments`` and ``context`` are excluded from ``repr`` so an accidental log line cannot
    leak them.
    """

    call_id: str
    tool_name: str
    arguments: Mapping[str, object] = field(repr=False)
    context: str = field(default="", repr=False)
    tool_schema: Mapping[str, object] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not self.call_id:
            raise AssumptionViolationError("ToolCall.call_id must be non-empty")
        if not self.tool_name:
            raise AssumptionViolationError("ToolCall.tool_name must be non-empty")

    @property
    def tool_schema_hash(self) -> str:
        """Hash of the tool's input schema; the hash of ``null`` when no schema was supplied."""
        return hash_json(self.tool_schema)

    @property
    def context_hash(self) -> str:
        """Hash of the retrieved context plus user turn the grounding channel will see."""
        return sha256_hex(self.context)


@dataclass(frozen=True, slots=True)
class Argument:
    """One argument with its role and value hash. The value is gone by the time this exists."""

    name: str
    role: ArgumentRole
    value_hash: str
    schema_type: str

    @classmethod
    def from_value(
        cls, name: str, role: ArgumentRole, value: object, schema_type: str | None = None
    ) -> Argument:
        return cls(
            name=name,
            role=role,
            value_hash=hash_value(value),
            schema_type=schema_type if schema_type is not None else json_type_of(value),
        )


def _check_unit_interval(label: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise AssumptionViolationError(f"{label} must be a number in [0, 1], got {value!r}")
    if math.isnan(value) or not 0.0 <= value <= 1.0:
        raise AssumptionViolationError(f"{label} must be a number in [0, 1], got {value!r}")


@dataclass(frozen=True, slots=True)
class ScoredArgument:
    """An argument with its per-channel scores and the combined score.

    ``score`` is ``None`` only for a captured-but-not-yet-scored argument (Phase 0.5). Every
    score present must lie in [0, 1]; anything else raises (Hard Rule 11).
    """

    argument: Argument
    channel_scores: Mapping[str, float]
    score: float | None

    def __post_init__(self) -> None:
        for channel_id, value in self.channel_scores.items():
            _check_unit_interval(
                f"channel score {channel_id!r} for argument {self.argument.name!r}", value
            )
        if self.score is not None:
            _check_unit_interval(f"combined score for argument {self.argument.name!r}", self.score)
        frozen = MappingProxyType(dict(sorted(self.channel_scores.items())))
        object.__setattr__(self, "channel_scores", frozen)

    @property
    def name(self) -> str:
        return self.argument.name

    @property
    def role(self) -> ArgumentRole:
        return self.argument.role

    @property
    def is_scored(self) -> bool:
        return self.score is not None


@dataclass(frozen=True, slots=True)
class ScoredCall:
    """The ledger-safe form of a tool call: ids, hashes, roles and scores. No values."""

    call_id: str
    tool_name: str
    tool_schema_hash: str
    arguments: tuple[ScoredArgument, ...]
    context_hash: str

    def __post_init__(self) -> None:
        names = [a.name for a in self.arguments]
        if len(set(names)) != len(names):
            dupes = sorted({n for n in names if names.count(n) > 1})
            raise AssumptionViolationError(
                f"call {self.call_id!r} on tool {self.tool_name!r} has duplicate arguments: {dupes}"
            )

    @property
    def roles_present(self) -> frozenset[ArgumentRole]:
        return frozenset(a.role for a in self.arguments)

    @property
    def is_scored(self) -> bool:
        return all(a.is_scored for a in self.arguments)

    def argument(self, name: str) -> ScoredArgument:
        for scored in self.arguments:
            if scored.name == name:
                return scored
        raise KeyError(name)

    @classmethod
    def unscored(cls, call: ToolCall, arguments: Sequence[Argument]) -> ScoredCall:
        """Build the record ``capture`` writes: roles and hashes present, no scores yet."""
        return cls(
            call_id=call.call_id,
            tool_name=call.tool_name,
            tool_schema_hash=call.tool_schema_hash,
            arguments=tuple(ScoredArgument(a, {}, None) for a in arguments),
            context_hash=call.context_hash,
        )

    def to_json(self) -> dict[str, object]:
        """The ledger form. Contains hashes, roles and scores only."""
        return {
            "call_id": self.call_id,
            "tool_name": self.tool_name,
            "tool_schema_hash": self.tool_schema_hash,
            "context_hash": self.context_hash,
            "arguments": [
                {
                    "name": a.name,
                    "role": a.role.value,
                    "value_hash": a.argument.value_hash,
                    "schema_type": a.argument.schema_type,
                    "channel_scores": dict(a.channel_scores),
                    "score": a.score,
                }
                for a in self.arguments
            ],
        }

    @classmethod
    def from_json(cls, obj: object, where: str = "call") -> ScoredCall:
        """Strict inverse of ``to_json``; any unknown or mistyped field raises ``ValueError``."""
        reader = StrictReader(obj, where)
        arguments: list[ScoredArgument] = []
        for i, raw in enumerate(reader.array("arguments")):
            arg = StrictReader(raw, f"{where}.arguments[{i}]")
            role_raw = arg.string("role")
            try:
                role = ArgumentRole(role_raw)
            except ValueError:
                raise ValueError(
                    f"{where}.arguments[{i}].role {role_raw!r} is not a known role"
                ) from None
            channel_scores: dict[str, float] = {}
            for channel_id, value in arg.mapping("channel_scores").items():
                if isinstance(value, bool) or not isinstance(value, int | float):
                    raise ValueError(
                        f"{where}.arguments[{i}].channel_scores[{channel_id!r}] must be a number"
                    )
                channel_scores[channel_id] = float(value)
            argument = Argument(
                name=arg.string("name"),
                role=role,
                value_hash=arg.string("value_hash"),
                schema_type=arg.string("schema_type"),
            )
            score = arg.optional_number("score")
            arg.done()
            arguments.append(ScoredArgument(argument, channel_scores, score))
        call = cls(
            call_id=reader.string("call_id"),
            tool_name=reader.string("tool_name"),
            tool_schema_hash=reader.string("tool_schema_hash"),
            arguments=tuple(arguments),
            context_hash=reader.string("context_hash"),
        )
        reader.done()
        return call

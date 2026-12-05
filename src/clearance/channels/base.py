"""The channel interface (Phase 3.1).

A channel looks at one argument of one tool call, with the value still in memory, and returns a
number in [0, 1]: higher means more likely correct. Channels are the only place in Clearance
where a model may be consulted, and what a model says never leaves a channel as anything but a
score. The gate sees scores; it never sees values, context, or a model's words.

Three rules every channel obeys:

* The score is in [0, 1] or the channel raises. A score outside the unit interval is an
  assumption violation (Hard Rule 11), not something to clamp quietly.
* ``ChannelScore.note`` and ``ChannelScore.components`` never carry an argument value or a
  fragment of context (Hard Rule 9). They are for the log and the human; the ledger stores the
  scores alone.
* A channel that cannot say anything about an argument says so with a score of 0.5 and a note,
  and logs it. 0.5 is the uninformative midpoint, not a pass.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import ClassVar

from clearance.config import ChannelId
from clearance.errors import AssumptionViolationError, ClearanceError
from clearance.model.calls import Argument, ArgumentRole, ToolCall

UNINFORMATIVE = 0.5
"""The score a channel returns when it has nothing to say. The midpoint, and always logged."""


class ChannelError(ClearanceError):
    """A channel could not score an argument and the configuration is at fault."""


@dataclass(frozen=True, slots=True)
class ScoringInput:
    """One argument of one call, as a channel sees it. Values stay in memory and out of ``repr``.

    ``call`` is the agent's proposal with its arguments, context and tool schema; ``argument`` is
    the role-assigned, value-hashed form of the one argument this input is about. ``value`` is
    looked up from the call so the two can never disagree.
    """

    call: ToolCall = field(repr=False)
    argument: Argument

    def __post_init__(self) -> None:
        if self.argument.name not in self.call.arguments:
            raise AssumptionViolationError(
                f"argument {self.argument.name!r} is not on call {self.call.call_id!r} "
                f"(tool {self.call.tool_name!r})"
            )

    @property
    def name(self) -> str:
        return self.argument.name

    @property
    def role(self) -> ArgumentRole:
        return self.argument.role

    @property
    def value(self) -> object:
        return self.call.arguments[self.argument.name]

    @property
    def context(self) -> str:
        """The retrieved context plus user turn. Never logged."""
        return self.call.context

    @property
    def tool_schema(self) -> Mapping[str, object] | None:
        return self.call.tool_schema

    @property
    def property_schema(self) -> Mapping[str, object] | None:
        """This argument's entry under the tool schema's ``properties``, when there is one."""
        schema = self.call.tool_schema
        if schema is None:
            return None
        properties = schema.get("properties")
        if not isinstance(properties, Mapping):
            return None
        prop = properties.get(self.argument.name)
        return prop if isinstance(prop, Mapping) else None


def _check_unit(label: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise AssumptionViolationError(f"{label} must be a number in [0, 1], got {value!r}")
    if math.isnan(value) or not 0.0 <= value <= 1.0:
        raise AssumptionViolationError(f"{label} must be in [0, 1], got {value!r}")
    return float(value)


@dataclass(frozen=True, slots=True)
class ChannelScore:
    """What a channel says about one argument.

    ``score`` is the number the combination rule consumes. ``components`` are the sub-scores it
    was built from (grounding has three), each in [0, 1], for the log and the benchmark; they are
    never written to the ledger. ``note`` is a short, value-free reason such as
    ``"no validator applies"``.
    """

    channel: ChannelId
    score: float
    components: Mapping[str, float] = field(default_factory=dict)
    note: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "score", _check_unit(f"{self.channel.value} score", self.score))
        checked = {
            key: _check_unit(f"{self.channel.value} component {key!r}", value)
            for key, value in sorted(self.components.items())
        }
        object.__setattr__(self, "components", MappingProxyType(checked))

    @property
    def informative(self) -> bool:
        """False when the channel declined to say anything (the 0.5 midpoint with a note)."""
        return not (self.score == UNINFORMATIVE and bool(self.note))


class Channel(ABC):
    """Scores one argument at a time; ``score_many`` exists so batching channels can override it.

    Subclasses set ``channel_id``. Construction is where a channel receives its dependencies (a
    completer, an embedder, declared allow-lists); ``score`` itself takes only the input.
    """

    channel_id: ClassVar[ChannelId]

    @abstractmethod
    def score(self, item: ScoringInput) -> ChannelScore:
        """The channel's score for one argument. Raises ``ChannelError`` on a config fault."""

    def score_many(self, items: Iterable[ScoringInput]) -> list[ChannelScore]:
        """Default: one at a time. Channels with a resident model batch here instead."""
        return [self.score(item) for item in items]

    def uninformative(self, note: str, **components: float) -> ChannelScore:
        """The 0.5 midpoint with a reason. Callers log it; this never pretends to be a pass."""
        if not note:
            raise AssumptionViolationError("an uninformative score must carry a note")
        return ChannelScore(self.channel_id, UNINFORMATIVE, components, note)


def scoring_inputs(call: ToolCall, arguments: Iterable[Argument]) -> list[ScoringInput]:
    """One ``ScoringInput`` per assigned argument of a call."""
    return [ScoringInput(call, argument) for argument in arguments]

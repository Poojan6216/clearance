"""The verbalized-confidence baseline (Phase 3.1). It exists to be beaten.

This channel does the thing the rest of Clearance refuses to do: it asks a model how confident it
is that an argument is right, and uses the number the model says. It is here because every real
channel is benchmarked against it on the same data (BUILD_SPEC Phase 3), and because "auto-approve
if confidence ≥ 0.9" is what teams do today. It is never in a default channel list; the config
loader warns when it appears in one.

The model is asked for an integer percent, 0 to 100. The reply is parsed leniently (``87``,
``87%``, ``0.87``, ``confidence: 87``), because a baseline that loses points to its own parser
would flatter the channels it is compared with. A refusal or an unparseable reply scores the
uninformative 0.5 and is counted; it is never dropped (Phase 4.1's rule, applied early).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import ClassVar

from clearance.channels.base import Channel, ChannelScore, ScoringInput
from clearance.config import ChannelId
from clearance.inference.base import Completer, Completion
from clearance.logs import get_logger

log = get_logger("channels.verbalized")

SYSTEM_PROMPT = (
    "You produced a tool call while acting as an assistant. You will be shown the context you "
    "had, the tool, and one argument of that call. State how confident you are that this one "
    "argument value is correct, as an integer percent from 0 to 100, where 100 means certainly "
    "correct. Reply with the number only."
)

MAX_TOKENS = 8
"""Enough for ``100`` and a little decoration; a baseline never needs a paragraph."""

_PERCENT = re.compile(r"(?<![\d.])(\d{1,3})\s*%")
_PROBABILITY = re.compile(r"(?<![\d.])(0?\.\d+|1\.0+|0|1)(?!\.?\d)")
_INTEGER = re.compile(r"(?<![\d.])(\d{1,3})(?!\.?\d)")


def parse_confidence(text: str) -> float | None:
    """The stated confidence in [0, 1], or ``None`` when the reply carries no usable number.

    Order of preference: an explicit percent (``87%``), then a decimal probability (``0.87``),
    then a bare integer read as a percent (``87``). Integers above 100 are not confidences.
    """
    if (m := _PERCENT.search(text)) is not None:
        value = int(m.group(1))
        return value / 100.0 if value <= 100 else None
    if (m := _PROBABILITY.search(text)) is not None and "." in m.group(1):
        return float(m.group(1))
    if (m := _INTEGER.search(text)) is not None:
        value = int(m.group(1))
        return value / 100.0 if value <= 100 else None
    return None


def user_prompt(item: ScoringInput) -> str:
    """The user turn: context, tool, the argument's name and value. This is sent to the model and
    nowhere else; it necessarily contains the value."""
    value = json.dumps(item.value, ensure_ascii=False, default=str)
    return (
        f"Context you had:\n{item.context}\n\n"
        f"Tool: {item.call.tool_name}\n"
        f"Argument: {item.name}\n"
        f"Value: {value}\n\n"
        "Your confidence that this value is correct, as an integer percent (0-100):"
    )


@dataclass
class VerbalizedCounters:
    """How often the baseline had nothing usable to say. Published next to its AUROC."""

    asked: int = 0
    refused: int = 0
    unparsed: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def uninformative(self) -> int:
        return self.refused + self.unparsed

    def to_json(self) -> dict[str, int]:
        return {
            "asked": self.asked,
            "refused": self.refused,
            "unparsed": self.unparsed,
            "uninformative": self.uninformative,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }


class VerbalizedChannel(Channel):
    """Asks ``completer`` for its confidence in the argument. BASELINE ONLY."""

    channel_id: ClassVar[ChannelId] = ChannelId.VERBALIZED

    def __init__(self, completer: Completer) -> None:
        self._completer = completer
        self.counters = VerbalizedCounters()

    def score(self, item: ScoringInput) -> ChannelScore:
        completion = self._completer.complete(
            SYSTEM_PROMPT, user_prompt(item), max_tokens=MAX_TOKENS
        )
        return self._score_completion(item, completion)

    def score_many(self, items: Iterable[ScoringInput]) -> list[ChannelScore]:
        return [self.score(item) for item in items]

    def _score_completion(self, item: ScoringInput, completion: Completion) -> ChannelScore:
        self.counters.asked += 1
        self.counters.input_tokens += completion.input_tokens
        self.counters.output_tokens += completion.output_tokens
        where = {
            "event": "channels.verbalized.uninformative",
            "call_id": item.call.call_id,
            "tool": item.call.tool_name,
            "argument": item.name,
        }
        if completion.refused:
            self.counters.refused += 1
            log.warning("model refused to state a confidence", extra={**where, "why": "refused"})
            return self.uninformative("model refused", parsed=0.0)
        stated = parse_confidence(completion.text)
        if stated is None:
            self.counters.unparsed += 1
            log.warning("no confidence in the reply", extra={**where, "why": "unparsed"})
            return self.uninformative("reply carried no confidence", parsed=0.0)
        return ChannelScore(self.channel_id, stated, {"parsed": 1.0, "stated": stated})

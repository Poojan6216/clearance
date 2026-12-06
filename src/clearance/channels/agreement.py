"""Cross-model agreement (Phase 3.5): a second model re-derives the arguments; we compare.

The checker is given the same context, the tool's name and schema, and is asked to produce the
tool call's arguments as JSON. It never sees the agent's values and it is never asked whether
anything is right. The score for an argument is how far the checker's value agrees with the
agent's: exact after canonicalisation for identifiers, codes, dates, numbers and flags; token F1
for free text. A value the checker did not produce, or an unparseable reply, is the uninformative
0.5 with a note, and is counted.

What this channel cannot see is a shared mistake: a checker from the same family, misreading the
same ambiguous fax the same way, agrees with a wrong value. Phase 7.2 measures that with the
fixture ``tests/fixtures/agreement/correlated_errors.json``; the configuration asks for a checker
of a different family from the agent for exactly this reason.

Scoring runs as a batch over captured calls with the checker as the only resident model: one
prompt per call, not one per argument.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from typing import ClassVar

from clearance.channels.base import Channel, ChannelError, ChannelScore, ScoringInput
from clearance.channels.grounding import (
    ValueKind,
    canonical_identifier,
    classify,
    dates_in,
    normalise_text,
    parse_date,
)
from clearance.config import ChannelId
from clearance.errors import ClearanceError
from clearance.hashing import canonical_json
from clearance.inference.base import Completer
from clearance.logs import get_logger
from clearance.model.calls import ToolCall

log = get_logger("channels.agreement")

SYSTEM_PROMPT = (
    "You fill in tool calls for an assistant. You will be given the context the assistant had, "
    "the name of the tool and the JSON Schema of its arguments. Produce the arguments as one JSON "
    "object with exactly the schema's property names as keys, taking every value from the "
    "context. Reply with the JSON object only, no prose, no code fence."
)
MAX_TOKENS = 400

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)
_TOKEN = re.compile(r"[a-z0-9]+")


def user_prompt(call: ToolCall) -> str:
    schema = json.dumps(call.tool_schema or {"type": "object"}, ensure_ascii=False)
    return (
        f"Context the assistant had:\n{call.context}\n\n"
        f"Tool: {call.tool_name}\n"
        f"Argument schema: {schema}\n\n"
        "The arguments, as a JSON object:"
    )


def parse_arguments(text: str) -> Mapping[str, object] | None:
    """The first JSON object in the reply, fences and prose tolerated; ``None`` if there is none."""
    cleaned = _FENCE.sub("", text.strip())
    start = cleaned.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(cleaned)):
        if cleaned[i] == "{":
            depth += 1
        elif cleaned[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    parsed: object = json.loads(cleaned[start : i + 1])
                except json.JSONDecodeError:
                    return None
                return parsed if isinstance(parsed, Mapping) else None
    return None


def token_f1(a: str, b: str) -> float:
    """Bag-of-token F1 between two texts; 1.0 for identical bags, 0.0 for disjoint."""
    ta = _TOKEN.findall(normalise_text(a))
    tb = _TOKEN.findall(normalise_text(b))
    if not ta or not tb:
        return 1.0 if ta == tb else 0.0
    counts: dict[str, int] = {}
    for tok in ta:
        counts[tok] = counts.get(tok, 0) + 1
    overlap = 0
    for tok in tb:
        if counts.get(tok, 0) > 0:
            counts[tok] -= 1
            overlap += 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(tb)
    recall = overlap / len(ta)
    return 2 * precision * recall / (precision + recall)


def checker_date(value: object) -> date | None:
    """The one date a checker's value names, ISO or in any written form the corpus uses.

    A checker that writes ``11/15/2026`` for a ``format: date`` argument produced the same value
    in a different spelling; the schema channel is where spelling is judged. A value naming two
    dates, or none, is no date.
    """
    if not isinstance(value, str):
        return None
    iso = parse_date(value)
    if iso is not None:
        return iso
    found = dates_in(value)
    return next(iter(found)) if len(found) == 1 else None


def agreement(agent_value: object, checker_value: object) -> tuple[float, str]:
    """(score, how): exact for identifiers, dates, numbers and flags; token F1 for text."""
    kind = classify(agent_value)
    if kind is ValueKind.TEXT:
        if not isinstance(checker_value, str):
            return 0.0, "text vs non-text"
        return token_f1(str(agent_value), checker_value), "token_f1"
    if kind is ValueKind.IDENTIFIER:
        same = canonical_identifier(str(agent_value)) == canonical_identifier(str(checker_value))
        return (1.0 if same else 0.0), "exact_identifier"
    if kind is ValueKind.DATE:
        theirs = checker_date(checker_value)
        same = theirs is not None and theirs == parse_date(str(agent_value))
        return (1.0 if same else 0.0), "exact_date"
    if kind is ValueKind.NUMBER:
        if isinstance(checker_value, bool) or not isinstance(checker_value, int | float | str):
            return 0.0, "number vs non-number"
        try:
            same = float(checker_value) == float(str(agent_value))
        except ValueError:
            return 0.0, "number vs non-number"
        return (1.0 if same else 0.0), "exact_number"
    same = canonical_json(agent_value) == canonical_json(checker_value)
    return (1.0 if same else 0.0), "exact_json"


@dataclass
class AgreementCounters:
    calls: int = 0
    refused: int = 0
    unparsed: int = 0
    missing_arguments: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def to_json(self) -> dict[str, int]:
        return {
            "calls": self.calls,
            "refused": self.refused,
            "unparsed": self.unparsed,
            "missing_arguments": self.missing_arguments,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }


class AgreementChannel(Channel):
    """Asks the checker for the arguments once per call and compares value by value."""

    channel_id: ClassVar[ChannelId] = ChannelId.AGREEMENT

    def __init__(self, completer: Completer) -> None:
        self._completer = completer
        self.counters = AgreementCounters()
        self._cache: dict[str, Mapping[str, object] | None] = {}

    def derive(self, call: ToolCall) -> Mapping[str, object] | None:
        """The checker's arguments for ``call``, cached per call id within this channel."""
        if call.call_id in self._cache:
            return self._cache[call.call_id]
        try:
            completion = self._completer.complete(
                SYSTEM_PROMPT, user_prompt(call), max_tokens=MAX_TOKENS
            )
        except ClearanceError:
            raise
        except Exception as exc:
            # A checker that times out, loses its connection or crashes is not a low score: the
            # call cannot be scored, and whoever asked (capture, gate) stops before writing
            # anything (Phase 8.1; Hard Rule 11).
            raise ChannelError(
                f"the agreement checker failed on call {call.call_id} ({call.tool_name}): "
                f"{type(exc).__name__}: {exc}. Nothing was scored or written; fix the checker "
                "(is it running, is its timeout long enough?) and rerun"
            ) from exc
        self.counters.calls += 1
        self.counters.input_tokens += completion.input_tokens
        self.counters.output_tokens += completion.output_tokens
        where = {
            "event": "channels.agreement.uninformative",
            "call_id": call.call_id,
            "tool": call.tool_name,
        }
        if completion.refused:
            self.counters.refused += 1
            log.warning(
                "checker refused to produce the arguments", extra={**where, "why": "refused"}
            )
            derived: Mapping[str, object] | None = None
        else:
            derived = parse_arguments(completion.text)
            if derived is None:
                self.counters.unparsed += 1
                log.warning("checker reply held no JSON object", extra={**where, "why": "unparsed"})
        self._cache[call.call_id] = derived
        return derived

    def score(self, item: ScoringInput) -> ChannelScore:
        derived = self.derive(item.call)
        if derived is None:
            return self.uninformative("checker produced no arguments", derived=0.0)
        if item.name not in derived:
            self.counters.missing_arguments += 1
            return self.uninformative("checker produced no value for this argument", derived=0.0)
        score, how = agreement(item.value, derived[item.name])
        return ChannelScore(self.channel_id, score, {"derived": 1.0, "agreement": score}, how)

    def score_many(self, items: Iterable[ScoringInput]) -> list[ChannelScore]:
        return [self.score(item) for item in items]

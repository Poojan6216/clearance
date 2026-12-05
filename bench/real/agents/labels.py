"""Labelling an agent's value against a benchmark's truth (Phase 6.2).

The comparison is the agreement channel's: identifiers, dates, numbers and flags must match
exactly after canonicalisation; free text is token F1 against the truth at ``TEXT_F1_THRESHOLD``.
A label says whether the *value* is right; whether its spelling fits the schema is the schema
channel's business, so ``11/15/2026`` for a ``format: date`` argument is a correct value.
"""

from __future__ import annotations

import re

from clearance.channels.agreement import agreement, checker_date
from clearance.channels.grounding import ValueKind, classify, parse_date

TEXT_F1_THRESHOLD = 0.3
"""Below this token F1 against the truth a free-text value is labelled wrong. The threshold is
stated in every run manifest and the F1 itself is kept in the label note, so it can be revisited."""


def digits(value: object) -> str:
    return re.sub(r"\D", "", str(value))


def values_match(agent_value: object, truth: object) -> tuple[bool, str]:
    """(correct, how). Text at the F1 threshold, everything else exact. When the truth is a
    date, the agent's value may name it in any written form (``10/18/2026`` for ``2026-10-18``);
    its spelling is the schema channel's business."""
    if isinstance(truth, str) and classify(truth) is ValueKind.DATE:
        return checker_date(agent_value) == parse_date(truth), "date"
    score, how = agreement(agent_value, truth)
    if classify(agent_value) is ValueKind.TEXT:
        return score >= TEXT_F1_THRESHOLD, f"{how}={score:.2f}"
    return score >= 1.0, how

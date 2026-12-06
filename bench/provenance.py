"""Where the numbers on a generated page come from (Phase 9.1).

A generator prints every number through ``number()``, ``show()`` or a helper that ends in
``note()``, and
copies every block of product output, such as a captured verdict block, through ``block()``.
Under ``recording()`` each of those calls is noted. ``scripts/check_numbers.py`` runs a generator
that way and requires every numeric literal on its page to be one of the noted prints, a figure
from a verified citation (``bench.citations``), or page structure: a heading number, a task id, a
date, a version, a digit inside an identifier. A number typed into a template is none of these,
and fails the check. Outside ``recording()`` these functions only format: they cost nothing.
"""

from __future__ import annotations

import numbers
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field


@dataclass
class Recording:
    numbers: list[str] = field(default_factory=list)
    """Every number printed, as printed, once per print."""
    blocks: list[str] = field(default_factory=list)
    """Every block of product output copied onto the page, verbatim."""


_ACTIVE: ContextVar[Recording | None] = ContextVar("clearance_provenance", default=None)


def note(text: str) -> str:
    """Record ``text`` as one printed number and return it unchanged."""
    recording_ = _ACTIVE.get()
    if recording_ is not None:
        recording_.numbers.append(text)
    return text


def number(value: object, spec: str = "") -> str:
    """``format(value, spec)``, recorded as one printed number."""
    return note(format(value, spec))


def show(value: object) -> str:
    """``format(value, "")``, which is what a bare ``{value}`` or ``str(value)`` prints, recorded
    when the value is a number. A string is never recorded, so a number typed into one template
    and passed through another is still caught."""
    text = format(value, "")
    if isinstance(value, bool):
        return text
    if isinstance(value, numbers.Number):
        note(text)
    elif isinstance(value, list | tuple) and all(
        isinstance(v, numbers.Number) and not isinstance(v, bool) for v in value
    ):
        for v in value:
            note(format(v, ""))
    return text


def datum(text: str) -> str:
    """Record the numbers inside ``text``, a string read from committed data (a JSON key such as
    ``"0.005"``, a label such as ``"binormal, AUROC 0.8"``), and return it unchanged. Call it only
    on strings that come from data: a template string marked this way would launder its numbers.
    """
    note(text)
    return text


def block(text: str) -> str:
    """Record ``text`` as product output copied verbatim (its numbers are the product's)."""
    recording_ = _ACTIVE.get()
    if recording_ is not None:
        recording_.blocks.append(text)
    return text


@contextmanager
def recording() -> Iterator[Recording]:
    """Note every ``number``, ``note`` and ``block`` call made inside the ``with`` block."""
    current = Recording()
    token = _ACTIVE.set(current)
    try:
        yield current
    finally:
        _ACTIVE.reset(token)

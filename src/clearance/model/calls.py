"""Tool-call data contracts (BUILD_SPEC §7).

This module holds the argument-role taxonomy. The ``Argument``, ``ScoredArgument`` and
``ScoredCall`` records land in Phase 0.3.
"""

from __future__ import annotations

from enum import StrEnum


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

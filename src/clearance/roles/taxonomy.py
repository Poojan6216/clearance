"""The six argument roles, their default error budgets, and why.

The budgets here are defaults for ``clearance init``. A team's real budgets are policy and live
in ``clearance.yaml``; nothing in the statistics depends on these particular numbers.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from clearance.model.calls import ArgumentRole

DEFAULT_ALPHA: Mapping[ArgumentRole, float] = MappingProxyType(
    {
        ArgumentRole.TARGET: 0.010,
        ArgumentRole.CREDENTIAL: 0.005,
        ArgumentRole.COMMAND: 0.005,
        ArgumentRole.SELECTOR: 0.020,
        ArgumentRole.CONTROL: 0.020,
        ArgumentRole.CONTENT: 0.050,
    }
)
"""Default selective error budget per role. Tighter where a wrong value does more damage."""

DESCRIPTIONS: Mapping[ArgumentRole, str] = MappingProxyType(
    {
        ArgumentRole.TARGET: (
            "who or what the action is directed at: recipient, account, record id, URL. "
            "A wrong target sends the right thing to the wrong place."
        ),
        ArgumentRole.CREDENTIAL: (
            "tokens, member ids, NPIs, auth material. A wrong credential acts as someone else."
        ),
        ArgumentRole.COMMAND: (
            "the operation itself where it is an argument: SQL, shell, API verb. "
            "A wrong command does a different thing."
        ),
        ArgumentRole.SELECTOR: (
            "filters, codes, dates, enum choices that pick WHICH thing. "
            "A wrong selector acts on the wrong item."
        ),
        ArgumentRole.CONTROL: (
            "flags that change behaviour: dry_run, force, limits, amount caps. "
            "A wrong control changes how much happens."
        ),
        ArgumentRole.CONTENT: (
            "free-text payload: message body, note, description. "
            "A wrong content is usually recoverable, which is why its budget is loosest."
        ),
    }
)

STAKES_ORDER: tuple[ArgumentRole, ...] = (
    ArgumentRole.CREDENTIAL,
    ArgumentRole.COMMAND,
    ArgumentRole.TARGET,
    ArgumentRole.SELECTOR,
    ArgumentRole.CONTROL,
    ArgumentRole.CONTENT,
)
"""Roles from highest stakes (tightest default budget) to lowest."""


def default_role_budgets() -> dict[str, dict[str, float]]:
    """The ``roles:`` section of a default ``clearance.yaml``, as plain data."""
    return {role.value: {"alpha": alpha} for role, alpha in DEFAULT_ALPHA.items()}

"""Composition across roles: all roles must clear, and the action-level union bound (§7).

An action is CLEAR iff every role present on it clears. Then

    P(any argument wrong | CLEAR)  ≤  Σ_r P(argument of role r wrong | role r cleared)  ≤  Σ_r α_r

over the roles on the action, by the union bound. That is the only action-level number a
certificate supports without a separately calibrated action-level certificate (Hard Rule 4).
"""

from __future__ import annotations

from collections.abc import Iterable

from clearance.errors import AssumptionViolationError
from clearance.model.calls import ArgumentRole
from clearance.model.certificate import Certificate


def action_level_bound(certificate: Certificate, roles: Iterable[ArgumentRole]) -> float | None:
    """Σ α_r over ``roles`` when every one of them is certified; ``None`` otherwise.

    ``None`` is deliberate: an action carrying an uncertified role can never be CLEAR, so no
    bound on its CLEAR error exists to report.
    """
    present = sorted(set(roles), key=lambda r: r.value)
    if not present:
        raise AssumptionViolationError("an action with no roles has nothing to bound")
    total = 0.0
    for role in present:
        cert = certificate.role_certificate(role)
        if not cert.certified:
            return None
        total += cert.alpha
    return min(1.0, total)

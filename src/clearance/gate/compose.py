"""Composition across roles: all roles must clear, and the action-level bounds (BUILD_SPEC §7).

An action is CLEAR iff every role present on it clears (lattice rule 7). Three numbers can be
said about P(any argument wrong | CLEAR):

* **Union bound**, Σ_r α_r over the roles on the action. It is what §7 asks the gate to report
  and it holds when a role's error is not made more likely by the *other* roles clearing, for
  example when the roles' (score, label) pairs are independent given the action. An adversary
  who makes one argument wrong while making every other argument look clean breaks that
  condition, and ``bench/sim/compose_check.py`` measures by how much.
* **Dependence-free bound**, Σ_r α_r · c_r / c_all, where c_r is role r's clear rate and c_all the
  rate at which whole actions clear. From P(y_r = 1 ∧ all clear) ≤ P(y_r = 1 ∧ s_r ≥ λ_r) ≤ α_r c_r
  it holds under any dependence, given the per-role certificates. It needs c_all, which only
  actions kept whole can estimate.
* **Action-level certificate**: Learn-Then-Test on (min score over the action, any argument wrong)
  at its own α and δ share. It bounds the action-level error directly, whatever the dependence,
  and is the tighter number a team can name instead of the union bound (Hard Rule 4).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

from clearance.errors import AssumptionViolationError
from clearance.model.calls import ArgumentRole, ScoredCall
from clearance.model.certificate import Certificate

type BoundSource = Literal["union", "action_certificate"]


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


def dependence_free_bound(
    alphas: Mapping[ArgumentRole, float],
    clear_rates: Mapping[ArgumentRole, float],
    all_clear_rate: float,
) -> float:
    """Σ_r α_r · c_r / c_all, capped at 1: valid under any dependence between roles."""
    if not 0.0 < all_clear_rate <= 1.0:
        raise AssumptionViolationError(
            f"the all-clear rate must be in (0, 1], got {all_clear_rate!r}; with no cleared "
            "actions there is nothing to bound"
        )
    total = 0.0
    for role, alpha in alphas.items():
        c_r = clear_rates[role]
        if not 0.0 <= c_r <= 1.0:
            raise AssumptionViolationError(f"clear rate of {role.value} must be in [0, 1]")
        if c_r < all_clear_rate - 1e-12:
            raise AssumptionViolationError(
                f"role {role.value} clears {c_r:.4f} of calls but whole actions clear "
                f"{all_clear_rate:.4f}: an action cannot clear more often than one of its roles"
            )
        total += alpha * c_r / all_clear_rate
    return min(1.0, total)


def action_score(call: ScoredCall) -> float:
    """The action-level score: the minimum combined score over the call's arguments."""
    scores = [a.score for a in call.arguments if a.score is not None]
    if len(scores) != len(call.arguments) or not scores:
        raise AssumptionViolationError(
            f"call {call.call_id} is not fully scored; the action-level score is undefined"
        )
    return min(scores)


@dataclass(frozen=True, slots=True)
class ActionBound:
    """The action-level numbers a verdict reports, and which one is the headline."""

    bound: float
    """The headline: the action-level certificate's α when it applies, else the union bound."""

    source: BoundSource
    union: float
    """Σ α_r over the roles on the call, always reported alongside."""

    action_alpha: float | None
    """The action-level certificate's α when it applies to this action."""


def action_bound(
    certificate: Certificate, roles: Iterable[ArgumentRole], score: float | None
) -> ActionBound | None:
    """The action-level bound for an action carrying ``roles`` with action score ``score``.

    When the certificate carries a certified action-level stratum and the action's own score
    clears its threshold, that α is the headline number: it bounds P(any wrong | cleared)
    directly, without the no-adverse-dependence assumption behind the union bound, which
    ``bench/sim/compose_check.py`` shows an adversary can break. The union bound is reported
    beside it either way. ``None`` when a role is uncertified (no CLEAR, so no bound).
    """
    union = action_level_bound(certificate, roles)
    if union is None:
        return None
    action = certificate.action
    if (
        action is not None
        and action.certified
        and action.threshold is not None
        and score is not None
        and score >= action.threshold
    ):
        return ActionBound(
            bound=action.alpha, source="action_certificate", union=union, action_alpha=action.alpha
        )
    return ActionBound(bound=union, source="union", union=union, action_alpha=None)

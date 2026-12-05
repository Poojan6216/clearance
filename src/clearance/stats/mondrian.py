"""Mondrian per-role calibration with a shared δ budget (BUILD_SPEC §7, "δ allocation").

Each argument role is its own stratum: it gets its own calibration pairs, its own error budget
α_r from ``clearance.yaml`` and its own Learn-Then-Test run (``stats/ltt.py``). The global
confidence budget δ is split across the roles present at calibration, and every role is
certified at its share δ_r. By the union bound,

    P(any role r has R_r(λ̂_r) > α_r)  ≤  Σ_r P(R_r(λ̂_r) > α_r)  ≤  Σ_r δ_r  =  δ,

so the whole certificate holds with probability at least 1 − δ. This is conservative: the roles'
failure events are counted as if they could all happen separately, so the realized global
violation rate is typically well below δ (the resplit study in ``bench/sim/mondrian_resplit.py``
reports both the global rate and the sum of per-role rates).

Two allocations:

* ``equal``: δ_r = δ / |roles present|. The default.
* ``weighted``: δ_r = δ · w_r / Σ w, with w_r the role's ``weight`` in ``clearance.yaml``.
  A role's weight is its *share of the confidence budget*: a larger share makes that role easier
  to certify (a looser 1 − δ_r), a smaller share makes its certificate stronger. Teams who want
  the strongest statement on their highest-stakes roles give those roles the smallest weights.

The action-level error bound is the other union bound in §7: an action is CLEAR only when every
role present clears, so P(any argument wrong | CLEAR) ≤ Σ_r α_r over the roles on the action.
``action_alpha_bound`` computes it; never report anything tighter without a separately calibrated
action-level certificate (Hard Rule 4).
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from clearance.config import DeltaAllocation, RiskDefinition, RoleBudget
from clearance.errors import AssumptionViolationError
from clearance.model.calls import ArgumentRole
from clearance.stats.ltt import DEFAULT_STARTS, GRID, LTTResult, learn_then_test

type RolePairs = tuple[Sequence[float] | NDArray[np.float64], Sequence[int] | NDArray[np.int64]]


ACTION_STRATUM = "action"
"""Key of the optional action-level stratum in a δ allocation."""


def _name(key: object) -> str:
    return key.value if isinstance(key, ArgumentRole) else str(key)


def allocate_delta[K: Hashable](
    delta: float,
    roles: Sequence[K],
    *,
    allocation: DeltaAllocation = DeltaAllocation.EQUAL,
    weights: Mapping[K, float] | None = None,
) -> dict[K, float]:
    """Split δ over the strata ``roles`` (roles, plus ``ACTION_STRATUM`` when an action-level
    certificate is calibrated too). The shares are positive and sum to δ."""
    if not 0.0 < delta < 1.0:
        raise AssumptionViolationError(f"delta must be strictly between 0 and 1, got {delta!r}")
    if not roles:
        raise AssumptionViolationError("no roles present at calibration: nothing to allocate δ to")
    if len(set(roles)) != len(roles):
        raise AssumptionViolationError(f"roles must be unique, got {[_name(r) for r in roles]}")
    if allocation is DeltaAllocation.EQUAL:
        share = delta / len(roles)
        return dict.fromkeys(roles, share)
    if weights is None:
        raise AssumptionViolationError("weighted δ allocation needs a weight for every role")
    missing = [_name(role) for role in roles if role not in weights]
    if missing:
        raise AssumptionViolationError(f"weighted δ allocation: no weight for roles {missing}")
    bad = [
        _name(role) for role in roles if not (weights[role] > 0.0 and math.isfinite(weights[role]))
    ]
    if bad:
        raise AssumptionViolationError(f"weights must be positive finite numbers; offending: {bad}")
    total = sum(weights[role] for role in roles)
    return {role: delta * weights[role] / total for role in roles}


def action_alpha_bound(
    budgets: Mapping[ArgumentRole, RoleBudget], roles: Iterable[ArgumentRole]
) -> float:
    """Union bound on P(any argument wrong | CLEAR) for an action carrying ``roles``."""
    total = sum(budgets[role].alpha for role in roles)
    return min(1.0, total)


@dataclass(frozen=True, slots=True)
class RoleCertification:
    """One role's calibration outcome."""

    role: ArgumentRole
    alpha: float
    delta: float
    weight: float
    result: LTTResult

    @property
    def threshold(self) -> float | None:
        return self.result.threshold

    @property
    def certified(self) -> bool:
        return self.result.certified

    @property
    def n(self) -> int:
        return self.result.n


@dataclass(frozen=True, slots=True)
class ActionCertification:
    """The optional action-level stratum's calibration outcome."""

    alpha: float
    delta: float
    weight: float
    result: LTTResult

    @property
    def threshold(self) -> float | None:
        return self.result.threshold

    @property
    def certified(self) -> bool:
        return self.result.certified


@dataclass(frozen=True, slots=True)
class MondrianResult:
    """Per-role certifications under one shared δ, plus the optional action-level stratum."""

    delta: float
    allocation: DeltaAllocation
    risk: RiskDefinition
    starts: int
    roles: Mapping[ArgumentRole, RoleCertification]
    action: ActionCertification | None = None

    @property
    def roles_present(self) -> tuple[ArgumentRole, ...]:
        return tuple(self.roles)

    @property
    def certified_roles(self) -> tuple[ArgumentRole, ...]:
        return tuple(role for role, cert in self.roles.items() if cert.certified)

    @property
    def uncertified_roles(self) -> tuple[ArgumentRole, ...]:
        return tuple(role for role, cert in self.roles.items() if not cert.certified)

    @property
    def delta_allocated(self) -> float:
        """Σ δ over strata; equals δ up to rounding, which is the whole union-bound argument."""
        total = sum(cert.delta for cert in self.roles.values())
        if self.action is not None:
            total += self.action.delta
        return total

    @property
    def action_alpha_bound(self) -> float:
        """Σ α_r over the roles present: the action-level bound when all of them appear."""
        return min(1.0, sum(cert.alpha for cert in self.roles.values()))

    def threshold(self, role: ArgumentRole) -> float | None:
        if role not in self.roles:
            raise AssumptionViolationError(f"role {role.value!r} was absent at calibration")
        return self.roles[role].threshold


def calibrate_roles(
    data: Mapping[ArgumentRole, RolePairs],
    budgets: Mapping[ArgumentRole, RoleBudget],
    delta: float,
    *,
    allocation: DeltaAllocation = DeltaAllocation.EQUAL,
    risk: RiskDefinition = RiskDefinition.SELECTIVE,
    starts: int = DEFAULT_STARTS,
    grid: Sequence[float] = GRID,
    action: RolePairs | None = None,
    action_alpha: float | None = None,
    action_weight: float = 1.0,
) -> MondrianResult:
    """Learn-Then-Test for every role in ``data``, each at its share of δ.

    ``data`` maps each role present at calibration to its (scores, labels). A role with no pairs
    is an error, not an absent role: leave it out instead. Roles absent from ``data`` get no
    certificate and no share of δ.

    ``action`` is the optional action-level stratum: one (min score, any wrong) pair per action,
    certified at ``action_alpha``. It takes a share of δ like a role, so the whole certificate,
    action level included, still holds with probability at least 1 − δ.
    """
    roles = tuple(data)
    for role in roles:
        if role not in budgets:
            raise AssumptionViolationError(f"role {role.value!r} has no budget in the config")
        scores, _ = data[role]
        if len(scores) == 0:
            raise AssumptionViolationError(
                f"role {role.value!r} has no calibration pairs; omit roles that were not observed"
            )
    if (action is None) != (action_alpha is None):
        raise AssumptionViolationError("action-level calibration needs both pairs and an alpha")
    if action is not None and len(action[0]) == 0:
        raise AssumptionViolationError("the action-level stratum has no calibration pairs")
    strata: list[ArgumentRole | str] = list(roles)
    weights: dict[ArgumentRole | str, float] = {role: budgets[role].weight for role in roles}
    if action is not None:
        strata.append(ACTION_STRATUM)
        weights[ACTION_STRATUM] = action_weight
    deltas = allocate_delta(delta, strata, allocation=allocation, weights=weights)
    action_certification: ActionCertification | None = None
    if action is not None and action_alpha is not None:
        action_certification = ActionCertification(
            alpha=action_alpha,
            delta=deltas[ACTION_STRATUM],
            weight=action_weight,
            result=learn_then_test(
                action[0],
                action[1],
                action_alpha,
                deltas[ACTION_STRATUM],
                risk=risk,
                starts=starts,
                grid=grid,
            ),
        )
    certifications: dict[ArgumentRole, RoleCertification] = {}
    for role in roles:
        scores, labels = data[role]
        result = learn_then_test(
            scores,
            labels,
            budgets[role].alpha,
            deltas[role],
            risk=risk,
            starts=starts,
            grid=grid,
        )
        certifications[role] = RoleCertification(
            role=role,
            alpha=budgets[role].alpha,
            delta=deltas[role],
            weight=weights[role],
            result=result,
        )
    return MondrianResult(
        delta=delta,
        allocation=allocation,
        risk=risk,
        starts=starts,
        roles=certifications,
        action=action_certification,
    )

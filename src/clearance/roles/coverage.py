"""Role coverage (Phase 3.7): which roles have calibration data, how much, and which are below
the certifiability floor at the configured α.

This is the input to UNCERTIFIABLE_N and the reason ``unknown_role`` exists. A role with no
labelled arguments in the calibration set gets no certificate and no share of δ; a later call
carrying that role is refused, not guessed (Hard Rule 11, lattice rule 3). A role with data but
fewer labelled arguments than the floor demands is certifiable only once more are captured, and
the report says how many more, with zero further errors, at the role's share of δ.

Everything here is arithmetic on counts and the Phase 1 floor; no model is consulted.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from clearance.config import DeltaAllocation, RoleBudget
from clearance.errors import AssumptionViolationError
from clearance.model.calls import ArgumentRole, ScoredCall
from clearance.stats.floor import Floor, describe_floor, min_calibration_size
from clearance.stats.ltt import DEFAULT_STARTS
from clearance.stats.mondrian import RolePairs, allocate_delta


class CoverageStatus(StrEnum):
    NO_DATA = "no_data"
    """No labelled argument of this role: it will be absent from the certificate."""

    BELOW_FLOOR = "below_floor"
    """Some data, but fewer labelled arguments than the floor at (α, δ share) demands."""

    COVERED = "covered"
    """Enough labelled arguments that certification is arithmetically possible."""


@dataclass(frozen=True, slots=True)
class RoleCoverage:
    """One role's calibration data against its floor."""

    role: ArgumentRole
    n: int
    n_wrong: int
    alpha: float
    starts: int
    delta_share: float
    """The role's share of δ: its actual share when it has data, otherwise the share it would
    get if it were added to the roles that do, so ``n_needed`` is the honest target."""

    n_needed: int
    """Labelled arguments with zero errors needed before α is reachable at ``delta_share``."""

    floor: Floor | None
    """The floor at the observed n; ``None`` when there is no data (the floor at n = 0 is 1)."""

    @property
    def status(self) -> CoverageStatus:
        if self.n == 0:
            return CoverageStatus.NO_DATA
        if self.n < self.n_needed:
            return CoverageStatus.BELOW_FLOOR
        return CoverageStatus.COVERED

    @property
    def more_needed(self) -> int:
        return max(0, self.n_needed - self.n)

    def describe(self) -> str:
        name = self.role.value
        if self.status is CoverageStatus.NO_DATA:
            return (
                f"{name}: no calibration data. Any call carrying a {name} argument will be "
                f"refused as unknown_role until it is captured and labelled: at least "
                f"{self.n_needed} labelled {name} arguments with zero errors are needed at "
                f"α = {self.alpha:g} (δ share {self.delta_share:.4g}, starts = {self.starts})"
            )
        assert self.floor is not None
        if self.status is CoverageStatus.BELOW_FLOOR:
            return (
                f"{name}: {self.n} labelled ({self.n_wrong} wrong); below the floor at "
                f"α = {self.alpha:g}: with n = {self.n} no threshold can be certified below "
                f"α = {self.floor.floor_alpha:.4g}. {self.n_needed} are needed with zero errors, "
                f"{self.more_needed} more"
            )
        return (
            f"{name}: {self.n} labelled ({self.n_wrong} wrong); above the floor at "
            f"α = {self.alpha:g} ({self.n_needed} needed). Whether a threshold certifies is "
            "for Learn-Then-Test to say"
        )

    def to_json(self) -> dict[str, object]:
        return {
            "role": self.role.value,
            "status": self.status.value,
            "n": self.n,
            "n_wrong": self.n_wrong,
            "alpha": self.alpha,
            "delta_share": self.delta_share,
            "starts": self.starts,
            "n_needed": self.n_needed,
            "more_needed": self.more_needed,
            "floor_alpha_at_n": self.floor.floor_alpha if self.floor is not None else None,
        }


@dataclass(frozen=True, slots=True)
class CoverageReport:
    """Every role in the taxonomy against the calibration data at hand."""

    delta: float
    allocation: DeltaAllocation
    starts: int
    roles: Mapping[ArgumentRole, RoleCoverage]

    def _with(self, status: CoverageStatus) -> tuple[ArgumentRole, ...]:
        return tuple(role for role, cov in self.roles.items() if cov.status is status)

    @property
    def missing(self) -> tuple[ArgumentRole, ...]:
        return self._with(CoverageStatus.NO_DATA)

    @property
    def below_floor(self) -> tuple[ArgumentRole, ...]:
        return self._with(CoverageStatus.BELOW_FLOOR)

    @property
    def covered(self) -> tuple[ArgumentRole, ...]:
        return self._with(CoverageStatus.COVERED)

    @property
    def with_data(self) -> tuple[ArgumentRole, ...]:
        """The roles ``calibrate_roles`` should be given: everything that has pairs."""
        return tuple(role for role, cov in self.roles.items() if cov.n > 0)

    def describe(self) -> list[str]:
        headline = (
            f"role coverage at δ = {self.delta:g} ({self.allocation.value} allocation over "
            f"{len(self.with_data)} role(s) with data, starts = {self.starts})"
        )
        lines = [headline]
        lines.extend(self.roles[role].describe() for role in ArgumentRole if role in self.roles)
        return lines

    def to_json(self) -> dict[str, object]:
        return {
            "delta": self.delta,
            "allocation": self.allocation.value,
            "starts": self.starts,
            "roles": {role.value: cov.to_json() for role, cov in self.roles.items()},
            "missing": [r.value for r in self.missing],
            "below_floor": [r.value for r in self.below_floor],
            "covered": [r.value for r in self.covered],
        }


def _counts(role: ArgumentRole, pairs: RolePairs) -> tuple[int, int]:
    scores = np.asarray(pairs[0], dtype=np.float64)
    labels = np.asarray(pairs[1])
    if scores.ndim != 1 or labels.ndim != 1 or scores.shape != labels.shape:
        raise AssumptionViolationError(
            f"role {role.value!r}: scores and labels must be one-dimensional and the same length, "
            f"got shapes {scores.shape} and {labels.shape}"
        )
    if scores.size and (
        np.any(scores < 0.0) or np.any(scores > 1.0) or not np.all(np.isfinite(scores))
    ):
        raise AssumptionViolationError(f"role {role.value!r}: every score must lie in [0, 1]")
    if labels.size and not np.all(np.isin(labels, (0, 1))):
        raise AssumptionViolationError(f"role {role.value!r}: every label must be 0 or 1")
    return int(scores.size), int(labels.sum()) if labels.size else 0


def coverage(
    data: Mapping[ArgumentRole, RolePairs],
    budgets: Mapping[ArgumentRole, RoleBudget],
    delta: float,
    *,
    allocation: DeltaAllocation = DeltaAllocation.EQUAL,
    starts: int = DEFAULT_STARTS,
) -> CoverageReport:
    """Coverage of every role in the taxonomy by ``data``, under the configured budgets.

    Roles with data share δ exactly as ``calibrate_roles`` will split it; a role without data
    is shown the share it would get if it joined them, so its ``n_needed`` is what capturing
    it would actually require.
    """
    absent = [role.value for role in ArgumentRole if role not in budgets]
    if absent:
        raise AssumptionViolationError(f"no error budget for role(s) {absent}; every role needs α")
    counts = {role: _counts(role, pairs) for role, pairs in data.items()}
    present = [role for role in ArgumentRole if counts.get(role, (0, 0))[0] > 0]

    def shares(roles: list[ArgumentRole]) -> dict[ArgumentRole, float]:
        weights = (
            {role: budgets[role].weight for role in roles}
            if allocation is DeltaAllocation.WEIGHTED
            else None
        )
        return allocate_delta(delta, roles, allocation=allocation, weights=weights)

    actual = shares(present) if present else {}
    report: dict[ArgumentRole, RoleCoverage] = {}
    for role in ArgumentRole:
        alpha = budgets[role].alpha
        n, n_wrong = counts.get(role, (0, 0))
        if n > 0:
            share = actual[role]
            floor: Floor | None = describe_floor(n, alpha, share, starts)
            n_needed = min_calibration_size(alpha, share, starts)
        else:
            share = shares([*present, role])[role]
            floor = None
            n_needed = min_calibration_size(alpha, share, starts)
        report[role] = RoleCoverage(
            role=role,
            n=n,
            n_wrong=n_wrong,
            alpha=alpha,
            starts=starts,
            delta_share=share,
            n_needed=n_needed,
            floor=floor,
        )
    return CoverageReport(delta=delta, allocation=allocation, starts=starts, roles=report)


def pairs_from_traces(
    calls: Iterable[ScoredCall], wrong: Callable[[str, str], bool | None]
) -> dict[ArgumentRole, RolePairs]:
    """Per-role (score, label) pairs from scored calls and a label oracle.

    ``wrong(call_id, argument_name)`` answers ``True`` for a wrong value, ``False`` for a right
    one and ``None`` for an argument that has no label, which is then left out. An argument
    without a combined score is an error: calibration pairs need both halves.
    """
    scores: dict[ArgumentRole, list[float]] = {}
    labels: dict[ArgumentRole, list[int]] = {}
    for call in calls:
        for argument in call.arguments:
            label = wrong(call.call_id, argument.name)
            if label is None:
                continue
            if argument.score is None:
                raise AssumptionViolationError(
                    f"argument {argument.name!r} on call {call.call_id} is labelled but has no "
                    "combined score; score the trace before measuring coverage"
                )
            scores.setdefault(argument.role, []).append(argument.score)
            labels.setdefault(argument.role, []).append(1 if label else 0)
    return {
        role: (np.asarray(scores[role], dtype=np.float64), np.asarray(labels[role], dtype=np.int64))
        for role in scores
    }

"""Per-role score-distribution shift monitor (BUILD_SPEC §7, Hard Rule 6).

Every certificate assumes exchangeability between the calibration calls and the calls it gates.
This monitor watches that assumption, per role, at runtime: the combined scores of the last
``window`` gated calls are compared with the role's calibration scores by a two-sample
Kolmogorov-Smirnov test at a pre-declared level ``alpha_shift``. When the test rejects, the
monitor fires and the certificate is marked RECERTIFY (Phase 2 applies the status; the lattice
then HOLDs every call until a human recertifies).

**What this is and is not.** It is a heuristic early warning with a fixed, non-overlapping window
and a per-window false-fire rate of about ``alpha_shift``: over K windows a perfectly stable
stream still fires about K·α_shift times, and a shift smaller than the window can resolve goes
unnoticed. It is *not* an anytime-valid guarantee: nothing here controls the error rate of
"watch the stream and stop when something looks off" over an open-ended horizon. Teams who need
that should use a streaming monitor with anytime-valid confidence sequences, such as Benchlock,
and treat this monitor as the smoke detector it is. The measured false-fire rate and the
detection rate for an injected shift are published from ``bench/sim/shift_check.py``.

The window compares scores only, never labels: it needs no ground truth at runtime, which is the
point, and it therefore cannot see a shift in P(wrong | score) that leaves the score distribution
alone. That blind spot is documented in the threat model, not papered over here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.stats import ks_2samp

from clearance.config import ShiftMonitorConfig
from clearance.errors import AssumptionViolationError
from clearance.model.calls import ArgumentRole

MIN_CALIBRATION = 20
"""Fewer calibration scores than this and a KS comparison is not worth running; the monitor
refuses rather than pretend."""


@dataclass(frozen=True, slots=True)
class ShiftCheck:
    """One window's verdict."""

    role: ArgumentRole
    window_index: int
    """0-based count of completed windows for this role, this one included."""
    window_size: int
    n_calibration: int
    statistic: float
    pvalue: float
    alpha_shift: float
    fired: bool

    @property
    def recommendation(self) -> str:
        return "RECERTIFY" if self.fired else "stable"


def ks_check(
    calibration: NDArray[np.float64], window: NDArray[np.float64], alpha_shift: float
) -> tuple[float, float, bool]:
    """Two-sample KS of ``window`` against ``calibration``: (statistic, p-value, fired)."""
    result = ks_2samp(calibration, window, alternative="two-sided", method="auto")
    statistic = float(result.statistic)
    pvalue = float(result.pvalue)
    return statistic, pvalue, pvalue <= alpha_shift


@dataclass(slots=True)
class ShiftMonitor:
    """A fixed, non-overlapping window of runtime scores for one role."""

    role: ArgumentRole
    calibration: NDArray[np.float64]
    window: int
    alpha_shift: float
    _buffer: list[float] = field(default_factory=list, repr=False)
    _checks: list[ShiftCheck] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        scores = np.asarray(self.calibration, dtype=np.float64).reshape(-1)
        if scores.size < MIN_CALIBRATION:
            raise AssumptionViolationError(
                f"role {self.role.value!r}: {scores.size} calibration scores is too few to monitor "
                f"(need at least {MIN_CALIBRATION})"
            )
        if np.isnan(scores).any() or scores.min() < 0.0 or scores.max() > 1.0:
            raise AssumptionViolationError("every calibration score must be a number in [0, 1]")
        if self.window < MIN_CALIBRATION:
            raise AssumptionViolationError(f"window must be at least {MIN_CALIBRATION}")
        if not 0.0 < self.alpha_shift < 1.0:
            raise AssumptionViolationError("alpha_shift must be strictly between 0 and 1")
        self.calibration = scores

    @classmethod
    def from_config(
        cls,
        role: ArgumentRole,
        calibration: Sequence[float] | NDArray[np.float64],
        config: ShiftMonitorConfig,
    ) -> ShiftMonitor:
        return cls(
            role=role,
            calibration=np.asarray(calibration, dtype=np.float64),
            window=config.window,
            alpha_shift=config.alpha_shift,
        )

    @property
    def pending(self) -> int:
        """Scores seen since the last completed window."""
        return len(self._buffer)

    @property
    def checks(self) -> tuple[ShiftCheck, ...]:
        return tuple(self._checks)

    @property
    def fired(self) -> bool:
        """Has any completed window fired? Once fired, the role stays flagged until recertified."""
        return any(check.fired for check in self._checks)

    def observe(self, score: float) -> ShiftCheck | None:
        """Add one runtime score. Returns the window's check when a window completes, else None."""
        if not 0.0 <= score <= 1.0 or score != score:
            raise AssumptionViolationError(f"score outside [0, 1]: {score!r}")
        self._buffer.append(float(score))
        if len(self._buffer) < self.window:
            return None
        window = np.asarray(self._buffer, dtype=np.float64)
        self._buffer = []
        return self._check(window)

    def observe_many(self, scores: Sequence[float] | NDArray[np.float64]) -> list[ShiftCheck]:
        """Feed a batch; returns every check that completed."""
        out: list[ShiftCheck] = []
        for score in np.asarray(scores, dtype=np.float64).reshape(-1):
            check = self.observe(float(score))
            if check is not None:
                out.append(check)
        return out

    def _check(self, window: NDArray[np.float64]) -> ShiftCheck:
        statistic, pvalue, fired = ks_check(self.calibration, window, self.alpha_shift)
        check = ShiftCheck(
            role=self.role,
            window_index=len(self._checks),
            window_size=int(window.size),
            n_calibration=int(self.calibration.size),
            statistic=statistic,
            pvalue=pvalue,
            alpha_shift=self.alpha_shift,
            fired=fired,
        )
        self._checks.append(check)
        return check


class RoleShiftMonitors:
    """One ``ShiftMonitor`` per role that was present at calibration."""

    def __init__(
        self,
        calibration: Mapping[ArgumentRole, Sequence[float] | NDArray[np.float64]],
        config: ShiftMonitorConfig,
    ) -> None:
        if not config.enabled:
            raise AssumptionViolationError("the shift monitor is disabled in the config")
        self.config = config
        self._monitors = {
            role: ShiftMonitor.from_config(role, scores, config)
            for role, scores in calibration.items()
        }

    @property
    def roles(self) -> tuple[ArgumentRole, ...]:
        return tuple(self._monitors)

    def monitor(self, role: ArgumentRole) -> ShiftMonitor:
        try:
            return self._monitors[role]
        except KeyError:
            raise AssumptionViolationError(
                f"role {role.value!r} was absent at calibration and cannot be monitored"
            ) from None

    def observe(self, role: ArgumentRole, score: float) -> ShiftCheck | None:
        return self.monitor(role).observe(score)

    @property
    def fired_roles(self) -> tuple[ArgumentRole, ...]:
        return tuple(role for role, m in self._monitors.items() if m.fired)

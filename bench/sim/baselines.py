"""Phase 5.2: the eight methods, each as a batch of per-role clearance rules.

Every method turns a batch of calibration streams into a ``Policy``: for each resplit and each
role, the threshold a runtime argument must reach to clear, on the channel-score scale or on the
verbalized-confidence scale, or NaN when the method refuses to certify that role. Two methods
need no calibration (B0, B1), one reads an action attribute instead of a score (B2), one is a
fixed number from vendor guidance (B3). The rest are Learn-Then-Test variants, which is the
point: the ablations isolate stratification (B5) and the certifiability floor (B6).

| id | method                                   | scale      | certificate |
|----|------------------------------------------|------------|-------------|
| B0 | review everything                        | —          | none        |
| B1 | auto-approve everything                  | —          | none        |
| B2 | static policy: ask for writes, run reads | —          | none        |
| B3 | fixed 0.90 threshold on verbalized conf. | verbalized | none        |
| B4 | verbalized confidence + per-role LTT     | verbalized | per role    |
| B5 | pooled single-threshold LTT              | channel    | one for all |
| B6 | per-role threshold tuned on calibration  | channel    | "always"    |
| B7 | Clearance: per-role LTT, floor, δ split  | channel    | per role    |
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from bench.sim.generate import VENDOR_THRESHOLD
from clearance.stats.ltt import DEFAULT_STARTS, GRID, counts_on_grid_batch, learn_then_test_batch

type F64 = NDArray[np.float64]
type I64 = NDArray[np.int64]
type Kind = Literal["none", "all", "static", "threshold"]
type Scale = Literal["channel", "verbalized"]

READ_SHARE = 0.5
"""B2: the fraction of actions that are reads. A stated assumption of the simulation: the
synthetic action has no read/write attribute, so half the actions are declared reads and run
without review, the other half are writes and always reviewed."""

METHODS: dict[str, str] = {
    "B0": "review everything",
    "B1": "auto-approve everything",
    "B2": f"static policy: run reads ({READ_SHARE:.0%} of actions), ask for writes",
    "B3": f"fixed {VENDOR_THRESHOLD:.2f} threshold on verbalized confidence, no certificate",
    "B4": "verbalized confidence + per-role LTT (the method with a bad score)",
    "B5": "pooled single-threshold LTT over all roles (no stratification)",
    "B6": "per-role threshold tuned to the calibration error rate, no floor, no test",
    "B7": "Clearance: per-role LTT at δ/roles, certifiability floor, union bound",
}
METHOD_IDS: tuple[str, ...] = tuple(METHODS)


@dataclass(frozen=True, slots=True)
class Calibration:
    """One cell's calibration streams: shapes (resplits, n, roles)."""

    scores: F64
    labels: I64
    verbalized: F64
    alpha: float
    delta: float
    starts: int = DEFAULT_STARTS

    @property
    def resplits(self) -> int:
        return int(self.scores.shape[0])

    @property
    def roles(self) -> int:
        return int(self.scores.shape[2])


@dataclass(frozen=True, slots=True)
class Policy:
    """What a method decided for every resplit."""

    method: str
    kind: Kind
    scale: Scale = "channel"
    thresholds: F64 | None = None
    """(resplits, roles); NaN where the role is not certified, so nothing clears."""

    @property
    def has_certificate(self) -> bool:
        return self.method in ("B4", "B5", "B7")

    def uncertified(self) -> NDArray[np.bool_]:
        """Per resplit: some role is NaN (the action can never clear)."""
        if self.thresholds is None:
            return np.zeros(0, dtype=bool)
        return np.isnan(self.thresholds).any(axis=1)


def _grid_thresholds(indices: I64) -> F64:
    grid = np.asarray(GRID, dtype=np.float64)
    out = np.where(indices >= 0, grid[np.maximum(indices, 0)], np.nan)
    return np.asarray(out, dtype=np.float64)


def _per_role_ltt(scores: F64, labels: I64, alpha: float, delta_role: float, starts: int) -> F64:
    thresholds = np.empty(scores.shape[::2], dtype=np.float64)  # (resplits, roles)
    for k in range(scores.shape[2]):
        idx = learn_then_test_batch(
            scores[:, :, k], labels[:, :, k], alpha, delta_role, starts=starts
        )
        thresholds[:, k] = _grid_thresholds(idx)
    return thresholds


def b0_review_everything(_cal: Calibration) -> Policy:
    return Policy("B0", "none")


def b1_auto_approve(_cal: Calibration) -> Policy:
    return Policy("B1", "all")


def b2_static_policy(_cal: Calibration) -> Policy:
    return Policy("B2", "static")


def b3_vendor_threshold(cal: Calibration) -> Policy:
    thresholds = np.full((cal.resplits, cal.roles), VENDOR_THRESHOLD, dtype=np.float64)
    return Policy("B3", "threshold", "verbalized", thresholds)


def b4_verbalized_ltt(cal: Calibration) -> Policy:
    thresholds = _per_role_ltt(
        cal.verbalized, cal.labels, cal.alpha, cal.delta / cal.roles, cal.starts
    )
    return Policy("B4", "threshold", "verbalized", thresholds)


def b5_pooled_ltt(cal: Calibration) -> Policy:
    """All roles' arguments in one stream, one threshold at the same per-argument α and the
    whole δ (one test, nothing to split)."""
    pooled_scores = cal.scores.reshape(cal.resplits, -1)
    pooled_labels = cal.labels.reshape(cal.resplits, -1)
    idx = learn_then_test_batch(
        pooled_scores, pooled_labels, cal.alpha, cal.delta, starts=cal.starts
    )
    one = _grid_thresholds(idx)
    thresholds = np.repeat(one[:, None], cal.roles, axis=1)
    return Policy("B5", "threshold", "channel", thresholds)


def b6_tuned_no_floor(cal: Calibration) -> Policy:
    """The most permissive grid threshold whose *empirical* selective error on the calibration
    set is at or below α, per role: the Learn-Then-Test search with its exact test replaced by
    the plug-in check a team makes on a validation set. No p-value, no floor: with five cleared
    arguments and no observed error the empirical rate is 0 and the threshold is "certified".
    When every threshold shows too many errors the most conservative one (clear nothing) is
    taken, so the method never says UNCERTIFIABLE.

    An LTT that keeps its exact binomial test cannot certify anything at n = 50 whether or not
    the floor is checked first (the floor is the early answer, with the count still needed); so
    the ablation that "certifies anything" has to drop the test as well, and this is it."""
    grid = np.asarray(GRID, dtype=np.float64)
    thresholds = np.empty((cal.resplits, cal.roles), dtype=np.float64)
    for k in range(cal.roles):
        cleared, errors = counts_on_grid_batch(cal.scores[:, :, k], cal.labels[:, :, k], GRID)
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = np.where(cleared > 0, errors / np.maximum(cleared, 1), 0.0)
        ok = (cleared > 0) & (rate <= cal.alpha)
        # the grid is decreasing: the last True along the axis is the most permissive λ
        any_ok = ok.any(axis=1)
        last = ok.shape[1] - 1 - np.argmax(ok[:, ::-1], axis=1)
        chosen = np.where(any_ok, grid[last], grid[0])
        thresholds[:, k] = chosen
    return Policy("B6", "threshold", "channel", thresholds)


def b7_clearance(cal: Calibration) -> Policy:
    thresholds = _per_role_ltt(cal.scores, cal.labels, cal.alpha, cal.delta / cal.roles, cal.starts)
    return Policy("B7", "threshold", "channel", thresholds)


BASELINES: dict[str, Callable[[Calibration], Policy]] = {
    "B0": b0_review_everything,
    "B1": b1_auto_approve,
    "B2": b2_static_policy,
    "B3": b3_vendor_threshold,
    "B4": b4_verbalized_ltt,
    "B5": b5_pooled_ltt,
    "B6": b6_tuned_no_floor,
    "B7": b7_clearance,
}


def run_all(cal: Calibration) -> dict[str, Policy]:
    return {method: fn(cal) for method, fn in BASELINES.items()}

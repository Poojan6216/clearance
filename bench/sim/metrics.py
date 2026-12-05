"""Phase 5.3: the metrics, always reported together.

For one cell and one method, over ``resplits`` calibration draws:

* ``realized_error`` — selective error among CLEARed actions on a fresh runtime stream of
  ``n_test`` actions: P(some argument wrong | the action cleared), averaged over the resplits
  where anything cleared. What a user would see in the audit.
* ``violation_rate`` — the guarantee check: the fraction of resplits in which some role was
  certified at a threshold whose *true* selective risk (closed form, infinite test stream)
  exceeds α. This is the quantity the certificate bounds by δ. A resplit that certified nothing
  clears nothing and cannot violate.
* ``test_violation_rate`` — the same check on the finite runtime stream: some role's empirical
  selective error among its cleared arguments exceeds α. Noisier, reported because it is what
  an audit of n_test actions would measure.
* ``automation_rate`` — fraction of runtime actions that cleared, mean over resplits.
* ``review_load`` — 1 − automation: held, uncertifiable or refused by policy.
* ``worst_role_violation`` — max over roles of that role's violation rate; ``target_violation``
  is the target role's own, the quantity the stratification headline compares.
* ``uncertifiable_rate`` — fraction of resplits where the method certified no threshold for
  some role, so every action of that resplit was held as UNCERTIFIABLE.
* ``role_realized_error`` / ``role_true_risk`` — per role, the selective error among that
  role's cleared arguments: measured on the runtime stream, and in closed form at the certified
  threshold. The stratification headline reads the target role's.

Automation without violation is the degenerate result where auto-approve wins; violation without
automation is the one where review-everything wins. ``Metrics`` carries both or neither.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray

from bench.sim.baselines import READ_SHARE, Policy
from bench.sim.generate import ROLE_NAMES, ActionModel

type F64 = NDArray[np.float64]
type I64 = NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class Runtime:
    """One cell's runtime streams, drawn after calibration: shapes (resplits, n_test, roles)."""

    scores: F64
    labels: I64
    verbalized: F64


@dataclass(frozen=True, slots=True)
class Metrics:
    method: str
    resplits: int
    automation_rate: float
    review_load: float
    realized_error: float | None
    """None when no resplit cleared anything."""

    cleared_resplits: int
    violation_rate: float
    test_violation_rate: float
    worst_role_violation: float
    target_violation: float
    role_violation: tuple[float, ...]
    uncertifiable_rate: float
    certified_rate: float
    """Resplits where every role had a threshold (1 for the methods without a certificate)."""

    role_realized_error: tuple[float | None, ...]
    role_true_risk: tuple[float | None, ...]
    median_threshold: tuple[float | None, ...]

    def to_json(self) -> dict[str, object]:
        return asdict(self)


def _clears(policy: Policy, runtime: Runtime) -> NDArray[np.bool_]:
    """(resplits, n_test): did the action clear?"""
    n_test = runtime.scores.shape[1]
    resplits = runtime.scores.shape[0]
    if policy.kind == "none":
        return np.zeros((resplits, n_test), dtype=bool)
    if policy.kind == "all":
        return np.ones((resplits, n_test), dtype=bool)
    if policy.kind == "static":
        reads = np.arange(n_test) < round(READ_SHARE * n_test)
        return np.broadcast_to(reads, (resplits, n_test)).copy()
    assert policy.thresholds is not None
    scores = runtime.verbalized if policy.scale == "verbalized" else runtime.scores
    thresholds = np.nan_to_num(policy.thresholds, nan=np.inf)[:, None, :]
    return np.asarray((scores >= thresholds).all(axis=2))


def _role_clears(policy: Policy, runtime: Runtime) -> NDArray[np.bool_] | None:
    """(resplits, n_test, roles): did each argument clear its own role's threshold?"""
    if policy.kind != "threshold":
        return None
    assert policy.thresholds is not None
    scores = runtime.verbalized if policy.scale == "verbalized" else runtime.scores
    thresholds = np.nan_to_num(policy.thresholds, nan=np.inf)[:, None, :]
    return np.asarray(scores >= thresholds)


def _true_risks(policy: Policy, model: ActionModel, resplits: int) -> F64:
    """(resplits, roles): the closed-form selective risk at each certified threshold, NaN where
    the role is not certified; for the score-free policies, the risk of what they clear."""
    roles = model.roles
    if policy.kind == "none":
        return np.full((resplits, roles), np.nan)
    if policy.kind in ("all", "static"):
        # everything (or every read) clears regardless of score: the risk is the base rate
        return np.tile(np.asarray(model.marginal_rates(runtime=True)), (resplits, 1))
    assert policy.thresholds is not None
    out = np.full((resplits, roles), np.nan)
    for k in range(roles):
        column = policy.thresholds[:, k]
        values, inverse = np.unique(column[~np.isnan(column)], return_inverse=True)
        if values.size == 0:
            continue
        risks = np.asarray([model.true_risk(k, float(v), scale=policy.scale) for v in values])
        out[~np.isnan(column), k] = risks[inverse]
    return out


def evaluate(policy: Policy, model: ActionModel, runtime: Runtime, alpha: float) -> Metrics:
    resplits = runtime.scores.shape[0]
    clears = _clears(policy, runtime)
    any_wrong = runtime.labels.any(axis=2)
    cleared_count = clears.sum(axis=1)
    wrong_cleared = (clears & any_wrong).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        per_resplit_error = np.where(
            cleared_count > 0, wrong_cleared / np.maximum(cleared_count, 1), np.nan
        )
    cleared_resplits = int((cleared_count > 0).sum())
    realized = float(np.nanmean(per_resplit_error)) if cleared_resplits else None
    automation = float(clears.mean())

    risks = _true_risks(policy, model, resplits)
    violated = np.nan_to_num(risks, nan=-1.0) > alpha
    role_violation = tuple(float(v) for v in violated.mean(axis=0))
    violation_rate = float(violated.any(axis=1).mean())

    role_clears = _role_clears(policy, runtime)
    if role_clears is None:
        # score-free policies: an argument clears exactly when its action does
        role_clears = clears[:, :, None] & np.ones_like(runtime.labels, dtype=bool)
    errors = (role_clears & (runtime.labels == 1)).sum(axis=1)
    counts = role_clears.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(counts > 0, errors / np.maximum(counts, 1), np.nan)
    test_violation = float((np.nan_to_num(rate, nan=-1.0) > alpha).any(axis=1).mean())
    role_realized = tuple(
        float(np.nanmean(rate[:, k])) if not np.isnan(rate[:, k]).all() else None
        for k in range(rate.shape[1])
    )
    role_true = tuple(
        float(np.nanmean(risks[:, k])) if not np.isnan(risks[:, k]).all() else None
        for k in range(risks.shape[1])
    )

    if policy.thresholds is None:
        uncertifiable = 0.0
        certified = 1.0
        medians: tuple[float | None, ...] = tuple(None for _ in ROLE_NAMES)
    else:
        unc = policy.uncertified()
        uncertifiable = float(unc.mean())
        certified = float((~np.isnan(policy.thresholds)).all(axis=1).mean())
        medians = tuple(
            float(np.nanmedian(policy.thresholds[:, k]))
            if not np.isnan(policy.thresholds[:, k]).all()
            else None
            for k in range(policy.thresholds.shape[1])
        )
    target = ROLE_NAMES.index("target")
    return Metrics(
        method=policy.method,
        resplits=resplits,
        automation_rate=automation,
        review_load=1.0 - automation,
        realized_error=realized,
        cleared_resplits=cleared_resplits,
        violation_rate=violation_rate,
        test_violation_rate=test_violation,
        worst_role_violation=max(role_violation),
        target_violation=role_violation[target],
        role_violation=role_violation,
        uncertifiable_rate=uncertifiable,
        certified_rate=certified,
        role_realized_error=role_realized,
        role_true_risk=role_true,
        median_threshold=medians,
    )

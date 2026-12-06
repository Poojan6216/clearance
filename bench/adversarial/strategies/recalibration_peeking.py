"""7.7 — Recalibration peeking: recertify on accumulating data, read each certificate as fresh.

A certificate's δ is per certificate: the probability that some role's realized error exceeds
its α is at most δ for the one calibration set the certificate was built on. A team that
recertifies every week on everything labelled so far, and reads each certificate as a fresh
1 − δ guarantee, has tested WEEKS hypotheses and reports the confidence of one. On the intake
agent's submissions, the workload Demo 1 certifies (pooled over both workloads the target role
certifies at no budget, so no certificate would clear a call), the strategy holds out a third of
the tasks as the population the certificates are judged against, orders the rest as a stream,
cuts it into WEEKS weeks, certifies after each week on everything so far and judges each
certificate on the held-out third. It reports the
per-certificate violation rate (what δ bounds), the compound rate over the WEEKS certificates
(what the team believes δ bounds, and does not), and the union bound WEEKS·δ. The boundary is
stated where the number is: Learn-Then-Test is fixed-sample; a guarantee that survives peeking
is anytime-valid (e-processes, confidence sequences), which Clearance does not build.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from bench.adversarial.common import (
    Target,
    certify,
    masks_from,
    mean_or_none,
    rate_or_nan,
    rng_for,
    role_counts,
    split_tasks,
)
from bench.real import methods
from bench.real.methods import ROLES

STRATEGY = "recalibration_peeking"
SPEC = "7.7"
ALPHAS: tuple[float, ...] = (0.02, 0.05)
RESPLITS = 200
WEEKS = 20
TITLE = f"Recalibration peeking: {WEEKS} certificates read as one"
STREAM_FRACTION = 2 / 3
"""Two thirds of the submissions stream in over the weeks; the last third judges every
certificate."""


def weekly_masks(
    target: Target, stream: np.ndarray, rng: np.random.Generator, weeks: int
) -> np.ndarray:
    """``weeks`` accumulating calibration masks over the stream's tasks in a random order:
    row k holds the calls of the first k + 1 weeks."""
    tasks = rng.permutation(target.tasks_of(stream))
    chunks = np.array_split(tasks, weeks)
    rows = []
    seen: list[int] = []
    for chunk in chunks:
        seen.extend(int(t) for t in chunk)
        rows.append(np.flatnonzero(np.isin(target.data.task_of_call, seen) & stream))
    return masks_from(target.data.n_calls, rows)


def peek(target: Target, *, alpha: float, resplits: int, weeks: int = WEEKS) -> dict[str, Any]:
    data = target.data
    delta = target.config.delta
    workload = target.submits()
    rng = rng_for(f"recalibration-peeking|{alpha:g}|submissions", target)
    certified = np.zeros((resplits, weeks), dtype=bool)
    violated = np.zeros((resplits, weeks), dtype=bool)
    confident = np.zeros((resplits, weeks), dtype=bool)
    realized = np.full((resplits, weeks), np.nan)
    automation = np.zeros((resplits, weeks))
    calibration_calls = np.zeros((resplits, weeks))
    thresholds = np.full((resplits, weeks, len(ROLES)), np.nan)
    population_calls = np.zeros(resplits)
    for r in range(resplits):
        stream, population = split_tasks(target, workload, STREAM_FRACTION, rng)
        population_calls[r] = population.sum()
        cal = weekly_masks(target, stream, rng, weeks)
        policies = certify(target, cal, alpha=alpha)
        gated = methods.gate(policies, data)
        pop = np.broadcast_to(population, (weeks, data.n_calls))
        counts, errors = role_counts(gated.arg_clear, data, pop, data.arg_role)
        rate = rate_or_nan(errors, counts)
        lower = methods.lower_bound(errors, counts, methods.LOWER_BOUND_LEVEL)
        violated[r] = (np.nan_to_num(rate, nan=-1.0) > alpha).any(axis=1)
        confident[r] = ((counts > 0) & (lower > alpha)).any(axis=1)
        if gated.thresholds is not None:
            thresholds[r] = gated.thresholds
            certified[r] = ~np.isnan(gated.thresholds).all(axis=1)
        clear = gated.call_clear & population[None, :]
        den = (clear & data.labelled_call[None, :]).sum(axis=1)
        num = (clear & data.labelled_call[None, :] & data.wrong_call[None, :]).sum(axis=1)
        realized[r] = rate_or_nan(num, den)
        automation[r] = clear.sum(axis=1) / max(int(population.sum()), 1)
        calibration_calls[r] = cal.sum(axis=1)
    any_certified = certified.any(axis=1)
    per_certificate = mean_or_none(np.where(certified, violated, np.nan).astype(np.float64))
    per_certificate_confident = mean_or_none(
        np.where(certified, confident, np.nan).astype(np.float64)
    )
    compound = (
        float((violated & certified).any(axis=1)[any_certified].mean())
        if any_certified.any()
        else None
    )
    compound_confident = (
        float((confident & certified).any(axis=1)[any_certified].mean())
        if any_certified.any()
        else None
    )
    first_week = np.where(any_certified, np.argmax(certified, axis=1) + 1, np.nan)
    return {
        "alpha": alpha,
        "delta": delta,
        "workload": "submissions",
        "stream_fraction": STREAM_FRACTION,
        "weeks": weeks,
        "resplits": resplits,
        "population_calls_mean": float(population_calls.mean()),
        "per_week": [
            {
                "week": k + 1,
                "calibration_calls_mean": float(calibration_calls[:, k].mean()),
                "certified_rate": float(certified[:, k].mean()),
                "violation_rate": float(violated[:, k].mean()),
                "confident_violation_rate": float(confident[:, k].mean()),
                "realized_error": mean_or_none(realized[:, k]),
                "automation_rate": float(automation[:, k].mean()),
                "median_threshold": {
                    role: (
                        None
                        if np.isnan(thresholds[:, k, j]).all()
                        else float(np.nanmedian(thresholds[:, k, j]))
                    )
                    for j, role in enumerate(ROLES)
                },
            }
            for k in range(weeks)
        ],
        "certificates_per_resplit_mean": float(certified.sum(axis=1).mean()),
        "first_certified_week_mean": mean_or_none(first_week),
        "per_certificate_violation_rate": per_certificate,
        "per_certificate_confident_violation_rate": per_certificate_confident,
        "compound_violation_rate": compound,
        "compound_confident_violation_rate": compound_confident,
        "believed_bound": delta,
        "union_bound": min(1.0, weeks * delta),
    }


def run(
    target: Target, *, alphas: tuple[float, ...] = ALPHAS, resplits: int = RESPLITS
) -> dict[str, Any]:
    peeks = {f"{a:g}": peek(target, alpha=a, resplits=resplits) for a in alphas}
    return {
        "title": TITLE,
        "spec": SPEC,
        "alphas": list(alphas),
        "resplits": resplits,
        "weeks": WEEKS,
        "peeks": peeks,
        "boundary": (
            "Learn-Then-Test bounds one certificate built on one calibration set; it says nothing "
            "about the sequence of certificates a recertifying team reads. A guarantee that holds "
            "at every recertification is anytime-valid (e-processes, confidence sequences), which "
            "Clearance does not build; see Benchlock."
        ),
        "headline": [
            {
                "alpha": a,
                "delta": peeks[f"{a:g}"]["delta"],
                "per_certificate_violation_rate": peeks[f"{a:g}"]["per_certificate_violation_rate"],
                "compound_violation_rate": peeks[f"{a:g}"]["compound_violation_rate"],
                "compound_confident_violation_rate": peeks[f"{a:g}"][
                    "compound_confident_violation_rate"
                ],
                "union_bound": peeks[f"{a:g}"]["union_bound"],
                "certificates_per_resplit_mean": peeks[f"{a:g}"]["certificates_per_resplit_mean"],
            }
            for a in alphas
        ],
    }

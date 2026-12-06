"""Phase 1.4 verify: the certifiability floor and the feasibility frontier, in simulation.

Floor. For each (α, δ, starts) the closed form gives n_min = min_calibration_size(α, δ, starts).
A perfect scorer scores every correct call high and every wrong call low; with all calls correct
(zero errors) the certificate must succeed in at least 1 − δ of resplits at n = n_min and never at
n = n_min − 1. Two perfect scorers are used: *discrete* (correct → 1.00, wrong → 0.00), the case
the single-start §7 walk can certify, and *continuous* (correct ~ U(0.9, 1), wrong ~ U(0, 0.1)),
which only the multi-start walk can certify. Both facts are recorded.

Frontier. For μ = 0.2 and α = 0.02 the ceiling on automation is (1 − μ)/(1 − α). For scorers of
every quality, including a perfect one, the true automation rate at the certified threshold must
not exceed the ceiling except in resplits where the certificate itself is violated (true risk
above α), and those are bounded by δ. The population curves are also swept directly: on every grid
point of every scorer, R(λ) ≤ α implies automation(λ) ≤ ceiling. If either check failed, the
formula would be wrong.

    uv run python bench/sim/floor_frontier.py          # writes bench/results/floor-frontier.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import binom

from bench.sim.generate import BinormalModel, seed_from
from clearance import __version__
from clearance.stats.floor import (
    floor_alpha,
    max_automation_rate,
    min_calibration_size,
    min_hold_fraction,
)
from clearance.stats.ltt import DEFAULT_STARTS, GRID, learn_then_test_batch

RESPLITS = 2000
FAMILY_ERROR = 0.01
DEFAULT_OUT = Path("bench/results") / "floor-frontier.json"

FLOOR_ALPHAS = (0.005, 0.01, 0.02, 0.05)
FLOOR_DELTAS = (0.01, 0.05, 0.10)
FLOOR_STARTS = (1, DEFAULT_STARTS)
FLOOR_SCORERS = ("perfect_discrete", "perfect_continuous")

FRONTIER_BASE_RATE = 0.2
FRONTIER_ALPHA = 0.02
FRONTIER_DELTA = 0.05
FRONTIER_SIZES = (1000, 5000)
FRONTIER_AUROCS = (0.6, 0.8, 0.95, 0.99)
TOLERANCE = 1e-9
"""Population quantities are exact; the tolerance only absorbs floating-point noise."""


DISCRETE_CORRECT = 1.0
"""The perfect discrete scorer's score for a correct call (a wrong one scores 0)."""
CONTINUOUS_CORRECT_LOW = 0.9
CONTINUOUS_CORRECT_HIGH = 1.0
"""The perfect continuous scorer draws correct calls from U(0.9, 1) ..."""
CONTINUOUS_WRONG_HIGH = 0.1
"""... and wrong calls from U(0, 0.1)."""
DEMO3_N = 23
"""Demo 3's labeled runs: the floor at this n is what the demo refuses on."""
DEMO3_DELTA = 0.05
DEMO3_ALPHA = 0.005
"""The α Demo 3 asks for; the study reports the n that would certify it."""


def perfect_scores(
    rng: np.random.Generator, labels: NDArray[np.int64], scorer: str
) -> NDArray[np.float64]:
    if scorer == "perfect_discrete":
        return np.where(labels == 1, 0.0, DISCRETE_CORRECT).astype(np.float64)
    if scorer == "perfect_continuous":
        high = rng.uniform(CONTINUOUS_CORRECT_LOW, CONTINUOUS_CORRECT_HIGH, labels.shape)
        low = rng.uniform(0.0, CONTINUOUS_WRONG_HIGH, labels.shape)
        return np.asarray(np.where(labels == 1, low, high), dtype=np.float64)
    raise ValueError(scorer)


@dataclass(frozen=True, slots=True)
class FloorCell:
    alpha: float
    delta: float
    starts: int
    scorer: str

    @property
    def tag(self) -> str:
        return f"alpha={self.alpha:g}|delta={self.delta:g}|starts={self.starts}|{self.scorer}"


@dataclass(frozen=True, slots=True)
class FloorResult:
    cell: FloorCell
    resplits: int
    n_min: int
    floor_at_n_min: float
    floor_at_n_min_minus_one: float
    certified_at_n_min: int
    certified_below_n_min: int
    can_start: bool
    """False for the continuous scorer with one start: nothing scores exactly 1.00."""
    passed: bool

    def to_json(self) -> dict[str, Any]:
        out = asdict(self)
        out["cell"]["tag"] = self.cell.tag
        return out


def floor_cells() -> tuple[FloorCell, ...]:
    return tuple(
        FloorCell(alpha, delta, starts, scorer)
        for alpha in FLOOR_ALPHAS
        for delta in FLOOR_DELTAS
        for starts in FLOOR_STARTS
        for scorer in FLOOR_SCORERS
    )


def run_floor_cell(cell: FloorCell, resplits: int = RESPLITS) -> FloorResult:
    n_min = min_calibration_size(cell.alpha, cell.delta, cell.starts)
    rng = np.random.default_rng(seed_from(f"floor|{cell.tag}"))
    counts: dict[int, int] = {}
    for n in (n_min, n_min - 1):
        if n <= 0:
            counts[n] = 0
            continue
        labels = np.zeros((resplits, n), dtype=np.int64)
        scores = perfect_scores(rng, labels, cell.scorer)
        idx = learn_then_test_batch(scores, labels, cell.alpha, cell.delta, starts=cell.starts)
        counts[n] = int((idx >= 0).sum())
    can_start = not (cell.scorer == "perfect_continuous" and cell.starts == 1)
    at_floor = counts[n_min]
    below = counts[n_min - 1]
    passed = below == 0 and (at_floor >= (1.0 - cell.delta) * resplits if can_start else True)
    return FloorResult(
        cell=cell,
        resplits=resplits,
        n_min=n_min,
        floor_at_n_min=floor_alpha(n_min, cell.delta, cell.starts),
        floor_at_n_min_minus_one=floor_alpha(n_min - 1, cell.delta, cell.starts)
        if n_min > 1
        else 1.0,
        certified_at_n_min=at_floor,
        certified_below_n_min=below,
        can_start=can_start,
        passed=passed,
    )


@dataclass(frozen=True, slots=True)
class FrontierCell:
    scorer: str
    n: int

    @property
    def tag(self) -> str:
        return f"{self.scorer}|n={self.n}"


@dataclass(frozen=True, slots=True)
class FrontierResult:
    cell: FrontierCell
    resplits: int
    ceiling: float
    certified: int
    violations: int
    exceedances: int
    exceedances_without_violation: int
    max_certified_automation: float
    max_violations_allowed: int
    passed: bool
    population_curve_consistent: bool
    """On every grid point: true risk ≤ α implies true automation ≤ ceiling."""

    def to_json(self) -> dict[str, Any]:
        out = asdict(self)
        out["cell"]["tag"] = self.cell.tag
        return out


def frontier_cells() -> tuple[FrontierCell, ...]:
    scorers = (*(f"binormal_auroc={a:g}" for a in FRONTIER_AUROCS), "perfect_continuous")
    return tuple(FrontierCell(scorer, n) for scorer in scorers for n in FRONTIER_SIZES)


def _frontier_model(scorer: str) -> BinormalModel | None:
    if scorer.startswith("binormal_auroc="):
        return BinormalModel(FRONTIER_BASE_RATE, float(scorer.split("=", 1)[1]))
    return None


def _perfect_population(threshold: float) -> tuple[float, float]:
    """(true selective risk, true automation) of the continuous perfect scorer at λ."""
    wrong_cleared = FRONTIER_BASE_RATE * max(0.0, min(1.0, (0.1 - threshold) / 0.1))
    right_cleared = (1.0 - FRONTIER_BASE_RATE) * (
        1.0 if threshold <= 0.9 else max(0.0, (1.0 - threshold) / 0.1)
    )
    total = wrong_cleared + right_cleared
    return (wrong_cleared / total if total > 0 else 0.0), total


def run_frontier_cell(
    cell: FrontierCell, resplits: int = RESPLITS, *, family_size: int = 1
) -> FrontierResult:
    ceiling = max_automation_rate(FRONTIER_BASE_RATE, FRONTIER_ALPHA)
    model = _frontier_model(cell.scorer)
    rng = np.random.default_rng(seed_from(f"frontier|{cell.tag}"))
    if model is not None:
        scores, labels = model.sample_many(rng, resplits, cell.n)
        risk_grid = model.selective_risk_on_grid(GRID)
        auto_grid = np.asarray([model.automation_rate(float(g)) for g in GRID])
    else:
        labels = (rng.random((resplits, cell.n)) < FRONTIER_BASE_RATE).astype(np.int64)
        scores = perfect_scores(rng, labels, "perfect_continuous")
        pop = [_perfect_population(float(g)) for g in GRID]
        risk_grid = np.asarray([r for r, _ in pop])
        auto_grid = np.asarray([a for _, a in pop])
    idx = learn_then_test_batch(scores, labels, FRONTIER_ALPHA, FRONTIER_DELTA)
    certified = idx >= 0
    safe = np.maximum(idx, 0)
    true_risk = np.where(certified, risk_grid[safe], 0.0)
    automation = np.where(certified, auto_grid[safe], 0.0)
    violations = certified & (true_risk > FRONTIER_ALPHA)
    exceed = certified & (automation > ceiling + TOLERANCE)
    allowed = int(binom.ppf(1.0 - FAMILY_ERROR / family_size, resplits, FRONTIER_DELTA))
    consistent = bool(np.all((risk_grid > FRONTIER_ALPHA) | (auto_grid <= ceiling + TOLERANCE)))
    return FrontierResult(
        cell=cell,
        resplits=resplits,
        ceiling=ceiling,
        certified=int(certified.sum()),
        violations=int(violations.sum()),
        exceedances=int(exceed.sum()),
        exceedances_without_violation=int((exceed & ~violations).sum()),
        max_certified_automation=float(automation.max()) if certified.any() else 0.0,
        max_violations_allowed=allowed,
        passed=bool(
            consistent and (exceed & ~violations).sum() == 0 and violations.sum() <= allowed
        ),
        population_curve_consistent=consistent,
    )


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def run_study(resplits: int = RESPLITS) -> dict[str, Any]:
    floors = [run_floor_cell(cell, resplits) for cell in floor_cells()]
    for r in floors:
        print(
            f"[floor] {'ok ' if r.passed else 'FAIL'} n_min={r.n_min:>4}"
            f" at_floor={r.certified_at_n_min / resplits:.3f}"
            f" below={r.certified_below_n_min}  {r.cell.tag}",
            file=sys.stderr,
        )
    cells = frontier_cells()
    frontier = [run_frontier_cell(cell, resplits, family_size=len(cells)) for cell in cells]
    for fr in frontier:
        print(
            f"[frontier] {'ok ' if fr.passed else 'FAIL'} cert={fr.certified / resplits:.3f}"
            f" max_auto={fr.max_certified_automation:.4f} ceiling={fr.ceiling:.4f}"
            f" exceed={fr.exceedances} viol={fr.violations}  {fr.cell.tag}",
            file=sys.stderr,
        )
    demo3 = {
        "n": DEMO3_N,
        "delta": DEMO3_DELTA,
        "floor_one_start": floor_alpha(DEMO3_N, DEMO3_DELTA, 1),
        "floor_default_starts": floor_alpha(DEMO3_N, DEMO3_DELTA, DEFAULT_STARTS),
        f"n_needed_alpha_{DEMO3_ALPHA}_one_start": min_calibration_size(
            DEMO3_ALPHA, DEMO3_DELTA, 1
        ),
        f"n_needed_alpha_{DEMO3_ALPHA}_default_starts": min_calibration_size(
            DEMO3_ALPHA, DEMO3_DELTA, DEFAULT_STARTS
        ),
    }
    return {
        "study": "floor-frontier",
        "format_version": 1,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "clearance_version": __version__,
        "generated_from_commit": git_commit(),
        "resplits": resplits,
        "default_starts": DEFAULT_STARTS,
        "floor": {
            "formula": "floor_alpha(n, delta, starts) = 1 - (delta/starts)^(1/n); "
            "min_calibration_size = ceil(ln(delta/starts) / ln(1 - alpha))",
            "cells": [r.to_json() for r in floors],
            "summary": {
                "cells": len(floors),
                "cells_passed": sum(r.passed for r in floors),
                "min_certified_fraction_at_floor_when_startable": min(
                    r.certified_at_n_min / resplits for r in floors if r.can_start
                ),
                "max_certified_below_floor": max(r.certified_below_n_min for r in floors),
                "continuous_scorer_one_start_certified_at_floor": sum(
                    r.certified_at_n_min for r in floors if not r.can_start
                ),
            },
            "demo3": demo3,
        },
        "frontier": {
            "base_rate": FRONTIER_BASE_RATE,
            "alpha": FRONTIER_ALPHA,
            "delta": FRONTIER_DELTA,
            "min_hold_fraction": min_hold_fraction(FRONTIER_BASE_RATE, FRONTIER_ALPHA),
            "max_automation_rate": max_automation_rate(FRONTIER_BASE_RATE, FRONTIER_ALPHA),
            "cells": [r.to_json() for r in frontier],
            "summary": {
                "cells": len(frontier),
                "cells_passed": sum(r.passed for r in frontier),
                "max_certified_automation": max(r.max_certified_automation for r in frontier),
                "exceedances_without_violation": sum(
                    r.exceedances_without_violation for r in frontier
                ),
                "all_population_curves_consistent": all(
                    r.population_curve_consistent for r in frontier
                ),
            },
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--resplits", type=int, default=RESPLITS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    study = run_study(args.resplits)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(study, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "floor": study["floor"]["summary"],
                "demo3": study["floor"]["demo3"],
                "frontier": study["frontier"]["summary"],
            },
            indent=2,
        )
    )
    print(f"wrote {args.out}", file=sys.stderr)
    ok = (
        study["floor"]["summary"]["cells_passed"] == study["floor"]["summary"]["cells"]
        and study["frontier"]["summary"]["cells_passed"] == study["frontier"]["summary"]["cells"]
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

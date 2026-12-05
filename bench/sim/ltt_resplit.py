"""Phase 1.2 verify (a) and (c): does fixed-sequence LTT hold its δ under resampling?

For every cell of base error rate × n × α × δ × scorer AUROC, draw ``RESPLITS`` independent
calibration sets from the binormal model, run the procedure on each, and look up the *true*
selective risk at the certified threshold in closed form. A violation is a resplit that certified a
threshold whose true risk exceeds α; an uncertified resplit clears nothing and cannot violate. The
guarantee says the violation rate is at most δ. The closed form is the infinite-test-split limit of
"realized test selective risk", so it checks the guarantee itself rather than a noisy estimate of
it; a finite test split of the same size n is also drawn and its violation rate reported, because
that is the number a user without ground truth would see.

Monte-Carlo tolerance: a cell fails when its violation count exceeds the 1 − FAMILY_ERROR / cells
quantile of Bin(RESPLITS, δ), so a perfectly valid procedure fails somewhere in the study with
probability at most FAMILY_ERROR. Nothing here is typed in by hand; run

    uv run python bench/sim/ltt_resplit.py            # full study → bench/results/ltt-resplit.json
    uv run python bench/sim/ltt_resplit.py --quick    # the reduced grid pytest uses

The study also sweeps the number of fixed-sequence starts (the Phase 1.2 finding: one start from
λ = 1.00 cannot certify a continuous score) and runs the non-monotone-risk scorer for verify (c).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.stats import binom

from bench.sim.generate import BinormalModel, NonMonotoneModel, seed_from
from clearance import __version__
from clearance.stats.ltt import DEFAULT_STARTS, GRID, counts_on_grid_batch, learn_then_test_batch

RESPLITS = 2000
SWEEP_RESPLITS = 500
"""Resplits per cell in the starts sweep, which measures power (a mean), not validity (a tail)."""
FAMILY_ERROR = 0.01
"""Probability that a valid procedure fails at least one cell of the whole study."""

BASE_RATES = (0.02, 0.05, 0.10, 0.20)
SIZES = (100, 300, 1000, 3000)
ALPHAS = (0.005, 0.01, 0.02, 0.05)
DELTAS = (0.01, 0.05, 0.10)
AUROCS = (0.80, 0.95)
STARTS_SWEEP = (1, 2, 3, 4, 5, 10, 20, 101)

DEFAULT_OUT = Path("bench/results") / "ltt-resplit.json"

type Scorer = Literal["binormal", "non_monotone"]


@dataclass(frozen=True, slots=True)
class Cell:
    scorer: Scorer
    base_rate: float
    n: int
    alpha: float
    delta: float
    auroc: float | None
    starts: int

    @property
    def tag(self) -> str:
        auroc = "-" if self.auroc is None else f"{self.auroc:g}"
        return (
            f"{self.scorer}|mu={self.base_rate:g}|n={self.n}|alpha={self.alpha:g}"
            f"|delta={self.delta:g}|auroc={auroc}|starts={self.starts}"
        )


@dataclass(frozen=True, slots=True)
class CellResult:
    cell: Cell
    resplits: int
    certified: int
    violations: int
    violation_rate: float
    violation_rate_given_certified: float
    max_violations_allowed: int
    passed: bool
    test_split_violations: int
    test_split_violation_rate: float
    mean_true_risk_at_threshold: float
    mean_automation_rate: float
    median_threshold: float | None

    def to_json(self) -> dict[str, Any]:
        out = asdict(self)
        out["cell"]["tag"] = self.cell.tag
        return out


def binormal_cells(starts: int = DEFAULT_STARTS) -> tuple[Cell, ...]:
    return tuple(
        Cell("binormal", mu, n, alpha, delta, auroc, starts)
        for mu in BASE_RATES
        for n in SIZES
        for alpha in ALPHAS
        for delta in DELTAS
        for auroc in AUROCS
    )


def quick_cells(starts: int = DEFAULT_STARTS) -> tuple[Cell, ...]:
    """The reduced grid pytest runs: 16 cells."""
    return tuple(
        Cell("binormal", mu, n, alpha, delta, 0.85, starts)
        for mu in (0.05, 0.20)
        for n in (200, 1000)
        for alpha in (0.01, 0.05)
        for delta in (0.05, 0.10)
    )


def starts_sweep_cells(quick: bool = False) -> tuple[Cell, ...]:
    """Every binormal cell at every number of starts: the evidence behind DEFAULT_STARTS."""
    base = quick_cells() if quick else binormal_cells()
    return tuple(
        Cell(c.scorer, c.base_rate, c.n, c.alpha, c.delta, c.auroc, starts)
        for starts in STARTS_SWEEP
        for c in base
    )


def non_monotone_cells(starts: int = DEFAULT_STARTS) -> tuple[Cell, ...]:
    return tuple(
        Cell("non_monotone", mu, n, alpha, delta, None, starts)
        for mu in (0.03, 0.05)
        for n in (300, 1000, 3000)
        for alpha in (0.02, 0.05)
        for delta in (0.05, 0.10)
    )


def model_for(cell: Cell) -> BinormalModel | NonMonotoneModel:
    if cell.scorer == "binormal":
        if cell.auroc is None:
            raise ValueError("a binormal cell needs an AUROC")
        return BinormalModel(cell.base_rate, cell.auroc)
    return NonMonotoneModel(cell.base_rate)


def max_violations_allowed(resplits: int, delta: float, cells: int) -> int:
    """Largest violation count consistent with validity at family error FAMILY_ERROR."""
    return int(binom.ppf(1.0 - FAMILY_ERROR / cells, resplits, delta))


def run_cell(
    cell: Cell, resplits: int = RESPLITS, *, family_size: int = 1, chunk: int = 500
) -> CellResult:
    model = model_for(cell)
    rng = np.random.default_rng(seed_from(f"ltt-resplit|{cell.tag}"))
    grid = np.asarray(GRID)
    risk_grid = model.selective_risk_on_grid(GRID)
    automation_grid = np.asarray([model.automation_rate(float(g)) for g in GRID])

    indices: list[NDArray[np.int64]] = []
    test_violations = 0
    for offset in range(0, resplits, chunk):
        rows = min(chunk, resplits - offset)
        scores, labels = model.sample_many(rng, rows, cell.n)
        idx = learn_then_test_batch(scores, labels, cell.alpha, cell.delta, starts=cell.starts)
        # An independent test split of the same size: what a user without ground truth sees.
        test_scores, test_labels = model.sample_many(rng, rows, cell.n)
        cleared, errors = counts_on_grid_batch(test_scores, test_labels, GRID)
        certified_rows = np.flatnonzero(idx >= 0)
        m = cleared[certified_rows, idx[certified_rows]]
        k = errors[certified_rows, idx[certified_rows]]
        realized = np.where(m > 0, k / np.maximum(m, 1), 0.0)
        test_violations += int((realized > cell.alpha).sum())
        indices.append(idx)

    idx = np.concatenate(indices)
    certified = idx >= 0
    safe_idx = np.maximum(idx, 0)
    true_risk = np.where(certified, risk_grid[safe_idx], 0.0)
    violations = int((certified & (true_risk > cell.alpha)).sum())
    n_certified = int(certified.sum())
    allowed = max_violations_allowed(resplits, cell.delta, family_size)
    thresholds = grid[idx[certified]]
    return CellResult(
        cell=cell,
        resplits=resplits,
        certified=n_certified,
        violations=violations,
        violation_rate=violations / resplits,
        violation_rate_given_certified=(violations / n_certified) if n_certified else 0.0,
        max_violations_allowed=allowed,
        passed=violations <= allowed,
        test_split_violations=test_violations,
        test_split_violation_rate=test_violations / resplits,
        mean_true_risk_at_threshold=float(true_risk[certified].mean()) if n_certified else 0.0,
        mean_automation_rate=float(np.where(certified, automation_grid[safe_idx], 0.0).mean()),
        median_threshold=float(np.median(thresholds)) if n_certified else None,
    )


def run_cells(cells: tuple[Cell, ...], resplits: int, *, label: str) -> list[CellResult]:
    results: list[CellResult] = []
    for i, cell in enumerate(cells, 1):
        result = run_cell(cell, resplits, family_size=len(cells))
        results.append(result)
        flag = "ok " if result.passed else "FAIL"
        print(
            f"[{label} {i:>3}/{len(cells)}] {flag} viol={result.violation_rate:.4f}"
            f" (max {result.max_violations_allowed / resplits:.4f})"
            f" cert={result.certified / resplits:.2f} auto={result.mean_automation_rate:.2f}"
            f"  {cell.tag}",
            file=sys.stderr,
        )
    return results


def summarize(results: list[CellResult]) -> dict[str, Any]:
    if not results:
        return {"cells": 0}
    worst = max(results, key=lambda r: r.violation_rate - r.cell.delta)
    return {
        "cells": len(results),
        "cells_passed": sum(r.passed for r in results),
        "max_violation_rate": max(r.violation_rate for r in results),
        "max_violation_rate_minus_delta": worst.violation_rate - worst.cell.delta,
        "worst_cell": worst.cell.tag,
        "mean_certified_fraction": float(np.mean([r.certified / r.resplits for r in results])),
        "mean_automation_rate": float(np.mean([r.mean_automation_rate for r in results])),
        "max_test_split_violation_rate": max(r.test_split_violation_rate for r in results),
    }


def summarize_sweep(results: list[CellResult]) -> dict[str, Any]:
    """Per number of starts: mean certified fraction, mean automation, worst violation rate."""
    per_starts: dict[str, Any] = {}
    for starts in STARTS_SWEEP:
        rows = [r for r in results if r.cell.starts == starts]
        if not rows:
            continue
        per_starts[str(starts)] = {
            "cells": len(rows),
            "cells_passed": sum(r.passed for r in rows),
            "mean_certified_fraction": float(np.mean([r.certified / r.resplits for r in rows])),
            "mean_automation_rate": float(np.mean([r.mean_automation_rate for r in rows])),
            "max_violation_rate": max(r.violation_rate for r in rows),
        }
    recommended = max(per_starts, key=lambda k: per_starts[k]["mean_automation_rate"])
    return {
        "criterion": "largest mean certified automation rate over the binormal grid "
        "(an uncertified resplit automates nothing)",
        "per_starts": per_starts,
        "recommended_starts": int(recommended),
    }


def compact(result: CellResult) -> dict[str, Any]:
    """The sweep's per-cell row: enough to recompute every summary, small enough to commit."""
    return {
        "tag": result.cell.tag,
        "starts": result.cell.starts,
        "resplits": result.resplits,
        "certified": result.certified,
        "violations": result.violations,
        "max_violations_allowed": result.max_violations_allowed,
        "passed": result.passed,
        "mean_automation_rate": round(result.mean_automation_rate, 6),
    }


def sign_changes(curve: NDArray[np.float64], tol: float = 1e-12) -> int:
    diffs = np.diff(curve)
    signs = np.sign(np.where(np.abs(diffs) <= tol, 0.0, diffs))
    nonzero = signs[signs != 0]
    return int((nonzero[1:] != nonzero[:-1]).sum())


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def run_study(resplits: int = RESPLITS, *, quick: bool = False) -> dict[str, Any]:
    main_cells = quick_cells() if quick else binormal_cells()
    main = run_cells(main_cells, resplits, label="binormal")
    sweep_resplits = min(resplits, SWEEP_RESPLITS)
    sweep = run_cells(starts_sweep_cells(quick), sweep_resplits, label="starts")
    nm_cells = non_monotone_cells()[:4] if quick else non_monotone_cells()
    non_monotone = run_cells(nm_cells, resplits, label="non-mono")
    curves = {
        f"{mu:g}": NonMonotoneModel(mu).selective_risk_on_grid(GRID)
        for mu in sorted({c.base_rate for c in nm_cells})
    }
    return {
        "study": "ltt-resplit",
        "format_version": 1,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "clearance_version": __version__,
        "generated_from_commit": git_commit(),
        "quick": quick,
        "resplits": resplits,
        "grid": {"size": len(GRID), "first": GRID[0], "last": GRID[-1], "step": 0.01},
        "pvalue_kind": "exact",
        "risk": "selective",
        "default_starts": DEFAULT_STARTS,
        "tolerance": {
            "rule": "a cell fails when violations exceed the 1 - FAMILY_ERROR/cells quantile "
            "of Bin(resplits, delta)",
            "family_error": FAMILY_ERROR,
        },
        "binormal": {"cells": [r.to_json() for r in main], "summary": summarize(main)},
        "starts_sweep": {
            "starts": list(STARTS_SWEEP),
            "resplits": sweep_resplits,
            "cells": [compact(r) for r in sweep],
            "summary": summarize(sweep) | summarize_sweep(sweep),
        },
        "non_monotone": {
            "model": asdict(NonMonotoneModel(0.05)) | {"base_rate": "per cell"},
            "risk_curves": {mu: curve.tolist() for mu, curve in curves.items()},
            "risk_curve_sign_changes": {mu: sign_changes(c) for mu, c in curves.items()},
            "cells": [r.to_json() for r in non_monotone],
            "summary": summarize(non_monotone),
        },
    }


def write_study(study: dict[str, Any], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(study, indent=2, sort_keys=True) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--resplits", type=int, default=RESPLITS)
    parser.add_argument("--quick", action="store_true", help="reduced grid, for smoke runs")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    study = run_study(args.resplits, quick=args.quick)
    write_study(study, args.out)
    all_passed = all(
        r["passed"]
        for block in ("binormal", "starts_sweep", "non_monotone")
        for r in study[block]["cells"]
    )
    print(
        json.dumps(
            {k: study[k]["summary"] for k in ("binormal", "starts_sweep", "non_monotone")}, indent=2
        )
    )
    print(f"wrote {args.out}", file=sys.stderr)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

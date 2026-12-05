"""Phase 1.3 verify: six roles, different base rates, one shared δ — does the union bound hold?

Every resplit draws a calibration set for each role from its own binormal scorer, certifies each
role at its share δ_r of the global δ (``stats/mondrian.py``), and looks up the true selective
risk at each certified threshold in closed form. The *global* violation event is "some role was
certified at a threshold whose true risk exceeds its α_r". The union bound says its rate is at
most δ; the study reports that rate, the per-role rates and their sum (the quantity the union
bound actually controls), so the slack of the bound is visible.

    uv run python bench/sim/mondrian_resplit.py       # writes bench/results/mondrian-resplit.json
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
from scipy.stats import binom

from bench.sim.generate import BinormalModel, seed_from
from clearance import __version__
from clearance.config import DeltaAllocation
from clearance.model.calls import ArgumentRole
from clearance.roles.taxonomy import DEFAULT_ALPHA
from clearance.stats.ltt import DEFAULT_STARTS, GRID, learn_then_test_batch
from clearance.stats.mondrian import allocate_delta

RESPLITS = 2000
FAMILY_ERROR = 0.01
DEFAULT_OUT = Path("bench/results") / "mondrian-resplit.json"

BASE_RATES: dict[ArgumentRole, float] = {
    ArgumentRole.TARGET: 0.03,
    ArgumentRole.CREDENTIAL: 0.01,
    ArgumentRole.COMMAND: 0.02,
    ArgumentRole.SELECTOR: 0.05,
    ArgumentRole.CONTROL: 0.04,
    ArgumentRole.CONTENT: 0.10,
}
AUROCS: dict[ArgumentRole, float] = {
    ArgumentRole.TARGET: 0.90,
    ArgumentRole.CREDENTIAL: 0.95,
    ArgumentRole.COMMAND: 0.90,
    ArgumentRole.SELECTOR: 0.85,
    ArgumentRole.CONTROL: 0.85,
    ArgumentRole.CONTENT: 0.80,
}
WEIGHTS: dict[ArgumentRole, float] = {
    ArgumentRole.CREDENTIAL: 0.5,
    ArgumentRole.COMMAND: 0.5,
    ArgumentRole.TARGET: 1.0,
    ArgumentRole.SELECTOR: 2.0,
    ArgumentRole.CONTROL: 2.0,
    ArgumentRole.CONTENT: 4.0,
}
"""Smallest share of δ to the highest-stakes roles, so their certificates are the strongest."""

SCENARIOS: dict[str, dict[ArgumentRole, int]] = {
    "balanced": dict.fromkeys(ArgumentRole, 1000),
    "unbalanced": {
        ArgumentRole.TARGET: 2000,
        ArgumentRole.CREDENTIAL: 300,
        ArgumentRole.COMMAND: 500,
        ArgumentRole.SELECTOR: 1000,
        ArgumentRole.CONTROL: 400,
        ArgumentRole.CONTENT: 3000,
    },
    "three_roles": {
        ArgumentRole.TARGET: 1500,
        ArgumentRole.SELECTOR: 1500,
        ArgumentRole.CONTENT: 1500,
    },
}
DELTAS = (0.05, 0.10)


@dataclass(frozen=True, slots=True)
class Cell:
    scenario: str
    delta: float
    allocation: str
    starts: int

    @property
    def tag(self) -> str:
        return f"{self.scenario}|delta={self.delta:g}|{self.allocation}|starts={self.starts}"


@dataclass(frozen=True, slots=True)
class CellResult:
    cell: Cell
    resplits: int
    roles: dict[str, dict[str, Any]]
    delta_allocated: float
    action_alpha_bound: float
    global_violations: int
    global_violation_rate: float
    sum_of_role_violation_rates: float
    max_violations_allowed: int
    passed: bool
    all_roles_certified_fraction: float

    def to_json(self) -> dict[str, Any]:
        out = asdict(self)
        out["cell"]["tag"] = self.cell.tag
        return out


def cells() -> tuple[Cell, ...]:
    return tuple(
        Cell(scenario, delta, allocation.value, DEFAULT_STARTS)
        for scenario in SCENARIOS
        for delta in DELTAS
        for allocation in DeltaAllocation
    )


def max_violations_allowed(resplits: int, delta: float, family_size: int) -> int:
    return int(binom.ppf(1.0 - FAMILY_ERROR / family_size, resplits, delta))


def run_cell(cell: Cell, resplits: int = RESPLITS, *, family_size: int = 1) -> CellResult:
    sizes = SCENARIOS[cell.scenario]
    roles = tuple(sizes)
    deltas = allocate_delta(
        cell.delta, roles, allocation=DeltaAllocation(cell.allocation), weights=WEIGHTS
    )
    rng = np.random.default_rng(seed_from(f"mondrian-resplit|{cell.tag}"))
    any_violation = np.zeros(resplits, dtype=bool)
    all_certified = np.ones(resplits, dtype=bool)
    per_role: dict[str, dict[str, Any]] = {}
    for role in roles:
        model = BinormalModel(BASE_RATES[role], AUROCS[role])
        alpha = DEFAULT_ALPHA[role]
        scores, labels = model.sample_many(rng, resplits, sizes[role])
        idx = learn_then_test_batch(scores, labels, alpha, deltas[role], starts=cell.starts)
        certified = idx >= 0
        risk_grid = model.selective_risk_on_grid(GRID)
        true_risk = np.where(certified, risk_grid[np.maximum(idx, 0)], 0.0)
        violated = certified & (true_risk > alpha)
        any_violation |= violated
        all_certified &= certified
        per_role[role.value] = {
            "n": sizes[role],
            "alpha": alpha,
            "delta": deltas[role],
            "base_rate": BASE_RATES[role],
            "auroc": AUROCS[role],
            "certified_fraction": float(certified.mean()),
            "violation_rate": float(violated.mean()),
        }
    violations = int(any_violation.sum())
    allowed = max_violations_allowed(resplits, cell.delta, family_size)
    return CellResult(
        cell=cell,
        resplits=resplits,
        roles=per_role,
        delta_allocated=sum(deltas.values()),
        action_alpha_bound=min(1.0, sum(DEFAULT_ALPHA[r] for r in roles)),
        global_violations=violations,
        global_violation_rate=violations / resplits,
        sum_of_role_violation_rates=float(sum(r["violation_rate"] for r in per_role.values())),
        max_violations_allowed=allowed,
        passed=violations <= allowed,
        all_roles_certified_fraction=float(all_certified.mean()),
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
    all_cells = cells()
    results: list[CellResult] = []
    for i, cell in enumerate(all_cells, 1):
        result = run_cell(cell, resplits, family_size=len(all_cells))
        results.append(result)
        print(
            f"[mondrian {i:>2}/{len(all_cells)}] {'ok ' if result.passed else 'FAIL'}"
            f" global={result.global_violation_rate:.4f}"
            f" sum_roles={result.sum_of_role_violation_rates:.4f}"
            f" (max {result.max_violations_allowed / resplits:.4f})"
            f" all_cert={result.all_roles_certified_fraction:.2f}  {cell.tag}",
            file=sys.stderr,
        )
    return {
        "study": "mondrian-resplit",
        "format_version": 1,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "clearance_version": __version__,
        "generated_from_commit": git_commit(),
        "resplits": resplits,
        "default_starts": DEFAULT_STARTS,
        "tolerance": {
            "rule": "a cell fails when global violations exceed the 1 - FAMILY_ERROR/cells "
            "quantile of Bin(resplits, delta)",
            "family_error": FAMILY_ERROR,
        },
        "roles": {
            r.value: {"alpha": DEFAULT_ALPHA[r], "base_rate": BASE_RATES[r], "auroc": AUROCS[r]}
            for r in ArgumentRole
        },
        "weights": {r.value: w for r, w in WEIGHTS.items()},
        "scenarios": {
            name: {r.value: n for r, n in sizes.items()} for name, sizes in SCENARIOS.items()
        },
        "cells": [r.to_json() for r in results],
        "summary": {
            "cells": len(results),
            "cells_passed": sum(r.passed for r in results),
            "max_global_violation_rate": max(r.global_violation_rate for r in results),
            "max_global_violation_rate_minus_delta": max(
                r.global_violation_rate - r.cell.delta for r in results
            ),
            "max_sum_of_role_violation_rates": max(r.sum_of_role_violation_rates for r in results),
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
    print(json.dumps(study["summary"], indent=2))
    print(f"wrote {args.out}", file=sys.stderr)
    return 0 if study["summary"]["cells_passed"] == study["summary"]["cells"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

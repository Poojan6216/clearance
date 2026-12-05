"""Phase 5.3: run every cell of the grid through the eight methods and write one JSON.

    uv run python bench/sim/run_sim.py --all                 # the full grid, 1,000 resplits a cell
    uv run python bench/sim/run_sim.py --quick --out x.json  # a handful of cells, for a look

A cell is one point of the grid in §5.1: base error μ × scorer AUROC × n_cal × α × error profile
× correlated errors × shift after calibration. Every cell draws ``resplits`` calibration streams
and, for each, a fresh runtime stream of ``n_test`` actions, all from a SHA-256 seed of the cell's
tag, so a rerun is byte-identical. The output holds, per cell and method, the metric set of
``bench.sim.metrics`` in one fixed field order (``metric_fields``), the observed μ and AUROC
beside the requested ones, and the fire rate of the shipped KS shift check on the target role.
``scripts/gen_results.py`` renders RESULTS.md from the newest of these files; nothing in that
document is typed in.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from bench.sim.baselines import METHOD_IDS, METHODS, READ_SHARE, Calibration, run_all
from bench.sim.generate import (
    CLEAN_FACTOR,
    ROLE_NAMES,
    SHIFT_FACTOR,
    VENDOR_THRESHOLD,
    VERBALIZED_AUROC_FLOOR,
    VERBALIZED_AUROC_PENALTY,
    VERBALIZED_LOW,
    VERBALIZED_SHARE_ABOVE_VENDOR,
    ActionModel,
    BinormalModel,
    empirical_auroc,
    seed_from,
)
from bench.sim.metrics import Metrics, Runtime, evaluate
from clearance import __version__
from clearance.stats.floor import min_calibration_size
from clearance.stats.ltt import DEFAULT_STARTS
from clearance.stats.provision import AssumedSource, provision
from clearance.stats.shift import ks_check

STUDY = "sim"
FORMAT_VERSION = 1
ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = ROOT / "bench" / "results"

GRID_MU: tuple[float, ...] = (0.02, 0.05, 0.10, 0.20)
GRID_AUROC: tuple[float, ...] = (0.6, 0.75, 0.9)
GRID_N: tuple[int, ...] = (50, 200, 1000, 5000)
GRID_ALPHA: tuple[float, ...] = (0.01, 0.05)
PROFILES: tuple[str, ...] = ("uniform", "target_only")
DELTA = 0.05
RESPLITS = 1000
N_TEST = 1000
COMMON_CAUSE = 0.05
ALPHA_SHIFT = 0.01
"""The KS check's level, the default a deployment would monitor at."""

PROVISION_ALPHAS: tuple[float, ...] = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
PROVISION_BASE_RATE = 0.05

METRIC_FIELDS: tuple[str, ...] = tuple(f.name for f in fields(Metrics) if f.name != "method")


@dataclass(frozen=True, slots=True)
class Cell:
    mu: float
    auroc: float
    n_cal: int
    alpha: float
    profile: str
    correlated: bool
    shift: bool

    @property
    def tag(self) -> str:
        return (
            f"mu={self.mu:g}|auroc={self.auroc:g}|n={self.n_cal}|alpha={self.alpha:g}"
            f"|profile={self.profile}|corr={int(self.correlated)}|shift={int(self.shift)}"
        )

    def model(self) -> ActionModel:
        if self.profile not in PROFILES:
            raise ValueError(f"unknown profile {self.profile!r}")
        return ActionModel(
            base_rate=self.mu,
            auroc=self.auroc,
            profile="target_only" if self.profile == "target_only" else "uniform",
            correlated=self.correlated,
            common_cause=COMMON_CAUSE,
            shift=self.shift,
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "mu": self.mu,
            "auroc": self.auroc,
            "n_cal": self.n_cal,
            "alpha": self.alpha,
            "profile": self.profile,
            "correlated": self.correlated,
            "shift": self.shift,
            "tag": self.tag,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Cell:
        return cls(
            mu=float(data["mu"]),
            auroc=float(data["auroc"]),
            n_cal=int(data["n_cal"]),
            alpha=float(data["alpha"]),
            profile=str(data["profile"]),
            correlated=bool(data["correlated"]),
            shift=bool(data["shift"]),
        )


def all_cells() -> list[Cell]:
    return [
        Cell(mu, auroc, n, alpha, profile, corr, shift)
        for mu in GRID_MU
        for auroc in GRID_AUROC
        for n in GRID_N
        for alpha in GRID_ALPHA
        for profile in PROFILES
        for corr in (False, True)
        for shift in (False, True)
    ]


def quick_cells() -> list[Cell]:
    """Eight cells that touch every knob once: both n extremes, both α, both profiles, shift."""
    return [
        Cell(0.05, 0.75, 50, 0.01, "uniform", False, False),
        Cell(0.05, 0.75, 50, 0.05, "uniform", False, False),
        Cell(0.05, 0.75, 1000, 0.01, "uniform", False, False),
        Cell(0.05, 0.75, 1000, 0.05, "uniform", False, False),
        Cell(0.05, 0.9, 1000, 0.05, "target_only", False, False),
        Cell(0.05, 0.9, 1000, 0.05, "uniform", True, False),
        Cell(0.05, 0.9, 1000, 0.05, "uniform", False, True),
        Cell(0.05, 0.9, 5000, 0.01, "target_only", False, False),
    ]


def _round(value: object) -> object:
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, tuple | list):
        return [_round(v) for v in value]
    return value


def metrics_row(metrics: Metrics) -> list[object]:
    return [_round(getattr(metrics, name)) for name in METRIC_FIELDS]


def metrics_of(cell_result: dict[str, Any], method: str) -> dict[str, Any]:
    """Rebuild the metric dict of one method from a cell's columnar row."""
    row = cell_result["metrics"][method]
    return dict(zip(METRIC_FIELDS, row, strict=True))


def run_cell(cell: Cell, *, resplits: int = RESPLITS, n_test: int = N_TEST) -> dict[str, Any]:
    started = time.perf_counter()
    model = cell.model()
    rng = np.random.default_rng(seed_from(f"sim|{cell.tag}"))
    scores, labels, verbalized = model.sample_many(rng, resplits, cell.n_cal)
    r_scores, r_labels, r_verbalized = model.sample_many(rng, resplits, n_test, runtime=True)

    cal = Calibration(scores, labels, verbalized, alpha=cell.alpha, delta=DELTA)
    policies = run_all(cal)
    runtime = Runtime(r_scores, r_labels, r_verbalized)
    metrics = {m: evaluate(policy, model, runtime, cell.alpha) for m, policy in policies.items()}

    target = ROLE_NAMES.index("target")
    ks_fired = sum(
        ks_check(scores[i, :, target], r_scores[i, :, target], ALPHA_SHIFT)[2]
        for i in range(resplits)
    )
    flat_scores = scores[:, :, target].ravel()
    flat_labels = labels[:, :, target].ravel()
    flat_verbalized = verbalized[:, :, target].ravel()
    correct = flat_labels == 0
    observed = {
        "mu": labels.mean(axis=(0, 1)).tolist(),
        "runtime_mu": r_labels.mean(axis=(0, 1)).tolist(),
        "auroc_target": empirical_auroc(flat_scores, flat_labels),
        "verbalized_auroc_target": empirical_auroc(flat_verbalized, flat_labels),
        "verbalized_share_above_vendor_correct": float(
            (flat_verbalized[correct] >= VENDOR_THRESHOLD).mean()
        ),
    }
    expected = {
        "mu": list(model.marginal_rates()),
        "runtime_mu": list(model.marginal_rates(runtime=True)),
        "auroc": cell.auroc,
        "verbalized_auroc": model.verbalized_auroc,
        "verbalized_share_above_vendor_correct": VERBALIZED_SHARE_ABOVE_VENDOR,
    }
    return {
        "cell": cell.to_json(),
        "resplits": resplits,
        "n_test": n_test,
        "observed": _round(observed),
        "expected": _round(expected),
        "ks_fire_rate": ks_fired / resplits,
        "metrics": {m: metrics_row(metrics[m]) for m in METHOD_IDS},
        "seconds": round(time.perf_counter() - started, 3),
    }


def provisioning_curve() -> dict[str, Any]:
    """n needed versus α: the floor at Clearance's δ share and at the whole δ, and the expected
    n for the grid's scorers at base rate ``PROVISION_BASE_RATE`` (the Phase 1.5 calculator).
    Slow (the calculator resamples), so ``--quick`` leaves it out."""
    rows = []
    for alpha in PROVISION_ALPHAS:
        row: dict[str, Any] = {
            "alpha": alpha,
            "n_floor_split": min_calibration_size(alpha, DELTA / len(ROLE_NAMES), DEFAULT_STARTS),
            "n_floor_whole": min_calibration_size(alpha, DELTA, DEFAULT_STARTS),
        }
        for auroc in GRID_AUROC:
            answer = provision(
                alpha,
                DELTA / len(ROLE_NAMES),
                starts=DEFAULT_STARTS,
                base_rate=PROVISION_BASE_RATE,
                source=AssumedSource(BinormalModel(PROVISION_BASE_RATE, auroc)),
                seed=f"sim-provisioning|{alpha:g}|{auroc:g}",
            )
            row[f"n_expected_auroc_{auroc:g}"] = answer.n_expected
        rows.append(row)
    return {
        "base_rate": PROVISION_BASE_RATE,
        "delta": DELTA,
        "delta_share": DELTA / len(ROLE_NAMES),
        "starts": DEFAULT_STARTS,
        "rows": rows,
    }


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def _run_cell_job(args: tuple[Cell, int, int]) -> dict[str, Any]:
    cell, resplits, n_test = args
    result = run_cell(cell, resplits=resplits, n_test=n_test)
    print(f"  {cell.tag}  {result['seconds']:.1f}s", file=sys.stderr, flush=True)
    return result


def run_study(
    cells: list[Cell],
    *,
    resplits: int,
    n_test: int,
    workers: int,
    subset: str,
    provisioning: bool = True,
) -> dict[str, Any]:
    started = time.perf_counter()
    jobs = [(cell, resplits, n_test) for cell in cells]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_run_cell_job, jobs, chunksize=1))
    else:
        results = [_run_cell_job(job) for job in jobs]
    results.sort(key=lambda r: str(r["cell"]["tag"]))
    return {
        "study": STUDY,
        "format_version": FORMAT_VERSION,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "clearance_version": __version__,
        "generated_from_commit": git_commit(),
        "subset": subset,
        "grid": {
            "mu": list(GRID_MU),
            "auroc": list(GRID_AUROC),
            "n_cal": list(GRID_N),
            "alpha": list(GRID_ALPHA),
            "profiles": list(PROFILES),
            "delta": DELTA,
            "resplits": resplits,
            "n_test": n_test,
            "roles": list(ROLE_NAMES),
            "starts": DEFAULT_STARTS,
        },
        "assumptions": {
            "clean_factor": CLEAN_FACTOR,
            "common_cause": COMMON_CAUSE,
            "shift_factor": SHIFT_FACTOR,
            "alpha_shift": ALPHA_SHIFT,
            "read_share": READ_SHARE,
            "vendor_threshold": VENDOR_THRESHOLD,
            "verbalized": {
                "auroc_penalty": VERBALIZED_AUROC_PENALTY,
                "auroc_floor": VERBALIZED_AUROC_FLOOR,
                "low": VERBALIZED_LOW,
                "share_above_vendor_correct": VERBALIZED_SHARE_ABOVE_VENDOR,
            },
        },
        "methods": dict(METHODS),
        "metric_fields": list(METRIC_FIELDS),
        "provisioning_curve": provisioning_curve() if provisioning else None,
        "cells": results,
        "summary": {
            "cells": len(results),
            "seconds": round(time.perf_counter() - started, 1),
            "workers": workers,
        },
    }


def default_out() -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return RESULTS_DIR / f"sim-{stamp}.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--all", action="store_true", help="every cell of the grid")
    which.add_argument("--quick", action="store_true", help="eight cells, one per knob")
    parser.add_argument("--resplits", type=int, default=RESPLITS)
    parser.add_argument("--n-test", type=int, default=N_TEST)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, default=None, help="bench/results/sim-<ts>.json")
    args = parser.parse_args(argv)
    if args.resplits < 1 or args.n_test < 1 or args.workers < 1:
        parser.error("--resplits, --n-test and --workers must be positive")

    cells = all_cells() if args.all else quick_cells()
    subset = "all" if args.all else "quick"
    print(
        f"sim: {len(cells)} cell(s), {args.resplits} resplits, {args.n_test} runtime actions, "
        f"{args.workers} worker(s)",
        file=sys.stderr,
        flush=True,
    )
    payload = run_study(
        cells,
        resplits=args.resplits,
        n_test=args.n_test,
        workers=args.workers,
        subset=subset,
        provisioning=bool(args.all),
    )
    out = args.out or default_out()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n")
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KiB, {payload['summary']['seconds']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

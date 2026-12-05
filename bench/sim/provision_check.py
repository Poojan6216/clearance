"""Phase 1.5 verify: at the provisioning calculator's recommended n, does certification succeed?

For each assumed (α, base rate, AUROC) the calculator returns the floor and the expected n. Fresh
resplits (a different seed from the calculator's own) are then drawn at the recommended n and the
fraction that certifies is recorded; it must be at least the target the calculator aimed for, up to
Monte-Carlo noise. Scenarios the calculator declares out of reach are recorded as such.

    uv run python bench/sim/provision_check.py         # writes bench/results/provision-check.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from clearance import __version__
from clearance.stats.ltt import DEFAULT_STARTS, GRID, learn_then_test_batch
from clearance.stats.provision import TARGET_SUCCESS, AssumedSource, provision
from clearance.stats.synthetic import BinormalModel, seed_from

RESPLITS = 2000
DEFAULT_OUT = Path("bench/results") / "provision-check.json"
DELTA = 0.05
ALPHAS = (0.01, 0.02, 0.05)
BASE_RATES = (0.02, 0.05, 0.10)
AUROCS = (0.85, 0.95)


def scenarios() -> tuple[tuple[float, float, float], ...]:
    return tuple((a, mu, auroc) for a in ALPHAS for mu in BASE_RATES for auroc in AUROCS)


def check_scenario(alpha: float, base_rate: float, auroc: float, resplits: int) -> dict[str, Any]:
    model = BinormalModel(base_rate, auroc)
    answer = provision(alpha, DELTA, base_rate=base_rate, source=AssumedSource(model))
    out: dict[str, Any] = {
        "alpha": alpha,
        "base_rate": base_rate,
        "auroc": auroc,
        "delta": DELTA,
        "starts": DEFAULT_STARTS,
        "provision": answer.to_json(),
        "fresh": None,
        "passed": True,
    }
    if answer.n_expected is not None:
        rng = np.random.default_rng(seed_from(f"provision-check|{alpha}|{base_rate}|{auroc}"))
        scores, labels = model.sample_many(rng, resplits, answer.n_expected)
        idx = learn_then_test_batch(scores, labels, alpha, DELTA, starts=DEFAULT_STARTS)
        success = idx >= 0
        automation_grid = np.asarray([model.automation_rate(float(g)) for g in GRID])
        risk_grid = model.selective_risk_on_grid(GRID)
        fresh_rate = float(success.mean())
        tolerance = 3.0 * (TARGET_SUCCESS * (1 - TARGET_SUCCESS) / resplits) ** 0.5
        out["fresh"] = {
            "resplits": resplits,
            "n": answer.n_expected,
            "success_rate": fresh_rate,
            "mean_automation_when_certified": float(automation_grid[idx[success]].mean())
            if success.any()
            else 0.0,
            "violation_rate": float((success & (risk_grid[np.maximum(idx, 0)] > alpha)).mean()),
            "target": TARGET_SUCCESS,
            "tolerance": tolerance,
        }
        out["passed"] = fresh_rate >= TARGET_SUCCESS - tolerance
    return out


def git_commit() -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return res.stdout.strip() or None


def run_study(resplits: int = RESPLITS) -> dict[str, Any]:
    rows = []
    for alpha, mu, auroc in scenarios():
        row = check_scenario(alpha, mu, auroc, resplits)
        rows.append(row)
        fresh = row["fresh"]
        exp = row["provision"]["expected"]
        print(
            f"[provision] {'ok ' if row['passed'] else 'FAIL'} alpha={alpha:g} mu={mu:g} "
            f"auroc={auroc:g} floor={row['provision']['floor']['n_floor']} "
            f"n_expected={exp['n_expected']} "
            + (
                f"fresh_success={fresh['success_rate']:.3f} "
                f"auto={fresh['mean_automation_when_certified']:.3f}"
                if fresh
                else f"unreachable (searched to {exp['searched_up_to']})"
            ),
            file=sys.stderr,
        )
    reachable = [r for r in rows if r["fresh"] is not None]
    return {
        "study": "provision-check",
        "format_version": 1,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "clearance_version": __version__,
        "generated_from_commit": git_commit(),
        "resplits": resplits,
        "delta": DELTA,
        "default_starts": DEFAULT_STARTS,
        "target_success": TARGET_SUCCESS,
        "scenarios": rows,
        "summary": {
            "scenarios": len(rows),
            "reachable": len(reachable),
            "passed": sum(r["passed"] for r in rows),
            "min_fresh_success_rate": min(
                (r["fresh"]["success_rate"] for r in reachable), default=None
            ),
            "max_fresh_violation_rate": max(
                (r["fresh"]["violation_rate"] for r in reachable), default=None
            ),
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
    return 0 if study["summary"]["passed"] == study["summary"]["scenarios"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

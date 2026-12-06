"""Fail on a regression of the two headline numbers (Phase 9.3, the nightly simulation).

    PYTHONPATH=. uv run python bench/sim/headline_check.py SIM.json
    PYTHONPATH=. uv run python bench/sim/headline_check.py --write-thresholds   # from the newest

The nightly CI job reruns the full Tier 1 study and hands its file to this script, which recomputes
the headlines of BUILD_SPEC 5.5 and compares them with ``bench/sim/headline-thresholds.json``:

* **the guarantee** (5.5.1): no shift-off cell in which B7's violation rate exceeds δ, and B7's
  worst cell no worse than the committed bound;
* **stratification** (5.5.2): on the ``target_only`` cells, B5's mean target-role violation rate
  minus B7's stays at least the committed gap;
* **the price** (5.4(a)): B7's mean automation over the shift-off cells stays at least the
  committed floor, so a "fix" that buys the guarantee by refusing everything is caught too.

The thresholds file is written from a baseline run with ``--write-thresholds``: the baseline value
minus a stated tolerance (``TOLERANCE``), committed, and changed only on purpose.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

from bench.sim.run_sim import metrics_of

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "bench" / "results"
THRESHOLDS = Path(__file__).with_name("headline-thresholds.json")
TOLERANCE = {
    "b7_max_violation": 0.01,
    "stratification_gap": 0.03,
    "b7_mean_automation": 0.02,
}
"""How far a nightly run may drift from the baseline before it fails: an absolute rate each. The
resplit noise at 1,000 resplits is about ±0.007 on a rate near 0.05, so these are a few standard
errors, not a licence to lose a headline."""


def _cells(sim: dict[str, Any], **where: object) -> list[dict[str, Any]]:
    return [c for c in sim["cells"] if all(c["cell"][k] == v for k, v in where.items())]


def headlines(sim: dict[str, Any]) -> dict[str, float]:
    if sim.get("subset") != "all":
        raise SystemExit(f"the headline check needs a full run (--all), not {sim.get('subset')!r}")
    delta = float(sim["grid"]["delta"])
    rows = _cells(sim, shift=False)
    b7 = [float(metrics_of(c, "B7")["violation_rate"]) for c in rows]
    target = _cells(sim, profile="target_only", shift=False)
    b5_t = [float(metrics_of(c, "B5")["target_violation"]) for c in target]
    b7_t = [float(metrics_of(c, "B7")["target_violation"]) for c in target]
    return {
        "delta": delta,
        "b7_cells_above_delta": float(sum(1 for v in b7 if v > delta)),
        "b7_max_violation": max(b7),
        "stratification_gap": statistics.fmean(b5_t) - statistics.fmean(b7_t),
        "b7_mean_automation": statistics.fmean(
            float(metrics_of(c, "B7")["automation_rate"]) for c in rows
        ),
    }


def thresholds_from(baseline: dict[str, Any], name: str) -> dict[str, Any]:
    h = headlines(baseline)
    return {
        "baseline": name,
        "tolerance": TOLERANCE,
        "b7_cells_above_delta_max": 0,
        "b7_max_violation_max": min(
            h["delta"], h["b7_max_violation"] + TOLERANCE["b7_max_violation"]
        ),
        "stratification_gap_min": h["stratification_gap"] - TOLERANCE["stratification_gap"],
        "b7_mean_automation_min": h["b7_mean_automation"] - TOLERANCE["b7_mean_automation"],
        "baseline_values": h,
    }


def regressions(h: dict[str, float], t: dict[str, Any]) -> list[str]:
    out = []
    if h["b7_cells_above_delta"] > t["b7_cells_above_delta_max"]:
        out.append(
            f"guarantee: B7 exceeds δ in {h['b7_cells_above_delta']:.0f} shift-off cell(s); the "
            f"committed maximum is {t['b7_cells_above_delta_max']}"
        )
    if h["b7_max_violation"] > t["b7_max_violation_max"]:
        out.append(
            f"guarantee: B7's worst cell violates in {h['b7_max_violation']:.4f} of resplits, "
            f"above the committed {t['b7_max_violation_max']:.4f}"
        )
    if h["stratification_gap"] < t["stratification_gap_min"]:
        out.append(
            f"stratification: B5 − B7 target violation is {h['stratification_gap']:.4f}, below the "
            f"committed {t['stratification_gap_min']:.4f}"
        )
    if h["b7_mean_automation"] < t["b7_mean_automation_min"]:
        out.append(
            f"price: B7's mean automation is {h['b7_mean_automation']:.4f}, below the committed "
            f"{t['b7_mean_automation_min']:.4f}"
        )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sim", nargs="?", type=Path, help="a full run's sim-<ts>.json")
    parser.add_argument("--thresholds", type=Path, default=THRESHOLDS)
    parser.add_argument("--write-thresholds", action="store_true")
    args = parser.parse_args(argv)
    path = args.sim or sorted(RESULTS.glob("sim-*.json"))[-1]
    sim = json.loads(path.read_text(encoding="utf-8"))
    if args.write_thresholds:
        out = thresholds_from(sim, path.name)
        args.thresholds.write_text(
            json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"wrote {args.thresholds} from {path.name}")
        return 0
    t = json.loads(args.thresholds.read_text(encoding="utf-8"))
    h = headlines(sim)
    found = regressions(h, t)
    print(json.dumps({"run": path.name, "headlines": h}, indent=2))
    for line in found:
        print(f"::error title=headline regression::{line}", file=sys.stderr)
    if found:
        return 1
    print(f"no headline regression against {t['baseline']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

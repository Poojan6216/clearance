"""Phase 1.6 verify: the shift monitor's false-fire rate on stable streams and its detection rate.

Stable streams: calibration and runtime scores from the same binormal scorer; every completed
window is a chance to fire falsely. The per-window false-fire rate is measured against the declared
α_shift, and the probability of at least one false fire over a certificate's horizon is reported,
because that is the number a team lives with.

Shifted streams: after calibration the runtime scores drop by a fixed amount (clipped to [0, 1]); a
new payer's forms scoring lower is the realistic failure mode. The detection rate within the first
window after the shift is measured for several shift sizes, including the 0.15 the spec names.

    uv run python bench/sim/shift_check.py             # writes bench/results/shift-check.json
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
from clearance.stats.shift import ks_check
from clearance.stats.synthetic import BinormalModel, seed_from

STREAMS = 2000
WINDOW = 200
ALPHA_SHIFT = 0.01
CALIBRATION_SIZES = (200, 1000, 5000)
SCORERS = ((0.05, 0.85), (0.10, 0.95))
SHIFTS = (0.0, 0.02, 0.05, 0.10, 0.15, 0.25)
SPEC_SHIFT = 0.15
"""The shift BUILD_SPEC names; the summary reports detection at it."""
LARGE_N_CAL = 1000
"""The calibration size from which the summary reports detection separately."""
HORIZON_WINDOWS = 25
"""A 5,000-call horizon at window 200: the default certificate horizon."""
DEFAULT_OUT = Path("bench/results") / "shift-check.json"


def run_cell(
    n_cal: int, base_rate: float, auroc: float, shift: float, streams: int
) -> dict[str, Any]:
    model = BinormalModel(base_rate, auroc)
    rng = np.random.default_rng(seed_from(f"shift|{n_cal}|{base_rate}|{auroc}|{shift}"))
    fired = 0
    statistics = []
    for _ in range(streams):
        calibration, _labels = model.sample(rng, n_cal)
        runtime, _labels = model.sample(rng, WINDOW)
        runtime = np.clip(runtime - shift, 0.0, 1.0)
        statistic, _pvalue, did_fire = ks_check(calibration, runtime, ALPHA_SHIFT)
        fired += int(did_fire)
        statistics.append(statistic)
    rate = fired / streams
    return {
        "n_calibration": n_cal,
        "base_rate": base_rate,
        "auroc": auroc,
        "shift": shift,
        "window": WINDOW,
        "alpha_shift": ALPHA_SHIFT,
        "streams": streams,
        "fired": fired,
        "fire_rate": rate,
        "mean_ks_statistic": float(np.mean(statistics)),
        "p_at_least_one_fire_over_horizon": 1.0 - (1.0 - rate) ** HORIZON_WINDOWS,
    }


def git_commit() -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return res.stdout.strip() or None


def run_study(streams: int = STREAMS) -> dict[str, Any]:
    cells = []
    for n_cal in CALIBRATION_SIZES:
        for base_rate, auroc in SCORERS:
            for shift in SHIFTS:
                cell = run_cell(n_cal, base_rate, auroc, shift, streams)
                cells.append(cell)
                print(
                    f"[shift] n_cal={n_cal:>5} mu={base_rate:g} auroc={auroc:g} "
                    f"shift={shift:.2f} fire_rate={cell['fire_rate']:.4f}",
                    file=sys.stderr,
                )
    stable = [c for c in cells if c["shift"] == 0.0]
    spec_shift = [c for c in cells if c["shift"] == SPEC_SHIFT]
    return {
        "study": "shift-check",
        "format_version": 1,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "clearance_version": __version__,
        "generated_from_commit": git_commit(),
        "streams": streams,
        "window": WINDOW,
        "alpha_shift": ALPHA_SHIFT,
        "horizon_windows": HORIZON_WINDOWS,
        "shift_model": "runtime scores minus the shift, clipped to [0, 1]",
        "cells": cells,
        "summary": {
            "cells": len(cells),
            "false_fire_rate_max": max(c["fire_rate"] for c in stable),
            "false_fire_rate_mean": float(np.mean([c["fire_rate"] for c in stable])),
            "p_at_least_one_false_fire_over_horizon_max": max(
                c["p_at_least_one_fire_over_horizon"] for c in stable
            ),
            "detection_rate_at_0.15_min": min(c["fire_rate"] for c in spec_shift),
            "detection_rate_at_0.15_min_n_cal_1000_plus": min(
                c["fire_rate"] for c in spec_shift if c["n_calibration"] >= LARGE_N_CAL
            ),
            "detection_rate_by_shift": {
                f"{s:g}": float(np.mean([c["fire_rate"] for c in cells if c["shift"] == s]))
                for s in SHIFTS
            },
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--streams", type=int, default=STREAMS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    study = run_study(args.streams)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(study, indent=2, sort_keys=True) + "\n")
    print(json.dumps(study["summary"], indent=2))
    print(f"wrote {args.out}", file=sys.stderr)
    # Acceptance: the spec's 0.15 shift is caught within the window at least 90 % of the time in
    # every cell, essentially always once the calibration set has 1,000 scores, and stable
    # streams fire at about the declared level.
    ok = (
        study["summary"]["detection_rate_at_0.15_min"] >= 0.9
        and study["summary"]["detection_rate_at_0.15_min_n_cal_1000_plus"] >= 0.99
        and study["summary"]["false_fire_rate_max"] <= 3 * ALPHA_SHIFT
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

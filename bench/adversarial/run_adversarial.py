"""Phase 7: run the attack strategies over the newest scored prior-auth run; one JSON each.

    PYTHONPATH=. uv run python bench/adversarial/run_adversarial.py [--strategies a,b] [--quick]

Writes ``bench/results/adversarial/<strategy>.json`` for every strategy run (``--strategies``
narrows the set; ``--quick`` cuts the resplits for a look and marks the file as such, which the
renderers refuse). ``scripts/gen_threat_model.py`` renders the files into ``docs/threat-model.md``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

from bench.adversarial.common import ADVERSARIAL_DIR, AdversarialError, Target, load_target, write
from bench.adversarial.strategies import STRATEGIES, run_strategy
from bench.real.methods import RealDataError
from bench.real.score_runs import SCORED_DIR

QUICK_RESPLITS = 20


def run_all(
    target: Target,
    *,
    strategies: tuple[str, ...] | None = None,
    quick: bool = False,
    out_dir: Path = ADVERSARIAL_DIR,
    progress: bool = True,
) -> dict[str, Path]:
    names = tuple(strategies) if strategies else tuple(sorted(STRATEGIES))
    written: dict[str, Path] = {}
    for name in names:
        started = time.perf_counter()
        options: dict[str, Any] = {}
        if quick and name != "long_tail":
            options["resplits"] = QUICK_RESPLITS
        payload = run_strategy(name, target, **options)
        payload["subset"] = "quick" if quick else "all"
        payload["seconds"] = round(time.perf_counter() - started, 1)
        written[name] = write(name, payload, target, out_dir)
        if progress:
            print(f"  {name}: {payload['seconds']} s -> {written[name]}", file=sys.stderr)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scored-dir", type=Path, default=SCORED_DIR)
    parser.add_argument("--out-dir", type=Path, default=ADVERSARIAL_DIR)
    parser.add_argument("--strategies", default=None, help="comma-separated; default all")
    parser.add_argument("--quick", action="store_true", help=f"{QUICK_RESPLITS} resplits, a look")
    args = parser.parse_args(argv)
    strategies = tuple(s for s in (args.strategies or "").split(",") if s) or None
    try:
        target = load_target(args.scored_dir)
        written = run_all(target, strategies=strategies, quick=args.quick, out_dir=args.out_dir)
    except (AdversarialError, RealDataError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {len(written)} strategy file(s) under {args.out_dir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

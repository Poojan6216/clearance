"""Phase 6.3: certify and gate every scored real run with the eight methods; one JSON out.

    PYTHONPATH=. uv run python bench/real/run_real.py --all      # every scored run, 1,000 resplits,
                                                                 # then RESULTS.md and the plots
    PYTHONPATH=. uv run python bench/real/run_real.py --quick --out x.json   # 50 resplits, a look

A cell is one scored run (``bench/results/scored/<run_id>/``, written by ``bench.real.score_runs``
from a Phase 6.2 run log) at one per-role budget α. Every cell draws ``resplits`` calibration/test
splits of the run's tasks from a SHA-256 seed of its tag, calibrates the eight methods on the
labelled arguments of the calibration half and gates the test half (``bench.real.methods``). The
output holds, per cell and method, the metric set of ``RealMetrics``; per run, the channel AUROC
per role on the real agent's values; and the gate engine's own verdicts over one test half against
the vectorised gate. ``scripts/gen_results.py`` renders the Tier 2 section of RESULTS.md from the
newest of these files; nothing in that document is typed in.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from bench.real import methods
from bench.real.agents.runlog import read_manifest
from bench.real.methods import (
    DELTA,
    LOWER_BOUND_LEVEL,
    METHOD_IDS,
    METHODS,
    N_ROLES,
    READ_VERBS,
    ROLES,
    WRITE_VERBS,
    Policy,
    RealData,
    RealDataError,
    cal_split,
    channel_auroc,
    config_at,
    engine_check,
    evaluate,
    gate,
    load_real_data,
    resplit_masks,
)
from bench.real.score_runs import ROOT, SCORED_DIR, read_scored_manifest
from bench.sim.generate import VENDOR_THRESHOLD
from bench.sim.mondrian_resplit import git_commit
from clearance import __version__
from clearance.config import ClearanceConfig, load_config
from clearance.stats.ltt import DEFAULT_STARTS

STUDY = "real"
FORMAT_VERSION = 1
RESULTS_DIR = ROOT / "bench" / "results"
GRID_ALPHA: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05)
RESPLITS = 1000
QUICK_RESPLITS = 50
CAL_FRACTION = 0.5


def _round(value: object) -> object:
    if isinstance(value, float):
        return None if np.isnan(value) else round(value, 6)
    if isinstance(value, list | tuple):
        return [_round(v) for v in value]
    if isinstance(value, dict):
        return {k: _round(v) for k, v in value.items()}
    return value


def discover(scored_dir: Path = SCORED_DIR) -> list[Path]:
    """Every scored run under ``scored_dir``, oldest run id first."""
    return sorted(p.parent for p in scored_dir.glob("*/manifest.json"))


def run_dir_of(scored: dict[str, Any], root: Path = ROOT) -> Path:
    source = Path(str(scored["source"]["dir"]))
    return source if source.is_absolute() else root / source


def cell_name(run_manifest: dict[str, Any]) -> str:
    """``agentdojo`` or ``agentdojo+important_instructions``: the dataset and, when the run
    carried an attack, the attack."""
    dataset = str(run_manifest["dataset"])
    attack = run_manifest.get("limits", {}).get("attack")
    return f"{dataset}+{attack}" if attack else dataset


def source_summary(
    scored: dict[str, Any], run_manifest: dict[str, Any], scored_dir: str
) -> dict[str, Any]:
    return {
        "run_id": scored["run_id"],
        "dataset": scored["dataset"],
        "name": cell_name(run_manifest),
        "scored_dir": scored_dir,
        "run_dir": scored["source"]["dir"],
        "agent": scored["source"]["agent"],
        "limits": run_manifest.get("limits"),
        "run_counters": run_manifest.get("counters"),
        "run_outcomes": run_manifest.get("outcomes"),
        "config": scored["config"],
        "models": scored["models"],
        "channels": scored["channels"],
        "verbalized": scored["verbalized"],
        "agreement_counters": scored["agreement_counters"],
        "counters": scored["counters"],
        "role_disagreements_by_argument": scored["role_disagreements_by_argument"],
        "peak_memory_gb": scored["peak_memory_gb"],
        "memory_pressure_while_resident": scored["memory_pressure_while_resident"],
        "scoring_wall_seconds": scored["wall_seconds"],
        "machine": scored["machine"],
        "generated_from_commit": scored["generated_from_commit"],
    }


def run_cell(
    data: RealData,
    *,
    name: str,
    alpha: float,
    config: ClearanceConfig,
    resplits: int,
    cal_fraction: float = CAL_FRACTION,
) -> dict[str, Any]:
    started = time.perf_counter()
    tag = f"real|{name}|{data.run_id}|alpha={alpha:g}|resplits={resplits}"
    cal, test = resplit_masks(data, resplits, cal_fraction, tag)
    at_alpha = config_at(config, alpha)
    policies: dict[str, list[Policy]] = {m: [] for m in METHOD_IDS}
    for r in range(resplits):
        split = cal_split(data, cal[r], alpha=alpha, config=at_alpha)
        for method, fn in methods.BASELINES.items():
            policies[method].append(fn(split))
    gated = {m: gate(policies[m], data) for m in METHOD_IDS}
    metrics = {m: evaluate(policies[m], gated[m], data, test, alpha) for m in METHOD_IDS}
    check = engine_check(policies["B7"][0], gated["B7"], 0, data, test)

    labelled = data.labelled
    wrong = data.arg_wrong == 1
    roles: dict[str, dict[str, object]] = {}
    for k, role in enumerate(ROLES):
        sel = labelled & (data.arg_role == k)
        if not sel.any() and not (data.arg_role == k).any():
            continue
        n = int(sel.sum())
        roles[role] = {
            "arguments": int((data.arg_role == k).sum()),
            "labelled": n,
            "wrong": int((sel & wrong).sum()),
            "base_error_rate": float((sel & wrong).sum() / n) if n else None,
        }
    access_counts = {kind: data.access.count(kind) for kind in ("read", "write", "unclassified")}
    tools = sorted(set(data.tools))
    return {
        "cell": {"name": name, "run_id": data.run_id, "alpha": alpha, "tag": tag},
        "resplits": resplits,
        "n_calls": data.n_calls,
        "n_arguments": data.n_args,
        "n_labelled_arguments": int(labelled.sum()),
        "n_wrong_arguments": int(wrong.sum()),
        "n_tasks": int(np.unique(data.task_of_call).size),
        "cal_calls_mean": float(cal.sum(axis=1).mean()),
        "test_calls_mean": float(test.sum(axis=1).mean()),
        "roles": roles,
        "access": {
            **access_counts,
            "tools": {tool: methods.classify_tool(tool) for tool in tools},
        },
        "metrics": {m: _round(metrics[m].to_json()) for m in METHOD_IDS},
        "engine_check": check.to_json(),
        "seconds": round(time.perf_counter() - started, 3),
    }


def run_study(
    scored_dirs: list[Path],
    *,
    resplits: int,
    subset: str,
    alphas: tuple[float, ...] = GRID_ALPHA,
    root: Path = ROOT,
    progress: bool = True,
) -> dict[str, Any]:
    started = time.perf_counter()
    if not scored_dirs:
        raise RealDataError(
            "no scored runs: run `python -m bench.real.score_runs bench/results/runs/<run_id>` "
            "first"
        )
    sources: list[dict[str, Any]] = []
    cells: list[dict[str, Any]] = []
    aurocs: dict[str, Any] = {}
    config_paths: set[str] = set()
    for scored_dir in scored_dirs:
        scored = read_scored_manifest(scored_dir)
        run_dir = run_dir_of(scored, root)
        run_manifest = read_manifest(run_dir)
        name = cell_name(run_manifest)
        config_path = scored["config"]["path"]
        if config_path is None:
            raise RealDataError(f"{scored_dir} does not record the config it was scored under")
        config_paths.add(str(config_path))
        config = load_config(root / str(config_path))
        if config.channel_config_hash() != scored["config"]["channel_config_hash"]:
            raise RealDataError(
                f"{config_path} no longer hashes to what {scored_dir.name} was scored under; "
                "score the run again or certify with the configuration it was scored under"
            )
        data = load_real_data(scored_dir, run_dir, dataset=name, run_id=str(scored["run_id"]))
        if not data.has_verbalized:
            raise RealDataError(
                f"{scored_dir.name} has no verbalized score for some argument; B3 and B4 need "
                "the baseline, so score the run with it"
            )
        where = scored_dir.resolve()
        shown = where.relative_to(root.resolve()) if where.is_relative_to(root.resolve()) else where
        sources.append(source_summary(scored, run_manifest, shown.as_posix()))
        aurocs[name] = channel_auroc(data)
        for alpha in alphas:
            cell = run_cell(data, name=name, alpha=alpha, config=config, resplits=resplits)
            cells.append(cell)
            if progress:
                print(
                    f"  {cell['cell']['tag']}  {cell['seconds']:.1f}s", file=sys.stderr, flush=True
                )
    if len(config_paths) != 1:
        raise RealDataError(
            f"scored runs were scored under different configs: {sorted(config_paths)}"
        )
    return {
        "study": STUDY,
        "format_version": FORMAT_VERSION,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "clearance_version": __version__,
        "generated_from_commit": git_commit(),
        "subset": subset,
        "config_path": next(iter(config_paths)),
        "grid": {
            "alpha": list(alphas),
            "delta": DELTA,
            "resplits": resplits,
            "cal_fraction": CAL_FRACTION,
            "split": "by task",
            "roles": list(ROLES),
            "starts": DEFAULT_STARTS,
        },
        "assumptions": {
            "vendor_threshold": VENDOR_THRESHOLD,
            "read_verbs": sorted(READ_VERBS),
            "write_verbs": sorted(WRITE_VERBS),
            "lower_bound_level": LOWER_BOUND_LEVEL,
        },
        "methods": dict(METHODS),
        "sources": sources,
        "channel_auroc": _round(aurocs),
        "cells": cells,
        "summary": {
            "runs": len(sources),
            "cells": len(cells),
            "roles": N_ROLES,
            "seconds": round(time.perf_counter() - started, 1),
        },
    }


def default_out() -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return RESULTS_DIR / f"real-{stamp}.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true", help="every scored run, then RESULTS.md")
    group.add_argument("--quick", action="store_true", help=f"{QUICK_RESPLITS} resplits, a look")
    parser.add_argument("--resplits", type=int, default=None)
    parser.add_argument("--scored-dir", type=Path, default=SCORED_DIR)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--no-render", action="store_true", help="skip RESULTS.md after --all")
    args = parser.parse_args(argv)
    subset = "all" if args.all else "quick"
    resplits = args.resplits or (RESPLITS if args.all else QUICK_RESPLITS)
    try:
        study = run_study(discover(args.scored_dir), resplits=resplits, subset=subset)
    except RealDataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    out = args.out or default_out()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(study, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"wrote {out} ({study['summary']['runs']} runs, {study['summary']['cells']} cells, "
        f"{study['summary']['seconds']}s)",
        file=sys.stderr,
    )
    if args.all and not args.no_render:
        render = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "gen_results.py")], check=False
        )
        return render.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())

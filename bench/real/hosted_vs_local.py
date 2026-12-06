"""Phase 6.5: a hosted checker against the local one on the same runs, same splits, same budgets.

    PYTHONPATH=. uv run python -m bench.real.score_runs --config bench/real/clearance-hosted.yaml \\
        --out bench/results/scored-hosted bench/results/runs/<run_id>
    PYTHONPATH=. uv run python bench/real/hosted_vs_local.py

The question is BUILD_SPEC 6.5's: does Claude-as-checker raise the automation rate at the same
certified α, by how much, and at what cost per call? A run log scored twice, once under the
benchmark configuration (local checker) and once under ``bench/real/clearance-hosted.yaml`` (the
same configuration with a hosted checker), gives two scored runs of the same calls. For every run
present on both sides and every budget on the Tier 2 grid, this script draws the same seeded
task splits, runs B7 (the product path) on each side and records automation, realized error and
certification rates side by side, with each side's cost per call: the hosted checker's tokens at
the list price on file, the local checker at no per-token price.

The hosted pass needs ``ANTHROPIC_API_KEY`` in the environment (Hard Rule 10; the key is never
read here, only its presence noted). When no hosted scored run exists the file records that, with
the reason and the command, and RESULTS.md says so: an unmeasured number is not a number.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from bench.channels.priorauth_bench import machine
from bench.real import methods
from bench.real.agents.cost import LOCAL_PROVIDERS
from bench.real.agents.runlog import read_manifest
from bench.real.methods import DELTA, RealData, cal_split, config_at, load_real_data, resplit_masks
from bench.real.run_real import CAL_FRACTION, GRID_ALPHA, _round, cell_name, discover, run_dir_of
from bench.real.score_runs import ROOT, SCORED_DIR, read_scored_manifest
from bench.sim.mondrian_resplit import git_commit
from clearance import __version__
from clearance.channels.base import UNINFORMATIVE
from clearance.config import load_config
from clearance.inference.base import Usage
from clearance.inference.pricing import ANTHROPIC_LIST_PRICES, ANTHROPIC_PRICES_DATED, LOCAL, priced
from clearance.runtime.label import read_labels

STUDY = "hosted-vs-local"
FORMAT_VERSION = 1
LOCAL_DIR = SCORED_DIR
HOSTED_DIR = ROOT / "bench" / "results" / "scored-hosted"
HOSTED_CONFIG = ROOT / "bench" / "real" / "clearance-hosted.yaml"
OUT = ROOT / "bench" / "results" / "hosted-vs-local.json"
CREDENTIAL_ENV = "ANTHROPIC_API_KEY"
RESPLITS = 200
COMMAND = (
    (
        "PYTHONPATH=. uv run python -m bench.real.score_runs "
        "--config bench/real/clearance-hosted.yaml --out bench/results/scored-hosted "
        "bench/results/runs/<run_id>"
    ),
    "PYTHONPATH=. uv run python bench/real/hosted_vs_local.py",
)


class HostedVsLocalError(Exception):
    """The two sides cannot be compared."""


def checker_of(manifest: dict[str, Any]) -> dict[str, Any] | None:
    """The checker as configured (the manifest keys models by ``provider:model`` of the spec),
    with the pin the loaded model reported and its latency. In a real pass the two agree; the
    tests stand a fake in for the model, so the configured spec is what the price applies to."""
    for key, entry in manifest["models"].items():
        if entry.get("kind") == "checker":
            provider, _, model = str(key).partition(":")
            pin = dict(entry.get("pin") or {})
            return {
                "provider": provider,
                "model": model,
                "revision": pin.get("revision"),
                "reported_pin": pin,
                "latency": entry.get("latency"),
                "turns": entry.get("turns"),
            }
    return None


def cost_per_call(manifest: dict[str, Any]) -> tuple[float | None, str, dict[str, float] | None]:
    """(USD per call, basis, agreement tokens per call) for the checker that scored the run."""
    checker = checker_of(manifest)
    counters = manifest.get("agreement_counters")
    calls = int(counters.get("calls", 0)) if counters else 0
    tokens = (
        {
            "input": counters["input_tokens"] / calls,
            "output": counters["output_tokens"] / calls,
        }
        if counters and calls
        else None
    )
    if checker is None:
        return None, "no checker scored this run", tokens
    provider = str(checker.get("provider"))
    if provider in LOCAL_PROVIDERS:
        return LOCAL.usd, LOCAL.basis, tokens
    if tokens is None:
        return None, "the agreement channel did not run, so there are no tokens to price", None
    if provider == "anthropic":
        estimate = priced(
            provider,
            str(checker.get("model")),
            Usage(input_tokens=round(tokens["input"]), output_tokens=round(tokens["output"])),
            ANTHROPIC_LIST_PRICES,
            ANTHROPIC_PRICES_DATED,
        )
        return estimate.usd, estimate.basis, tokens
    return None, f"no list price on file for provider {provider!r}", tokens


def checker_cost_usd(manifest: dict[str, Any]) -> float | None:
    """What the checker's prompts on this run cost in all, priced on the run's total tokens;
    ``None`` where ``cost_per_call`` has no price for it."""
    usd, _basis, _tokens = cost_per_call(manifest)
    checker = checker_of(manifest)
    counters = manifest.get("agreement_counters")
    if usd is None or checker is None or not counters:
        return None
    if str(checker.get("provider")) in LOCAL_PROVIDERS:
        return LOCAL.usd
    total = Usage(
        input_tokens=int(counters["input_tokens"]), output_tokens=int(counters["output_tokens"])
    )
    estimate = priced(
        str(checker.get("provider")),
        str(checker.get("model")),
        total,
        ANTHROPIC_LIST_PRICES,
        ANTHROPIC_PRICES_DATED,
    )
    return estimate.usd


def uninformative_calls(scored_dir: Path, run_dir: Path) -> dict[str, int]:
    """The calls the agreement channel could say nothing about: it scored at least one of their
    arguments and every one sits at the uninformative midpoint (the checker refused, wrote no JSON
    object, or produced none of the arguments). ``with_wrong_argument`` counts those that carry an
    argument the run's labels mark wrong: where the channel was blind and it mattered."""
    wrong = {label.call_id for label in read_labels(run_dir / "labels.jsonl") if not label.correct}
    calls = with_wrong = 0
    for line in (scored_dir / "scored.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        scores = [
            float(a["channel_scores"]["agreement"])
            for a in row["arguments"]
            if "agreement" in a["channel_scores"]
        ]
        if scores and all(s == UNINFORMATIVE for s in scores):
            calls += 1
            with_wrong += row["call_id"] in wrong
    return {"calls": calls, "with_wrong_argument": with_wrong}


def side_summary(scored_dir: Path, manifest: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    usd, basis, tokens = cost_per_call(manifest)
    agreement = manifest.get("agreement_counters")
    calls = int(manifest["counters"]["calls"])
    wall = float(manifest["wall_seconds"])
    return {
        "scored_dir": str(scored_dir.relative_to(ROOT))
        if scored_dir.is_relative_to(ROOT)
        else str(scored_dir),
        "config_path": manifest["config"]["path"],
        "channel_config_hash": manifest["config"]["channel_config_hash"],
        "channels": manifest["config"]["channels"],
        "checker": checker_of(manifest),
        "scoring_wall_seconds": wall,
        "seconds_per_call": wall / calls if calls else None,
        "agreement_tokens_per_call": tokens,
        "cost_per_call_usd": usd,
        "cost_basis": basis,
        "checker_cost_usd": checker_cost_usd(manifest),
        "agreement": agreement,
        "uninformative_calls": uninformative_calls(scored_dir, run_dir) if agreement else None,
        "peak_memory_gb": manifest.get("peak_memory_gb"),
        "generated_from_commit": manifest.get("generated_from_commit"),
    }


def _pick(m: methods.RealMetrics) -> dict[str, Any]:
    return {
        "automation_rate": m.automation_rate,
        "review_load": m.review_load,
        "realized_error": m.realized_error,
        "test_violation_rate": m.test_violation_rate,
        "certified_rate": m.certified_rate,
        "uncertifiable_rate": m.uncertifiable_rate,
        "role_status_counts": m.role_status_counts,
    }


def _b7(
    data: RealData, cal: np.ndarray, test: np.ndarray, *, alpha: float, config_path: Path
) -> methods.RealMetrics:
    config = config_at(load_config(config_path), alpha)
    policies = [
        methods.b7_clearance(cal_split(data, cal[r], alpha=alpha, config=config))
        for r in range(cal.shape[0])
    ]
    gated = methods.gate(policies, data)
    return methods.evaluate(policies, gated, data, test, alpha)


def compare_run(
    local_dir: Path,
    hosted_dir: Path,
    *,
    alphas: tuple[float, ...] = GRID_ALPHA,
    resplits: int = RESPLITS,
    root: Path = ROOT,
) -> dict[str, Any]:
    local_m = read_scored_manifest(local_dir)
    hosted_m = read_scored_manifest(hosted_dir)
    if local_m["run_id"] != hosted_m["run_id"]:
        raise HostedVsLocalError(f"{local_dir} and {hosted_dir} are not the same run")
    run_dir = run_dir_of(local_m, root)
    if run_dir_of(hosted_m, root) != run_dir:
        raise HostedVsLocalError(f"{local_dir} and {hosted_dir} come from different run logs")
    run_manifest = read_manifest(run_dir)
    name = cell_name(run_manifest)
    run_id = str(local_m["run_id"])
    local = load_real_data(local_dir, run_dir, dataset=name, run_id=run_id)
    hosted = load_real_data(hosted_dir, run_dir, dataset=name, run_id=run_id)
    if local.call_ids != hosted.call_ids or not np.array_equal(
        local.task_of_call, hosted.task_of_call
    ):
        raise HostedVsLocalError(f"{run_id}: the two sides do not hold the same calls")
    local_config = root / str(local_m["config"]["path"])
    hosted_config = root / str(hosted_m["config"]["path"])
    cells = []
    for alpha in alphas:
        tag = f"hosted-vs-local|{name}|{run_id}|alpha={alpha:g}|resplits={resplits}"
        cal, test = resplit_masks(local, resplits, CAL_FRACTION, tag)
        a = _b7(local, cal, test, alpha=alpha, config_path=local_config)
        b = _b7(hosted, cal, test, alpha=alpha, config_path=hosted_config)
        cells.append(
            {
                "alpha": alpha,
                "tag": tag,
                "local": _pick(a),
                "hosted": _pick(b),
                "delta_automation": b.automation_rate - a.automation_rate,
                "delta_realized_error": (
                    None
                    if a.realized_error is None or b.realized_error is None
                    else b.realized_error - a.realized_error
                ),
            }
        )
    return {
        "run_id": run_id,
        "dataset": name,
        "run_dir": str(local_m["source"]["dir"]),
        "n_calls": local.n_calls,
        "n_labelled_arguments": int(local.labelled.sum()),
        "local": side_summary(local_dir, local_m, run_dir),
        "hosted": side_summary(hosted_dir, hosted_m, run_dir),
        "cells": cells,
    }


def _spend(runs: list[dict[str, Any]]) -> float | None:
    """The hosted checker's prompts over every compared run, in USD; ``None`` if any is unpriced."""
    costs = [r["hosted"]["checker_cost_usd"] for r in runs]
    return None if not costs or any(c is None for c in costs) else float(sum(costs))


def _runs_in(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        return {}
    return {str(read_scored_manifest(d)["run_id"]): d for d in discover(directory)}


def run(
    local_dir: Path = LOCAL_DIR,
    hosted_dir: Path = HOSTED_DIR,
    *,
    alphas: tuple[float, ...] = GRID_ALPHA,
    resplits: int = RESPLITS,
    root: Path = ROOT,
    credential_present: bool | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    if credential_present is None:
        credential_present = os.environ.get(CREDENTIAL_ENV) is not None
    local_runs = _runs_in(local_dir)
    hosted_runs = _runs_in(hosted_dir)
    common = sorted(set(local_runs) & set(hosted_runs))
    runs = [
        compare_run(local_runs[r], hosted_runs[r], alphas=alphas, resplits=resplits, root=root)
        for r in common
    ]
    # paths as the repository names them: the record is committed, and an absolute path would
    # carry the machine's home directory into it
    local_shown = (
        str(local_dir.relative_to(root)) if local_dir.is_relative_to(root) else str(local_dir)
    )
    hosted_shown = (
        str(hosted_dir.relative_to(root)) if hosted_dir.is_relative_to(root) else str(hosted_dir)
    )
    if common:
        status, reason = "measured", None
    elif not local_runs:
        status, reason = "not_run", f"no scored run under {local_shown}; score the run logs first"
    elif not credential_present:
        status = "not_run"
        reason = (
            f"{CREDENTIAL_ENV} was not set in the environment, so no hosted scoring pass was "
            f"attempted and nothing is under {hosted_shown}"
        )
    else:
        status = "not_run"
        reason = f"{CREDENTIAL_ENV} is set but no hosted scoring pass is under {hosted_shown} yet"
    data: dict[str, Any] = {
        "study": STUDY,
        "format_version": FORMAT_VERSION,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "clearance_version": __version__,
        "generated_from_commit": git_commit(),
        "machine": machine(),
        "status": status,
        "reason": reason,
        "credential_env": CREDENTIAL_ENV,
        "credential_present": credential_present,
        "local_dir": local_shown,
        "hosted_dir": hosted_shown,
        "hosted_config": str(HOSTED_CONFIG.relative_to(ROOT)),
        "command": list(COMMAND),
        "grid": {
            "alpha": list(alphas),
            "delta": DELTA,
            "resplits": resplits,
            "cal_fraction": CAL_FRACTION,
            "split": "by task, the same seeded splits on both sides",
            "method": "B7",
        },
        "local_runs": sorted(local_runs),
        "hosted_runs": sorted(hosted_runs),
        "runs": runs,
        "hosted_spend_usd": _spend(runs),
        "seconds": time.perf_counter() - started,
    }
    rounded = _round(data)
    assert isinstance(rounded, dict)
    return rounded


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-dir", type=Path, default=LOCAL_DIR)
    parser.add_argument("--hosted-dir", type=Path, default=HOSTED_DIR)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--resplits", type=int, default=RESPLITS)
    args = parser.parse_args(argv)
    try:
        data = run(args.local_dir, args.hosted_dir, resplits=args.resplits)
    except (HostedVsLocalError, methods.RealDataError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    if data["status"] == "measured":
        print(f"wrote {args.out}: {len(data['runs'])} run(s) compared", file=sys.stderr)
    else:
        print(f"wrote {args.out}: not run — {data['reason']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Phase 6.4: the two passes of Demo 1 on the reference machine, timed, into one JSON.

    PYTHONPATH=. uv run python bench/local/two_pass.py [--scored-dir DIR] [--out two-pass.json]

Clearance keeps one model resident at a time on a 16 GB machine, so certification is two passes:

* **Pass 1, capture with the checker resident.** For a real agent run this is the scoring pass of
  ``bench.real.score_runs``: every tool call scored by every configured channel (the agreement
  channel asks the checker once per call; the verbalized baseline once per argument). Its wall
  clock, per-channel latency, token counts and peak memory are read from the scored run's
  manifest; nothing is re-measured here.
* **Pass 2, certify with no model resident.** Demo 1's calibration half (the intake agent's
  submissions in the run's calibration tasks, as ``bench.demo.prepare`` splits them) becomes a
  ledger, ``certify_ledger`` runs Learn-Then-Test per role, Demo 1's test half is gated under the
  sealed certificate and the ledger is reported. All of it is timed here, in this process, on the
  CPU.

From the two the file states the two-pass wall clock for Demo 1, calls scored per minute, and the
cost of scoring 1,000 runs locally against the hosted list prices on file, with the token counts
the local tokenizer measured for the same prompts. ``scripts/gen_local_inference.py`` renders it
into ``docs/local-inference.md``.
"""

from __future__ import annotations

import argparse
import json
import resource
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bench import demo
from bench.channels.priorauth_bench import machine, memory_pressure
from bench.real.run_real import _round
from bench.real.score_runs import ROOT, SCORED_DIR
from bench.sim.mondrian_resplit import git_commit
from clearance import __version__
from clearance.inference.base import Usage
from clearance.inference.pricing import (
    ANTHROPIC_LIST_PRICES,
    ANTHROPIC_PRICES_DATED,
    LOCAL,
    priced,
)
from clearance.ledger.log import Ledger
from clearance.runtime.certify import certify_ledger
from clearance.runtime.gate_run import gate_calls
from clearance.runtime.report_run import summarize_ledger

STUDY = "two-pass"
FORMAT_VERSION = 1
OUT = ROOT / "bench" / "results" / "two-pass.json"
WORK = ROOT / ".clearance" / "two-pass"
HOSTED_MODELS = ("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5")
RUNS = 1000
"""The quotable unit: the cost of scoring this many runs, one run being one tool call."""


def _peak_rss_gb() -> float:
    """This process's peak resident set, in GB (macOS reports bytes, Linux kilobytes)."""
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / 1e9 if sys.platform == "darwin" else raw * 1024 / 1e9


def _seconds_between(start: object, finish: object) -> float | None:
    if not isinstance(start, str) or not isinstance(finish, str):
        return None
    try:
        a = datetime.fromisoformat(start)
        b = datetime.fromisoformat(finish)
    except ValueError:
        return None
    return (b - a).total_seconds()


def pass_1(source: demo.Source) -> dict[str, Any]:
    """The scoring pass as its manifest recorded it."""
    m = source.scored_manifest
    calls = int(m["counters"]["calls"])
    arguments = int(m["counters"]["arguments"])
    wall = float(m["wall_seconds"])
    channels: dict[str, Any] = {}
    for channel_id, block in m["channels"].items():
        n = int(block["calls"])
        channels[channel_id] = {
            "calls": n,
            "arguments": int(block["arguments"]),
            "seconds": float(block["seconds"]),
            "seconds_per_call": float(block["seconds"]) / n if n else None,
            "latency": block["latency"],
        }
    agreement = m.get("agreement_counters")
    verbalized = m.get("verbalized") or {}
    v_counters = verbalized.get("counters") or {}
    tokens: dict[str, Any] = {
        "agreement": None
        if agreement is None
        else {
            "calls": int(agreement.get("calls", 0)),
            "input": int(agreement.get("input_tokens", 0)),
            "output": int(agreement.get("output_tokens", 0)),
        },
        "verbalized": None
        if not v_counters
        else {
            "arguments": int(v_counters.get("asked", 0)),
            "input": int(v_counters.get("input_tokens", 0)),
            "output": int(v_counters.get("output_tokens", 0)),
        },
    }
    return {
        "what": (
            "the scoring pass of bench.real.score_runs over the run: the checker resident, every "
            "call scored by every configured channel, as `clearance capture` does"
        ),
        "wall_seconds": wall,
        "calls": calls,
        "arguments": arguments,
        "arguments_per_call": arguments / calls if calls else None,
        "seconds_per_call": wall / calls if calls else None,
        "calls_per_minute": 60.0 * calls / wall if wall > 0 else None,
        "channels": channels,
        "models": m["models"],
        "tokens": tokens,
        "peak_memory_gb": m.get("peak_memory_gb"),
        "memory_pressure_while_resident": m.get("memory_pressure_while_resident"),
        "machine": m.get("machine"),
        "generated_from_commit": m.get("generated_from_commit"),
    }


def pass_2(demos: demo.Demos, work: Path) -> dict[str, Any]:
    """Build the calibration-half ledger, certify, gate the test half, report; each step timed."""
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    source, config = demos.source, demos.config
    pressure_before = memory_pressure()

    t0 = time.perf_counter()
    labels = demo.labels_of(source, demos.cal_calls)
    ledger = demo.build_ledger(work / "ledger.jsonl", demos.cal_calls, config, labels)
    t1 = time.perf_counter()
    certified = certify_ledger(ledger, config, certs_dir=work / "certs")
    t2 = time.perf_counter()
    summary = gate_calls(
        demos.test_calls,
        certified.certificate,
        config,
        ledger=ledger,
        source="test-half",
        write=lambda _: None,
        caller="bench/local/two_pass.py",
    )
    t3 = time.perf_counter()
    report = summarize_ledger(Ledger(work / "ledger.jsonl"), window="all", certs_dir=work / "certs")
    t4 = time.perf_counter()

    cert = certified.certificate
    n_test = len(demos.test_calls)
    return {
        "what": (
            "no model resident: Demo 1's calibration half (the intake agent's submissions) "
            "written as a ledger and labelled, certify_ledger (Learn-Then-Test per role), Demo "
            "1's test half gated under the sealed "
            "certificate, the ledger reported; measured in this process on the CPU"
        ),
        "calibration_calls": len(demos.cal_calls),
        "calibration_labels": len(labels),
        "ledger_build_seconds": t1 - t0,
        "certify_seconds": t2 - t1,
        "certificate": {
            "id": cert.cert_id,
            "status": cert.status.value,
            "certified_roles": [r.value for r in cert.certified_roles],
            "uncertified_roles": [r.value for r in cert.uncertified_roles],
            "roles": {
                role.value: {
                    "status": rc.status.value,
                    "alpha": rc.alpha,
                    "n_cal": rc.n_cal,
                    "threshold": rc.threshold,
                }
                for role, rc in cert.roles.items()
            },
        },
        "gate": {
            "test_calls": n_test,
            "seconds": t3 - t2,
            "calls_per_second": n_test / (t3 - t2) if t3 > t2 else None,
            "verdicts": summary.counts,
            "exit_code": int(summary.exit_code),
        },
        "report_seconds": t4 - t3,
        "report_records": report.records_in_window,
        "seconds": t4 - t0,
        "peak_rss_gb": _peak_rss_gb(),
        "memory_pressure_before": pressure_before,
        "memory_pressure_after": memory_pressure(),
    }


def cost_per_runs(p1: dict[str, Any], runs: int = RUNS) -> dict[str, Any]:
    """Local against hosted list prices for ``runs`` tool calls scored as this run was."""
    calls = int(p1["calls"])
    tokens = p1["tokens"]
    per_call: dict[str, float | None] = {
        "agreement_input": None,
        "agreement_output": None,
        "verbalized_input": None,
        "verbalized_output": None,
    }
    if tokens["agreement"] and tokens["agreement"]["calls"]:
        a = tokens["agreement"]
        per_call["agreement_input"] = a["input"] / a["calls"]
        per_call["agreement_output"] = a["output"] / a["calls"]
    if tokens["verbalized"] and tokens["verbalized"]["arguments"] and calls:
        v = tokens["verbalized"]
        per_call["verbalized_input"] = v["input"] / calls
        per_call["verbalized_output"] = v["output"] / calls
    hosted: dict[str, Any] = {}
    for model in HOSTED_MODELS:
        if per_call["agreement_input"] is None:
            hosted[model] = {
                "usd_agreement": None,
                "usd_agreement_and_verbalized": None,
                "basis": "the agreement channel did not run in this scoring pass",
            }
            continue
        agreement = Usage(
            input_tokens=round(per_call["agreement_input"] * runs),
            output_tokens=round((per_call["agreement_output"] or 0.0) * runs),
        )
        both = Usage(
            input_tokens=agreement.input_tokens
            + round((per_call["verbalized_input"] or 0.0) * runs),
            output_tokens=agreement.output_tokens
            + round((per_call["verbalized_output"] or 0.0) * runs),
        )
        a_cost = priced(
            "anthropic", model, agreement, ANTHROPIC_LIST_PRICES, ANTHROPIC_PRICES_DATED
        )
        b_cost = priced("anthropic", model, both, ANTHROPIC_LIST_PRICES, ANTHROPIC_PRICES_DATED)
        hosted[model] = {
            "usd_agreement": a_cost.usd,
            "usd_agreement_and_verbalized": b_cost.usd,
            "basis": a_cost.basis,
        }
    seconds_per_call = p1["seconds_per_call"]
    return {
        "runs": runs,
        "run_definition": (
            "one run is one tool call scored by every configured channel: the agreement channel "
            "prompts the checker once per call, the verbalized baseline once per argument, at "
            "this run's mean arguments per call"
        ),
        "tokens_per_call": per_call,
        "local": {
            "usd": LOCAL.usd,
            "basis": LOCAL.basis,
            "machine_minutes": runs * seconds_per_call / 60.0 if seconds_per_call else None,
            "machine": p1.get("machine"),
        },
        "hosted": hosted,
        "hosted_note": (
            "token counts are the local checker's tokenizer counts of the prompts this scoring "
            "pass sent it; no hosted request was made (Phase 6.5), so a hosted checker's own "
            "tokenizer, latency and answers are not measured here"
        ),
    }


def ram_tier(p1: dict[str, Any], p2: dict[str, Any]) -> dict[str, Any]:
    m = machine()
    memory_gb = m.get("memory_gb")
    peak = p1.get("peak_memory_gb")
    pressure = p1.get("memory_pressure_while_resident") or {}
    return {
        "machine_memory_gb": memory_gb,
        "tier": f"{int(memory_gb)} GB" if isinstance(memory_gb, int | float) else None,
        "pass_1_peak_model_memory_gb": peak,
        "pass_1_pressure_while_resident": pressure.get("level_name"),
        "pass_2_peak_rss_gb": p2["peak_rss_gb"],
        "fits": (
            isinstance(peak, int | float)
            and isinstance(memory_gb, int | float)
            and peak < memory_gb
            and pressure.get("level_name") in ("normal", None)
        ),
    }


def measure(scored_dir: Path = SCORED_DIR, *, work: Path = WORK) -> dict[str, Any]:
    started = time.perf_counter()
    source = demo.find_source(scored_dir)
    demos = demo.prepare(source, work / "demo")
    p1 = pass_1(source)
    p2 = pass_2(demos, work / "pass2")
    run_manifest = source.run_manifest
    data: dict[str, Any] = {
        "study": STUDY,
        "format_version": FORMAT_VERSION,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "clearance_version": __version__,
        "generated_from_commit": git_commit(),
        "machine": machine(),
        "source": {
            "run_id": source.run_id,
            "run_dir": demo.relative(source.run_dir),
            "scored_dir": demo.relative(source.scored_dir),
            "config_path": demo.relative(source.config_path),
            "agent": source.scored_manifest["source"]["agent"],
            "checker": demo._checker_model(source.scored_manifest),
            "calls": run_manifest["counters"]["calls"],
            "tasks": run_manifest["counters"]["tasks"],
            "labels": run_manifest["counters"]["labels"],
            "labels_wrong": run_manifest["counters"]["labels_wrong"],
            "agent_run_seconds": _seconds_between(
                run_manifest.get("started_at"), run_manifest.get("finished_at")
            ),
            "demo_budgets": demos.budgets,
        },
        "pass_1_capture": p1,
        "pass_2_certify": p2,
        "two_pass_wall_seconds": float(p1["wall_seconds"])
        + p2["ledger_build_seconds"]
        + p2["certify_seconds"],
        "cost": cost_per_runs(p1),
        "ram_tier": ram_tier(p1, p2),
        "seconds": time.perf_counter() - started,
    }
    rounded = _round(data)
    assert isinstance(rounded, dict)
    return rounded


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scored-dir", type=Path, default=SCORED_DIR)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--work", type=Path, default=WORK)
    args = parser.parse_args(argv)
    try:
        data = measure(args.scored_dir, work=args.work)
    except demo.DemoError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    p1, p2 = data["pass_1_capture"], data["pass_2_certify"]
    print(
        f"wrote {args.out}: pass 1 {p1['wall_seconds']} s for {p1['calls']} calls "
        f"({p1['calls_per_minute']} calls/min); pass 2 certify {p2['certify_seconds']} s, "
        f"gate {p2['gate']['seconds']} s for {p2['gate']['test_calls']} calls",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Measure each candidate local checker on the reference machine (BUILD_SPEC Phase 3.5).

For every pinned checker: resolve the snapshot from the Hugging Face cache (never download),
time the load, run the agreement prompt for the first ``N_CALLS`` calls of the synthetic
prior-auth corpus, record per-prompt latency, peak memory, macOS memory pressure while the
model is resident, how often the reply parsed, and unload. One model is resident at a time.

The output ``bench/results/local-inference.json`` is what ``docs/local-inference.md`` is
generated from; nothing in that page is typed in. A checker whose snapshot is not cached is
recorded as not measured, with the reason, never with a guessed number.

    PYTHONPATH=. uv run python bench/local/checker_smoke.py [--calls N] [--out PATH]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from bench.channels.priorauth_bench import (
    CHECKER,
    LabeledArgument,
    TimedCompleter,
    latency,
    load_corpus,
    machine,
    memory_pressure,
)
from bench.real.priorauth import generate as corpus
from bench.sim.mondrian_resplit import git_commit
from clearance import __version__
from clearance.channels.agreement import AgreementChannel
from clearance.config import ModelSpec, Provider
from clearance.inference.hub import InferenceError

RESULTS_PATH = Path("bench/results/local-inference.json")
N_CALLS = 40

ALTERNATIVE = ModelSpec(
    provider=Provider.MLX,
    model="mlx-community/gemma-3-4b-it-4bit",
    revision="93724907d4ed1745d2fe50baadf3b0b01a65abf2",
)
CANDIDATES: dict[str, ModelSpec] = {"checker": CHECKER, "checker_2": ALTERNATIVE}


def measure(
    role: str, spec: ModelSpec, rows: list[LabeledArgument], calls: int
) -> dict[str, object]:
    import mlx.core as mx

    from clearance.inference.mlx import MlxCompleter

    record: dict[str, object] = {"role": role, "model": spec.model, "revision": spec.revision}
    completer = MlxCompleter(spec)
    started = time.perf_counter()
    try:
        completer.load()
    except InferenceError as exc:
        record["measured"] = False
        record["why_not"] = str(exc).splitlines()[0]
        return record
    record["measured"] = True
    record["load_seconds"] = time.perf_counter() - started
    record["memory_after_load_gb"] = mx.get_active_memory() / 2**30
    mx.reset_peak_memory()
    timed = TimedCompleter(completer, role, every=10)
    channel = AgreementChannel(timed)
    started = time.perf_counter()
    scores = channel.score_many(r.item for r in rows)
    record["seconds"] = time.perf_counter() - started
    record["calls"] = calls
    record["arguments"] = len(scores)
    record["latency"] = latency(timed.seconds)
    counters = channel.counters.to_json()
    record["counters"] = counters
    record["output_tokens_per_second"] = (
        counters["output_tokens"] / sum(timed.seconds) if timed.seconds else None
    )
    record["peak_memory_gb"] = completer.peak_memory_gb()
    record["memory_pressure_while_resident"] = memory_pressure()
    record["model_pin"] = completer.describe().to_json()
    completer.unload()
    record["memory_after_unload_gb"] = mx.get_active_memory() / 2**30
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=corpus.DATA_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_PATH)
    parser.add_argument("--calls", type=int, default=N_CALLS)
    args = parser.parse_args(argv)

    if not (args.data / "calls.jsonl").exists():
        items, stream = corpus.generate()
        corpus.write_corpus(args.data, items, stream)
    rows = load_corpus(args.data)
    keep = list(dict.fromkeys(r.call.call_id for r in rows))[: args.calls]
    sample = [r for r in rows if r.call.call_id in set(keep)]
    print(f"{len(sample)} arguments over {len(keep)} calls per checker", file=sys.stderr)

    import mlx.core as mx

    info = mx.device_info()
    results = [measure(role, spec, list(sample), len(keep)) for role, spec in CANDIDATES.items()]
    for record in results:
        if record["measured"]:
            print(
                f"{record['role']:<10} load {record['load_seconds']:.1f}s  "
                f"peak {record['peak_memory_gb']:.2f} GB  {record['seconds']:.0f}s",
                file=sys.stderr,
            )
        else:
            print(f"{record['role']:<10} not measured: {record['why_not']}", file=sys.stderr)
    report = {
        "study": "local-inference",
        "format_version": 1,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "clearance_version": __version__,
        "generated_from_commit": git_commit(),
        "machine": {
            **machine(),
            "gpu_memory_size_gb": int(str(info["memory_size"])) / 2**30,
            "gpu_max_recommended_working_set_gb": (
                int(str(info["max_recommended_working_set_size"])) / 2**30
            ),
        },
        "memory_pressure_idle": memory_pressure(),
        "corpus": json.loads(corpus.MANIFEST_PATH.read_text(encoding="utf-8"))
        if corpus.MANIFEST_PATH.exists()
        else None,
        "calls_per_checker": len(keep),
        "checkers": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

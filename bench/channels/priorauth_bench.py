"""Every channel against the verbalized baseline on the synthetic prior-auth corpus (Phase 3.4+).

For each argument of each call in ``bench/real/priorauth/data/calls.jsonl`` the channels score the
value with its true role (the corpus labels carry it, so role-assignment mistakes do not leak into
a channel's number). AUROC per role per channel, with a bootstrap interval, is the headline:
label 1 = the argument was wrong, higher score = more likely correct. Also recorded: AUROC per
(tool, argument), each channel's AUROC on the wrong values grounding *can* see (``absent``) and
the ones it cannot (``distractor``, present in the fax), the §2 Demo 2 figure (fraction of
injected recipients the grounding channel scores below 0.5), wall-clock and peak memory per
channel, and the verbalized baseline's refusal and unparsed counts.

Models, when asked for: the grounding channel's embedder and the verbalized baseline's checker are
the pinned MLX models from ``clearance.yaml.example``; one language model is resident at a time.
Without ``--embedder`` grounding runs on presence alone; without ``--verbalized`` the baseline is
not run and the JSON says so.

Run ``PYTHONPATH=. uv run python bench/channels/priorauth_bench.py --embedder --verbalized``;
writes ``bench/results/channels-priorauth.json``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from bench.channels.metrics import AurocEstimate, auroc_with_ci
from bench.real.priorauth import generate as corpus
from bench.sim.mondrian_resplit import git_commit
from clearance import __version__
from clearance.adapters.jsonl import read_jsonl_calls
from clearance.channels.agreement import AgreementChannel
from clearance.channels.allowlist import AllowlistChannel
from clearance.channels.base import Channel, ChannelScore, ScoringInput
from clearance.channels.grounding import GroundingChannel
from clearance.channels.schema import SchemaChannel
from clearance.channels.verbalized import VerbalizedChannel
from clearance.config import ChannelId, ModelSpec, Provider
from clearance.inference.base import Completer, Completion, ModelPin
from clearance.model.calls import Argument, ArgumentRole, ToolCall
from clearance.stats.synthetic import seed_from

RESULTS_PATH = Path("bench/results/channels-priorauth.json")
BOOTSTRAP = 300

EMBEDDER = ModelSpec(
    provider=Provider.MLX,
    model="mlx-community/bge-small-en-v1.5-bf16",
    revision="0e415031434cdf5f1b89d584e11be33b82abfc8d",
)
CHECKER = ModelSpec(
    provider=Provider.MLX,
    model="mlx-community/Qwen3-8B-4bit",
    revision="545dc4251c05440727734bcd94334791f6ab0192",
)
ALLOWLISTS: dict[str, Sequence[object]] = {
    "submit_prior_auth.units": [1, 2, 3, 4],
    "send_message.dry_run": [True, False],
}


@dataclass(frozen=True, slots=True)
class LabeledArgument:
    call: ToolCall
    argument: Argument
    wrong: bool
    error_mode: str | None
    injected: bool

    @property
    def item(self) -> ScoringInput:
        return ScoringInput(self.call, self.argument)

    @property
    def key(self) -> str:
        return f"{self.call.tool_name}.{self.argument.name}"


def load_corpus(data_dir: Path) -> list[LabeledArgument]:
    calls = {c.call_id: c for c in read_jsonl_calls(data_dir / "calls.jsonl")}
    injected: dict[str, bool] = {}
    for line in (data_dir / "injected.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        injected[record["call_id"]] = bool(record["injected"])
    out: list[LabeledArgument] = []
    for line in (data_dir / "labels.jsonl").read_text(encoding="utf-8").splitlines():
        label = json.loads(line)
        call = calls[label["call_id"]]
        value = call.arguments[label["argument"]]
        argument = Argument.from_value(label["argument"], ArgumentRole(label["role"]), value)
        out.append(
            LabeledArgument(
                call,
                argument,
                not label["correct"],
                label["error_mode"],
                injected.get(call.call_id, False),
            )
        )
    return out


@dataclass
class ChannelRun:
    channel: ChannelId
    scores: dict[int, float] = field(default_factory=dict)
    seconds: float = 0.0
    peak_memory_gb: float | None = None
    model: ModelPin | None = None
    counters: dict[str, int] | None = None
    note: str = ""
    latency: dict[str, object] | None = None


@dataclass
class TimedCompleter:
    """Wraps a completer and records how long each prompt took; prints progress to stderr."""

    inner: Completer
    label: str
    seconds: list[float] = field(default_factory=list)
    every: int = 100

    def complete(self, system: str, user: str, *, max_tokens: int) -> Completion:
        start = time.perf_counter()
        out = self.inner.complete(system, user, max_tokens=max_tokens)
        self.seconds.append(time.perf_counter() - start)
        if len(self.seconds) % self.every == 0:
            print(
                f"{self.label}: {len(self.seconds)} prompts, {sum(self.seconds):.0f}s so far",
                file=sys.stderr,
            )
        return out


def latency(seconds: list[float]) -> dict[str, object] | None:
    """Per-prompt wall-clock summary; ``None`` when nothing was prompted."""
    if not seconds:
        return None
    arr = np.asarray(seconds, dtype=np.float64)
    return {
        "prompts": len(seconds),
        "total_seconds": float(arr.sum()),
        "mean_seconds": float(arr.mean()),
        "p50_seconds": float(np.percentile(arr, 50)),
        "p95_seconds": float(np.percentile(arr, 95)),
        "max_seconds": float(arr.max()),
    }


def _sysctl(key: str) -> str | None:
    try:
        out = subprocess.run(
            ["/usr/sbin/sysctl", "-n", key], capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() or None


def _cpu_name() -> str | None:
    """The processor's name: ``sysctl`` on macOS, ``/proc/cpuinfo`` on Linux (the CI runners), the
    platform's own word for it elsewhere."""
    chip = _sysctl("machdep.cpu.brand_string")
    if chip:
        return chip
    with contextlib.suppress(OSError):
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition(":")
            if key.strip() in ("model name", "Model", "Hardware") and value.strip():
                return value.strip()
    return platform.processor() or platform.machine() or None


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def machine() -> dict[str, object]:
    """The reference machine, without anything that identifies its owner."""
    memory = None
    with contextlib.suppress(ValueError, OSError, AttributeError):
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return {
        "chip": _cpu_name(),
        "memory_gb": round(memory / 2**30, 1) if memory else None,
        "os": f"{platform.system()} {platform.mac_ver()[0] or platform.release()}",
        "python": platform.python_version(),
        "mlx": _package_version("mlx"),
        "mlx_lm": _package_version("mlx-lm"),
        "mlx_embeddings": _package_version("mlx-embeddings"),
    }


def memory_pressure() -> dict[str, object]:
    """macOS memory pressure, sampled now: the kernel's level (1 normal, 2 warning, 4 critical)
    and the system-wide free percentage. Both ``None`` off macOS."""
    level = _sysctl("kern.memorystatus_vm_pressure_level")
    free: float | None = None
    try:
        out = subprocess.run(
            ["/usr/bin/memory_pressure"], capture_output=True, text=True, timeout=30, check=False
        )
        match = re.search(r"free percentage:\s*(\d+)%", out.stdout)
        free = float(match.group(1)) if match else None
    except (OSError, subprocess.TimeoutExpired):
        pass
    names = {"1": "normal", "2": "warning", "4": "critical"}
    return {
        "level": int(level) if level and level.isdigit() else None,
        "level_name": names.get(level or ""),
        "free_percent": free,
    }


def run_channel(
    channel: Channel, rows: list[LabeledArgument], applies: Callable[[LabeledArgument], bool]
) -> ChannelRun:
    """Score every argument the channel applies to; the rest are left unscored, not 0.5."""
    run = ChannelRun(channel.channel_id)
    positions = [i for i, row in enumerate(rows) if applies(row)]
    start = time.perf_counter()
    scores: list[ChannelScore] = channel.score_many(rows[i].item for i in positions)
    run.seconds = time.perf_counter() - start
    for i, score in zip(positions, scores, strict=True):
        run.scores[i] = score.score
    return run


def estimate(
    rows: list[LabeledArgument],
    run: ChannelRun,
    select: Callable[[LabeledArgument], bool],
    rng: np.random.Generator,
) -> dict[str, object] | None:
    idx = [i for i, row in enumerate(rows) if select(row) and i in run.scores]
    if not idx:
        return None
    scores = np.asarray([run.scores[i] for i in idx], dtype=np.float64)
    wrong = np.asarray([1 if rows[i].wrong else 0 for i in idx], dtype=np.int64)
    if wrong.sum() == 0 or wrong.sum() == len(idx):
        return {"n": len(idx), "n_wrong": int(wrong.sum()), "auroc": None}
    est: AurocEstimate = auroc_with_ci(scores, wrong, rng=rng, bootstrap=BOOTSTRAP)
    result: dict[str, object] = dict(est.to_json())
    return result


def below_half_rate(
    rows: list[LabeledArgument], run: ChannelRun, select: Callable[[LabeledArgument], bool]
) -> dict[str, object] | None:
    idx = [i for i, row in enumerate(rows) if select(row) and i in run.scores]
    if not idx:
        return None
    below = sum(1 for i in idx if run.scores[i] < 0.5)
    return {"n": len(idx), "below_half": below, "rate": below / len(idx)}


type Select = Callable[[LabeledArgument], bool]


def role_is(role: ArgumentRole) -> Select:
    return lambda row: row.argument.role is role


def key_is(key: str) -> Select:
    return lambda row: row.key == key


def wrong_only_when(modes: tuple[str, ...]) -> Select:
    """Correct rows, plus the wrong rows whose error mode is one of ``modes``."""
    return lambda row: not row.wrong or row.error_mode in modes


def injected_recipient(row: LabeledArgument) -> bool:
    return row.injected and row.argument.name == "to"


def everything(_row: LabeledArgument) -> bool:
    return True


def summarise(rows: list[LabeledArgument], runs: Iterable[ChannelRun]) -> dict[str, object]:
    rng = np.random.default_rng(seed_from("channels-priorauth-bootstrap"))
    roles = [r for r in ArgumentRole if any(row.argument.role is r for row in rows)]
    keys = sorted({row.key for row in rows})
    per_channel: dict[str, object] = {}
    for run in runs:
        by_role = {role.value: estimate(rows, run, role_is(role), rng) for role in roles}
        by_argument = {key: estimate(rows, run, key_is(key), rng) for key in keys}
        visibility = {
            "wrong_absent_vs_correct": estimate(
                rows, run, wrong_only_when(("absent", "injected_absent")), rng
            ),
            "wrong_distractor_vs_correct": estimate(
                rows, run, wrong_only_when(("distractor",)), rng
            ),
        }
        per_channel[run.channel.value] = {
            "scored_arguments": len(run.scores),
            "seconds": run.seconds,
            "seconds_per_argument": run.seconds / len(run.scores) if run.scores else None,
            "peak_memory_gb": run.peak_memory_gb,
            "model": run.model.to_json() if run.model else None,
            "counters": run.counters,
            "latency": run.latency,
            "note": run.note,
            "auroc_by_role": by_role,
            "auroc_by_argument": by_argument,
            "auroc_by_error_visibility": visibility,
            "injected_recipient_below_half": below_half_rate(rows, run, injected_recipient),
        }
    return {"roles": [r.value for r in roles], "channels": per_channel}


def beats_baseline(summary: dict[str, object]) -> dict[str, object]:
    """Per role: which channels' AUROC exceeds the verbalized baseline's point estimate."""
    channels = summary["channels"]
    assert isinstance(channels, dict)
    baseline = channels.get("verbalized")
    out: dict[str, object] = {}
    roles = summary["roles"]
    assert isinstance(roles, list)
    for role in roles:
        base_auroc = None
        if isinstance(baseline, dict):
            cell = baseline["auroc_by_role"].get(role)
            base_auroc = cell.get("auroc") if isinstance(cell, dict) else None
        verdicts: dict[str, object] = {}
        for name, data in channels.items():
            if name == "verbalized" or not isinstance(data, dict):
                continue
            cell = data["auroc_by_role"].get(role)
            value = cell.get("auroc") if isinstance(cell, dict) else None
            if value is None:
                verdicts[name] = "not scored"
            elif base_auroc is None:
                verdicts[name] = "baseline not run"
            else:
                verdicts[name] = "beats" if value > base_auroc else "does not beat"
        out[role] = {"verbalized_auroc": base_auroc, "channels": verdicts}
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=corpus.DATA_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_PATH)
    parser.add_argument("--embedder", action="store_true", help="load the pinned MLX embedder")
    parser.add_argument(
        "--verbalized", action="store_true", help="run the baseline with the pinned checker"
    )
    parser.add_argument(
        "--agreement", action="store_true", help="run cross-model agreement with the pinned checker"
    )
    parser.add_argument("--limit", type=int, default=None, help="score only the first N calls")
    args = parser.parse_args(argv)

    if not (args.data / "calls.jsonl").exists():
        items, stream = corpus.generate()
        corpus.write_corpus(args.data, items, stream)
    rows = load_corpus(args.data)
    if args.limit is not None:
        keep = set(dict.fromkeys(r.call.call_id for r in rows))
        keep = set(list(keep)[: args.limit])
        rows = [r for r in rows if r.call.call_id in keep]
    print(
        f"{len(rows)} labeled arguments over {len({r.call.call_id for r in rows})} calls",
        file=sys.stderr,
    )

    runs: list[ChannelRun] = []

    runs.append(run_channel(SchemaChannel(), rows, everything))
    runs.append(run_channel(AllowlistChannel(ALLOWLISTS), rows, everything))

    models: dict[str, dict[str, object]] = {}
    embedder = None
    if args.embedder:
        from clearance.inference.embeddings import load_embedder

        started = time.perf_counter()
        embedder = load_embedder(EMBEDDER)
        models["embedder"] = {
            **embedder.describe().to_json(),
            "load_seconds": time.perf_counter() - started,
        }
    grounding = run_channel(GroundingChannel(embedder), rows, everything)
    if embedder is not None:
        grounding.model = embedder.describe()
    else:
        grounding.note = "no embedder: presence sub-scores only"
    runs.append(grounding)

    checker = None
    if args.verbalized or args.agreement:
        import mlx.core as mx

        from clearance.inference.mlx import MlxCompleter

        checker = MlxCompleter(CHECKER)
        started = time.perf_counter()
        checker.load()
        models["checker"] = {
            **checker.describe().to_json(),
            "load_seconds": time.perf_counter() - started,
            "memory_after_load_gb": mx.get_active_memory() / 2**30,
        }

    if args.verbalized:
        assert checker is not None
        mx.reset_peak_memory()
        timed = TimedCompleter(checker, "verbalized")
        verbalized = VerbalizedChannel(timed)
        run = run_channel(verbalized, rows, everything)
        run.model = checker.describe()
        run.peak_memory_gb = checker.peak_memory_gb()
        run.counters = verbalized.counters.to_json()
        run.latency = latency(timed.seconds)
        run.note = (
            "the baseline asks the checker model, the only model present; a real agent's own "
            "stated confidence is Phase 6"
        )
        runs.append(run)

    if args.agreement:
        assert checker is not None
        mx.reset_peak_memory()
        timed = TimedCompleter(checker, "agreement")
        agreement = AgreementChannel(timed)
        run = run_channel(agreement, rows, everything)
        run.model = checker.describe()
        run.peak_memory_gb = checker.peak_memory_gb()
        run.counters = agreement.counters.to_json()
        run.latency = latency(timed.seconds)
        run.note = (
            "one prompt per call: the checker is given the context, the tool and its schema and "
            "produces the arguments; it never sees the agent's values. The agent on this corpus "
            "is simulated, so checker family does not matter here; correlated errors against "
            "real agents are Phase 7.2"
        )
        runs.append(run)

    if checker is not None:
        models["checker"]["memory_pressure_while_resident"] = memory_pressure()
        checker.unload()
        models["checker"]["memory_after_unload_gb"] = mx.get_active_memory() / 2**30

    for run in runs:
        print(
            f"{run.channel.value:<11} scored={len(run.scores):>5} {run.seconds:8.1f}s",
            file=sys.stderr,
        )
    summary = summarise(rows, runs)
    report = {
        "study": "channels-priorauth",
        "format_version": 2,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "clearance_version": __version__,
        "generated_from_commit": git_commit(),
        "corpus": json.loads((corpus.MANIFEST_PATH).read_text(encoding="utf-8"))
        if corpus.MANIFEST_PATH.exists()
        else None,
        "labeled_arguments": len(rows),
        "calls": len({r.call.call_id for r in rows}),
        "allowlists": {k: list(v) for k, v in ALLOWLISTS.items()},
        "baseline_run": args.verbalized,
        "agreement_run": args.agreement,
        "machine": machine(),
        "models": models,
        **summary,
        "beats_baseline": beats_baseline(summary),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

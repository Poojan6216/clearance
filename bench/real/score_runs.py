"""Phase 6.3, the scoring pass: a run log in, value-free scored calls out, every channel timed.

``clearance capture`` scores at capture time. A benchmark run is recorded first (Phase 6.2, with
the agent model resident) and scored afterwards (this pass, with the checker resident), the two
passes the 16 GB reference machine is designed around. For every call in ``RUN_DIR/calls.jsonl``
the configured role assigner assigns roles and ``score_call`` runs the configured channels, exactly
as capture does, and the ``ScoredCall`` (hashes, roles, per-channel and combined scores; never a
value) goes to ``OUT/<run_id>/scored.jsonl``. The verbalized baseline is scored beside it, one
prompt per argument, into ``verbalized.jsonl``: it is never in a role's channel list, and B3/B4
of the eight methods need it.

``manifest.json`` records the config's channel and role-assignment hashes, the model pins, the
wall-clock and per-prompt latency of every channel and model, the checker's refusal and parse
counters, a hosted checker's turns as its provider counted them (refusals, errors, replies cut
off at the token cap), peak memory, memory pressure while resident, and how often the label's
role disagreed with the assigned one. Nothing with a value is written, and the pass checks that
before it returns (Hard Rule 9). A hosted checker's spend on each run is booked in
``bench/results/cost.json`` once the run is scored (Phase 6: every dollar is logged).

    PYTHONPATH=. uv run python -m bench.real.score_runs bench/results/runs/<run_id> [...]
        [--config bench/real/clearance.yaml] [--out bench/results/scored] [--no-verbalized]
        [--cost bench/results/cost.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bench.channels.priorauth_bench import TimedCompleter, latency, machine, memory_pressure
from bench.real.agents import cost as cost_ledger
from bench.real.agents.runlog import read_manifest, utc_now
from bench.real.datasets.common import sha256_file
from bench.real.leaks import checked_values, count_leaks, jsonl_rows
from bench.sim.mondrian_resplit import git_commit
from clearance import __version__
from clearance.adapters.jsonl import read_jsonl_calls
from clearance.channels.base import Channel, ChannelScore, ScoringInput
from clearance.channels.build import build_channels
from clearance.channels.combine import score_call
from clearance.channels.verbalized import VerbalizedChannel
from clearance.config import ChannelId, ClearanceConfig, ModelSpec, load_config
from clearance.inference.base import Completer, Embedder, ModelPin
from clearance.inference.embeddings import load_embedder
from clearance.inference.providers import make_completer
from clearance.model.calls import ArgumentRole, ScoredCall
from clearance.roles.assign import RoleAssigner
from clearance.runtime.label import read_labels

ROOT = Path(__file__).resolve().parents[2]
BENCH_CONFIG = ROOT / "bench" / "real" / "clearance.yaml"
SCORED_DIR = ROOT / "bench" / "results" / "scored"
STUDY = "scored-run"
FORMAT_VERSION = 1

type ModelKey = tuple[str, str, str | None]


class ScoreRunError(Exception):
    """The run cannot be scored as asked, or the output failed its own check."""


# --- timing wrappers ------------------------------------------------------------------------------


@dataclass
class ChannelTimer:
    """Wall-clock per ``score_many`` batch (one batch per channel per call) and arguments scored."""

    batches: list[float] = field(default_factory=list)
    arguments: int = 0

    def add(self, seconds: float, arguments: int) -> None:
        self.batches.append(seconds)
        self.arguments += arguments

    def reset(self) -> None:
        self.batches.clear()
        self.arguments = 0

    def to_json(self) -> dict[str, object]:
        return {
            "calls": len(self.batches),
            "arguments": self.arguments,
            "seconds": float(sum(self.batches)),
            "latency": latency(self.batches),
        }


def timed_channel(inner: Channel, timer: ChannelTimer) -> Channel:
    """``inner`` behind a stopwatch. ``score_call`` keys channels by id, so the wrapper's own
    ``channel_id`` only has to agree with the inner one's."""

    class Timed(Channel):
        channel_id = inner.channel_id

        def score(self, item: ScoringInput) -> ChannelScore:
            return inner.score(item)

        def score_many(self, items: Iterable[ScoringInput]) -> list[ChannelScore]:
            batch = list(items)
            start = time.perf_counter()
            out = inner.score_many(batch)
            timer.add(time.perf_counter() - start, len(batch))
            return out

    return Timed()


def _pin_json(owner: object, key: ModelKey) -> Mapping[str, object]:
    describe = getattr(owner, "describe", None)
    pin: ModelPin | None = describe() if callable(describe) else None
    if pin is not None:
        return pin.to_json()
    return {"provider": key[0], "model": key[1], "revision": key[2]}


def _turn_counters(completer: object) -> dict[str, int] | None:
    """The turns a provider-backed checker's provider counted (calls, refusals, errors, replies
    cut off at the token cap, tokens); ``None`` for a completer with no provider behind it, such
    as the local MLX checker, whose text completions are not a provider's turns."""
    provider = getattr(completer, "provider", None)
    counters = getattr(provider, "counters", None)
    if counters is None:
        return None
    return {str(k): v for k, v in counters.to_json().items() if isinstance(v, int)}


@dataclass
class Models:
    """The completers and embedders built for one pass, each constructed once and timed, so the
    agreement channel and the verbalized baseline share one resident checker."""

    completers: dict[ModelKey, Completer] = field(default_factory=dict)
    timed: dict[ModelKey, TimedCompleter] = field(default_factory=dict)
    embedders: dict[ModelKey, Embedder] = field(default_factory=dict)
    turns_start: dict[ModelKey, dict[str, int]] = field(default_factory=dict)

    @staticmethod
    def key(spec: ModelSpec) -> ModelKey:
        return (spec.provider.value, spec.model, spec.revision)

    def completer_factory(
        self, make: Callable[[ModelSpec], Completer]
    ) -> Callable[[ModelSpec], Completer]:
        def factory(spec: ModelSpec) -> Completer:
            key = self.key(spec)
            if key not in self.timed:
                inner = make(spec)
                self.completers[key] = inner
                self.timed[key] = TimedCompleter(inner, f"checker {spec.model}", every=50)
            return self.timed[key]

        return factory

    def embedder_factory(
        self, make: Callable[[ModelSpec], Embedder]
    ) -> Callable[[ModelSpec], Embedder]:
        def factory(spec: ModelSpec) -> Embedder:
            key = self.key(spec)
            if key not in self.embedders:
                self.embedders[key] = make(spec)
            return self.embedders[key]

        return factory

    def to_json(self) -> dict[str, object]:
        out: dict[str, object] = {}
        for key, completer in self.completers.items():
            entry: dict[str, object] = {
                "kind": "checker",
                "pin": _pin_json(completer, key),
                "latency": latency(self.timed[key].seconds),
            }
            turns = _turn_counters(completer)
            if turns is not None:
                entry["turns"] = _since(turns, self.turns_start.get(key, {}))
            out[f"{key[0]}:{key[1]}"] = entry
        for key, embedder in self.embedders.items():
            out[f"{key[0]}:{key[1]}"] = {"kind": "embedder", "pin": _pin_json(embedder, key)}
        return out

    def begin_run(self) -> None:
        """Start a run's latency, turn and peak-memory readings; resident models stay loaded."""
        for timed in self.timed.values():
            timed.seconds.clear()
        self.turns_start = {}
        for key, completer in self.completers.items():
            turns = _turn_counters(completer)
            if turns is not None:
                self.turns_start[key] = turns
        try:
            import mlx.core as mx
        except ImportError:
            return
        mx.reset_peak_memory()

    def unload(self) -> None:
        for completer in self.completers.values():
            release = getattr(completer, "unload", None)
            if callable(release):
                release()

    def peak_memory_gb(self) -> float | None:
        for completer in self.completers.values():
            peak = getattr(completer, "peak_memory_gb", None)
            if callable(peak):
                return float(peak())
        return None


@dataclass
class Scorer:
    """Everything one pass needs: the config, the channels (raw and timed), the baseline, the
    models and the role assigner. Build once, score any number of runs, unload. ``score_run``
    calls ``begin_run`` first, so every timer, counter and peak-memory reading in a manifest is
    its own run's, however many runs one scorer scores."""

    config: ClearanceConfig
    raw: dict[ChannelId, Channel]
    channels: dict[ChannelId, Channel]
    timers: dict[ChannelId, ChannelTimer]
    verbalized: VerbalizedChannel | None
    verbalized_timer: ChannelTimer
    models: Models
    assigner: RoleAssigner
    agreement_start: dict[str, int] = field(default_factory=dict)
    verbalized_start: dict[str, int] = field(default_factory=dict)

    @classmethod
    def build(
        cls,
        config: ClearanceConfig,
        *,
        with_verbalized: bool = True,
        completer_factory: Callable[[ModelSpec], Completer] = make_completer,
        embedder_factory: Callable[[ModelSpec], Embedder] = load_embedder,
    ) -> Scorer:
        models = Models()
        completers = models.completer_factory(completer_factory)
        raw = build_channels(
            config,
            completer_factory=completers,
            embedder_factory=models.embedder_factory(embedder_factory),
        )
        timers = {channel_id: ChannelTimer() for channel_id in raw}
        channels = {cid: timed_channel(ch, timers[cid]) for cid, ch in raw.items()}
        verbalized = (
            VerbalizedChannel(completers(config.inference.checker)) if with_verbalized else None
        )
        return cls(
            config,
            raw,
            channels,
            timers,
            verbalized,
            ChannelTimer(),
            models,
            RoleAssigner(config.role_assignment),
        )

    def begin_run(self) -> None:
        """Start a run's accounting: channel timers and model latencies restart, peak memory is
        read from here on, and the channels' counters are reported relative to this point."""
        for timer in self.timers.values():
            timer.reset()
        self.verbalized_timer.reset()
        self.models.begin_run()
        self.agreement_start = self._agreement_total() or {}
        self.verbalized_start = self._verbalized_total() or {}

    def _agreement_total(self) -> dict[str, int] | None:
        channel = self.raw.get(ChannelId.AGREEMENT)
        counters = getattr(channel, "counters", None) if channel is not None else None
        return dict(counters.to_json()) if counters is not None else None

    def _verbalized_total(self) -> dict[str, int] | None:
        return dict(self.verbalized.counters.to_json()) if self.verbalized is not None else None

    def agreement_counters(self) -> dict[str, int] | None:
        """The agreement channel's counters since ``begin_run``."""
        total = self._agreement_total()
        return None if total is None else _since(total, self.agreement_start)

    def verbalized_counters(self) -> dict[str, int] | None:
        """The verbalized baseline's counters since ``begin_run``."""
        total = self._verbalized_total()
        return None if total is None else _since(total, self.verbalized_start)


def _since(total: Mapping[str, int], start: Mapping[str, int]) -> dict[str, int]:
    return {key: int(value) - int(start.get(key, 0)) for key, value in total.items()}


# --- the pass -------------------------------------------------------------------------------------


def _progress(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def _relative(path: Path | None) -> str | None:
    if path is None:
        return None
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def score_run(
    run_dir: Path,
    scorer: Scorer,
    *,
    out_dir: Path = SCORED_DIR,
    config_path: Path | None = None,
    progress: Callable[[str], None] = _progress,
) -> Path:
    """Score one run into ``out_dir/<run_id>/``; returns that directory. Never overwrites."""
    manifest = read_manifest(run_dir)
    run_id = str(manifest["run_id"])
    total = int(manifest["counters"]["calls"])
    target = out_dir / run_id
    if target.exists() and any(target.iterdir()):
        raise ScoreRunError(f"{target} already holds a scored run; it is never overwritten")
    target.mkdir(parents=True, exist_ok=True)
    config = scorer.config
    scorer.begin_run()
    started = time.perf_counter()
    started_at = utc_now()

    labels_path = run_dir / "labels.jsonl"
    labels = read_labels(labels_path) if labels_path.read_text(encoding="utf-8").strip() else []
    label_role = {(x.call_id, x.argument): x.role for x in labels if x.role is not None}
    mismatch: dict[str, dict[str, int]] = {}
    disagreements = 0
    n_calls = 0
    n_arguments = 0
    informative = 0
    values: list[str] = []
    scored_path = target / "scored.jsonl"
    verbalized_path = target / "verbalized.jsonl"
    with (
        scored_path.open("x", encoding="utf-8") as scored_out,
        verbalized_path.open("x", encoding="utf-8") as verbalized_out,
    ):
        for call in read_jsonl_calls(run_dir / "calls.jsonl"):
            arguments = scorer.assigner.assign_call(call)
            scored: ScoredCall = score_call(call, arguments, scorer.channels, config.channels)
            scored_out.write(json.dumps(scored.to_json(), separators=(",", ":")) + "\n")
            for argument in arguments:
                want = label_role.get((call.call_id, argument.name))
                if want is not None and want != argument.role.value:
                    disagreements += 1
                    by = mismatch.setdefault(f"{call.tool_name}.{argument.name}", {})
                    key = f"label {want} / assigned {argument.role.value}"
                    by[key] = by.get(key, 0) + 1
            values.extend(checked_values(call.arguments))
            if scorer.verbalized is not None and arguments:
                items = [ScoringInput(call, a) for a in arguments]
                start = time.perf_counter()
                results = scorer.verbalized.score_many(items)
                scorer.verbalized_timer.add(time.perf_counter() - start, len(items))
                for argument, result in zip(arguments, results, strict=True):
                    informative += int(result.informative)
                    row = {
                        "call_id": call.call_id,
                        "argument": argument.name,
                        "score": result.score,
                        "informative": result.informative,
                    }
                    verbalized_out.write(json.dumps(row, separators=(",", ":")) + "\n")
            n_calls += 1
            n_arguments += len(arguments)
            if n_calls % 10 == 0:
                elapsed = time.perf_counter() - started
                eta = elapsed / n_calls * max(total - n_calls, 0)
                progress(
                    f"{run_id}: {n_calls}/{total} calls scored, {elapsed:.0f}s, "
                    f"about {eta / 60:.0f} min left"
                )

    leaked = count_leaks(values, [*jsonl_rows(scored_path), *jsonl_rows(verbalized_path)])
    if leaked:
        raise ScoreRunError(
            f"{leaked} argument value(s) of {len(values)} appear in the scored output; refusing "
            "to keep it (Hard Rule 9)"
        )
    verbalized_json: dict[str, object] | None = None
    if scorer.verbalized is not None:
        verbalized_json = {
            **scorer.verbalized_timer.to_json(),
            "informative": informative,
            "counters": scorer.verbalized_counters(),
        }
    out: dict[str, Any] = {
        "study": STUDY,
        "format_version": FORMAT_VERSION,
        "run_id": run_id,
        "dataset": manifest["dataset"],
        "source": {
            "dir": _relative(run_dir),
            "manifest_sha256": sha256_file(run_dir / "manifest.json"),
            "agent": manifest["agent"],
            "calls": manifest["counters"]["calls"],
            "labels": manifest["counters"]["labels"],
            "labels_wrong": manifest["counters"]["labels_wrong"],
            "started_at": manifest.get("started_at"),
            "finished_at": manifest.get("finished_at"),
        },
        "config": {
            "path": _relative(config_path),
            "channel_config_hash": config.channel_config_hash(),
            "role_assignment_hash": config.role_assignment_hash(),
            "channels": {
                role.value: [c.value for c in config.channels.for_role(role)]
                for role in ArgumentRole
            },
            "combine": config.channels.combine.value,
        },
        "models": scorer.models.to_json(),
        "started_at": started_at,
        "generated_at": utc_now(),
        "clearance_version": __version__,
        "generated_from_commit": git_commit(),
        "machine": machine(),
        "counters": {
            "calls": n_calls,
            "arguments": n_arguments,
            "labels": len(labels),
            "labels_with_role": len(label_role),
            "role_disagreements": disagreements,
            "values_checked": len(values),
            "values_leaked": leaked,
        },
        "role_disagreements_by_argument": mismatch,
        "channels": {cid.value: timer.to_json() for cid, timer in scorer.timers.items()},
        "agreement_counters": scorer.agreement_counters(),
        "verbalized": verbalized_json,
        "peak_memory_gb": scorer.models.peak_memory_gb(),
        "memory_pressure_while_resident": memory_pressure(),
        "wall_seconds": round(time.perf_counter() - started, 1),
        "files": {
            "scored.jsonl": sha256_file(scored_path),
            "verbalized.jsonl": sha256_file(verbalized_path),
        },
    }
    (target / "manifest.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return target


# --- reading a scored run -------------------------------------------------------------------------


def read_scored_manifest(scored_dir: Path) -> dict[str, Any]:
    path = scored_dir / "manifest.json"
    if not path.is_file():
        raise ScoreRunError(f"{scored_dir} has no manifest.json")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if data.get("study") != STUDY or data.get("format_version") != FORMAT_VERSION:
        raise ScoreRunError(f"{path} is not a format-{FORMAT_VERSION} {STUDY} manifest")
    return data


def read_verbalized(scored_dir: Path) -> dict[tuple[str, str], float]:
    """(call id, argument) -> the baseline's score; empty when the pass skipped the baseline."""
    out: dict[tuple[str, str], float] = {}
    path = scored_dir / "verbalized.jsonl"
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[(str(row["call_id"]), str(row["argument"]))] = float(row["score"])
    return out


# --- entry point ----------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bench.real.score_runs", description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--config", type=Path, default=BENCH_CONFIG)
    parser.add_argument("--out", type=Path, default=SCORED_DIR)
    parser.add_argument("--no-verbalized", action="store_true", help="skip the baseline")
    parser.add_argument("--cost", type=Path, default=cost_ledger.COST_PATH)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    scorer = Scorer.build(config, with_verbalized=not args.no_verbalized)
    code = 0
    try:
        for run_dir in args.run_dirs:
            target = score_run(run_dir, scorer, out_dir=args.out, config_path=args.config)
            data = read_scored_manifest(target)
            for entry in cost_ledger.book_scoring(data, args.cost):
                print(f"booked ${entry['usd']} of hosted checker spend", file=sys.stderr)
            counters = data["counters"]
            print(
                f"{data['run_id']}: {counters['calls']} calls, {counters['arguments']} arguments "
                f"scored in {data['wall_seconds']}s; {counters['role_disagreements']} role "
                f"disagreements; peak {data['peak_memory_gb']} GB -> {target}",
                file=sys.stderr,
            )
    except ScoreRunError as exc:
        print(f"error: {exc}", file=sys.stderr)
        code = 1
    finally:
        scorer.models.unload()
    return code


if __name__ == "__main__":
    sys.exit(main())

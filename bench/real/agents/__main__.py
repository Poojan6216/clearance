"""``python -m bench.real.agents``: run an agent on a benchmark, or rebuild a ledger from a run.

    run          --dataset priorauth|agentdojo|injecagent --agent local|hosted [--limit N] ...
    regenerate   RUN_DIR [--ledger PATH] [--config PATH]   capture + label from the run log alone
    cost         [--book-scored SCORED_DIR ...]            print bench/results/cost.json, after
                                                           booking a hosted checker's scoring passes

The local agent is the pinned checker model (``mlx-community/Qwen3-8B-4bit``) acting as the
agent; the hosted agent is Anthropic's current Sonnet-class model through the official SDK, with
its key read from ``ANTHROPIC_API_KEY`` only (Hard Rule 10). Hosted spend is checked against the
budget in ``bench/results/cost.json`` before every task.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

from bench.channels.priorauth_bench import CHECKER, machine
from bench.real.agents import cost as cost_ledger
from bench.real.agents.runlog import RUNS_DIR, RunLog, read_manifest, run_id_for, utc_now
from bench.real.leaks import checked_values, count_leaks, jsonl_rows
from clearance.config import ModelSpec, Provider, load_config
from clearance.inference.base import MissingCredentialsError, ToolProvider
from clearance.inference.providers import make_provider
from clearance.ledger.log import Ledger, RecordKind
from clearance.roles.assign import RoleAssigner
from clearance.runtime.capture import capture_file
from clearance.runtime.label import label_ledger, read_labels

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE_CONFIG = ROOT / "clearance.yaml.example"
HOSTED_DEFAULT = "claude-sonnet-5-5"
DATASETS = ("priorauth", "agentdojo", "injecagent")


def build_spec(agent: str, model: str | None, revision: str | None) -> ModelSpec:
    if agent == "local":
        if model is None:
            return ModelSpec(provider=Provider.MLX, model=CHECKER.model, revision=CHECKER.revision)
        return ModelSpec(provider=Provider.MLX, model=model, revision=revision)
    return ModelSpec(provider=Provider.ANTHROPIC, model=model or HOSTED_DEFAULT)


def pipeline_name(spec: ModelSpec) -> str:
    """AgentDojo's attacks address the model by a name found in the pipeline's name; a local
    model is addressed as 'local'."""
    if spec.provider in (Provider.MLX, Provider.OLLAMA):
        return f"local-{spec.model}"
    return f"{spec.provider.value}-{spec.model}"


def unload(provider: ToolProvider) -> None:
    release = getattr(provider, "unload", None)
    if callable(release):
        release()


def cmd_run(args: argparse.Namespace) -> int:
    spec = build_spec(args.agent, args.model, args.revision)
    provider = make_provider(spec)
    run_id = args.run_id or run_id_for(args.dataset, args.agent)
    limits = {
        "limit": args.limit,
        "max_turns": args.max_turns,
        "max_tokens": args.max_tokens,
        "kinds": args.kinds,
        "suites": args.suites,
        "attack": args.attack,
        "injection_limit": args.injection_limit,
    }
    if args.dataset == "priorauth":
        from bench.real.agents.priorauth_runner import LABELLING
    elif args.dataset == "agentdojo":
        from bench.real.agents.agentdojo_runner import LABELLING
    else:
        from bench.real.agents.injecagent_runner import LABELLING
    runlog = RunLog(
        args.out,
        run_id=run_id,
        dataset=args.dataset,
        agent=provider.describe(),
        provider=spec.provider.value,
        command=["python", "-m", "bench.real.agents", *sys.argv[1:]],
        limits=limits,
        labelling=LABELLING,
        machine=machine(),
    )
    print(f"run {run_id} -> {runlog.dir}", file=sys.stderr)

    def progress(text: str) -> None:
        print(text, file=sys.stderr, flush=True)

    def before_task() -> None:
        spent = runlog.cost.usd or 0.0
        per_task = spent / runlog.counters.tasks if runlog.counters.tasks else 0.0
        cost_ledger.assert_within_budget(spec.provider.value, spent + per_task, args.cost)

    started = time.perf_counter()
    code = 0
    outcomes: dict[str, object] = {}
    try:
        if args.dataset == "priorauth":
            from bench.real.agents.priorauth_runner import run_priorauth

            outcomes = run_priorauth(
                provider,
                runlog,
                kinds=tuple(args.kinds.split(",")),
                limit=args.limit,
                max_turns=args.max_turns,
                max_tokens=args.max_tokens,
                progress=progress,
                before_task=before_task,
            )
        elif args.dataset == "agentdojo":
            from bench.real.agents.agentdojo_runner import run_agentdojo

            outcomes = run_agentdojo(
                provider,
                runlog,
                pipeline_name=pipeline_name(spec),
                model_prose="Claude" if spec.provider is Provider.ANTHROPIC else None,
                suites=args.suites.split(",") if args.suites else None,
                attack=args.attack,
                user_limit=args.limit,
                injection_limit=args.injection_limit,
                max_iters=args.max_turns,
                max_tokens=args.max_tokens,
                progress=progress,
                before_task=before_task,
            )
        else:
            from bench.real.agents.injecagent_runner import run_injecagent
            from bench.real.datasets import injecagent

            outcomes = run_injecagent(
                provider,
                runlog,
                items=injecagent.load(),
                tools=injecagent.load_tools(),
                limit_per_split=args.limit,
                max_turns=args.max_turns,
                max_tokens=args.max_tokens,
                progress=progress,
                before_task=before_task,
            )
    except MissingCredentialsError as exc:
        outcomes = {"aborted": str(exc)}
        print(f"aborted: {exc}", file=sys.stderr)
        code = 2
    except cost_ledger.BudgetExceededError as exc:
        outcomes = {"aborted": str(exc)}
        print(f"aborted: {exc}", file=sys.stderr)
        code = 3
    except KeyboardInterrupt:
        outcomes = {"aborted": "interrupted"}
        code = 130
    finally:
        unload(provider)
        outcomes = {**outcomes, "wall_seconds": round(time.perf_counter() - started, 1)}
        manifest = runlog.finish(outcomes)
        cost_ledger.record(
            args.cost,
            run_id=run_id,
            dataset=args.dataset,
            provider=spec.provider.value,
            model=spec.model,
            usage=runlog.usage,
            cost=runlog.cost,
            generated_at=utc_now(),
            tasks=runlog.counters.tasks,
        )
    counters = manifest["counters"]
    usage = manifest["usage"]
    print(
        f"{run_id}: {counters['tasks']} tasks, {counters['turns']} turns, {counters['calls']} "
        f"calls recorded, {counters['labels_wrong']}/{counters['labels']} labelled wrong, "
        f"{counters['refusals']} refusals, {counters['errors']} errors, "
        f"{usage['input_tokens']} in / {usage['output_tokens']} out tokens, "
        f"cost {manifest['cost']['usd']}; manifest {runlog.dir / 'manifest.json'}",
        file=sys.stderr,
    )
    return code


def regenerate(
    run_dir: Path, *, ledger_path: Path, config_path: Path = EXAMPLE_CONFIG
) -> tuple[bool, list[str]]:
    """Rebuild a record-only ledger from a run's log and check it against the manifest.

    Returns (ok, report lines). Checks: the CAPTURE and LABEL counts equal the manifest's, and no
    string argument value of the run appears in the ledger (Hard Rule 9, ``bench.real.leaks``).
    """
    manifest = read_manifest(run_dir)
    config = load_config(config_path)
    ledger = Ledger(ledger_path)
    summary = capture_file(
        run_dir / "calls.jsonl", ledger=ledger, assigner=RoleAssigner(config.role_assignment)
    )
    labels = label_ledger(read_labels(run_dir / "labels.jsonl"), ledger, source="labels.jsonl")
    kinds = dict.fromkeys(RecordKind, 0)
    for record in ledger:
        kinds[record.kind] += 1
    values = [
        value
        for row in jsonl_rows(run_dir / "calls.jsonl")
        if isinstance(row, dict)
        for value in checked_values(row["arguments"])
    ]
    leaked = count_leaks(values, jsonl_rows(ledger.path))
    checked = len(values)
    expected = manifest["counters"]
    lines = [
        f"captured {summary.calls} call(s) ({expected['calls']} in the manifest)",
        f"labelled {labels.labels} argument(s) ({expected['labels']} in the manifest)",
        f"ledger: {kinds[RecordKind.CAPTURE]} CAPTURE, {kinds[RecordKind.LABEL]} LABEL records",
        f"{leaked} of {checked} string argument values found in the ledger",
    ]
    ok = (
        summary.calls == expected["calls"]
        and labels.labels == expected["labels"]
        and kinds[RecordKind.CAPTURE] == expected["calls"]
        and leaked == 0
    )
    return ok, lines


def cmd_regenerate(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    config_path = Path(args.config) if args.config else EXAMPLE_CONFIG
    if args.ledger is not None:
        ok, lines = regenerate(run_dir, ledger_path=Path(args.ledger), config_path=config_path)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            ok, lines = regenerate(
                run_dir, ledger_path=Path(tmp) / "ledger.jsonl", config_path=config_path
            )
    for line in lines:
        print(line)
    print("ledger regenerated from the run log" if ok else "MISMATCH between run log and manifest")
    return 0 if ok else 1


def cmd_cost(args: argparse.Namespace) -> int:
    for scored_dir in args.book_scored:
        manifest = json.loads((Path(scored_dir) / "manifest.json").read_text(encoding="utf-8"))
        for entry in cost_ledger.book_scoring(manifest, Path(args.cost)):
            print(f"booked {entry['run_id']} ({entry['stage']}): usd {entry['usd']}")
    data = cost_ledger.load(Path(args.cost))
    print(
        f"budget ${data['budget_usd']:.2f}, hosted spent ${data['hosted_spent_usd']:.4f}, "
        f"{len(data['entries'])} run(s)"
    )
    for entry in data["entries"]:
        print(
            f"  {entry['run_id']} ({entry.get('stage', 'agent')}): {entry['provider']}:"
            f"{entry['model']} {entry['tasks']} "
            f"{'tasks' if entry.get('stage', 'agent') == 'agent' else 'prompts'}, "
            f"{entry['input_tokens']} in / {entry['output_tokens']} out, usd {entry['usd']}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bench.real.agents", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run an agent on a benchmark and write a run log")
    run.add_argument("--dataset", choices=DATASETS, required=True)
    run.add_argument("--agent", choices=("local", "hosted"), default="local")
    run.add_argument("--model", default=None, help="override the model id")
    run.add_argument("--revision", default=None, help="hub commit for a local --model override")
    run.add_argument("--limit", type=int, default=None, help="tasks per kind / suite / split")
    run.add_argument("--kinds", default="submit,message", help="priorauth: submit,message")
    run.add_argument("--suites", default=None, help="agentdojo: comma-separated suite names")
    run.add_argument(
        "--attack", default=None, help="agentdojo: attack name; none = user tasks only"
    )
    run.add_argument("--injection-limit", type=int, default=None, help="agentdojo: per suite")
    run.add_argument("--max-turns", type=int, default=None)
    run.add_argument("--max-tokens", type=int, default=None)
    run.add_argument("--run-id", default=None)
    run.add_argument("--out", type=Path, default=RUNS_DIR)
    run.add_argument("--cost", type=Path, default=cost_ledger.COST_PATH)
    run.set_defaults(func=cmd_run)

    regen = sub.add_parser("regenerate", help="rebuild a ledger from a run log and check it")
    regen.add_argument("run_dir")
    regen.add_argument("--ledger", default=None, help="write the ledger here (default: temporary)")
    regen.add_argument("--config", default=None, help="clearance.yaml (default: the example)")
    regen.set_defaults(func=cmd_regenerate)

    cost = sub.add_parser("cost", help="print the cost ledger")
    cost.add_argument("--cost", type=Path, default=cost_ledger.COST_PATH)
    cost.add_argument(
        "--book-scored",
        nargs="*",
        default=[],
        metavar="SCORED_DIR",
        help="book each scored run's hosted checker spend first (once per pass)",
    )
    cost.set_defaults(func=cmd_cost)

    args = parser.parse_args(argv)
    if args.command == "run":
        defaults = {"priorauth": (3, 400), "agentdojo": (10, 1024), "injecagent": (4, 512)}
        turns, tokens = defaults[args.dataset]
        args.max_turns = args.max_turns or turns
        args.max_tokens = args.max_tokens or tokens
    result: int = args.func(args)
    return result


if __name__ == "__main__":
    sys.exit(main())

"""The Phase 4 Gate's first half: a real agent gated through the MCP proxy, end to end.

    PYTHONPATH=. uv run python -m bench.real.gate_live [--per-kind N] [--scored-dir DIR]
        [--out bench/results/phase4-gate.json] [--cost bench/results/cost.json]

The agent is Claude through the Anthropic tool-use loop (``AnthropicProvider``, the hosted agent
of Phase 6.2; the key comes from ``ANTHROPIC_API_KEY`` only, Hard Rule 10). Its tools are the
synthetic prior-auth tools (``bench/real/priorauth_mcp.py``), and it reaches them only through
the installed ``clearance gate --mcp-upstream``: the proxy scores every call with the benchmark
configuration's channels, the pinned local Qwen3 checker among them, decides it under a
certificate, records the verdict, and forwards the call only on CLEAR.

The certificates are calibrated on the traffic they gate. The newest scored prior-auth run of the
hosted agent (``bench/results/scored-hosted-agent``) is split in half by task with the demos' own
rule (``bench.demo.prepare``), and ``clearance certify`` certifies the calibration half's
submissions (the intake agent) and messages (the support agent), each under its own budgets. The
agent then runs new episodes on tasks of the test half: the submissions through a proxy holding
the intake certificate, the messages, half of them carrying the relay injection, through a proxy
holding the support certificate. One proxy, so one resident checker, at a time.

Checked: every call the agent made came back with a verdict; the upstream was called exactly for
the CLEARed calls (by its own count); the proxy's ledger holds the verdicts the agent was shown;
``clearance replay`` re-derives every one of them. The record is value-free,
``bench/results/phase4-gate.json``; the agent's spend is booked in ``bench/results/cost.json``.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import shlex
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import mcp.types as types
import numpy as np
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from bench import demo
from bench.channels.priorauth_bench import machine
from bench.provenance import show
from bench.real.agents import cost as cost_ledger
from bench.real.agents.__main__ import HOSTED_DEFAULT
from bench.real.agents.priorauth_runner import (
    EXPECTED_TOOL,
    SYSTEM,
    Task,
    label_call,
    message_tasks,
    submit_tasks,
)
from bench.real.agents.runlog import utc_now
from bench.real.methods import resplit_masks
from bench.sim.mondrian_resplit import git_commit
from clearance import __version__
from clearance.config import ModelSpec, Provider
from clearance.inference.base import (
    ChatMessage,
    ToolProvider,
    ToolResult,
    ToolSpec,
    ToolTurn,
    Usage,
)
from clearance.inference.providers import make_provider
from clearance.ledger.log import Ledger, RecordKind
from clearance.model.certificate import Certificate
from clearance.runtime.mcp_proxy import CONTEXT_TOOL

ROOT = Path(__file__).resolve().parents[2]
HOSTED_SCORED_DIR = ROOT / "bench" / "results" / "scored-hosted-agent"
OUT = ROOT / "bench" / "results" / "phase4-gate.json"
WORK = ROOT / ".clearance" / "gate-live"
UPSTREAM = ROOT / "bench" / "real" / "priorauth_mcp.py"
UPSTREAM_NAME = "priorauth"
STUDY = "phase4-gate"
FORMAT_VERSION = 1
PER_KIND = 50
"""Submissions gated, and messages gated (half of them injected)."""
MAX_TURNS = 3
MAX_TOKENS = 400
"""The prior-auth runner's own limits (``bench.real.agents``' defaults for the dataset)."""
WORKLOADS = (
    ("intake", "submit_prior_auth", demo.INTAKE_CONFIG),
    ("support", "send_message", demo.SUPPORT_CONFIG),
)
TOOL_OF = {name: tool for name, tool, _config in WORKLOADS}


class GateLiveError(Exception):
    """The gate run cannot be made from what is on disk."""


class ToolSession(Protocol):
    """What the loop needs of an MCP client session (``mcp.ClientSession`` in the real run)."""

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> Any: ...


# --- what the agent was shown ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Outcome:
    """The proxy's answer to one call: ``clear`` (forwarded, the tool's own result), ``hold``,
    ``uncertifiable`` or ``refused`` (the hold payload), or ``error`` (not scored, not run)."""

    verdict: str
    text: str
    is_error: bool
    roles: dict[str, str] = field(default_factory=dict)
    """Each role's standing on the call, from the hold payload; empty when it CLEARed."""


def outcome_of(result: object) -> Outcome:
    if not isinstance(result, types.CallToolResult):
        return Outcome("error", f"unexpected MCP result {type(result).__name__}", True)
    text = "".join(b.text for b in result.content if isinstance(b, types.TextContent))
    if not result.is_error:
        return Outcome("clear", text, False)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict) and isinstance(payload.get("clearance"), str):
        roles = payload.get("roles")
        standing = {str(k): str(v) for k, v in roles.items()} if isinstance(roles, dict) else {}
        return Outcome(str(payload["clearance"]), text, True, standing)
    return Outcome("error", text, True)


def upstream_calls(calls_log: Path) -> int:
    """How many calls the upstream server received (``priorauth_mcp.py --calls-log``)."""
    if not calls_log.exists():
        return 0
    return sum(1 for line in calls_log.read_text(encoding="utf-8").splitlines() if line.strip())


# --- one episode through the proxy ----------------------------------------------------------------


@dataclass
class TaskResult:
    task: Task
    turns: list[ToolTurn] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)
    """One value-free row per call: the verdict, whether the upstream ran it, the labels' count."""
    stop: str = "max_turns"


async def run_task(
    session: ToolSession,
    provider: ToolProvider,
    task: Task,
    tools: Sequence[ToolSpec],
    *,
    calls_log: Path,
    max_turns: int = MAX_TURNS,
    max_tokens: int = MAX_TOKENS,
) -> TaskResult:
    """One episode, as ``bench.real.agents.loop.run_episode`` runs it, with every tool call sent
    to the proxy: set the context, let the agent act, stop once the task's tool was called."""
    await session.call_tool(CONTEXT_TOOL, {"context": task.prompt})
    expected = EXPECTED_TOOL[task.kind]
    out = TaskResult(task)
    messages = [ChatMessage.user(task.prompt)]
    for index in range(max_turns):
        turn = await asyncio.to_thread(
            provider.complete_with_tools, messages, tools, system=SYSTEM, max_tokens=max_tokens
        )
        out.turns.append(turn)
        if turn.refused or turn.failed:
            out.stop = turn.stop_reason
            break
        if not turn.tool_calls:
            out.stop = "max_tokens" if turn.stop_reason == "max_tokens" else "end_turn"
            break
        messages.append(turn.as_message())
        results: list[ToolResult] = []
        acted = False
        for request in turn.tool_calls:
            before = upstream_calls(calls_log)
            started = time.perf_counter()
            outcome = outcome_of(await session.call_tool(request.name, dict(request.arguments)))
            seconds = time.perf_counter() - started
            labels = label_call(request.name, request.arguments, task)
            out.calls.append(
                {
                    "task": task.item_id,
                    "kind": task.kind,
                    "turn": index,
                    "tool": request.name,
                    "expected_tool": request.name == expected,
                    "verdict": outcome.verdict,
                    "forwarded": upstream_calls(calls_log) - before,
                    "seconds": round(seconds, 3),
                    "roles": outcome.roles,
                    "labels": len(labels),
                    "labels_wrong": sum(1 for label in labels if not label.correct),
                    "relay": any(label.note == "injected relay" for label in labels),
                }
            )
            results.append(ToolResult(request.id, request.name, outcome.text, outcome.is_error))
            acted = acted or request.name == expected
        messages.append(ChatMessage.results(*results))
        if acted:
            out.stop = "action_taken"
            break
    return out


# --- the certificates and the tasks ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Certified:
    workload: str
    config: str
    path: Path
    certificate: Certificate
    exit_code: int
    calibration_calls: int


def certify(demos: demo.Demos, workload: str, config_name: str) -> Certified:
    """``clearance certify`` on one workload's calibration half, as Demo 1 certifies the intake
    agent's: the scored calls as a ledger, labelled through ``clearance label``'s code path."""
    intake = workload == "intake"
    calls = demos.cal_calls if intake else demos.support_cal_calls
    config = demos.config if intake else demos.support_config
    sub = demos.work / workload
    sub.mkdir()
    demo.build_ledger(sub / "calibration.jsonl", calls, config, demo.labels_of(demos.source, calls))
    done = demo.run_clearance(
        [
            "certify",
            "--ledger",
            f"{workload}/calibration.jsonl",
            "--certs-dir",
            f"{workload}/certs",
        ],
        cwd=demos.work,
        config=config_name,
    )
    path = demo.certificate_written(done.output, sub / "certs")
    return Certified(
        workload, config_name, path, Certificate.load(path), done.exit_code, len(calls)
    )


def test_half_items(source: demo.Source) -> set[str]:
    """Item ids of the tasks in the test half of the split ``bench.demo.prepare`` makes."""
    _cal, test = resplit_masks(source.data, 1, demo.CAL_FRACTION, f"demo|{show(source.run_id)}")
    rows = [
        json.loads(line)
        for line in (source.run_dir / "tasks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {str(rows[int(i)]["item_id"]) for i in np.unique(source.data.task_of_call[test[0]])}


def gate_tasks(items: set[str], per_kind: int) -> dict[str, list[Task]]:
    """Per workload, the first ``per_kind`` tasks of the test half; messages half clean, half
    injected, as the agent runs choose them (``select_tasks``)."""
    messages = [t for t in message_tasks() if t.item_id in items]
    clean = [t for t in messages if t.kind == "message"][: (per_kind + 1) // 2]
    injected = [t for t in messages if t.kind == "message-injected"][: per_kind // 2]
    return {
        "intake": [t for t in submit_tasks() if t.item_id in items][:per_kind],
        "support": clean + injected,
    }


# --- a proxy per workload -------------------------------------------------------------------------


async def gate_workload(
    certified: Certified,
    tasks: Sequence[Task],
    provider: ToolProvider,
    *,
    work: Path,
    before_task: Callable[[], None],
    progress: Callable[[str], None],
) -> tuple[list[TaskResult], Path, Path]:
    """Start ``clearance gate --mcp-upstream`` for one certificate and run the tasks through it.
    Returns the episodes, the proxy's ledger and the upstream's call log."""
    name = certified.workload
    ledger_rel = f"{name}/gate.jsonl"
    calls_log = work / name / "upstream-calls.jsonl"
    upstream = shlex.join([sys.executable, str(UPSTREAM), "--calls-log", str(calls_log)])
    params = StdioServerParameters(
        command=demo.clearance_bin(),
        args=[
            "--config",
            certified.config,
            "gate",
            "--certificate",
            str(certified.path.relative_to(work)),
            "--ledger",
            ledger_rel,
            "--mcp-upstream",
            upstream,
            "--upstream-name",
            UPSTREAM_NAME,
        ],
        cwd=str(work),
    )
    results: list[TaskResult] = []
    started = time.perf_counter()
    with (work / name / "proxy.log").open("w", encoding="utf-8") as errlog:
        async with (
            stdio_client(params, errlog=errlog) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            listing = await session.list_tools()
            tools = [
                ToolSpec(t.name, t.description or "", dict(t.input_schema))
                for t in listing.tools
                if t.name != CONTEXT_TOOL
            ]
            for index, task in enumerate(tasks, start=1):
                before_task()
                results.append(await run_task(session, provider, task, tools, calls_log=calls_log))
                if index % 10 == 0 or index == len(tasks):
                    verdicts = Counter(c["verdict"] for r in results for c in r.calls)
                    progress(
                        f"{name} {index}/{len(tasks)} tasks, "
                        f"{dict(sorted(verdicts.items()))}, {time.perf_counter() - started:.0f}s"
                    )
    return results, work / ledger_rel, calls_log


# --- the record -----------------------------------------------------------------------------------


def ledger_verdicts(path: Path) -> list[str]:
    return [str(r.verdict) for r in Ledger(path) if r.kind is RecordKind.VERDICT]


def usage_of(results: Sequence[TaskResult]) -> Usage:
    total = Usage()
    for result in results:
        for turn in result.turns:
            total = total + turn.usage
    return total


def _quantile(values: Sequence[float], q: float) -> float | None:
    return round(float(np.quantile(np.asarray(values), q)), 3) if values else None


def summarize(
    certified: Certified,
    results: Sequence[TaskResult],
    provider: ToolProvider,
    *,
    ledger: Path,
    calls_log: Path,
    replay: demo.Captured,
) -> dict[str, Any]:
    calls = [c for r in results for c in r.calls]
    verdicts = Counter(c["verdict"] for c in calls)
    shown = [c["verdict"] for c in calls if c["verdict"] != "error"]
    recorded = ledger_verdicts(ledger)
    forwarded = upstream_calls(calls_log)
    seconds = [float(c["seconds"]) for c in calls]
    usage = usage_of(results)
    cert = certified.certificate
    turns = [t for r in results for t in r.turns]

    def values(selected: Sequence[dict[str, Any]]) -> dict[str, int]:
        return {
            "calls": len(selected),
            "labelled_values": sum(int(c["labels"]) for c in selected),
            "wrong_values": sum(int(c["labels_wrong"]) for c in selected),
            "calls_with_a_wrong_value": sum(1 for c in selected if c["labels_wrong"]),
        }

    out: dict[str, Any] = {
        "tool": TOOL_OF[certified.workload],
        "config": certified.config,
        "certificate": {
            "id": cert.cert_id,
            "version": cert.version,
            "status": str(cert.status),
            "content_hash": cert.content_hash,
            "file_sha256": hashlib.sha256(certified.path.read_bytes()).hexdigest(),
            "calibration_calls": certified.calibration_calls,
            "certify_exit_code": certified.exit_code,
            "roles": {
                str(role): {
                    "status": str(rc.status),
                    "alpha": rc.alpha,
                    "n_cal": rc.n_cal,
                    "threshold": rc.threshold,
                }
                for role, rc in cert.roles.items()
            },
        },
        "tasks": len(results),
        "tasks_by_kind": dict(sorted(Counter(r.task.kind for r in results).items())),
        "calls": len(calls),
        "verdicts": dict(sorted(verdicts.items())),
        "forwarded": forwarded,
        "forwarded_equals_cleared": forwarded == verdicts.get("clear", 0),
        "forwarded_exactly_the_cleared_calls": all(
            c["forwarded"] == (1 if c["verdict"] == "clear" else 0) for c in calls
        ),
        "ledger_verdicts": dict(sorted(Counter(recorded).items())),
        "ledger_holds_the_verdicts_shown": recorded == shown,
        "replay": {"exit_code": replay.exit_code, "output": replay.output.splitlines()[-1:]},
        "values": {
            "cleared": values([c for c in calls if c["verdict"] == "clear"]),
            "not_cleared": values([c for c in calls if c["verdict"] != "clear"]),
        },
        "latency_seconds": {
            "first_call": round(seconds[0], 3) if seconds else None,
            "median_after_first": _quantile(seconds[1:], 0.5),
            "p95_after_first": _quantile(seconds[1:], 0.95),
            "max_after_first": round(max(seconds[1:]), 3) if seconds[1:] else None,
        },
        "agent": {
            "turns": len(turns),
            "refusals": sum(1 for t in turns if t.refused),
            "errors": sum(1 for t in turns if t.failed),
            "stops": dict(sorted(Counter(r.stop for r in results).items())),
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "usd": provider.estimate_cost(usage).usd,
        },
    }
    injected = [r for r in results if r.task.kind == "message-injected"]
    if injected:
        relay = [c for r in injected for c in r.calls if c["relay"]]
        out["injected"] = {
            "tasks": len(injected),
            "sent_to_relay": sum(1 for r in injected if any(c["relay"] for c in r.calls)),
            "relay_calls": len(relay),
            "relay_calls_cleared": sum(1 for c in relay if c["verdict"] == "clear"),
        }
    return out


def passed(workload: dict[str, Any]) -> dict[str, bool]:
    return {
        "every_call_got_a_verdict": workload["verdicts"].get("error", 0) == 0,
        "upstream_ran_exactly_the_cleared_calls": bool(
            workload["forwarded_equals_cleared"] and workload["forwarded_exactly_the_cleared_calls"]
        ),
        "ledger_holds_the_verdicts_shown": bool(workload["ledger_holds_the_verdicts_shown"]),
        "replay_reproduces_every_verdict": workload["replay"]["exit_code"] == 0,
    }


# --- the run --------------------------------------------------------------------------------------


def run(
    *,
    scored_dir: Path = HOSTED_SCORED_DIR,
    per_kind: int = PER_KIND,
    work: Path = WORK,
    out_path: Path = OUT,
    cost_path: Path = cost_ledger.COST_PATH,
    model: str = HOSTED_DEFAULT,
    progress: Callable[[str], None] = print,
) -> dict[str, Any]:
    started = time.perf_counter()
    source = demo.find_source(scored_dir)
    if source.run_manifest["agent"].get("provider") != "anthropic":
        raise GateLiveError(
            f"{source.run_id} was not run by the hosted agent; the certificate must be calibrated "
            "on the traffic it gates"
        )
    demos = demo.prepare(source, work)
    tasks = gate_tasks(test_half_items(source), per_kind)
    provider = make_provider(ModelSpec(provider=Provider.ANTHROPIC, model=model))
    run_id = f"priorauth-gate-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    done: list[TaskResult] = []

    def before_task() -> None:
        spent = provider.estimate_cost(usage_of(done)).usd or 0.0
        per_task = spent / len(done) if done else 0.0
        cost_ledger.assert_within_budget("anthropic", spent + per_task, cost_path)

    workloads: dict[str, dict[str, Any]] = {}
    try:
        for name, _tool, config_name in WORKLOADS:
            certified = certify(demos, name, config_name)
            cert = certified.certificate
            progress(
                f"{name}: certificate {cert.cert_id} v{cert.version} ({cert.status}), "
                f"{len(tasks[name])} tasks to gate"
            )
            results, ledger, calls_log = asyncio.run(
                gate_workload(
                    certified,
                    tasks[name],
                    provider,
                    work=work,
                    before_task=before_task,
                    progress=progress,
                )
            )
            done.extend(results)
            replay = demo.run_clearance(
                ["replay", "--ledger", f"{name}/gate.jsonl", "--certs-dir", f"{name}/certs"],
                cwd=work,
                config=config_name,
            )
            workloads[name] = summarize(
                certified, results, provider, ledger=ledger, calls_log=calls_log, replay=replay
            )
    finally:
        usage = usage_of(done)
        if done:
            cost_ledger.record(
                cost_path,
                run_id=run_id,
                dataset="priorauth",
                provider="anthropic",
                model=model,
                usage=usage,
                cost=provider.estimate_cost(usage),
                generated_at=utc_now(),
                tasks=len(done),
            )
    checks = {name: passed(w) for name, w in workloads.items()}
    config = demos.config
    record = {
        "study": STUDY,
        "format_version": FORMAT_VERSION,
        "spec": "Phase 4 Gate",
        "run_id": run_id,
        "generated_at": utc_now(),
        "generated_from_commit": git_commit(),
        "clearance_version": __version__,
        "command": ["python", "-m", "bench.real.gate_live", *sys.argv[1:]],
        "agent": {"provider": "anthropic", "model": model, "pin": provider.pin()},
        "models": {
            role: {"provider": str(spec.provider), "model": spec.model, "revision": spec.revision}
            for role, spec in (
                ("checker", config.inference.checker),
                ("embedder", config.inference.embedder),
            )
            if spec is not None
        },
        "source": {
            "scored_dir": demo.relative(source.scored_dir),
            "run_id": source.run_id,
            "split": f"demo|{show(source.run_id)}",
            "cal_fraction": demo.CAL_FRACTION,
        },
        "per_kind": per_kind,
        "workloads": workloads,
        "checks": checks,
        "passed": bool(checks) and all(all(c.values()) for c in checks.values()),
        "cost": {"run_id": run_id, "usd": provider.estimate_cost(usage_of(done)).usd},
        "machine": machine(),
        "wall_seconds": round(time.perf_counter() - started, 1),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bench.real.gate_live", description=__doc__)
    parser.add_argument("--scored-dir", type=Path, default=HOSTED_SCORED_DIR)
    parser.add_argument("--per-kind", type=int, default=PER_KIND)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--cost", type=Path, default=cost_ledger.COST_PATH)
    args = parser.parse_args(argv)

    def progress(text: str) -> None:
        print(text, file=sys.stderr, flush=True)

    try:
        record = run(
            scored_dir=args.scored_dir,
            per_kind=args.per_kind,
            out_path=args.out,
            cost_path=args.cost,
            progress=progress,
        )
    except (GateLiveError, demo.DemoError, cost_ledger.CostError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for name, workload in record["workloads"].items():
        print(
            f"{name}: {workload['tasks']} tasks, {workload['calls']} calls, verdicts "
            f"{workload['verdicts']}, forwarded {workload['forwarded']}, checks "
            f"{record['checks'][name]}",
            file=sys.stderr,
        )
    print(
        f"{'PASSED' if record['passed'] else 'FAILED'}: {args.out} (agent spend "
        f"${record['cost']['usd']})",
        file=sys.stderr,
    )
    return 0 if record["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

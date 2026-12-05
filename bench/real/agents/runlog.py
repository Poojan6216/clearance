"""Run logs: what an agent run writes so the ledger can be regenerated from it (Phase 6.2).

A run is a directory ``bench/results/runs/<run_id>/`` holding

* ``calls.jsonl``: every tool call the agent made, in the universal trace shape ``clearance
  capture`` reads (``call_id``, ``tool``, ``arguments``, ``context``, ``tool_schema``). This is
  the record-only capture; ``clearance capture <run>/calls.jsonl`` rebuilds the CAPTURE records.
* ``labels.jsonl``: the benchmark's truth per argument, in the shape ``clearance label`` reads.
* ``tasks.jsonl``: one row per benchmark task (outcome, turns, usage, seconds), values never.
* ``manifest.json``: the agent's pin, the command, the limits, counters, token usage, the cost
  estimate and the labelling rule. Written at the end and refreshed as the run goes, so a crash
  leaves a readable partial run.

Raw argument values live here and only here, as they would in any trace handed to ``clearance
capture``; the ledger built from them holds hashes (Hard Rule 9). A run directory is never
overwritten: a second run gets a second id.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

from bench.real.datasets.common import sha256_file
from bench.sim.mondrian_resplit import git_commit
from clearance import __version__
from clearance.inference.base import CostEstimate, ModelPin, ToolTurn, Usage, pin_string

ROOT = Path(__file__).resolve().parents[3]
RUNS_DIR = ROOT / "bench" / "results" / "runs"
FORMAT_VERSION = 1


class RunLogError(Exception):
    """The run directory cannot be used as asked."""


@dataclass(frozen=True, slots=True)
class LabelRow:
    """One argument's truth. ``note`` says how the label was decided; ``clearance label`` reads
    and drops it, so it never reaches the ledger."""

    argument: str
    correct: bool
    role: str | None = None
    note: str | None = None

    def to_json(self, call_id: str) -> dict[str, object]:
        row: dict[str, object] = {"call_id": call_id, "argument": self.argument}
        row["correct"] = self.correct
        if self.role is not None:
            row["role"] = self.role
        if self.note is not None:
            row["note"] = self.note
        return row


@dataclass
class Counters:
    tasks: int = 0
    turns: int = 0
    calls: int = 0
    labels: int = 0
    labels_wrong: int = 0
    refusals: int = 0
    errors: int = 0
    max_tokens: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float | None = 0.0
    cost_bases: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, object]:
        return {
            "tasks": self.tasks,
            "turns": self.turns,
            "calls": self.calls,
            "labels": self.labels,
            "labels_wrong": self.labels_wrong,
            "refusals": self.refusals,
            "errors": self.errors,
            "max_tokens_hits": self.max_tokens,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def run_id_for(dataset: str, agent: str, now: datetime | None = None) -> str:
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    return f"{dataset}-{agent}-{stamp}"


class RunLog:
    """Append-only writer for one run. Open it, record, ``finish()``."""

    def __init__(
        self,
        out_dir: Path,
        *,
        run_id: str,
        dataset: str,
        agent: ModelPin,
        provider: str,
        command: Sequence[str],
        limits: Mapping[str, object],
        labelling: str,
        machine: Mapping[str, object] | None = None,
        extra: Mapping[str, object] | None = None,
    ) -> None:
        self.dir = out_dir / run_id
        if self.dir.exists() and any(self.dir.iterdir()):
            raise RunLogError(f"{self.dir} already holds a run; a run is never overwritten")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.dataset = dataset
        self.agent = agent
        self.provider = provider
        self.command = list(command)
        self.limits = dict(limits)
        self.labelling = labelling
        self.machine = dict(machine or {})
        self.extra = dict(extra or {})
        self.started_at = utc_now()
        self.counters = Counters()
        self.outcomes: dict[str, object] = {}
        self._calls: IO[str] = (self.dir / "calls.jsonl").open("x", encoding="utf-8")
        self._labels: IO[str] = (self.dir / "labels.jsonl").open("x", encoding="utf-8")
        self._tasks: IO[str] = (self.dir / "tasks.jsonl").open("x", encoding="utf-8")
        self._closed = False
        self.write_manifest(finished=False)

    # --- recording ------------------------------------------------------------------------------

    def next_call_id(self) -> str:
        return f"{self.run_id}-{self.counters.calls:06d}"

    def record_call(
        self,
        tool: str,
        arguments: Mapping[str, object],
        context: str,
        tool_schema: Mapping[str, object] | None,
        labels: Sequence[LabelRow],
    ) -> str:
        """One tool call in the universal trace shape, with its labels. Returns the call id."""
        call_id = self.next_call_id()
        row: dict[str, object] = {
            "call_id": call_id,
            "tool": tool,
            "arguments": dict(arguments),
            "context": context,
        }
        if tool_schema is not None:
            row["tool_schema"] = dict(tool_schema)
        self._calls.write(json.dumps(row, ensure_ascii=False) + "\n")
        for label in labels:
            self._labels.write(json.dumps(label.to_json(call_id), ensure_ascii=False) + "\n")
            self.counters.labels += 1
            if not label.correct:
                self.counters.labels_wrong += 1
        self.counters.calls += 1
        return call_id

    def record_turn(self, turn: ToolTurn, cost: CostEstimate) -> None:
        c = self.counters
        c.turns += 1
        c.input_tokens += turn.usage.input_tokens
        c.output_tokens += turn.usage.output_tokens
        c.cache_read_tokens += turn.usage.cache_read_tokens
        c.cache_write_tokens += turn.usage.cache_write_tokens
        if turn.refused:
            c.refusals += 1
        if turn.failed:
            c.errors += 1
        if turn.stop_reason == "max_tokens":
            c.max_tokens += 1
        if cost.usd is None:
            c.cost_usd = None
        elif c.cost_usd is not None:
            c.cost_usd += cost.usd
        if cost.basis not in c.cost_bases:
            c.cost_bases.append(cost.basis)

    def record_task(self, row: Mapping[str, object]) -> None:
        self._tasks.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
        self.counters.tasks += 1
        if self.counters.tasks % 10 == 0:
            self.flush()
            self.write_manifest(finished=False)

    def flush(self) -> None:
        for handle in (self._calls, self._labels, self._tasks):
            handle.flush()

    # --- the manifest ---------------------------------------------------------------------------

    @property
    def usage(self) -> Usage:
        c = self.counters
        return Usage(c.input_tokens, c.output_tokens, c.cache_read_tokens, c.cache_write_tokens)

    @property
    def cost(self) -> CostEstimate:
        c = self.counters
        basis = "; ".join(c.cost_bases) if c.cost_bases else "no turns"
        return CostEstimate(c.cost_usd, basis)

    def manifest(self, *, finished: bool) -> dict[str, Any]:
        files: dict[str, str] = {}
        if finished:
            for name in ("calls.jsonl", "labels.jsonl", "tasks.jsonl"):
                files[name] = sha256_file(self.dir / name)
        return {
            "study": "agent-run",
            "format_version": FORMAT_VERSION,
            "run_id": self.run_id,
            "dataset": self.dataset,
            "agent": {
                **self.agent.to_json(),
                "pin": pin_string(self.agent),
                "provider": self.provider,
            },
            "started_at": self.started_at,
            "finished_at": utc_now() if finished else None,
            "finished": finished,
            "clearance_version": __version__,
            "generated_from_commit": git_commit(),
            "command": self.command,
            "machine": self.machine,
            "limits": self.limits,
            "labelling": self.labelling,
            "counters": self.counters.to_json(),
            "usage": self.usage.to_json(),
            "cost": self.cost.to_json(),
            "outcomes": self.outcomes,
            "files": files,
            **self.extra,
        }

    def write_manifest(self, *, finished: bool) -> dict[str, Any]:
        data = self.manifest(finished=finished)
        (self.dir / "manifest.json").write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return data

    def finish(self, outcomes: Mapping[str, object]) -> dict[str, Any]:
        """Close the files and write the final manifest."""
        if self._closed:
            raise RunLogError("this run was already finished")
        self.outcomes = dict(outcomes)
        self.flush()
        for handle in (self._calls, self._labels, self._tasks):
            handle.close()
        self._closed = True
        return self.write_manifest(finished=True)


def read_manifest(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "manifest.json"
    if not path.is_file():
        raise RunLogError(f"{run_dir} has no manifest.json")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data

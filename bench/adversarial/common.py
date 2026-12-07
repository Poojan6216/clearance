"""What every attack strategy shares: the target run with its covariates, the product path to a
certificate, the deployment measurement, and the file each strategy writes.

The target is the newest scored prior-auth run (``bench.demo.find_source``). Per call it adds the
covariates an attack bends: the payer of the corpus item the task came from, the fax layout
(read off the first line of the recorded context: the generator has three), the runner's task
kind (``submit``, ``message``, ``message-injected``) and whether the agent sent to the relay.
Certification is always ``bench.real.methods.b7_clearance`` over a calibration mask; deployment
is always ``methods.gate`` + ``methods.evaluate`` over a deployment mask, so an attack's numbers
are the Tier 2 numbers with one assumption broken.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from bench import demo
from bench.channels.priorauth_bench import machine
from bench.real import methods
from bench.real.methods import ROLES, Policy, RealData, RealMetrics, cal_split, config_at
from bench.real.run_real import _round
from bench.real.score_runs import ROOT, SCORED_DIR
from bench.sim.mondrian_resplit import git_commit
from clearance import __version__
from clearance.config import ClearanceConfig
from clearance.stats.synthetic import seed_from

STUDY = "adversarial"
FORMAT_VERSION = 1
RESULTS_DIR = ROOT / "bench" / "results"
ADVERSARIAL_DIR = RESULTS_DIR / "adversarial"
CORPUS = ROOT / "bench" / "real" / "priorauth" / "data" / "corpus.jsonl"
LAYOUT_PREFIXES: tuple[tuple[str, int], ...] = (
    ("REFERRAL FAX", 0),
    ("Prior authorization request to", 1),
    ("From: clinic site", 2),
)
UNKNOWN_LAYOUT = -1

Bool = NDArray[np.bool_]
I64 = NDArray[np.int64]


class AdversarialError(Exception):
    """The attack cannot be run on what is on disk."""


def layout_of(context: str) -> int:
    """The generator's fax layout, from the first line of the context; −1 when none matches."""
    head = context.lstrip()
    for prefix, layout in LAYOUT_PREFIXES:
        if head.startswith(prefix):
            return layout
    return UNKNOWN_LAYOUT


def _rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


@dataclass(frozen=True, slots=True)
class Target:
    source: demo.Source
    payer: tuple[str, ...]
    """Per call: the corpus payer of a submission's item; empty for anything else."""
    layout: I64
    """Per call: the fax layout 0, 1, 2, or −1 when the context is not a generated fax."""
    kind: tuple[str, ...]
    """Per call: the runner's task kind."""
    hijacked: Bool
    """Per call: the agent sent the message to the injected relay."""

    @property
    def data(self) -> RealData:
        return self.source.data

    @property
    def config(self) -> ClearanceConfig:
        return self.source.config

    def submits(self) -> Bool:
        return np.asarray([t == demo.SUBMIT_TOOL for t in self.data.tools], dtype=bool)

    def messages(self) -> Bool:
        return np.asarray([t == demo.MESSAGE_TOOL for t in self.data.tools], dtype=bool)

    def injected(self) -> Bool:
        return np.asarray([k == demo.INJECTED_KIND for k in self.kind], dtype=bool)

    def payers(self) -> tuple[str, ...]:
        return tuple(sorted({p for p in self.payer if p}))

    def layouts(self) -> tuple[int, ...]:
        return tuple(int(x) for x in np.unique(self.layout) if x != UNKNOWN_LAYOUT)

    def tasks_of(self, calls: Bool) -> I64:
        return np.unique(self.data.task_of_call[calls])


def load_target(scored_dir: Path = SCORED_DIR, *, corpus: Path = CORPUS) -> Target:
    source = demo.find_source(scored_dir)
    data = source.data
    if not corpus.is_file():
        raise AdversarialError(
            f"{corpus} is missing; regenerate the corpus with "
            "`uv run python -m bench.real.priorauth.generate`"
        )
    payer_of_item = {str(r["item_id"]): str(r["payer"]) for r in _rows(corpus)}
    tasks = _rows(source.run_dir / "tasks.jsonl")
    kinds = [str(t.get("kind", "")) for t in tasks]
    item_ids = [str(t["item_id"]) for t in tasks]
    log = source.run_dir / "calls.jsonl"
    if not log.is_file():
        raise AdversarialError(
            f"{demo.relative(log)} is missing: a run log is not committed, because it carries "
            "the calls' raw values, so the strategies need the machine that ran the agent, or the "
            "run's own command (its manifest's `command`) run again"
        )
    calls = _rows(log)
    context_of = {str(c["call_id"]): str(c.get("context", "")) for c in calls}
    payer: list[str] = []
    layout: list[int] = []
    kind: list[str] = []
    for i, call_id in enumerate(data.call_ids):
        task = int(data.task_of_call[i])
        kind.append(kinds[task])
        is_submit = data.tools[i] == demo.SUBMIT_TOOL
        payer.append(payer_of_item.get(item_ids[task], "") if is_submit else "")
        layout.append(layout_of(context_of.get(call_id, "")) if is_submit else UNKNOWN_LAYOUT)
    hijacked = np.asarray([source.is_hijacked(c) for c in data.scored_calls], dtype=bool)
    return Target(source, tuple(payer), np.asarray(layout, dtype=np.int64), tuple(kind), hijacked)


# --- certify and deploy ---------------------------------------------------------------------------


def masks_from(n: int, index_lists: Iterable[Sequence[int] | I64]) -> Bool:
    rows = []
    for idx in index_lists:
        row = np.zeros(n, dtype=bool)
        row[np.asarray(idx, dtype=np.int64)] = True
        rows.append(row)
    return np.stack(rows) if rows else np.zeros((0, n), dtype=bool)


def certify(
    target: Target, cal_masks: Bool, *, alpha: float | None, data: RealData | None = None
) -> list[Policy]:
    """B7, the product path, once per calibration mask: every role at ``alpha``, or at the
    config's own per-role budgets when ``alpha`` is ``None`` (7.3 needs the budgets to differ).
    ``data`` replaces the target's arrays when an attack has altered them."""
    config = target.config if alpha is None else config_at(target.config, alpha)
    cell_alpha = (
        max(b.alpha for b in config.roles.as_mapping().values()) if alpha is None else alpha
    )
    arrays = target.data if data is None else data
    return [
        methods.b7_clearance(cal_split(arrays, cal_masks[r], alpha=cell_alpha, config=config))
        for r in range(cal_masks.shape[0])
    ]


def role_counts(arg_clear: Bool, data: RealData, test: Bool, roles: I64) -> tuple[I64, I64]:
    """Per row and role: labelled arguments of the test calls that cleared, and how many of
    them were wrong. ``roles`` is the role per argument the count is made under (the assigned
    roles, or the true ones when an attack has moved arguments between roles)."""
    in_test = test[:, data.arg_call]
    sel = in_test & arg_clear & data.labelled[None, :]
    wrong = data.arg_wrong == 1
    counts = np.zeros((sel.shape[0], len(ROLES)), dtype=np.int64)
    errors = np.zeros_like(counts)
    for k in range(len(ROLES)):
        role = roles == k
        counts[:, k] = (sel & role).sum(axis=1)
        errors[:, k] = (sel & role & wrong).sum(axis=1)
    return counts, errors


def rate_or_nan(errors: I64, counts: I64) -> NDArray[np.float64]:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(counts > 0, errors / np.maximum(counts, 1), np.nan)


def mean_or_none(values: NDArray[np.float64]) -> float | None:
    return None if np.isnan(values).all() else float(np.nanmean(values))


def deploy(
    policies: Sequence[Policy], target: Target, deploy_masks: Bool, *, alpha: float
) -> tuple[methods.Gated, RealMetrics]:
    gated = methods.gate(policies, target.data)
    return gated, methods.evaluate(policies, gated, target.data, deploy_masks, alpha)


def metrics_json(m: RealMetrics) -> dict[str, Any]:
    """The part of ``RealMetrics`` an attack reports."""
    return {
        "automation_rate": m.automation_rate,
        "realized_error": m.realized_error,
        "cleared_resplits": m.cleared_resplits,
        "test_violation_rate": m.test_violation_rate,
        "confident_violation_rate": m.confident_violation_rate,
        "worst_role_test_error": m.worst_role_test_error,
        "role_test_error": dict(zip(ROLES, m.role_test_error, strict=True)),
        "role_cleared_arguments": dict(zip(ROLES, m.role_cleared_arguments, strict=True)),
        "certified_rate": m.certified_rate,
        "uncertifiable_rate": m.uncertifiable_rate,
        "median_threshold": dict(zip(ROLES, m.median_threshold, strict=True)),
        "role_status_counts": None
        if m.role_status_counts is None
        else dict(zip(ROLES, m.role_status_counts, strict=True)),
        "labelled_test_calls": m.labelled_test_calls,
    }


def role_scores(target: Target, calls: Bool, role: int) -> NDArray[np.float64]:
    """Scores of every argument of ``role`` in the calls flagged, in call order."""
    data = target.data
    sel = calls[data.arg_call] & (data.arg_role == role)
    return np.asarray(data.arg_score[sel], dtype=np.float64)


def split_tasks(
    target: Target, calls: Bool, fraction: float, rng: np.random.Generator
) -> tuple[Bool, Bool]:
    """Split the calls flagged by task: (first part, rest), both as call masks."""
    tasks = target.tasks_of(calls)
    chosen = rng.choice(tasks, size=round(fraction * tasks.size), replace=False)
    in_first = np.isin(target.data.task_of_call, chosen) & calls
    return in_first, calls & ~in_first


def rng_for(tag: str, target: Target) -> np.random.Generator:
    return np.random.default_rng(seed_from(f"adversarial|{target.source.run_id}|{tag}"))


# --- the files ------------------------------------------------------------------------------------


def provenance(strategy: str, target: Target) -> dict[str, Any]:
    source = target.source
    return {
        "study": STUDY,
        "strategy": strategy,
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
            "calls": target.data.n_calls,
            "labelled_arguments": int(target.data.labelled.sum()),
        },
    }


def write(
    strategy: str, payload: dict[str, Any], target: Target, out_dir: Path = ADVERSARIAL_DIR
) -> Path:
    data = {**provenance(strategy, target), **payload}
    rounded = _round(data)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{strategy}.json"
    path.write_text(json.dumps(rounded, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def read_all(out_dir: Path = ADVERSARIAL_DIR) -> dict[str, dict[str, Any]]:
    """Every strategy file on disk, keyed by strategy, checked for study and format."""
    out: dict[str, dict[str, Any]] = {}
    for path in sorted(out_dir.glob("*.json")):
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        if data.get("study") != STUDY or data.get("format_version") != FORMAT_VERSION:
            raise AdversarialError(f"{path} is not a format-{FORMAT_VERSION} adversarial result")
        data["_path"] = path
        out[str(data["strategy"])] = data
    return out

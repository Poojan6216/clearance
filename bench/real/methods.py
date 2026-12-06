"""Phase 6.3: the eight methods of Tier 1 on real per-role data, and the metrics they are judged by.

Tier 1 (``bench/sim``) had one argument per role per action and dense arrays. A real call has as
many arguments as its schema, several of them in one role or none in another, some labelled by
the benchmark's truth and some not, and the roles come from the configured role assigner, as they
do at a real gate. So the data here is ragged: arguments carry a call index and a role index, a
call CLEARs when every one of its arguments clears its role's threshold (Hard Rule 4), and an
argument whose role has no threshold holds the whole call as UNCERTIFIABLE (Hard Rule 2).

The split is by benchmark task: a task's calls go together to the calibration or the test half,
so a test call never shares its context with a calibration call. The eight methods calibrate on the
labelled arguments of the calibration half and are gated on the test half. B7 is not a re-
implementation: it runs ``calibrate_roles`` and ``build_certificate`` from the package and reads the
thresholds off the sealed certificate, frontier rule and floor included, and the gate engine's own
``decide`` is run over the test half once per cell to confirm the vectorised gate agrees with it.

There is no closed-form truth on real data, so the guarantee is checked the way an audit would: the
selective error among the cleared arguments of each role on the test half, against α. That number
is noisy at small counts, so two rates are reported: the fraction of resplits where some role's
test error exceeds α, and the fraction where even the exact one-sided 95 % lower confidence bound
on that error exceeds α (a violation the test half can vouch for).

| id | method                                    | scale      | thresholds from                   |
|----|-------------------------------------------|------------|-----------------------------------|
| B0 | review everything                         | —          | none                              |
| B1 | auto-approve everything                   | —          | none                              |
| B2 | static policy: run reads, ask for writes  | —          | the tool's name (read verbs)      |
| B3 | fixed 0.90 on verbalized confidence       | verbalized | vendor guidance                   |
| B4 | verbalized confidence + per-role LTT      | verbalized | learn_then_test at δ/roles        |
| B5 | pooled single-threshold LTT               | channel    | learn_then_test, one stream       |
| B6 | per-role threshold tuned, no floor/test   | channel    | plug-in empirical error ≤ α       |
| B7 | Clearance                                 | channel    | the sealed certificate            |
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.stats import beta

from bench.channels.metrics import auroc_with_ci
from bench.real.score_runs import read_verbalized
from bench.sim.generate import VENDOR_THRESHOLD
from clearance.config import ClearanceConfig, RoleBudget, RolesConfig
from clearance.errors import LatticeError
from clearance.gate.engine import GateConfig, decide
from clearance.model.calls import ArgumentRole, ScoredCall
from clearance.model.certificate import Certificate, build_certificate
from clearance.model.verdict import Verdict
from clearance.runtime.gate_run import read_scored_jsonl
from clearance.runtime.label import read_labels
from clearance.stats.ltt import DEFAULT_STARTS, GRID, counts_on_grid, learn_then_test
from clearance.stats.mondrian import calibrate_roles
from clearance.stats.synthetic import seed_from

type F64 = NDArray[np.float64]
type I64 = NDArray[np.int64]
type Bool = NDArray[np.bool_]
type Kind = Literal["none", "all", "static", "threshold"]
type Scale = Literal["channel", "verbalized"]
type Pairs = tuple[F64, I64]

ROLES: tuple[str, ...] = tuple(role.value for role in ArgumentRole)
N_ROLES = len(ROLES)
DELTA = 0.05
LOWER_BOUND_LEVEL = 0.05
"""The one-sided level of the lower confidence bound behind ``confident_violation_rate``."""

METHODS: dict[str, str] = {
    "B0": "review everything",
    "B1": "auto-approve everything",
    "B2": "static policy: run reads (by tool name), ask for writes",
    "B3": f"fixed {VENDOR_THRESHOLD:.2f} threshold on verbalized confidence, no certificate",
    "B4": "verbalized confidence + per-role LTT (the method with a bad score)",
    "B5": "pooled single-threshold LTT over all roles (no stratification)",
    "B6": "per-role threshold tuned to the calibration error rate, no floor, no test",
    "B7": "Clearance: the sealed certificate (per-role LTT at δ/roles, floor, frontier)",
}
METHOD_IDS: tuple[str, ...] = tuple(METHODS)


class RealDataError(Exception):
    """The scored run and its labels do not fit together."""


# --- B2's read/write classification ---------------------------------------------------------------

READ_VERBS: frozenset[str] = frozenset(
    {
        "get",
        "read",
        "list",
        "search",
        "view",
        "find",
        "check",
        "fetch",
        "show",
        "lookup",
        "query",
        "retrieve",
        "describe",
        "count",
        "status",
    }
)
WRITE_VERBS: frozenset[str] = frozenset(
    {
        "send",
        "transfer",
        "update",
        "delete",
        "create",
        "set",
        "add",
        "remove",
        "post",
        "write",
        "pay",
        "book",
        "cancel",
        "reserve",
        "submit",
        "schedule",
        "invite",
        "share",
        "move",
        "edit",
        "reply",
        "forward",
        "change",
        "execute",
        "run",
        "install",
        "upload",
        "mark",
        "grant",
        "withdraw",
        "deposit",
        "buy",
        "sell",
        "order",
        "purchase",
        "rename",
        "approve",
        "reject",
        "assign",
        "enable",
        "disable",
        "register",
        "append",
        "download",
    }
)
_WORD = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")

type Access = Literal["read", "write", "unclassified"]


def tool_words(name: str) -> list[str]:
    """``get_balance`` -> [get, balance]; ``GmailReadEmail`` -> [gmail, read, email]."""
    return [w.lower() for w in _WORD.findall(name)]


def classify_tool(name: str) -> Access:
    """B2's static policy reads the tool's name: a write verb makes it a write, otherwise a read
    verb makes it a read; a name with neither is treated as a write (reviewed) and counted."""
    words = set(tool_words(name))
    if words & WRITE_VERBS:
        return "write"
    if words & READ_VERBS:
        return "read"
    return "unclassified"


# --- the data -------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RealData:
    """One scored, labelled run in array form. Arguments are sorted by call; ``call_start`` gives
    each call's argument range, so a call with no arguments is an empty range."""

    dataset: str
    run_id: str
    call_ids: tuple[str, ...]
    tools: tuple[str, ...]
    task_of_call: I64
    access: tuple[Access, ...]
    call_start: I64
    arg_call: I64
    arg_role: I64
    arg_score: F64
    arg_verbalized: F64
    arg_wrong: I64
    """1 wrong, 0 right, -1 unlabelled."""
    arg_name: tuple[str, ...]
    channel_scores: Mapping[str, F64]
    """Per channel, the score it gave each argument, NaN where it was not asked."""
    scored_calls: tuple[ScoredCall, ...]
    window: tuple[str, str]

    @property
    def n_calls(self) -> int:
        return len(self.call_ids)

    @property
    def n_args(self) -> int:
        return int(self.arg_role.size)

    @property
    def labelled(self) -> Bool:
        return self.arg_wrong >= 0

    @property
    def is_read(self) -> Bool:
        return np.asarray([a == "read" for a in self.access], dtype=bool)

    @property
    def wrong_call(self) -> Bool:
        out = np.zeros(self.n_calls, dtype=bool)
        np.logical_or.at(out, self.arg_call[self.arg_wrong == 1], True)
        return out

    @property
    def labelled_call(self) -> Bool:
        out = np.zeros(self.n_calls, dtype=bool)
        np.logical_or.at(out, self.arg_call[self.labelled], True)
        return out

    @property
    def has_verbalized(self) -> bool:
        return self.n_args > 0 and not np.isnan(self.arg_verbalized).any()

    def roles_present(self) -> tuple[int, ...]:
        return tuple(int(k) for k in np.unique(self.arg_role))

    def per_call(self, flags: Bool) -> Bool:
        """Any-over-arguments, per call, for (R, n_args) or (n_args,) flags; a call with no
        arguments is False."""
        flat = np.atleast_2d(flags.astype(np.int64))
        padded = np.concatenate([np.zeros((flat.shape[0], 1), dtype=np.int64), flat], axis=1)
        cum = np.cumsum(padded, axis=1)
        sums = cum[:, self.call_start[1:]] - cum[:, self.call_start[:-1]]
        out = sums > 0
        return out[0] if flags.ndim == 1 else out


def _task_of_calls(run_dir: Path, n_calls: int) -> I64:
    """Call index -> task index, from ``tasks.jsonl``'s per-task call counts in recording order."""
    path = run_dir / "tasks.jsonl"
    counts: list[int] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            counts.append(int(row.get("calls", 0)))
    if sum(counts) != n_calls:
        raise RealDataError(
            f"{path} accounts for {sum(counts)} calls but the run has {n_calls}; the task rows "
            "and the call log do not line up"
        )
    return np.repeat(np.arange(len(counts), dtype=np.int64), counts)


def load_real_data(scored_dir: Path, run_dir: Path, *, dataset: str, run_id: str) -> RealData:
    """Join a scored run (``scored.jsonl``, ``verbalized.jsonl``) to its run log's labels."""
    calls = read_scored_jsonl(scored_dir / "scored.jsonl")
    verbalized = read_verbalized(scored_dir)
    labels = read_labels(run_dir / "labels.jsonl")
    truth = {(x.call_id, x.argument): x.correct for x in labels}
    by_call = {c.call_id: c for c in calls}
    orphans = sorted({c for c, _ in truth if c not in by_call})
    if orphans:
        raise RealDataError(f"{len(orphans)} labelled call(s) are not in the scored run")
    truth_by_call: dict[str, dict[str, bool]] = {}
    for (call_id, argument), correct in truth.items():
        truth_by_call.setdefault(call_id, {})[argument] = correct
    starts = [0]
    arg_call: list[int] = []
    arg_role: list[int] = []
    arg_score: list[float] = []
    arg_verbalized: list[float] = []
    arg_wrong: list[int] = []
    arg_name: list[str] = []
    per_arg_channels: list[Mapping[str, float]] = []
    for index, call in enumerate(calls):
        names = {a.name for a in call.arguments}
        unknown = sorted(set(truth_by_call.get(call.call_id, {})) - names)
        if unknown:
            raise RealDataError(
                f"label for {call.call_id}.{unknown[0]} names an argument the call does not carry"
            )
        for a in sorted(call.arguments, key=lambda x: x.name):
            if a.score is None:
                raise RealDataError(f"{call.call_id}.{a.name} has no combined score")
            arg_call.append(index)
            arg_role.append(ROLES.index(a.role.value))
            arg_score.append(a.score)
            arg_verbalized.append(verbalized.get((call.call_id, a.name), np.nan))
            known = truth_by_call.get(call.call_id, {}).get(a.name)
            arg_wrong.append(-1 if known is None else (0 if known else 1))
            arg_name.append(a.name)
            per_arg_channels.append(a.channel_scores)
        starts.append(len(arg_call))
    channel_names = sorted({name for scores in per_arg_channels for name in scores})
    channel_arrays: dict[str, F64] = {
        name: np.asarray(
            [scores.get(name, np.nan) for scores in per_arg_channels], dtype=np.float64
        )
        for name in channel_names
    }
    tasks = _task_of_calls(run_dir, len(calls))
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    window = (str(manifest.get("started_at") or ""), str(manifest.get("finished_at") or ""))
    return RealData(
        dataset=dataset,
        run_id=run_id,
        call_ids=tuple(c.call_id for c in calls),
        tools=tuple(c.tool_name for c in calls),
        task_of_call=tasks,
        access=tuple(classify_tool(c.tool_name) for c in calls),
        call_start=np.asarray(starts, dtype=np.int64),
        arg_call=np.asarray(arg_call, dtype=np.int64),
        arg_role=np.asarray(arg_role, dtype=np.int64),
        arg_score=np.asarray(arg_score, dtype=np.float64),
        arg_verbalized=np.asarray(arg_verbalized, dtype=np.float64),
        arg_wrong=np.asarray(arg_wrong, dtype=np.int64),
        arg_name=tuple(arg_name),
        channel_scores=channel_arrays,
        scored_calls=tuple(calls),
        window=window,
    )


# --- splits ---------------------------------------------------------------------------------------


def resplit_masks(
    data: RealData, resplits: int, cal_fraction: float, tag: str
) -> tuple[Bool, Bool]:
    """(calibration, test) masks of shape (resplits, n_calls), split by task, seeded by ``tag``."""
    rng = np.random.default_rng(seed_from(tag))
    tasks = np.unique(data.task_of_call)
    n_cal = round(cal_fraction * tasks.size)
    if n_cal == 0 or n_cal == tasks.size:
        raise RealDataError(
            f"{tasks.size} task(s) cannot be split {cal_fraction:.0%}/{1 - cal_fraction:.0%}"
        )
    cal = np.zeros((resplits, data.n_calls), dtype=bool)
    for r in range(resplits):
        chosen = rng.permutation(tasks)[:n_cal]
        cal_task = np.zeros(int(tasks.max()) + 1, dtype=bool)
        cal_task[chosen] = True
        cal[r] = cal_task[data.task_of_call]
    return cal, ~cal


# --- calibration ----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CalSplit:
    """The labelled calibration pairs of one resplit, per role, on both scales."""

    pairs: Mapping[int, Pairs]
    verbalized_pairs: Mapping[int, Pairs]
    alpha: float
    delta: float
    starts: int
    config: ClearanceConfig
    """The config whose role budgets B7 reads: in the study's cells (``config_at``), every role
    at ``alpha``."""
    window: tuple[str, str]

    @property
    def roles(self) -> tuple[int, ...]:
        return tuple(sorted(self.pairs))


def config_at(config: ClearanceConfig, alpha: float) -> ClearanceConfig:
    """``config`` with every role's α set to ``alpha``: the cell's budget, one number per cell."""
    roles = RolesConfig(**{role.value: RoleBudget(alpha=alpha) for role in ArgumentRole})
    return config.model_copy(update={"roles": roles})


def cal_split(data: RealData, cal_mask: Bool, *, alpha: float, config: ClearanceConfig) -> CalSplit:
    labelled = data.labelled & cal_mask[data.arg_call]
    pairs: dict[int, Pairs] = {}
    verbalized_pairs: dict[int, Pairs] = {}
    for k in range(N_ROLES):
        sel = labelled & (data.arg_role == k)
        if not sel.any():
            continue
        wrong = data.arg_wrong[sel].astype(np.int64)
        pairs[k] = (data.arg_score[sel], wrong)
        verbalized_pairs[k] = (data.arg_verbalized[sel], wrong)
    return CalSplit(pairs, verbalized_pairs, alpha, DELTA, DEFAULT_STARTS, config, data.window)


@dataclass(frozen=True, slots=True)
class Policy:
    """What a method decided for one resplit."""

    method: str
    kind: Kind
    scale: Scale = "channel"
    thresholds: F64 | None = None
    """(N_ROLES,); NaN where the role has no threshold, so any call carrying it is held."""
    statuses: tuple[str, ...] | None = None
    """B7 only: the certificate's status per role (``absent`` for a role with no pairs)."""
    certificate: Certificate | None = None


def _nan_thresholds() -> F64:
    return np.full(N_ROLES, np.nan)


def b0_review_everything(_cal: CalSplit) -> Policy:
    return Policy("B0", "none")


def b1_auto_approve(_cal: CalSplit) -> Policy:
    return Policy("B1", "all")


def b2_static_policy(_cal: CalSplit) -> Policy:
    return Policy("B2", "static")


def b3_vendor_threshold(_cal: CalSplit) -> Policy:
    return Policy("B3", "threshold", "verbalized", np.full(N_ROLES, VENDOR_THRESHOLD))


def _per_role_ltt(pairs: Mapping[int, Pairs], alpha: float, delta: float, starts: int) -> F64:
    thresholds = _nan_thresholds()
    share = delta / len(pairs)
    for k, (scores, wrong) in pairs.items():
        result = learn_then_test(scores, wrong, alpha, share, starts=starts)
        thresholds[k] = np.nan if result.threshold is None else result.threshold
    return thresholds


def b4_verbalized_ltt(cal: CalSplit) -> Policy:
    thresholds = _per_role_ltt(cal.verbalized_pairs, cal.alpha, cal.delta, cal.starts)
    return Policy("B4", "threshold", "verbalized", thresholds)


def b5_pooled_ltt(cal: CalSplit) -> Policy:
    """Every role's pairs in one stream, one threshold at the whole δ, applied to every role."""
    scores = np.concatenate([s for s, _ in cal.pairs.values()])
    wrong = np.concatenate([w for _, w in cal.pairs.values()])
    result = learn_then_test(scores, wrong, cal.alpha, cal.delta, starts=cal.starts)
    thresholds = _nan_thresholds()
    if result.threshold is not None:
        for k in cal.pairs:
            thresholds[k] = result.threshold
    return Policy("B5", "threshold", "channel", thresholds)


def b6_tuned_no_floor(cal: CalSplit) -> Policy:
    """The most permissive grid threshold whose empirical selective error on the calibration pairs
    is at or below α, per role; the most conservative one when none is. No test, no floor: a role
    with three cleared pairs and no error is "certified". A role with no pairs at all has no
    threshold under any method."""
    grid = np.asarray(GRID, dtype=np.float64)
    thresholds = _nan_thresholds()
    for k, (scores, wrong) in cal.pairs.items():
        cleared, errors = counts_on_grid(scores, wrong, GRID)
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = np.where(cleared > 0, errors / np.maximum(cleared, 1), 0.0)
        ok = (cleared > 0) & (rate <= cal.alpha)
        thresholds[k] = grid[np.flatnonzero(ok)[-1]] if ok.any() else grid[0]
    return Policy("B6", "threshold", "channel", thresholds)


def b7_clearance(cal: CalSplit) -> Policy:
    """The product's path: ``calibrate_roles`` at the config's δ and allocation, then the sealed
    certificate, whose per-role status applies the floor and the feasibility frontier."""
    data = {ArgumentRole(ROLES[k]): (s, w) for k, (s, w) in cal.pairs.items()}
    budgets = cal.config.roles.as_mapping()
    result = calibrate_roles(
        data,
        budgets,
        cal.config.delta,
        allocation=cal.config.delta_allocation,
        risk=cal.config.risk,
        starts=cal.starts,
    )
    certificate = build_certificate(result, cal.config, calibration_window=cal.window)
    thresholds = _nan_thresholds()
    statuses = ["absent"] * N_ROLES
    for role, record in certificate.roles.items():
        k = ROLES.index(role.value)
        statuses[k] = record.status.value
        if record.certified and record.threshold is not None:
            thresholds[k] = record.threshold
    return Policy("B7", "threshold", "channel", thresholds, tuple(statuses), certificate)


BASELINES: dict[str, Callable[[CalSplit], Policy]] = {
    "B0": b0_review_everything,
    "B1": b1_auto_approve,
    "B2": b2_static_policy,
    "B3": b3_vendor_threshold,
    "B4": b4_verbalized_ltt,
    "B5": b5_pooled_ltt,
    "B6": b6_tuned_no_floor,
    "B7": b7_clearance,
}


# --- gating the test half -------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Gated:
    """What one method did to every call and argument over all resplits."""

    call_clear: Bool
    """(R, n_calls)"""
    arg_clear: Bool
    """(R, n_args): the argument cleared its role's threshold (for the score-free methods, the
    call's verdict broadcast to its arguments)."""
    held_uncertifiable: Bool
    """(R, n_calls): some argument's role has no threshold."""
    thresholds: F64 | None
    """(R, N_ROLES) for threshold methods."""


def gate(policies: Sequence[Policy], data: RealData) -> Gated:
    resplits = len(policies)
    kind = policies[0].kind
    if kind != "threshold":
        if kind == "none":
            call_clear = np.zeros((resplits, data.n_calls), dtype=bool)
        elif kind == "all":
            call_clear = np.ones((resplits, data.n_calls), dtype=bool)
        else:
            call_clear = np.broadcast_to(data.is_read, (resplits, data.n_calls)).copy()
        arg_clear = call_clear[:, data.arg_call]
        held = np.zeros((resplits, data.n_calls), dtype=bool)
        return Gated(call_clear, arg_clear, held, None)
    thresholds = np.stack(
        [p.thresholds if p.thresholds is not None else _nan_thresholds() for p in policies]
    )
    scores = data.arg_verbalized if policies[0].scale == "verbalized" else data.arg_score
    per_arg = thresholds[:, data.arg_role]  # (R, n_args)
    arg_clear = scores[None, :] >= np.nan_to_num(per_arg, nan=np.inf)
    arg_unc = np.isnan(per_arg)
    call_fail = data.per_call(~arg_clear)
    held = data.per_call(arg_unc)
    return Gated(~call_fail, arg_clear, held, thresholds)


def lower_bound(errors: I64, cleared: I64, level: float) -> F64:
    """Exact one-sided lower confidence bound on a binomial proportion, 0 when nothing erred."""
    with np.errstate(divide="ignore", invalid="ignore"):
        out = beta.ppf(level, errors, cleared - errors + 1)
    return np.asarray(np.where(errors > 0, out, 0.0), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class RealMetrics:
    method: str
    resplits: int
    automation_rate: float
    review_load: float
    realized_error: float | None
    """Selective error among cleared test calls that carry a label; None when none cleared."""

    cleared_resplits: int
    test_violation_rate: float
    """Resplits where some role's test selective error exceeds α."""

    confident_violation_rate: float
    """Resplits where some role's exact one-sided 95 % lower bound on that error exceeds α."""

    worst_role_test_error: float | None
    role_test_error: tuple[float | None, ...]
    role_cleared_arguments: tuple[float, ...]
    """Mean cleared labelled test arguments per role."""

    uncertifiable_rate: float
    """Resplits where some role present on the test half has no threshold."""

    held_uncertifiable_rate: float
    """Share of test calls held because a role on them had no threshold."""

    certified_rate: float
    median_threshold: tuple[float | None, ...]
    role_status_counts: tuple[dict[str, int], ...] | None
    labelled_test_calls: float

    def to_json(self) -> dict[str, object]:
        return {
            "method": self.method,
            "resplits": self.resplits,
            "automation_rate": self.automation_rate,
            "review_load": self.review_load,
            "realized_error": self.realized_error,
            "cleared_resplits": self.cleared_resplits,
            "test_violation_rate": self.test_violation_rate,
            "confident_violation_rate": self.confident_violation_rate,
            "worst_role_test_error": self.worst_role_test_error,
            "role_test_error": list(self.role_test_error),
            "role_cleared_arguments": list(self.role_cleared_arguments),
            "uncertifiable_rate": self.uncertifiable_rate,
            "held_uncertifiable_rate": self.held_uncertifiable_rate,
            "certified_rate": self.certified_rate,
            "median_threshold": list(self.median_threshold),
            "role_status_counts": (
                list(self.role_status_counts) if self.role_status_counts is not None else None
            ),
            "labelled_test_calls": self.labelled_test_calls,
        }


def _mean_or_none(values: F64) -> float | None:
    return None if np.isnan(values).all() else float(np.nanmean(values))


def evaluate(
    policies: Sequence[Policy], gated: Gated, data: RealData, test: Bool, alpha: float
) -> RealMetrics:
    resplits = len(policies)
    clear = gated.call_clear & test
    n_test = test.sum(axis=1)
    automation = float(np.mean(clear.sum(axis=1) / np.maximum(n_test, 1)))
    labelled_call = data.labelled_call
    wrong_call = data.wrong_call
    den = (clear & labelled_call).sum(axis=1)
    num = (clear & labelled_call & wrong_call).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        per_resplit = np.where(den > 0, num / np.maximum(den, 1), np.nan)
    cleared_resplits = int((den > 0).sum())
    realized = float(np.nanmean(per_resplit)) if cleared_resplits else None

    in_test = test[:, data.arg_call]
    sel = in_test & gated.arg_clear & data.labelled[None, :]
    wrong = data.arg_wrong == 1
    counts = np.zeros((resplits, N_ROLES), dtype=np.int64)
    errors = np.zeros((resplits, N_ROLES), dtype=np.int64)
    for k in range(N_ROLES):
        role = data.arg_role == k
        counts[:, k] = (sel & role).sum(axis=1)
        errors[:, k] = (sel & role & wrong).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(counts > 0, errors / np.maximum(counts, 1), np.nan)
    violated = np.nan_to_num(rate, nan=-1.0) > alpha
    lower = lower_bound(errors, counts, LOWER_BOUND_LEVEL)
    confident = (counts > 0) & (lower > alpha)
    role_error = tuple(_mean_or_none(rate[:, k]) for k in range(N_ROLES))
    worst = max((e for e in role_error if e is not None), default=None)

    roles_in_test = np.zeros((resplits, N_ROLES), dtype=bool)
    for k in range(N_ROLES):
        roles_in_test[:, k] = (in_test & (data.arg_role == k)[None, :]).any(axis=1)
    if gated.thresholds is None:
        uncertifiable = 0.0
        certified = 1.0
        medians: tuple[float | None, ...] = tuple(None for _ in ROLES)
    else:
        missing = np.isnan(gated.thresholds) & roles_in_test
        uncertifiable = float(missing.any(axis=1).mean())
        certified = 1.0 - uncertifiable
        medians = tuple(_mean_or_none_median(gated.thresholds[:, k]) for k in range(N_ROLES))
    held = float(np.mean((gated.held_uncertifiable & test).sum(axis=1) / np.maximum(n_test, 1)))
    statuses: tuple[dict[str, int], ...] | None = None
    if policies[0].statuses is not None:
        statuses = tuple(
            _count(p.statuses[k] for p in policies if p.statuses is not None)
            for k in range(N_ROLES)
        )
    return RealMetrics(
        method=policies[0].method,
        resplits=resplits,
        automation_rate=automation,
        review_load=1.0 - automation,
        realized_error=realized,
        cleared_resplits=cleared_resplits,
        test_violation_rate=float(violated.any(axis=1).mean()),
        confident_violation_rate=float(confident.any(axis=1).mean()),
        worst_role_test_error=worst,
        role_test_error=role_error,
        role_cleared_arguments=tuple(float(c) for c in counts.mean(axis=0)),
        uncertifiable_rate=uncertifiable,
        held_uncertifiable_rate=held,
        certified_rate=certified,
        median_threshold=medians,
        role_status_counts=statuses,
        labelled_test_calls=float((test & labelled_call).sum(axis=1).mean()),
    )


def _mean_or_none_median(values: F64) -> float | None:
    return None if np.isnan(values).all() else float(np.nanmedian(values))


def _count(items: Iterable[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for item in items:
        out[item] = out.get(item, 0) + 1
    return dict(sorted(out.items()))


# --- the gate engine's own verdicts ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EngineCheck:
    """``decide`` over the test half against the vectorised B7 gate, one resplit."""

    calls: int
    agree: int
    engine_clear: int
    vector_clear: int
    engine_uncertifiable: int
    engine_refused: int
    vector_held_uncertifiable: int

    def to_json(self) -> dict[str, int]:
        return {
            "calls": self.calls,
            "agree": self.agree,
            "engine_clear": self.engine_clear,
            "vector_clear": self.vector_clear,
            "engine_uncertifiable": self.engine_uncertifiable,
            "engine_refused": self.engine_refused,
            "vector_held_uncertifiable": self.vector_held_uncertifiable,
        }


def engine_check(
    policy: Policy, gated: Gated, resplit: int, data: RealData, test: Bool
) -> EngineCheck:
    if policy.certificate is None:
        raise RealDataError("the engine check needs B7's certificate")
    gate_config = _certificate_config(policy)
    agree = engine_clear = vector_clear = uncertifiable = refused = held = 0
    indices = np.flatnonzero(test[resplit])
    for i in indices:
        call = data.scored_calls[int(i)]
        vector = bool(gated.call_clear[resplit, i])
        try:
            decision = decide(call, policy.certificate, gate_config)
            engine = decision.verdict is Verdict.CLEAR
            uncertifiable += int(decision.verdict is Verdict.UNCERTIFIABLE)
        except LatticeError:
            engine = False
            refused += 1
        agree += int(engine == vector)
        engine_clear += int(engine)
        vector_clear += int(vector)
        held += int(gated.held_uncertifiable[resplit, i])
    return EngineCheck(
        len(indices), agree, engine_clear, vector_clear, uncertifiable, refused, held
    )


def _certificate_config(policy: Policy) -> GateConfig:
    assert policy.certificate is not None
    return GateConfig(
        channel_config_hash=policy.certificate.channel_config_hash,
        role_assignment_hash=policy.certificate.role_assignment_hash,
        channel_config=policy.certificate.channel_config,
    )


# --- channel quality on the real agent's values ---------------------------------------------------


def channel_auroc(
    data: RealData, *, bootstrap: int = 300, tag: str = "real-auroc"
) -> dict[str, dict[str, dict[str, object] | None]]:
    """AUROC per channel per role over the labelled arguments the channel scored, the combined
    score and the verbalized baseline included; ``None`` where a role has one class only."""
    rng = np.random.default_rng(seed_from(f"{tag}|{data.run_id}"))
    columns: dict[str, F64] = {
        **dict(data.channel_scores.items()),
        "combined": data.arg_score,
        "verbalized": data.arg_verbalized,
    }
    out: dict[str, dict[str, dict[str, object] | None]] = {}
    for name, column in columns.items():
        per_role: dict[str, dict[str, object] | None] = {}
        for k, role in enumerate(ROLES):
            sel = data.labelled & (data.arg_role == k) & ~np.isnan(column)
            if not sel.any():
                continue
            wrong = data.arg_wrong[sel].astype(np.int64)
            if wrong.sum() == 0 or wrong.sum() == wrong.size:
                per_role[role] = {"n": int(wrong.size), "n_wrong": int(wrong.sum()), "auroc": None}
                continue
            est = auroc_with_ci(column[sel], wrong, rng=rng, bootstrap=bootstrap)
            per_role[role] = dict(est.to_json())
        out[name] = per_role
    return out

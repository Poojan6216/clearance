"""The provisioning calculator: how many labeled calls until role r can be certified (§2 Demo 3).

Two answers, always both:

* **floor** — the unconditional one. ``min_calibration_size(α, δ_r, starts)`` is the smallest n at
  which *any* data could certify α: every call cleared, none wrong. Below it the role is
  UNCERTIFIABLE_N whatever the agent does. It depends on nothing but (α, δ_r, starts).
* **expected** — the conditional one. Given a picture of the role's calls, either an assumed
  (base rate, scorer AUROC) pair or the (score, label) pairs observed so far, the smallest n on a
  geometric grid at which certification succeeds in at least ``target_success`` of resamples,
  with the success proportion's one-sided Clopper-Pearson lower bound at ``confidence`` used as
  the criterion so that fresh data at that n meets the target with high probability. The
  resampling method is stated on the result: binormal draws for an assumed source, a
  nonparametric bootstrap of the observed pairs for an empirical one. The expected automation
  rate is the mean true (or empirical) clear rate at the certified thresholds of the successful
  resamples.

The frontier is reported alongside: if the base rate leaves the automation ceiling
(1 − μ)/(1 − α) under the team's ``min_useful_automation``, no amount of labelling helps and the
role is UNCERTIFIABLE_RATE; the calculator says so instead of printing an n.

The expected answer is an estimate from a stated model of the data; the floor is arithmetic. A
refusal message quotes the floor first.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from scipy.stats import beta

from clearance.errors import AssumptionViolationError
from clearance.stats.floor import (
    describe_floor,
    floor_alpha,
    max_automation_rate,
    min_calibration_size,
    min_hold_fraction,
    round_up,
)
from clearance.stats.ltt import DEFAULT_STARTS, GRID, learn_then_test_batch
from clearance.stats.synthetic import BinormalModel, seed_from

TARGET_SUCCESS = 0.90
CONFIDENCE = 0.95
RESAMPLES = 300
GROWTH = 1.1
"""Candidate sizes grow by this factor from the floor upward."""
MAX_MULTIPLE = 200
"""The search gives up above MAX_MULTIPLE × n_floor and says the budget is out of reach."""
EVALUATION_CELLS = 1 << 22
"""At most this many (resample, call) values in one block of an evaluation. The search looks at
its largest candidate first, just under MAX_MULTIPLE × n_floor, which at α = 0.001 is about a
million calls per resample: held whole, 300 such resamples peaked at 15 GB, and the nightly
simulation lost its runner to it. A ``BlockSource`` (both built-in sources are) hands the
resamples over a block of rows at a time instead, drawn from the same numbers in the same order,
so the answer is the same at any block size. An evaluation then holds one block's arrays however
large n grows, and for an assumed source the labels too, at one bit per value."""


class Source(Protocol):
    """Where the calculator's picture of the role comes from."""

    @property
    def description(self) -> str: ...

    @property
    def base_rate(self) -> float: ...

    def sample_many(
        self, rng: np.random.Generator, resplits: int, n: int
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]: ...

    def automation_on_grid(self, grid: Sequence[float]) -> NDArray[np.float64]: ...


@runtime_checkable
class BlockSource(Source, Protocol):
    """A source that can also hand ``sample_many``'s rows over a block at a time: the same values,
    drawn in the same order, so the blocks concatenate to exactly what ``sample_many`` returns. The
    calculator evaluates such a source block by block; any other source is drawn whole."""

    def sample_blocks(
        self, rng: np.random.Generator, resplits: int, n: int, rows: int
    ) -> Iterator[tuple[NDArray[np.float64], NDArray[np.int64]]]: ...


@dataclass(frozen=True, slots=True)
class AssumedSource:
    """An assumed base rate and scorer AUROC, realised as the binormal model."""

    model: BinormalModel

    @property
    def description(self) -> str:
        return (
            f"binormal scorer with assumed base error rate {self.model.base_rate:g} and "
            f"AUROC {self.model.auroc:g}"
        )

    @property
    def base_rate(self) -> float:
        return self.model.base_rate

    def sample_many(
        self, rng: np.random.Generator, resplits: int, n: int
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        return self.model.sample_many(rng, resplits, n)

    def sample_blocks(
        self, rng: np.random.Generator, resplits: int, n: int, rows: int
    ) -> Iterator[tuple[NDArray[np.float64], NDArray[np.int64]]]:
        return self.model.sample_blocks(rng, resplits, n, rows)

    def automation_on_grid(self, grid: Sequence[float]) -> NDArray[np.float64]:
        return np.asarray([self.model.automation_rate(float(g)) for g in grid], dtype=np.float64)


@dataclass(frozen=True, slots=True)
class EmpiricalSource:
    """The (score, label) pairs labelled so far, resampled with replacement."""

    scores: NDArray[np.float64]
    labels: NDArray[np.int64]

    def __post_init__(self) -> None:
        if self.scores.ndim != 1 or self.scores.shape != self.labels.shape:
            raise AssumptionViolationError("scores and labels must be 1-D and the same length")
        if self.scores.size == 0:
            raise AssumptionViolationError("an empirical source needs at least one observed pair")
        if np.isnan(self.scores).any() or self.scores.min() < 0.0 or self.scores.max() > 1.0:
            raise AssumptionViolationError("every score must be a number in [0, 1]")
        if not np.isin(self.labels, (0, 1)).all():
            raise AssumptionViolationError("every label must be 0 (correct) or 1 (wrong)")

    @property
    def description(self) -> str:
        wrong = int(self.labels.sum())
        note = (
            " (no errors observed yet: the bootstrap cannot produce any, so this is optimistic)"
            if wrong == 0
            else ""
        )
        return (
            f"nonparametric bootstrap of the {self.scores.size} observed (score, label) pairs, "
            f"{wrong} wrong{note}"
        )

    @property
    def base_rate(self) -> float:
        return float(self.labels.mean())

    def sample_many(
        self, rng: np.random.Generator, resplits: int, n: int
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        picks = rng.integers(0, self.scores.size, size=(resplits, n))
        return self.scores[picks], self.labels[picks]

    def sample_blocks(
        self, rng: np.random.Generator, resplits: int, n: int, rows: int
    ) -> Iterator[tuple[NDArray[np.float64], NDArray[np.int64]]]:
        """``sample_many``'s picks, at most ``rows`` resplits at a time, in the same order."""
        if rows < 1:
            raise ValueError(f"rows must be at least 1, got {rows}")
        for lo in range(0, resplits, rows):
            picks = rng.integers(0, self.scores.size, size=(min(rows, resplits - lo), n))
            yield self.scores[picks], self.labels[picks]

    def automation_on_grid(self, grid: Sequence[float]) -> NDArray[np.float64]:
        grid_array = np.asarray(grid, dtype=np.float64)
        return np.asarray(
            (self.scores[None, :] >= grid_array[:, None]).mean(axis=1), dtype=np.float64
        )


@dataclass(frozen=True, slots=True)
class Provision:
    """The calculator's answer for one role."""

    alpha: float
    delta: float
    starts: int
    n_now: int
    # floor: unconditional
    n_floor: int
    floor_alpha_now: float
    more_needed_floor: int
    # frontier: needs a base rate
    base_rate: float | None
    max_automation: float | None
    min_hold_fraction: float | None
    min_useful_automation: float | None
    rate_feasible: bool | None
    # expected: needs a source
    source: str | None
    n_expected: int | None
    expected_automation: float | None
    success_rate_at_n: float | None
    success_lower_bound_at_n: float | None
    target_success: float
    confidence: float
    resamples: int
    searched_up_to: int | None
    unreachable_reason: str | None

    @property
    def level(self) -> float:
        return self.delta / self.starts

    @property
    def more_needed_expected(self) -> int | None:
        return None if self.n_expected is None else max(0, self.n_expected - self.n_now)

    def summary_lines(self) -> list[str]:
        """The refusal-message sentences, from the arithmetic above and nothing else."""
        floor_now = round_up(self.floor_alpha_now, 3)
        first = (
            f"At δ={self.delta:g} (level {self.level:g} per walk, {self.starts} starts) the "
            f"smallest selective error rate any distribution-free certificate can state with "
            f"{self.n_now} samples is {floor_now:g}. Your budget for this role is {self.alpha:g}."
        )
        second = (
            f"Floor: minimum {self.n_floor} labeled runs with zero observed errors; "
            f"{self.more_needed_floor} more needed. This is the only unconditional number."
        )
        lines = [first, second]
        if self.rate_feasible is False and self.max_automation is not None:
            lines.append(
                f"Base error rate {self.base_rate:g} caps automation at "
                f"{self.max_automation:.3f} under any α={self.alpha:g} certificate, below your "
                f"min_useful_automation {self.min_useful_automation:g}: UNCERTIFIABLE_RATE. More "
                f"labels will not change this; a better agent or a looser budget would."
            )
        elif self.n_expected is not None and self.expected_automation is not None:
            lines.append(
                f"Expected ({self.source}): about {self.n_expected} labeled runs "
                f"({self.more_needed_expected} more) for certification in ≥ "
                f"{self.target_success:.0%} of resamples, with expected automation "
                f"{self.expected_automation:.3f}."
            )
        elif self.unreachable_reason is not None:
            lines.append(f"Expected ({self.source}): {self.unreachable_reason}")
        return lines

    def to_json(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "delta": self.delta,
            "starts": self.starts,
            "level": self.level,
            "n_now": self.n_now,
            "floor": {
                "n_floor": self.n_floor,
                "floor_alpha_now": self.floor_alpha_now,
                "more_needed": self.more_needed_floor,
            },
            "frontier": {
                "base_rate": self.base_rate,
                "max_automation": self.max_automation,
                "min_hold_fraction": self.min_hold_fraction,
                "min_useful_automation": self.min_useful_automation,
                "rate_feasible": self.rate_feasible,
            },
            "expected": {
                "source": self.source,
                "n_expected": self.n_expected,
                "more_needed": self.more_needed_expected,
                "expected_automation": self.expected_automation,
                "success_rate_at_n": self.success_rate_at_n,
                "success_lower_bound_at_n": self.success_lower_bound_at_n,
                "target_success": self.target_success,
                "confidence": self.confidence,
                "resamples": self.resamples,
                "searched_up_to": self.searched_up_to,
                "unreachable_reason": self.unreachable_reason,
            },
            "summary": self.summary_lines(),
        }


def success_lower_bound(successes: int, trials: int, confidence: float) -> float:
    """One-sided Clopper-Pearson lower bound on a success proportion."""
    if successes <= 0:
        return 0.0
    if successes >= trials:
        return float((1.0 - confidence) ** (1.0 / trials))
    return float(beta.ppf(1.0 - confidence, successes, trials - successes + 1))


def _evaluate(
    source: Source,
    n: int,
    alpha: float,
    delta: float,
    starts: int,
    resamples: int,
    rng: np.random.Generator,
    automation_grid: NDArray[np.float64],
) -> tuple[int, float]:
    """(number of successful resamples, mean automation at their thresholds)."""
    blocks: Iterable[tuple[NDArray[np.float64], NDArray[np.int64]]]
    if isinstance(source, BlockSource):
        blocks = source.sample_blocks(rng, resamples, n, max(1, EVALUATION_CELLS // n))
    else:
        blocks = [source.sample_many(rng, resamples, n)]
    # learn_then_test_batch answers each row on its own, so a block's rows answer as they would
    # inside the whole draw
    idx = np.concatenate(
        [learn_then_test_batch(s, y, alpha, delta, starts=starts) for s, y in blocks]
    )
    success = idx >= 0
    automation = float(automation_grid[idx[success]].mean()) if success.any() else 0.0
    return int(success.sum()), automation


def candidate_sizes(n_floor: int, max_multiple: int, growth: float = GROWTH) -> list[int]:
    """n_floor, then geometric growth, deduplicated, capped at max_multiple × n_floor."""
    sizes: list[int] = []
    n = n_floor
    cap = n_floor * max_multiple
    while n <= cap:
        if not sizes or n > sizes[-1]:
            sizes.append(n)
        n = max(n + 1, math.ceil(n * growth))
    return sizes


def provision(
    alpha: float,
    delta: float,
    *,
    starts: int = DEFAULT_STARTS,
    n_now: int = 0,
    base_rate: float | None = None,
    source: Source | None = None,
    min_useful_automation: float | None = None,
    target_success: float = TARGET_SUCCESS,
    confidence: float = CONFIDENCE,
    resamples: int = RESAMPLES,
    max_multiple: int = MAX_MULTIPLE,
    seed: str = "provision",
) -> Provision:
    """Floor, frontier and expected sample size for one role at (α, δ_r, starts)."""
    if n_now < 0:
        raise AssumptionViolationError(f"n_now must be non-negative, got {n_now!r}")
    if not 0.0 < target_success < 1.0 or not 0.0 < confidence < 1.0:
        raise AssumptionViolationError("target_success and confidence must be in (0, 1)")
    if resamples < 1:
        raise AssumptionViolationError("resamples must be at least 1")
    floor = describe_floor(n_now, alpha, delta, starts)

    mu = base_rate if base_rate is not None else (source.base_rate if source else None)
    max_auto = max_automation_rate(mu, alpha) if mu is not None else None
    min_hold = min_hold_fraction(mu, alpha) if mu is not None else None
    feasible: bool | None = None
    if max_auto is not None and min_useful_automation is not None:
        feasible = max_auto >= min_useful_automation

    n_expected: int | None = None
    expected_automation: float | None = None
    success_rate: float | None = None
    lower: float | None = None
    searched: int | None = None
    reason: str | None = None
    if source is not None and feasible is not False:
        rng = np.random.default_rng(seed_from(f"{seed}|{alpha}|{delta}|{starts}"))
        automation_grid = source.automation_on_grid(GRID)
        sizes = candidate_sizes(floor.n_needed, max_multiple)
        searched = sizes[-1]

        def meets(n: int) -> tuple[bool, float, float, float]:
            ok, auto = _evaluate(source, n, alpha, delta, starts, resamples, rng, automation_grid)
            lb = success_lower_bound(ok, resamples, confidence)
            return lb >= target_success, ok / resamples, lb, auto

        top_ok, top_rate, top_lb, top_auto = meets(sizes[-1])
        if not top_ok:
            reason = (
                f"certification in ≥ {target_success:.0%} of resamples was not reached by "
                f"n = {sizes[-1]} ({max_multiple}× the floor): success {top_rate:.1%} there. "
                "Past that many labels the scorer, not the label count, is what limits this "
                "budget: a sharper scorer or a looser budget is the practical fix."
            )
        else:
            lo, hi = 0, len(sizes) - 1
            best = (sizes[-1], top_rate, top_lb, top_auto)
            while lo < hi:
                mid = (lo + hi) // 2
                ok, rate, lb, auto = meets(sizes[mid])
                if ok:
                    best = (sizes[mid], rate, lb, auto)
                    hi = mid
                else:
                    lo = mid + 1
            n_expected, success_rate, lower, expected_automation = best

    return Provision(
        alpha=alpha,
        delta=delta,
        starts=starts,
        n_now=n_now,
        n_floor=floor.n_needed,
        floor_alpha_now=floor.floor_alpha,
        more_needed_floor=floor.more_needed,
        base_rate=mu,
        max_automation=max_auto,
        min_hold_fraction=min_hold,
        min_useful_automation=min_useful_automation,
        rate_feasible=feasible,
        source=source.description if source is not None else None,
        n_expected=n_expected,
        expected_automation=expected_automation,
        success_rate_at_n=success_rate,
        success_lower_bound_at_n=lower,
        target_success=target_success,
        confidence=confidence,
        resamples=resamples,
        searched_up_to=searched,
        unreachable_reason=reason,
    )


__all__ = [
    "AssumedSource",
    "BlockSource",
    "EmpiricalSource",
    "Provision",
    "Source",
    "candidate_sizes",
    "floor_alpha",
    "min_calibration_size",
    "provision",
    "success_lower_bound",
]

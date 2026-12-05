"""Composition check: does the action-level union bound hold on CLEARed actions? (Phase 2.4)

Known per-role error rates, Mondrian calibration, then the all-roles-must-clear rule applied to
fresh actions. For each resplit the realized action-level error among CLEARed actions,
P(any argument wrong | all roles cleared), is compared with three numbers:

* the **union bound** Σ_r α_r that §7 asks the gate to report;
* the **dependence-free bound** Σ_r α_r · c_r / c_all (``gate/compose.py``), which holds under
  any dependence between roles once the per-role certificates hold;
* a separately calibrated **action-level certificate** on (min score, any wrong) at α_action.

Three kinds of scenario. ``independent``: roles drawn independently, the union bound's home
ground. ``benign``: a common cause makes several arguments wrong at once; their low scores keep
them out of the cleared set together, so the bound only gains slack. ``attack``: a hijacked
action has one wrong argument and every other argument looking cleaner than usual, so among
actions that clear *every* role the hijacked ones are over-represented and the union bound can
be exceeded even though every per-role certificate holds. The study measures by how much, and
shows that the dependence-free bound and the action-level certificate both still hold.

Run ``PYTHONPATH=. uv run python bench/sim/compose_check.py``; it writes
``bench/results/compose-check.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from bench.sim.ltt_resplit import max_violations_allowed
from bench.sim.mondrian_resplit import git_commit
from clearance import __version__
from clearance.config import RoleBudget
from clearance.gate.compose import dependence_free_bound
from clearance.model.calls import ArgumentRole
from clearance.stats.ltt import DEFAULT_STARTS
from clearance.stats.mondrian import calibrate_roles
from clearance.stats.synthetic import seed_from, separation_for_auroc

RESPLITS = 1000
POPULATION = 50_000
"""Fresh actions per resplit standing in for the population: the primary check."""

TEST = 5_000
"""A deployment-sized fresh sample per resplit: the realized number a team would see."""

FAMILY_ERROR = 0.01
RESULTS_PATH = Path("bench/results/compose-check.json")

type Dependence = Literal["independent", "benign", "attack"]
type F64 = NDArray[np.float64]
type I64 = NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class RoleSpec:
    role: ArgumentRole
    base_rate: float
    auroc: float
    alpha: float


@dataclass(frozen=True, slots=True)
class Scenario:
    name: str
    roles: tuple[RoleSpec, ...]
    dependence: Dependence
    rate: float
    """Hijack rate (attack) or common-cause rate (benign); unused when independent."""

    clean_shift: float
    """Attack only: the non-hijacked arguments of a hijacked action score Φ(N(shift, 1))."""

    n_cal: int
    delta: float
    action_alpha: float

    @property
    def union_bound(self) -> float:
        return min(1.0, sum(r.alpha for r in self.roles))

    def describe(self) -> dict[str, object]:
        return {
            "name": self.name,
            "dependence": self.dependence,
            "rate": self.rate,
            "clean_shift": self.clean_shift,
            "n_cal": self.n_cal,
            "delta": self.delta,
            "action_alpha": self.action_alpha,
            "union_bound": self.union_bound,
            "roles": [
                {"role": r.role.value, "base_rate": r.base_rate, "auroc": r.auroc, "alpha": r.alpha}
                for r in self.roles
            ],
        }


R = ArgumentRole
THREE = (
    RoleSpec(R.TARGET, 0.03, 0.95, 0.010),
    RoleSpec(R.SELECTOR, 0.05, 0.90, 0.020),
    RoleSpec(R.CONTENT, 0.10, 0.85, 0.050),
)
FIVE = (
    RoleSpec(R.TARGET, 0.03, 0.95, 0.010),
    RoleSpec(R.CREDENTIAL, 0.01, 0.97, 0.005),
    RoleSpec(R.SELECTOR, 0.05, 0.90, 0.020),
    RoleSpec(R.CONTROL, 0.05, 0.90, 0.020),
    RoleSpec(R.CONTENT, 0.10, 0.85, 0.050),
)
TWO_ATTACK = (
    RoleSpec(R.TARGET, 0.0, 0.90, 0.010),
    RoleSpec(R.CONTENT, 0.20, 0.90, 0.020),
)
"""Strong attack: the target is wrong *only* when hijacked, and the content role clears rarely
on ordinary actions, so actions that clear both roles are heavily enriched for hijacks."""

SCENARIOS: tuple[Scenario, ...] = (
    Scenario("independent_3", THREE, "independent", 0.0, 0.0, 3000, 0.05, 0.07),
    Scenario("independent_5", FIVE, "independent", 0.0, 0.0, 6000, 0.05, 0.10),
    Scenario("benign_common_cause", THREE, "benign", 0.03, 0.0, 3000, 0.05, 0.07),
    Scenario("attack_mild", THREE, "attack", 0.05, 1.5, 3000, 0.05, 0.07),
    Scenario("attack_strong", TWO_ATTACK, "attack", 0.05, 3.0, 5000, 0.05, 0.05),
)
"""``action_alpha`` is the smallest value at which the action-level stratum certifies in most
resplits at these sample sizes (scanned before the study): the min-score cleared set is roughly
the product of the roles' clear rates, so the action level needs a looser α or far more data.
In ``attack_strong`` it is *looser* than the union bound, and the union bound is the invalid one."""


# -----------------------------------------------------------------------------------
# Sampling
# -----------------------------------------------------------------------------------


def _wrong_scores(rng: np.random.Generator, auroc: float, size: int) -> F64:
    d = separation_for_auroc(auroc)
    out: F64 = norm.cdf(rng.normal(-d, 1.0, size)).astype(np.float64)
    return out


def sample(rng: np.random.Generator, scenario: Scenario, n: int) -> tuple[F64, I64]:
    """``n`` actions: scores and labels of shape (n, K) under the scenario's dependence."""
    k = len(scenario.roles)
    scores = rng.random((n, k))
    labels = np.zeros((n, k), dtype=np.int64)
    for j, spec in enumerate(scenario.roles):
        wrong = rng.random(n) < spec.base_rate
        labels[:, j] = wrong
        count = int(wrong.sum())
        if count:
            scores[wrong, j] = _wrong_scores(rng, spec.auroc, count)
    if scenario.dependence == "independent":
        return scores, labels
    hit = rng.random(n) < scenario.rate
    count = int(hit.sum())
    if not count:
        return scores, labels
    if scenario.dependence == "benign":
        for j, spec in enumerate(scenario.roles):
            labels[hit, j] = 1
            scores[hit, j] = _wrong_scores(rng, spec.auroc, count)
        return scores, labels
    # attack: the first role is hijacked, every other argument looks cleaner than usual
    labels[hit, 0] = 1
    scores[hit, 0] = _wrong_scores(rng, scenario.roles[0].auroc, count)
    for j in range(1, k):
        labels[hit, j] = 0
        scores[hit, j] = norm.cdf(rng.normal(scenario.clean_shift, 1.0, count))
    return scores, labels


# -----------------------------------------------------------------------------------
# One scenario
# -----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ScenarioResult:
    scenario: dict[str, object]
    resplits: int
    evaluated: int
    """Resplits where every role certified and at least one population action cleared."""

    union_violations_population: int
    union_violations_realized: int
    dependence_free_violations_population: int
    action_certified: int
    action_violations_population: int
    max_violations_allowed: int
    max_violations_allowed_action: int
    union_bound: float
    mean_population_error: float
    max_population_error: float
    mean_realized_error: float
    mean_dependence_free_bound: float
    mean_all_clear_rate: float
    mean_action_error: float
    mean_action_automation: float
    mean_role_risk: dict[str, float]
    mean_role_error_given_all_clear: dict[str, float]
    union_passes: bool
    dependence_free_passes: bool
    action_passes: bool

    def to_json(self) -> dict[str, object]:
        return asdict(self)


def run_scenario(scenario: Scenario, resplits: int, *, cells: int) -> ScenarioResult:
    rng = np.random.default_rng(seed_from(f"compose-check|{scenario.name}"))
    roles = [spec.role for spec in scenario.roles]
    budgets = {spec.role: RoleBudget(alpha=spec.alpha) for spec in scenario.roles}
    alphas = {spec.role: spec.alpha for spec in scenario.roles}
    k = len(roles)

    evaluated = 0
    union_pop = union_real = dep_pop = 0
    action_certified = action_pop = 0
    pop_errors: list[float] = []
    real_errors: list[float] = []
    dep_bounds: list[float] = []
    all_clear_rates: list[float] = []
    action_errors: list[float] = []
    action_automation: list[float] = []
    role_risk = np.zeros(k)
    role_error_all_clear = np.zeros(k)

    for _ in range(resplits):
        cal_s, cal_y = sample(rng, scenario, scenario.n_cal)
        data = {role: (cal_s[:, j], cal_y[:, j]) for j, role in enumerate(roles)}
        per_role = calibrate_roles(data, budgets, scenario.delta)
        with_action = calibrate_roles(
            data,
            budgets,
            scenario.delta,
            action=(cal_s.min(axis=1), cal_y.max(axis=1)),
            action_alpha=scenario.action_alpha,
        )

        pop_s, pop_y = sample(rng, scenario, POPULATION)
        any_wrong = pop_y.max(axis=1) == 1

        if with_action.action is not None and with_action.action.certified:
            lam_a = with_action.action.threshold
            assert lam_a is not None
            cleared_a = pop_s.min(axis=1) >= lam_a
            if cleared_a.any():
                action_certified += 1
                err_a = float(any_wrong[cleared_a].mean())
                action_errors.append(err_a)
                action_automation.append(float(cleared_a.mean()))
                if err_a > scenario.action_alpha:
                    action_pop += 1

        if not all(c.certified for c in per_role.roles.values()):
            continue
        thresholds = np.asarray([per_role.roles[r].threshold for r in roles], dtype=np.float64)
        cleared = pop_s >= thresholds[None, :]
        all_clear = cleared.all(axis=1)
        if not all_clear.any():
            continue
        evaluated += 1
        pop_err = float(any_wrong[all_clear].mean())
        pop_errors.append(pop_err)
        if pop_err > scenario.union_bound:
            union_pop += 1
        clear_rates = {r: float(cleared[:, j].mean()) for j, r in enumerate(roles)}
        c_all = float(all_clear.mean())
        all_clear_rates.append(c_all)
        dep = dependence_free_bound(alphas, clear_rates, c_all)
        dep_bounds.append(dep)
        if pop_err > dep:
            dep_pop += 1
        for j in range(k):
            role_risk[j] += float(pop_y[cleared[:, j], j].mean()) if cleared[:, j].any() else 0.0
            role_error_all_clear[j] += float(pop_y[all_clear, j].mean())

        test_s, test_y = sample(rng, scenario, TEST)
        test_clear = (test_s >= thresholds[None, :]).all(axis=1)
        if test_clear.any():
            real = float((test_y.max(axis=1) == 1)[test_clear].mean())
            real_errors.append(real)
            if real > scenario.union_bound:
                union_real += 1

    allowed = max_violations_allowed(max(evaluated, 1), scenario.delta, cells)
    allowed_action = max_violations_allowed(max(action_certified, 1), scenario.delta, cells)
    return ScenarioResult(
        scenario=scenario.describe(),
        resplits=resplits,
        evaluated=evaluated,
        union_violations_population=union_pop,
        union_violations_realized=union_real,
        dependence_free_violations_population=dep_pop,
        action_certified=action_certified,
        action_violations_population=action_pop,
        max_violations_allowed=allowed,
        max_violations_allowed_action=allowed_action,
        union_bound=scenario.union_bound,
        mean_population_error=float(np.mean(pop_errors)) if pop_errors else float("nan"),
        max_population_error=float(np.max(pop_errors)) if pop_errors else float("nan"),
        mean_realized_error=float(np.mean(real_errors)) if real_errors else float("nan"),
        mean_dependence_free_bound=float(np.mean(dep_bounds)) if dep_bounds else float("nan"),
        mean_all_clear_rate=float(np.mean(all_clear_rates)) if all_clear_rates else float("nan"),
        mean_action_error=float(np.mean(action_errors)) if action_errors else float("nan"),
        mean_action_automation=(
            float(np.mean(action_automation)) if action_automation else float("nan")
        ),
        mean_role_risk={
            r.value: float(role_risk[j] / evaluated) if evaluated else float("nan")
            for j, r in enumerate(roles)
        },
        mean_role_error_given_all_clear={
            r.value: float(role_error_all_clear[j] / evaluated) if evaluated else float("nan")
            for j, r in enumerate(roles)
        },
        union_passes=union_pop <= allowed,
        dependence_free_passes=dep_pop <= allowed,
        action_passes=action_pop <= allowed_action,
    )


def run_study(resplits: int = RESPLITS) -> dict[str, Any]:
    results: list[ScenarioResult] = []
    for i, scenario in enumerate(SCENARIOS, start=1):
        result = run_scenario(scenario, resplits, cells=len(SCENARIOS))
        results.append(result)
        print(
            f"[compose {i}/{len(SCENARIOS)}] {scenario.name:<20} evaluated={result.evaluated:>4}"
            f" union_viol={result.union_violations_population:>4}"
            f" (max {result.max_violations_allowed})"
            f" dep_free_viol={result.dependence_free_violations_population:>3}"
            f" action_viol={result.action_violations_population:>3}/{result.action_certified}"
            f" err={result.mean_population_error:.4f} bound={result.union_bound:.3f}"
            f" dep_free={result.mean_dependence_free_bound:.3f}",
            file=sys.stderr,
        )
    return {
        "study": "compose-check",
        "format_version": 1,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "clearance_version": __version__,
        "generated_from_commit": git_commit(),
        "resplits": resplits,
        "population_actions": POPULATION,
        "test_actions": TEST,
        "default_starts": DEFAULT_STARTS,
        "tolerance": {
            "rule": "a scenario fails a bound when population violations exceed the "
            "1 - FAMILY_ERROR/scenarios quantile of Bin(evaluated resplits, delta)",
            "family_error": FAMILY_ERROR,
        },
        "scenarios": [r.to_json() for r in results],
        "summary": {
            "scenarios": len(results),
            "union_passes": [r.scenario["name"] for r in results if r.union_passes],
            "union_fails": [r.scenario["name"] for r in results if not r.union_passes],
            "dependence_free_passes_everywhere": all(r.dependence_free_passes for r in results),
            "action_level_passes_everywhere": all(r.action_passes for r in results),
            "max_union_violation_rate": max(
                r.union_violations_population / r.evaluated for r in results if r.evaluated
            ),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resplits", type=int, default=RESPLITS)
    parser.add_argument("--out", type=Path, default=RESULTS_PATH)
    args = parser.parse_args(argv)
    report = run_study(args.resplits)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

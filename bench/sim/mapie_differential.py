"""Phase 1.2 verify (b): the MAPIE differential.

MAPIE (scikit-learn-contrib) ships a reviewed Learn-Then-Test; BUILD_SPEC makes it the test oracle:
our certified threshold must never be more permissive than MAPIE's on the same data. Over ``SETS``
random (score, label) sets the comparison is made like for like, same grid, same number of
fixed-sequence starts, same p-value family, in three layers so any disagreement is located:

1. **Correction oracle.** Our p-values fed to MAPIE's ``control_fwer`` with
   ``FWERFixedSequenceTesting(n_starts)`` must reproduce our rejected set exactly.
2. **p-value oracle.** MAPIE's ``compute_hoeffding_bentkus_p_value(binary=True)`` on the same
   (k, m, α) must equal our exact binomial tail. MAPIE computes the Bentkus term as
   ``binom.cdf(ceil(n_obs * r_hat))`` with ``r_hat = k / n_obs``; in floating point
   ``ceil(n_obs * (k / n_obs))`` is sometimes ``k + 1``, which makes MAPIE's p-value *larger*
   (more conservative) by one count at those grid points. Every discrepancy must be exactly that
   artifact, and is counted.
3. **End to end.** MAPIE's ``BinaryClassificationController`` run on the raw data. Its most
   permissive valid threshold is compared with ours: equal, ours stricter, or ours more
   permissive. A more-permissive case is acceptable only when layer 1 agrees and layer 2
   attributes it to the ceil artifact, i.e. MAPIE with its own intended p-values gives our answer.

The marginal-risk case is what the spec requires (it is where the methods coincide by definition);
the selective-risk case, MAPIE's conditional risk with effective sample size m(λ), is run too
because that is the risk our certificates use. One adjustment is needed there: MAPIE's
``ltt_procedure`` guesses the direction of the risk along the grid and *reverses* the grid when it
looks decreasing. Selective risk is reported as 1 at λ = 1.00 (nothing cleared, MAPIE's sentinel)
and falls to the base rate at λ = 0.00, so MAPIE would walk from the permissive end, which is not
Learn-Then-Test as §7 states it. For that case MAPIE's own ``FWERFixedSequenceTesting`` is handed
over through a thin wrapper that only prevents the reordering; the walk itself is MAPIE's. The
marginal case uses stock MAPIE throughout.

    uv run python bench/sim/mapie_differential.py     # writes bench/results/mapie-differential.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import warnings
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import binom

from bench.sim.generate import BinormalModel, seed_from
from clearance import __version__
from clearance.config import RiskDefinition
from clearance.stats.ltt import DEFAULT_STARTS, GRID, learn_then_test

SETS = 500
BASE_RATES = (0.02, 0.05, 0.10, 0.20)
SIZES = (50, 100, 200, 500, 1000, 2000)
ALPHAS = (0.005, 0.01, 0.02, 0.05, 0.10)
DELTAS = (0.01, 0.05, 0.10)
AUROC_RANGE = (0.70, 0.98)
STARTS_OPTIONS = (1, DEFAULT_STARTS)
DEFAULT_OUT = Path("bench/results") / "mapie-differential.json"


@dataclass(frozen=True, slots=True)
class SetSpec:
    index: int
    base_rate: float
    n: int
    alpha: float
    delta: float
    auroc: float


@dataclass(frozen=True, slots=True)
class SetOutcome:
    spec: SetSpec
    risk: str
    starts: int
    ours: float | None
    mapie: float | None
    relation: str
    """``equal`` | ``ours_stricter`` | ``ours_more_permissive`` | ``both_uncertifiable``."""
    correction_oracle_agrees: bool
    pvalue_points_compared: int
    pvalue_points_equal: int
    pvalue_points_ceil_artifact: int
    pvalue_points_unexplained: int
    replica_matches_end_to_end: bool

    @property
    def explained(self) -> bool:
        """True when any difference from MAPIE is fully attributed to MAPIE's ceil artifact."""
        return (
            self.correction_oracle_agrees
            and self.pvalue_points_unexplained == 0
            and self.replica_matches_end_to_end
        )


@dataclass(frozen=True, slots=True)
class BlockSummary:
    risk: str
    starts: int
    mapie_end_to_end: str
    sets: int
    equal: int
    ours_stricter: int
    ours_more_permissive: int
    ours_more_permissive_explained_by_ceil_artifact: int
    both_uncertifiable: int
    correction_oracle_agreements: int
    pvalue_points_compared: int
    pvalue_points_equal: int
    pvalue_points_ceil_artifact: int
    pvalue_points_unexplained: int
    replica_matches_end_to_end: int

    @property
    def unexplained_more_permissive(self) -> int:
        return self.ours_more_permissive - self.ours_more_permissive_explained_by_ceil_artifact


def draw_specs(sets: int, tag: str) -> tuple[SetSpec, ...]:
    rng = np.random.default_rng(seed_from(f"mapie-differential|specs|{tag}"))
    return tuple(
        SetSpec(
            index=i,
            base_rate=float(rng.choice(BASE_RATES)),
            n=int(rng.choice(SIZES)),
            alpha=float(rng.choice(ALPHAS)),
            delta=float(rng.choice(DELTAS)),
            auroc=float(rng.uniform(*AUROC_RANGE)),
        )
        for i in range(sets)
    )


def _mapie() -> Any:
    import mapie.risk_control as rc
    from mapie.risk_control import methods

    rc.compute_hoeffding_bentkus_p_value = methods.compute_hoeffding_bentkus_p_value
    return rc


def _fixed_sequence(starts: int, *, preserve_order: bool) -> Any:
    """MAPIE's multi-start fixed-sequence procedure, optionally shielded from grid reversal.

    ``ltt_procedure`` reverses the grid when ``isinstance(fwer_method, FWERFixedSequenceTesting)``
    and the empirical risk looks decreasing. The wrapper is a different ``FWERProcedure`` subclass
    that delegates every step to a real ``FWERFixedSequenceTesting``, so MAPIE walks the grid in
    the order given, conservative first, exactly as §7 prescribes.
    """
    rc = _mapie()
    inner = rc.FWERFixedSequenceTesting(n_starts=starts)
    if not preserve_order:
        return inner

    class OrderPreservingFixedSequence(rc.FWERProcedure):  # type: ignore[misc,name-defined]
        def run(self, p_values: NDArray[np.float64], delta: float) -> NDArray[np.int64]:
            return np.asarray(inner.run(p_values, delta), dtype=np.int64)

        def _init_state(self, n_lambdas: int, delta: float) -> None:
            inner._init_state(n_lambdas, delta)

        def _select_next_hypothesis(self, p_values: NDArray[np.float64]) -> int | None:
            result = inner._select_next_hypothesis(p_values)
            return None if result is None else int(result)

        def _local_significance_levels(self) -> NDArray[np.float64]:
            return np.asarray(inner._local_significance_levels(), dtype=np.float64)

        def _update_on_reject(self, hypothesis_index: int) -> None:
            inner._update_on_reject(hypothesis_index)

    return OrderPreservingFixedSequence()


def _predict_proba(x: Any) -> NDArray[np.float64]:
    p = np.asarray(x, dtype=np.float64).ravel()
    return np.column_stack([1.0 - p, p])


def _risk_object(risk: RiskDefinition) -> Any:
    rc = _mapie()
    if risk is RiskDefinition.MARGINAL:
        return rc.BinaryRisk(
            risk_occurrence=lambda yt, yp: (yt == 1) & (yp == 1),
            risk_condition=lambda yt, _yp: np.ones_like(yt, dtype=bool),
            higher_is_better=False,
        )
    return rc.BinaryRisk(
        risk_occurrence=lambda yt, yp: (yt == 1) & (yp == 1),
        risk_condition=lambda _yt, yp: yp == 1,
        higher_is_better=False,
    )


def mapie_end_to_end(
    scores: NDArray[np.float64],
    labels: NDArray[np.int64],
    alpha: float,
    delta: float,
    *,
    risk: RiskDefinition,
    starts: int,
) -> tuple[float | None, NDArray[np.float64]]:
    """MAPIE's most permissive valid threshold and its p-values on our grid, or (None, p)."""
    rc = _mapie()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        controller = rc.BinaryClassificationController(
            predict_function=_predict_proba,
            risk=_risk_object(risk),
            target_level=alpha,
            confidence_level=1.0 - delta,
            best_predict_param_choice=_risk_object(risk),
            list_predict_params=np.asarray(GRID, dtype=np.float64),
            fwer_method=_fixed_sequence(starts, preserve_order=risk is RiskDefinition.SELECTIVE),
        )
        controller.calibrate(scores.reshape(-1, 1), labels)
    valid = np.asarray(controller.valid_predict_params, dtype=np.float64)
    pvalues = np.asarray(controller.p_values, dtype=np.float64).reshape(len(GRID), -1)[:, 0]
    return (float(valid.min()) if valid.size else None), pvalues


def compare_set(
    spec: SetSpec, *, risk: RiskDefinition, starts: int, rng: np.random.Generator
) -> SetOutcome:
    rc = _mapie()
    model = BinormalModel(spec.base_rate, spec.auroc)
    scores, labels = model.sample(rng, spec.n)
    ours = learn_then_test(scores, labels, spec.alpha, spec.delta, risk=risk, starts=starts)
    our_p = np.asarray([pt.pvalue for pt in ours.path])
    our_rejected = np.asarray([pt.rejected for pt in ours.path])

    # Layer 1: MAPIE's correction on our p-values.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mapie_rejected_idx = np.asarray(
            rc.control_fwer(our_p, spec.delta, rc.FWERFixedSequenceTesting(n_starts=starts)),
            dtype=np.int64,
        )
    mapie_rejected = np.zeros(len(GRID), dtype=bool)
    mapie_rejected[mapie_rejected_idx] = True
    correction_agrees = bool(np.array_equal(mapie_rejected, our_rejected))

    # Layer 2: MAPIE's p-values on the same counts, with the ceil artifact accounted for.
    cleared = np.asarray([pt.cleared for pt in ours.path], dtype=np.int64)
    errors = np.asarray([pt.errors for pt in ours.path], dtype=np.int64)
    trials = cleared if risk is RiskDefinition.SELECTIVE else np.full_like(cleared, spec.n)
    testable = trials > 0
    r_hat = np.where(testable, errors / np.maximum(trials, 1), 1.0)
    n_obs = np.where(testable, trials, -1).astype(np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mapie_p = np.asarray(
            rc.compute_hoeffding_bentkus_p_value(r_hat, n_obs, spec.alpha, binary=True)
        ).reshape(len(GRID), -1)[:, 0]
    ceil_count = np.ceil(n_obs * r_hat)
    artifact = testable & (ceil_count != errors)
    equal = testable & ~artifact & np.isclose(mapie_p, our_p, rtol=1e-9, atol=0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        hoeffding = np.exp(
            -n_obs
            * (
                np.where(r_hat > 0, r_hat * np.log(r_hat / spec.alpha), 0.0)
                + np.where(r_hat < 1, (1 - r_hat) * np.log((1 - r_hat) / (1 - spec.alpha)), 0.0)
            )
        )
        hoeffding = np.where(r_hat >= spec.alpha, 1.0, hoeffding)
    bumped = binom.cdf(errors + 1, np.maximum(trials, 1), spec.alpha)
    artifact_explained = artifact & np.isclose(
        mapie_p, np.minimum(hoeffding, bumped), rtol=1e-9, atol=0.0
    )
    unexplained = int((testable & ~equal & ~artifact_explained).sum())

    # Layer 3: MAPIE end to end, and a replica of its walk on its own p-values.
    mapie_threshold, mapie_p_e2e = mapie_end_to_end(
        scores, labels, spec.alpha, spec.delta, risk=risk, starts=starts
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        replica_idx = np.asarray(
            rc.control_fwer(
                np.nan_to_num(mapie_p, nan=1.0),
                spec.delta,
                rc.FWERFixedSequenceTesting(n_starts=starts),
            ),
            dtype=np.int64,
        )
    replica_threshold = float(GRID[int(replica_idx.max())]) if replica_idx.size else None
    replica_matches = replica_threshold == mapie_threshold and bool(
        np.allclose(np.nan_to_num(mapie_p_e2e, nan=1.0), np.nan_to_num(mapie_p, nan=1.0), rtol=1e-9)
    )

    if ours.threshold is None and mapie_threshold is None:
        relation = "both_uncertifiable"
    elif ours.threshold is None:
        relation = "ours_stricter"
    elif mapie_threshold is None or ours.threshold < mapie_threshold:
        relation = "ours_more_permissive"
    elif ours.threshold == mapie_threshold:
        relation = "equal"
    else:
        relation = "ours_stricter"

    return SetOutcome(
        spec=spec,
        risk=risk.value,
        starts=starts,
        ours=ours.threshold,
        mapie=mapie_threshold,
        relation=relation,
        correction_oracle_agrees=correction_agrees,
        pvalue_points_compared=int(testable.sum()),
        pvalue_points_equal=int(equal.sum()),
        pvalue_points_ceil_artifact=int(artifact_explained.sum()),
        pvalue_points_unexplained=unexplained,
        replica_matches_end_to_end=replica_matches,
    )


def summarize_block(outcomes: list[SetOutcome], *, risk: str, starts: int) -> BlockSummary:
    more = [o for o in outcomes if o.relation == "ours_more_permissive"]
    oracle = (
        "BinaryClassificationController + FWERFixedSequenceTesting (stock)"
        if risk == RiskDefinition.MARGINAL.value
        else "BinaryClassificationController + FWERFixedSequenceTesting behind an "
        "order-preserving wrapper (MAPIE would otherwise reverse the grid)"
    )
    return BlockSummary(
        risk=risk,
        starts=starts,
        mapie_end_to_end=oracle,
        sets=len(outcomes),
        equal=sum(o.relation == "equal" for o in outcomes),
        ours_stricter=sum(o.relation == "ours_stricter" for o in outcomes),
        ours_more_permissive=len(more),
        ours_more_permissive_explained_by_ceil_artifact=sum(o.explained for o in more),
        both_uncertifiable=sum(o.relation == "both_uncertifiable" for o in outcomes),
        correction_oracle_agreements=sum(o.correction_oracle_agrees for o in outcomes),
        pvalue_points_compared=sum(o.pvalue_points_compared for o in outcomes),
        pvalue_points_equal=sum(o.pvalue_points_equal for o in outcomes),
        pvalue_points_ceil_artifact=sum(o.pvalue_points_ceil_artifact for o in outcomes),
        pvalue_points_unexplained=sum(o.pvalue_points_unexplained for o in outcomes),
        replica_matches_end_to_end=sum(o.replica_matches_end_to_end for o in outcomes),
    )


def run_differential(
    sets: int = SETS,
    *,
    risks: tuple[RiskDefinition, ...] = (RiskDefinition.MARGINAL, RiskDefinition.SELECTIVE),
    starts_options: tuple[int, ...] = STARTS_OPTIONS,
    tag: str = "v1",
) -> tuple[list[BlockSummary], list[SetOutcome]]:
    specs = draw_specs(sets, tag)
    summaries: list[BlockSummary] = []
    outcomes: list[SetOutcome] = []
    for risk in risks:
        for starts in starts_options:
            rng = np.random.default_rng(seed_from(f"mapie-differential|{tag}|{risk}|{starts}"))
            block = [compare_set(spec, risk=risk, starts=starts, rng=rng) for spec in specs]
            outcomes.extend(block)
            summaries.append(summarize_block(block, risk=risk.value, starts=starts))
    return summaries, outcomes


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def build_report(
    summaries: list[BlockSummary], outcomes: list[SetOutcome], sets: int
) -> dict[str, Any]:
    disagreements = [
        asdict(o) for o in outcomes if o.relation == "ours_more_permissive" or not o.explained
    ]
    return {
        "study": "mapie-differential",
        "format_version": 1,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "clearance_version": __version__,
        "mapie_version": package_version("mapie"),
        "generated_from_commit": git_commit(),
        "sets": sets,
        "draw": {
            "base_rates": list(BASE_RATES),
            "sizes": list(SIZES),
            "alphas": list(ALPHAS),
            "deltas": list(DELTAS),
            "auroc_range": list(AUROC_RANGE),
        },
        "grid": {"size": len(GRID), "first": GRID[0], "last": GRID[-1], "step": 0.01},
        "blocks": [
            asdict(s) | {"unexplained_more_permissive": s.unexplained_more_permissive}
            for s in summaries
        ],
        "disagreements": disagreements,
        "verdict": {
            "ours_ever_more_permissive_like_for_like": any(
                s.unexplained_more_permissive > 0 for s in summaries
            ),
            "all_correction_oracle_agree": all(
                s.correction_oracle_agreements == s.sets for s in summaries
            ),
            "all_pvalue_discrepancies_are_ceil_artifact": all(
                s.pvalue_points_unexplained == 0 for s in summaries
            ),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sets", type=int, default=SETS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    summaries, outcomes = run_differential(args.sets)
    report = build_report(summaries, outcomes, args.sets)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["blocks"], indent=2))
    print(json.dumps(report["verdict"], indent=2))
    print(f"wrote {args.out}", file=sys.stderr)
    verdict = report["verdict"]
    ok = (
        not verdict["ours_ever_more_permissive_like_for_like"]
        and verdict["all_correction_oracle_agree"]
        and verdict["all_pvalue_discrepancies_are_ceil_artifact"]
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

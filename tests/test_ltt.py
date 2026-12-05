"""Phase 1.2: fixed-sequence LTT — exactness, resplit validity, MAPIE differential, non-monotone."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest
from bench.sim import ltt_resplit
from bench.sim.generate import BinormalModel, NonMonotoneModel, seed_from
from bench.sim.ltt_resplit import Cell, max_violations_allowed, run_cell, sign_changes
from bench.sim.mapie_differential import run_differential
from hypothesis import given, settings
from hypothesis import strategies as st

from clearance.config import RiskDefinition
from clearance.errors import AssumptionViolationError
from clearance.stats.binomial import exact_pvalue
from clearance.stats.ltt import (
    DEFAULT_STARTS,
    GRID,
    counts_on_grid,
    counts_on_grid_batch,
    learn_then_test,
    learn_then_test_batch,
    pvalues_on_grid,
    rejections_batch,
    start_positions,
    threshold_indices,
)

pairs = st.lists(
    st.tuples(st.floats(min_value=0.0, max_value=1.0), st.integers(min_value=0, max_value=1)),
    min_size=0,
    max_size=80,
)


# --- the committed grid and the starts -------------------------------------------------


def test_grid_is_the_committed_one() -> None:
    assert len(GRID) == 101
    assert GRID[0] == 1.0
    assert GRID[-1] == 0.0
    assert all(a > b for a, b in itertools.pairwise(GRID))
    assert tuple(round(1.0 - i / 100, 2) for i in range(101)) == GRID


def test_start_positions() -> None:
    assert start_positions(101, 1) == (0,)
    assert start_positions(101, 4) == (0, 25, 50, 75)
    assert start_positions(101, 101) == tuple(range(101))
    assert [GRID[i] for i in start_positions(101, DEFAULT_STARTS)] == [1.0, 0.75, 0.5, 0.25]
    with pytest.raises(AssumptionViolationError):
        start_positions(101, 0)
    with pytest.raises(AssumptionViolationError):
        start_positions(101, 102)


# --- counts -----------------------------------------------------------------------------


@given(pairs)
@settings(max_examples=200, deadline=None)
def test_counts_on_grid_match_brute_force(data: list[tuple[float, int]]) -> None:
    scores = np.asarray([s for s, _ in data], dtype=np.float64)
    labels = np.asarray([y for _, y in data], dtype=np.int64)
    cleared, errors = counts_on_grid(scores, labels)
    for j, lam in enumerate(GRID):
        mask = scores >= lam
        assert cleared[j] == int(mask.sum())
        assert errors[j] == int(labels[mask].sum())
    batch_cleared, batch_errors = counts_on_grid_batch(scores.reshape(1, -1), labels.reshape(1, -1))
    assert np.array_equal(batch_cleared[0], cleared)
    assert np.array_equal(batch_errors[0], errors)


def test_batch_matches_single_for_every_option() -> None:
    rng = np.random.default_rng(seed_from("test|batch-vs-single"))
    model = BinormalModel(0.1, 0.85)
    scores, labels = model.sample_many(rng, 40, 300)
    for risk in RiskDefinition:
        for starts in (1, DEFAULT_STARTS, 101):
            for kind in ("exact", "hoeffding_bentkus"):
                batch = learn_then_test_batch(
                    scores, labels, 0.05, 0.05, risk=risk, starts=starts, pvalue_kind=kind
                )
                for row in range(scores.shape[0]):
                    single = learn_then_test(
                        scores[row],
                        labels[row],
                        0.05,
                        0.05,
                        risk=risk,
                        starts=starts,
                        pvalue_kind=kind,
                    )
                    expected = -1 if single.threshold is None else GRID.index(single.threshold)
                    assert batch[row] == expected, (risk, starts, kind, row)


# --- the procedure itself ---------------------------------------------------------------


def test_single_start_is_a_prefix_walk_and_cannot_start_on_a_continuous_score() -> None:
    rng = np.random.default_rng(seed_from("test|single-start"))
    scores, labels = BinormalModel(0.05, 0.9).sample(rng, 1000)
    result = learn_then_test(scores, labels, 0.05, 0.05, starts=1)
    # §7 as written: λ = 1.00 clears nothing, p = 1, the walk stops before it starts.
    assert result.path[0].cleared == 0
    assert result.path[0].pvalue == 1.0
    assert not result.path[0].rejected
    assert result.threshold is None
    # With the default starts the same data certifies, and the rejected set is a union of prefixes
    # beginning at the start positions.
    result = learn_then_test(scores, labels, 0.05, 0.05)
    assert result.threshold is not None
    rejected = [pt.rejected for pt in result.path]
    origins = set(start_positions(len(GRID), DEFAULT_STARTS))
    for i, flag in enumerate(rejected):
        if flag and i not in origins:
            assert rejected[i - 1], "a rejection must be reached by a walk from a start"
    assert result.threshold == min(result.rejected_thresholds)
    assert result.level == pytest.approx(0.05 / DEFAULT_STARTS)


def test_marginal_risk_is_never_stricter_than_selective_on_the_same_data() -> None:
    rng = np.random.default_rng(seed_from("test|marginal-vs-selective"))
    for _ in range(20):
        scores, labels = BinormalModel(0.1, 0.85).sample(rng, 500)
        cleared, errors = counts_on_grid(scores, labels)
        p_sel = pvalues_on_grid(
            cleared, errors, 500, 0.05, risk=RiskDefinition.SELECTIVE, kind="exact"
        )
        p_mar = pvalues_on_grid(
            cleared, errors, 500, 0.05, risk=RiskDefinition.MARGINAL, kind="exact"
        )
        assert np.all(p_mar <= p_sel + 1e-15)
        sel = learn_then_test(scores, labels, 0.05, 0.05, risk=RiskDefinition.SELECTIVE)
        mar = learn_then_test(scores, labels, 0.05, 0.05, risk=RiskDefinition.MARGINAL)
        if sel.threshold is not None:
            assert mar.threshold is not None
            assert mar.threshold <= sel.threshold


def test_zero_error_boundary_is_derived_not_typed() -> None:
    """All scores 1.0 and all correct: certified at the smallest m with (1-α)^m ≤ level."""
    for starts in (1, DEFAULT_STARTS):
        alpha, delta = 0.005, 0.05
        level = delta / starts
        m_min = math.ceil(math.log(level) / math.log(1 - alpha))
        assert exact_pvalue(0, m_min, alpha) <= level < exact_pvalue(0, m_min - 1, alpha)
        certified = learn_then_test([1.0] * m_min, [0] * m_min, alpha, delta, starts=starts)
        assert certified.threshold == 0.0, "every λ clears everything, so the walk runs to 0.00"
        refused = learn_then_test(
            [1.0] * (m_min - 1), [0] * (m_min - 1), alpha, delta, starts=starts
        )
        assert refused.threshold is None
        if starts == 1:
            assert m_min == 598  # the §2 Demo-3 figure, corrected from 599 in Phase 1.1


def test_bonferroni_is_one_start_per_grid_point() -> None:
    rng = np.random.default_rng(seed_from("test|bonferroni"))
    p = rng.random((30, len(GRID)))
    rejected = rejections_batch(p, 0.05, len(GRID))
    assert np.array_equal(rejected, p <= 0.05 / len(GRID))
    idx = threshold_indices(rejected)
    for row in range(30):
        hits = np.flatnonzero(rejected[row])
        assert idx[row] == (hits.max() if hits.size else -1)


def test_result_bookkeeping() -> None:
    result = learn_then_test([1.0] * 100 + [0.0] * 5, [0] * 100 + [1] * 5, 0.05, 0.05, starts=1)
    assert result.certified
    assert result.threshold == 0.01
    assert result.cleared_at_threshold == 100
    assert result.errors_at_threshold == 0
    assert (result.n, result.starts, result.pvalue_kind) == (105, 1, "exact")
    assert (result.path[-1].cleared, result.path[-1].errors) == (105, 5)
    assert not result.path[-1].rejected


def test_hoeffding_bentkus_option_is_never_tighter_than_exact() -> None:
    rng = np.random.default_rng(seed_from("test|hb-option"))
    scores, labels = BinormalModel(0.1, 0.8).sample_many(rng, 20, 400)
    cleared, errors = counts_on_grid_batch(scores, labels)
    for risk in RiskDefinition:
        exact = pvalues_on_grid(cleared, errors, 400, 0.05, risk=risk, kind="exact")
        hb = pvalues_on_grid(cleared, errors, 400, 0.05, risk=risk, kind="hoeffding_bentkus")
        assert np.all(hb >= exact - 1e-12)
        assert np.all((exact <= 1.0) & (exact >= 0.0))


def test_input_validation() -> None:
    with pytest.raises(AssumptionViolationError):
        learn_then_test([0.5, 1.5], [0, 0], 0.05, 0.05)
    with pytest.raises(AssumptionViolationError):
        learn_then_test([0.5, 0.5], [0, 2], 0.05, 0.05)
    with pytest.raises(AssumptionViolationError):
        learn_then_test([0.5], [0, 0], 0.05, 0.05)
    with pytest.raises(AssumptionViolationError):
        learn_then_test([0.5], [0], 0.0, 0.05)
    with pytest.raises(AssumptionViolationError):
        learn_then_test([0.5], [0], 0.05, 1.0)
    with pytest.raises(AssumptionViolationError):
        learn_then_test([0.5], [0], 0.05, 0.05, grid=(0.5, 0.5))
    with pytest.raises(AssumptionViolationError):
        learn_then_test([0.5], [0], 0.05, 0.05, starts=0)
    with pytest.raises(AssumptionViolationError):
        learn_then_test_batch(np.zeros((2, 3)), np.zeros((3, 2), dtype=np.int64), 0.05, 0.05)
    empty = learn_then_test([], [], 0.05, 0.05)
    assert empty.threshold is None
    assert empty.n == 0


# --- verify (a): resplit validity on the reduced grid ------------------------------------


def test_resplit_validity_binormal_quick_grid() -> None:
    cells = ltt_resplit.quick_cells()
    results = [run_cell(cell, 2000, family_size=len(cells)) for cell in cells]
    failures = [r for r in results if not r.passed]
    assert not failures, [(r.cell.tag, r.violations, r.max_violations_allowed) for r in failures]
    for r in results:
        assert r.max_violations_allowed == max_violations_allowed(2000, r.cell.delta, len(cells))
        assert r.violation_rate <= r.cell.delta + (r.max_violations_allowed / 2000 - r.cell.delta)
    # Power sanity: the easy cell certifies most of the time.
    easy = next(
        r for r in results if r.cell.n == 1000 and r.cell.alpha == 0.05 and r.cell.base_rate == 0.05
    )
    assert easy.certified / easy.resplits > 0.5


# --- verify (c): non-monotone selective risk --------------------------------------------


def test_non_monotone_risk_curve_and_validity() -> None:
    model = NonMonotoneModel(0.05)
    curve = model.selective_risk_on_grid(GRID)
    assert sign_changes(curve) >= 2, "the scorer must rise, fall and rise again"
    cells = (
        Cell("non_monotone", 0.05, 1000, 0.05, 0.05, None, DEFAULT_STARTS),
        Cell("non_monotone", 0.05, 3000, 0.05, 0.05, None, DEFAULT_STARTS),
        Cell("non_monotone", 0.03, 1000, 0.05, 0.10, None, DEFAULT_STARTS),
    )
    results = [run_cell(cell, 2000, family_size=len(cells)) for cell in cells]
    for r in results:
        assert r.passed, (r.cell.tag, r.violations, r.max_violations_allowed)


# --- verify (b): the MAPIE differential -------------------------------------------------


@pytest.mark.mandatory
def test_mapie_differential_500_sets() -> None:
    summaries, _ = run_differential(500)
    assert {(s.risk, s.starts) for s in summaries} == {
        ("marginal", 1),
        ("marginal", DEFAULT_STARTS),
        ("selective", 1),
        ("selective", DEFAULT_STARTS),
    }
    for s in summaries:
        assert s.sets == 500
        assert s.correction_oracle_agreements == 500, s
        assert s.replica_matches_end_to_end == 500, s
        assert s.pvalue_points_unexplained == 0, s
        assert s.unexplained_more_permissive == 0, s
        assert s.pvalue_points_equal + s.pvalue_points_ceil_artifact == s.pvalue_points_compared
    marginal_default = next(
        s for s in summaries if s.risk == "marginal" and s.starts == DEFAULT_STARTS
    )
    assert marginal_default.equal > 0


# --- the committed study results feed the Phase 1 gate document --------------------------


def test_committed_results_match_the_code(repo_root: Path) -> None:
    resplit = json.loads((repo_root / "bench/results/ltt-resplit.json").read_text())
    assert resplit["study"] == "ltt-resplit"
    assert resplit["quick"] is False
    assert resplit["resplits"] == ltt_resplit.RESPLITS == 2000
    assert resplit["default_starts"] == DEFAULT_STARTS
    assert resplit["grid"] == {"size": 101, "first": 1.0, "last": 0.0, "step": 0.01}
    assert resplit["starts_sweep"]["starts"] == list(ltt_resplit.STARTS_SWEEP)
    for block in ("binormal", "starts_sweep", "non_monotone"):
        cells = resplit[block]["cells"]
        assert cells, block
        assert all(c["passed"] for c in cells), block
        assert resplit[block]["summary"]["cells_passed"] == len(cells)
    assert len(resplit["binormal"]["cells"]) == len(ltt_resplit.binormal_cells())
    assert all(v >= 2 for v in resplit["non_monotone"]["risk_curve_sign_changes"].values())
    # One start never certifies a continuous score; the default does.
    sweep = resplit["starts_sweep"]["cells"]
    assert len(sweep) == len(ltt_resplit.starts_sweep_cells())
    assert all(c["certified"] == 0 for c in sweep if c["starts"] == 1)
    assert any(c["certified"] > 0 for c in sweep if c["starts"] == DEFAULT_STARTS)
    assert resplit["starts_sweep"]["summary"]["recommended_starts"] == DEFAULT_STARTS

    mapie = json.loads((repo_root / "bench/results/mapie-differential.json").read_text())
    assert mapie["sets"] == 500
    assert mapie["verdict"]["ours_ever_more_permissive_like_for_like"] is False
    assert mapie["verdict"]["all_correction_oracle_agree"] is True
    assert mapie["verdict"]["all_pvalue_discrepancies_are_ceil_artifact"] is True

"""Phase 5: the generator hits its targets and repeats byte for byte; each baseline behaves as
its textbook says on a canonical case; the metrics carry automation and violation together."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from bench.sim import run_sim
from bench.sim.baselines import (
    METHOD_IDS,
    READ_SHARE,
    Calibration,
    b5_pooled_ltt,
    b6_tuned_no_floor,
    b7_clearance,
    run_all,
)
from bench.sim.generate import (
    ROLE_NAMES,
    SHIFT_FACTOR,
    VENDOR_THRESHOLD,
    VERBALIZED_SHARE_ABOVE_VENDOR,
    ActionModel,
    empirical_auroc,
    latent_of_verbalized,
    seed_from,
    verbalize,
)
from bench.sim.metrics import Runtime, evaluate
from bench.sim.plots import Chart, Series, render

TARGET = ROLE_NAMES.index("target")


def draw(
    model: ActionModel, *, resplits: int, n: int, tag: str, runtime: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed_from(tag))
    return model.sample_many(rng, resplits, n, runtime=runtime)


# --- 5.1 the generator --------------------------------------------------------------------------


@pytest.mark.parametrize(("mu", "auroc"), [(0.02, 0.6), (0.05, 0.75), (0.2, 0.9)])
def test_streams_have_the_requested_mu_and_auroc(mu: float, auroc: float) -> None:
    model = ActionModel(base_rate=mu, auroc=auroc)
    scores, labels, verbalized = draw(model, resplits=200, n=1000, tag=f"t|gen|{mu}|{auroc}")
    assert scores.shape == labels.shape == verbalized.shape == (200, 1000, 3)
    for k in range(3):
        assert labels[:, :, k].mean() == pytest.approx(mu, abs=0.004)
        got = empirical_auroc(scores[:, :, k].ravel(), labels[:, :, k].ravel())
        assert got == pytest.approx(auroc, abs=0.01)
    v_auroc = empirical_auroc(verbalized[:, :, TARGET].ravel(), labels[:, :, TARGET].ravel())
    assert v_auroc == pytest.approx(model.verbalized_auroc, abs=0.015)
    correct = verbalized[labels == 0]
    assert float((correct >= VENDOR_THRESHOLD).mean()) == pytest.approx(
        VERBALIZED_SHARE_ABOVE_VENDOR, abs=0.01
    )
    assert verbalized.min() >= 0.70
    assert verbalized.max() <= 1.0


def test_target_only_correlated_and_shift_match_their_closed_forms() -> None:
    model = ActionModel(
        base_rate=0.1, auroc=0.75, profile="target_only", correlated=True, shift=True
    )
    _, labels, _ = draw(model, resplits=200, n=1000, tag="t|gen|closed")
    _, r_labels, _ = draw(model, resplits=200, n=1000, tag="t|gen|closed|rt", runtime=True)
    expected = model.marginal_rates()
    assert expected[TARGET] == pytest.approx(0.05 + 0.95 * 0.1)
    assert expected[1] == pytest.approx(0.05 + 0.95 * 0.01)
    for k in range(3):
        assert labels[:, :, k].mean() == pytest.approx(expected[k], abs=0.005)
    runtime_expected = model.marginal_rates(runtime=True)
    assert runtime_expected[TARGET] == pytest.approx(0.05 + 0.95 * 0.1 * SHIFT_FACTOR)
    for k in range(3):
        assert r_labels[:, :, k].mean() == pytest.approx(runtime_expected[k], abs=0.005)
    # the common cause makes whole actions wrong: all three wrong far more often than independence
    all_wrong = float(labels.all(axis=2).mean())
    assert all_wrong > 0.04


def test_regeneration_is_byte_identical() -> None:
    model = ActionModel(base_rate=0.05, auroc=0.75, correlated=True)
    first = draw(model, resplits=50, n=500, tag="t|gen|bytes")
    second = draw(model, resplits=50, n=500, tag="t|gen|bytes")
    for a, b in zip(first, second, strict=True):
        assert hashlib.sha256(a.tobytes()).hexdigest() == hashlib.sha256(b.tobytes()).hexdigest()
    other = draw(model, resplits=50, n=500, tag="t|gen|bytes|2")
    assert not np.array_equal(first[0], other[0])


def test_true_risk_matches_the_empirical_selective_error_on_both_scales() -> None:
    model = ActionModel(base_rate=0.1, auroc=0.8, shift=True)
    scores, labels, verbalized = draw(model, resplits=1, n=400_000, tag="t|gen|risk", runtime=True)
    s, wrong, v = scores[0, :, TARGET], labels[0, :, TARGET], verbalized[0, :, TARGET]
    for threshold in (0.3, 0.6):
        cleared = s >= threshold
        assert wrong[cleared].mean() == pytest.approx(model.true_risk(TARGET, threshold), abs=0.004)
        assert cleared.mean() == pytest.approx(model.true_automation(TARGET, threshold), abs=0.004)
    for threshold in (0.85, 0.95):
        cleared = v >= threshold
        got = model.true_risk(TARGET, threshold, scale="verbalized")
        assert wrong[cleared].mean() == pytest.approx(got, abs=0.004)
    assert latent_of_verbalized(0.7) == 0.0
    assert latent_of_verbalized(1.0) == 1.0
    assert verbalize(np.asarray([latent_of_verbalized(0.9)]))[0] == pytest.approx(0.9)


# --- 5.2 the baselines on a canonical case -------------------------------------------------------


@pytest.fixture(scope="module")
def canonical() -> tuple[ActionModel, Calibration, Runtime]:
    model = ActionModel(base_rate=0.05, auroc=0.9)
    scores, labels, verbalized = draw(model, resplits=200, n=1000, tag="t|canon|cal")
    r = draw(model, resplits=200, n=1000, tag="t|canon|rt", runtime=True)
    return model, Calibration(scores, labels, verbalized, alpha=0.05, delta=0.05), Runtime(*r)


def test_each_baseline_reproduces_its_textbook_behaviour(
    canonical: tuple[ActionModel, Calibration, Runtime],
) -> None:
    model, cal, runtime = canonical
    policies = run_all(cal)
    assert tuple(policies) == METHOD_IDS
    m = {k: evaluate(p, model, runtime, cal.alpha) for k, p in policies.items()}

    assert m["B0"].automation_rate == 0.0
    assert m["B0"].violation_rate == 0.0
    assert m["B1"].automation_rate == 1.0
    assert m["B1"].violation_rate == 0.0
    assert m["B2"].automation_rate == pytest.approx(READ_SHARE)
    assert policies["B3"].scale == "verbalized"
    assert policies["B3"].thresholds is not None
    assert (policies["B3"].thresholds == VENDOR_THRESHOLD).all()
    # all three stated confidences at or above 0.90: the product of the per-role shares
    above = (runtime.verbalized >= VENDOR_THRESHOLD).mean(axis=(0, 1))
    assert m["B3"].automation_rate == pytest.approx(float(np.prod(above)), abs=0.02)
    assert float(above[TARGET]) == pytest.approx(0.95 * VERBALIZED_SHARE_ABOVE_VENDOR, abs=0.03)
    assert policies["B4"].scale == "verbalized"
    assert policies["B4"].has_certificate
    b5 = policies["B5"].thresholds
    assert b5 is not None
    assert np.allclose(np.nan_to_num(b5[:, 0]), np.nan_to_num(b5[:, 1]))
    b6 = policies["B6"].thresholds
    assert b6 is not None
    assert not np.isnan(b6).any(), "B6 never says UNCERTIFIABLE"
    b7 = policies["B7"].thresholds
    assert b7 is not None
    assert m["B7"].certified_rate > 0.9
    assert m["B7"].violation_rate <= cal.delta
    assert m["B7"].automation_rate > 0.3
    assert m["B6"].automation_rate >= m["B7"].automation_rate


def test_b6_certifies_at_n_50_where_b7_refuses_and_pays_in_violations() -> None:
    model = ActionModel(base_rate=0.05, auroc=0.75)
    scores, labels, verbalized = draw(model, resplits=300, n=50, tag="t|small|cal")
    runtime = Runtime(*draw(model, resplits=300, n=1000, tag="t|small|rt", runtime=True))
    cal = Calibration(scores, labels, verbalized, alpha=0.01, delta=0.05)
    b7 = evaluate(b7_clearance(cal), model, runtime, cal.alpha)
    b6 = evaluate(b6_tuned_no_floor(cal), model, runtime, cal.alpha)
    assert b7.uncertifiable_rate == 1.0
    assert b7.automation_rate == 0.0
    assert b7.violation_rate == 0.0
    assert b6.uncertifiable_rate == 0.0
    assert b6.violation_rate > 0.5
    assert b6.automation_rate > 0.0


def test_pooled_threshold_lets_the_target_through_on_target_only_cells() -> None:
    model = ActionModel(base_rate=0.1, auroc=0.9, profile="target_only")
    scores, labels, verbalized = draw(model, resplits=200, n=2000, tag="t|strat|cal")
    runtime = Runtime(*draw(model, resplits=200, n=1000, tag="t|strat|rt", runtime=True))
    cal = Calibration(scores, labels, verbalized, alpha=0.05, delta=0.05)
    b5 = evaluate(b5_pooled_ltt(cal), model, runtime, cal.alpha)
    b7 = evaluate(b7_clearance(cal), model, runtime, cal.alpha)
    assert b5.certified_rate > 0.9
    assert b7.certified_rate > 0.9
    assert b5.target_violation > 0.5
    assert b7.target_violation <= cal.delta / 3 + 0.02
    target_risk = b5.role_true_risk[TARGET]
    assert target_risk is not None
    assert target_risk > cal.alpha


# --- 5.3 the metrics ----------------------------------------------------------------------------


def test_metrics_carry_automation_and_violation_together(
    canonical: tuple[ActionModel, Calibration, Runtime],
) -> None:
    model, cal, runtime = canonical
    for policy in run_all(cal).values():
        m = evaluate(policy, model, runtime, cal.alpha)
        assert m.automation_rate + m.review_load == pytest.approx(1.0)
        assert 0.0 <= m.violation_rate <= 1.0
        assert m.worst_role_violation == max(m.role_violation)
        assert m.target_violation == m.role_violation[TARGET]
        row = run_sim.metrics_row(m)
        assert len(row) == len(run_sim.METRIC_FIELDS)
        assert {"automation_rate", "violation_rate", "uncertifiable_rate"} <= set(
            run_sim.METRIC_FIELDS
        )
        assert json.dumps(row)  # serialisable


def test_run_cell_is_deterministic_and_round_trips(tmp_path: Path) -> None:
    cell = run_sim.Cell(0.05, 0.75, 200, 0.05, "uniform", False, False)
    a = run_sim.run_cell(cell, resplits=30, n_test=200)
    b = run_sim.run_cell(cell, resplits=30, n_test=200)
    a.pop("seconds")
    b.pop("seconds")
    assert a == b
    assert run_sim.Cell.from_json(a["cell"]) == cell
    assert abs(a["observed"]["mu"][TARGET] - a["expected"]["mu"][TARGET]) < 0.02
    out = tmp_path / "sim.json"
    assert (
        run_sim.main(
            ["--quick", "--resplits", "5", "--n-test", "50", "--workers", "1", "--out", str(out)]
        )
        == 0
    )
    payload = json.loads(out.read_text())
    assert payload["study"] == "sim"
    assert payload["subset"] == "quick"
    assert payload["provisioning_curve"] is None
    assert len(payload["cells"]) == len(run_sim.quick_cells())
    first = payload["cells"][0]
    metrics = run_sim.metrics_of(first, "B7")
    assert set(metrics) == set(run_sim.METRIC_FIELDS)
    assert len(run_sim.all_cells()) == 4 * 3 * 4 * 2 * 2 * 2 * 2


# --- 5.6 plots ----------------------------------------------------------------------------------


def test_svg_rendering_is_deterministic_and_well_formed() -> None:
    chart = Chart(
        title="t",
        subtitle="s",
        series=(
            Series("a", ((50.0, 0.1), (200.0, 0.5), (1000.0, 0.9)), "#257de0"),
            Series("b", ((50.0, 0.2), (200.0, 0.4), (1000.0, 0.8)), "#f47230", dashed=True),
        ),
        x_label="x",
        y_label="y",
        x_log=True,
    )
    svg = render(chart)
    assert svg == render(chart)
    assert svg.startswith("<svg")
    assert svg.rstrip().endswith("</svg>")
    assert svg.count("<polyline") == 2
    assert svg.count("<circle") == 6 + 0  # markers; legend uses lines for line series
    import xml.etree.ElementTree as ET

    ET.fromstring(svg)

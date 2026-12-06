"""Phase 9.3: the nightly simulation fails on a headline regression beyond the committed
thresholds (``bench/sim/headline_check.py`` and ``bench/sim/headline-thresholds.json``)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from bench.sim import headline_check as hc
from bench.sim.run_sim import METRIC_FIELDS

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def baseline() -> dict[str, Any]:
    thresholds = json.loads(hc.THRESHOLDS.read_text(encoding="utf-8"))
    data: dict[str, Any] = json.loads(
        (ROOT / "bench" / "results" / thresholds["baseline"]).read_text(encoding="utf-8")
    )
    return data


def test_the_committed_thresholds_are_the_baseline_minus_the_tolerance(
    baseline: dict[str, Any],
) -> None:
    committed = json.loads(hc.THRESHOLDS.read_text(encoding="utf-8"))
    assert hc.thresholds_from(baseline, committed["baseline"]) == committed


def test_the_baseline_has_no_regression(baseline: dict[str, Any]) -> None:
    t = json.loads(hc.THRESHOLDS.read_text(encoding="utf-8"))
    assert hc.regressions(hc.headlines(baseline), t) == []


def _doctor(sim: dict[str, Any], method: str, name: str, value: float, **where: object) -> None:
    """Overwrite one metric of one method in every matching cell (rows are columnar)."""
    column = METRIC_FIELDS.index(name)
    for cell in sim["cells"]:
        if all(cell["cell"][k] == v for k, v in where.items()):
            cell["metrics"][method][column] = value


def test_a_broken_guarantee_fails(baseline: dict[str, Any]) -> None:
    sim = copy.deepcopy(baseline)
    t = json.loads(hc.THRESHOLDS.read_text(encoding="utf-8"))
    shift_off = next(c for c in sim["cells"] if not c["cell"]["shift"])["cell"]
    _doctor(sim, "B7", "violation_rate", 0.2, tag=shift_off["tag"])
    found = hc.regressions(hc.headlines(sim), t)
    assert any(line.startswith("guarantee: B7 exceeds δ in 1 shift-off cell") for line in found)


def test_a_lost_stratification_gap_fails(baseline: dict[str, Any]) -> None:
    sim = copy.deepcopy(baseline)
    t = json.loads(hc.THRESHOLDS.read_text(encoding="utf-8"))
    _doctor(sim, "B5", "target_violation", 0.0, profile="target_only")
    found = hc.regressions(hc.headlines(sim), t)
    assert found == [line for line in found if line.startswith("stratification:")]
    assert len(found) == 1


def test_buying_the_guarantee_by_refusing_everything_fails(baseline: dict[str, Any]) -> None:
    sim = copy.deepcopy(baseline)
    t = json.loads(hc.THRESHOLDS.read_text(encoding="utf-8"))
    _doctor(sim, "B7", "automation_rate", 0.0)
    assert [line.split(":")[0] for line in hc.regressions(hc.headlines(sim), t)] == ["price"]


def test_a_quick_run_is_refused(baseline: dict[str, Any]) -> None:
    sim = copy.deepcopy(baseline)
    sim["subset"] = "quick"
    with pytest.raises(SystemExit, match="needs a full run"):
        hc.headlines(sim)

"""Phase 1.6: the shift monitor detects an injected shift and its false-fire rate is measured."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from bench.sim import shift_check

from clearance.config import ShiftMonitorConfig
from clearance.errors import AssumptionViolationError
from clearance.model.calls import ArgumentRole
from clearance.stats.shift import MIN_CALIBRATION, RoleShiftMonitors, ShiftMonitor, ks_check
from clearance.stats.synthetic import BinormalModel, seed_from


def test_monitor_fires_on_an_injected_0_15_shift_within_one_window() -> None:
    rng = np.random.default_rng(seed_from("test|shift-detect"))
    model = BinormalModel(0.05, 0.85)
    calibration, _ = model.sample(rng, 1000)
    monitor = ShiftMonitor(ArgumentRole.TARGET, calibration, window=200, alpha_shift=0.01)
    runtime, _ = model.sample(rng, 200)
    checks = monitor.observe_many(np.clip(runtime - 0.15, 0.0, 1.0))
    assert len(checks) == 1
    check = checks[0]
    assert check.fired
    assert check.recommendation == "RECERTIFY"
    assert check.window_index == 0
    assert check.window_size == 200
    assert check.n_calibration == 1000
    assert check.pvalue <= 0.01
    assert monitor.fired
    assert monitor.pending == 0


def test_windows_are_fixed_and_non_overlapping() -> None:
    rng = np.random.default_rng(seed_from("test|shift-windows"))
    model = BinormalModel(0.05, 0.85)
    calibration, _ = model.sample(rng, 500)
    monitor = ShiftMonitor(ArgumentRole.CONTENT, calibration, window=50, alpha_shift=0.01)
    runtime, _ = model.sample(rng, 175)
    checks = monitor.observe_many(runtime)
    assert [c.window_index for c in checks] == [0, 1, 2]
    assert monitor.pending == 25
    assert len(monitor.checks) == 3
    assert monitor.observe(0.5) is None
    assert monitor.pending == 26


def test_false_fire_rate_on_a_stable_stream_is_near_alpha_shift() -> None:
    rng = np.random.default_rng(seed_from("test|shift-stable"))
    model = BinormalModel(0.10, 0.95)
    fired = 0
    windows = 1000
    for _ in range(windows):
        calibration, _ = model.sample(rng, 1000)
        runtime, _ = model.sample(rng, 200)
        fired += int(ks_check(calibration, runtime, 0.01)[2])
    rate = fired / windows
    # Bin(1000, 0.01) has sd ≈ 3.1 fires; stay within 4 sd of the declared level.
    assert rate <= 0.01 + 4 * (0.01 * 0.99 / windows) ** 0.5, rate


def test_from_config_and_role_container() -> None:
    rng = np.random.default_rng(seed_from("test|shift-config"))
    config = ShiftMonitorConfig(enabled=True, window=100, alpha_shift=0.05)
    calibration = {
        ArgumentRole.TARGET: BinormalModel(0.05, 0.9).sample(rng, 300)[0],
        ArgumentRole.CONTENT: BinormalModel(0.10, 0.8).sample(rng, 300)[0],
    }
    monitors = RoleShiftMonitors(calibration, config)
    assert monitors.roles == (ArgumentRole.TARGET, ArgumentRole.CONTENT)
    assert monitors.monitor(ArgumentRole.TARGET).window == 100
    assert monitors.monitor(ArgumentRole.TARGET).alpha_shift == 0.05
    assert list(monitors.fired_roles) == []
    with pytest.raises(AssumptionViolationError):
        monitors.observe(ArgumentRole.CREDENTIAL, 0.9)
    shifted = np.clip(BinormalModel(0.10, 0.8).sample(rng, 100)[0] - 0.3, 0.0, 1.0)
    for s in shifted:
        monitors.observe(ArgumentRole.CONTENT, float(s))
    assert list(monitors.fired_roles) == [ArgumentRole.CONTENT]
    with pytest.raises(AssumptionViolationError):
        RoleShiftMonitors(calibration, ShiftMonitorConfig(enabled=False))


def test_monitor_refuses_what_it_cannot_judge() -> None:
    few = np.linspace(0.1, 0.9, MIN_CALIBRATION - 1)
    with pytest.raises(AssumptionViolationError):
        ShiftMonitor(ArgumentRole.TARGET, few, window=200, alpha_shift=0.01)
    enough = np.linspace(0.1, 0.9, 200)
    with pytest.raises(AssumptionViolationError):
        ShiftMonitor(ArgumentRole.TARGET, enough, window=5, alpha_shift=0.01)
    with pytest.raises(AssumptionViolationError):
        ShiftMonitor(ArgumentRole.TARGET, enough, window=50, alpha_shift=0.0)
    with pytest.raises(AssumptionViolationError):
        ShiftMonitor(ArgumentRole.TARGET, np.asarray([1.5] * 50), window=50, alpha_shift=0.01)
    monitor = ShiftMonitor(ArgumentRole.TARGET, enough, window=50, alpha_shift=0.01)
    with pytest.raises(AssumptionViolationError):
        monitor.observe(1.2)
    with pytest.raises(AssumptionViolationError):
        monitor.observe(float("nan"))


def test_committed_shift_results_match_the_code(repo_root: Path) -> None:
    study = json.loads((repo_root / "bench/results/shift-check.json").read_text())
    assert study["study"] == "shift-check"
    assert study["window"] == shift_check.WINDOW == 200
    assert study["alpha_shift"] == shift_check.ALPHA_SHIFT
    assert study["streams"] == shift_check.STREAMS == 2000
    assert len(study["cells"]) == len(shift_check.CALIBRATION_SIZES) * len(
        shift_check.SCORERS
    ) * len(shift_check.SHIFTS)
    summary = study["summary"]
    # A 0.15 shift is caught within one window at least 90 % of the time in every cell, and
    # essentially always once the calibration set has 1,000 scores (KS power grows with both
    # sample sizes). Stable streams fire at about the declared level.
    assert summary["detection_rate_at_0.15_min"] >= 0.9
    assert summary["detection_rate_at_0.15_min_n_cal_1000_plus"] >= 0.99
    assert summary["false_fire_rate_max"] <= 3 * shift_check.ALPHA_SHIFT
    assert abs(summary["false_fire_rate_mean"] - shift_check.ALPHA_SHIFT) < 0.005
    by_shift = summary["detection_rate_by_shift"]
    shifts = [float(k) for k in by_shift]
    rates = [by_shift[k] for k in by_shift]
    assert rates == sorted(rates), "detection improves with the size of the shift"
    assert shifts == sorted(shifts)

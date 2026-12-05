"""Phase 3.1: the AUROC used by every channel benchmark."""

from __future__ import annotations

import math

import numpy as np
import pytest
from bench.channels.metrics import auroc, auroc_with_ci
from numpy.typing import NDArray


def brute_force(scores: NDArray[np.float64], wrong: NDArray[np.int64]) -> float:
    right = scores[wrong == 0]
    bad = scores[wrong == 1]
    total = 0.0
    for r in right:
        for b in bad:
            total += 1.0 if r > b else (0.5 if r == b else 0.0)
    return total / (len(right) * len(bad))


def test_perfect_reversed_and_tied() -> None:
    scores = np.array([0.9, 0.8, 0.2, 0.1])
    assert auroc(scores, np.array([0, 0, 1, 1])) == 1.0
    assert auroc(scores, np.array([1, 1, 0, 0])) == 0.0
    assert auroc(np.full(4, 0.5), np.array([0, 1, 0, 1])) == 0.5


def test_one_class_missing_is_nan() -> None:
    assert math.isnan(auroc(np.array([0.1, 0.2]), np.array([0, 0])))
    assert math.isnan(auroc(np.array([0.1, 0.2]), np.array([1, 1])))


def test_matches_pairwise_definition_with_ties() -> None:
    rng = np.random.default_rng(7)
    for _ in range(20):
        n = int(rng.integers(5, 40))
        scores = rng.integers(0, 5, size=n).astype(np.float64) / 4.0  # many ties
        wrong = rng.integers(0, 2, size=n)
        if wrong.sum() in (0, n):
            continue
        assert auroc(scores, wrong) == pytest.approx(brute_force(scores, wrong))


def test_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="same length"):
        auroc(np.array([0.1, 0.2]), np.array([0]))


def test_bootstrap_interval_contains_the_point_estimate() -> None:
    rng = np.random.default_rng(1)
    wrong = (rng.random(400) < 0.2).astype(np.int64)
    scores = np.clip(rng.normal(0.7 - 0.3 * wrong, 0.15), 0, 1)
    est = auroc_with_ci(scores, wrong, rng=rng, bootstrap=200)
    assert est.ci_low <= est.value <= est.ci_high
    assert est.n == 400
    assert est.n_wrong == int(wrong.sum())
    assert est.to_json()["bootstrap_resamples"] == 200

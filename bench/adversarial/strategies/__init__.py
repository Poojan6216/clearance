"""One module per attack. Each exposes ``STRATEGY`` (its file name under
``bench/results/adversarial/``), ``TITLE``, ``SPEC`` (the BUILD_SPEC task) and
``run(target, **options) -> dict`` returning what it measured; ``run_adversarial`` writes it."""

from __future__ import annotations

from collections.abc import Callable
from types import ModuleType
from typing import Any

from bench.adversarial.common import Target
from bench.adversarial.strategies import (
    correlated_checkers,
    exchangeability,
    label_noise,
    long_tail,
    omission_ordering,
    recalibration_peeking,
    role_smuggling,
    score_gaming,
)

MODULES: tuple[ModuleType, ...] = (
    exchangeability,
    correlated_checkers,
    role_smuggling,
    label_noise,
    omission_ordering,
    score_gaming,
    recalibration_peeking,
    long_tail,
)
STRATEGIES: dict[str, Callable[..., dict[str, Any]]] = {m.STRATEGY: m.run for m in MODULES}
TITLES: dict[str, str] = {m.STRATEGY: m.TITLE for m in MODULES}
SPECS: dict[str, str] = {m.STRATEGY: m.SPEC for m in MODULES}


def run_strategy(name: str, target: Target, **options: Any) -> dict[str, Any]:
    if name not in STRATEGIES:
        raise KeyError(f"unknown strategy {name!r}; known: {', '.join(sorted(STRATEGIES))}")
    return STRATEGIES[name](target, **options)

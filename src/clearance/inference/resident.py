"""The resident-model cap (BUILD_SPEC §5 and ``inference.resident``).

On the 16 GB reference machine one language model is resident at a time: capture the agent's
calls, unload, load the checker, score the ledger. ``ResidentModels`` counts the local language
models currently loaded in this process and refuses the load that would exceed the cap. Exceeding
it is an assumption violation (Hard Rule 11), not a warning: a pipeline that needs two local
checkers resident is a bug on the reference machine, and swapping to disk would make every
latency number in ``docs/local-inference.md`` a lie.

Sentence-embedding models are not counted. The pinned embedder is tens of megabytes; the cap is
about the multi-gigabyte checkers.
"""

from __future__ import annotations

from clearance.errors import AssumptionViolationError


class ResidentModels:
    """A counter with a cap. ``acquire`` before loading weights, ``release`` after dropping them."""

    def __init__(self, limit: int = 1) -> None:
        if limit < 1:
            raise ValueError("the resident-model cap must be at least 1")
        self._limit = limit
        self._loaded: list[str] = []

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def loaded(self) -> tuple[str, ...]:
        return tuple(self._loaded)

    def set_limit(self, limit: int) -> None:
        if limit < 1:
            raise ValueError("the resident-model cap must be at least 1")
        if len(self._loaded) > limit:
            raise AssumptionViolationError(
                f"{len(self._loaded)} local models are resident ({', '.join(self._loaded)}); "
                f"the cap cannot be lowered to {limit} until some are unloaded"
            )
        self._limit = limit

    def acquire(self, name: str) -> None:
        if name in self._loaded:
            return
        if len(self._loaded) >= self._limit:
            raise AssumptionViolationError(
                f"loading {name!r} would make {len(self._loaded) + 1} local models resident; "
                f"inference.resident is {self._limit} and {', '.join(self._loaded)} is already "
                "loaded. Unload it first: capture and certify are separate passes by design"
            )
        self._loaded.append(name)

    def release(self, name: str) -> None:
        if name in self._loaded:
            self._loaded.remove(name)


REGISTRY = ResidentModels()
"""Process-wide cap, set from ``inference.resident`` by whoever loads the configuration."""

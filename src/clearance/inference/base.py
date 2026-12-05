"""The narrow completion contract channels need from a model (Phase 3.1).

Phase 4.1 adds the full four-method provider adapter (``describe``, ``pin``,
``complete_with_tools``, ``estimate_cost``) on top of this. Channels only ever need one thing
from a model: hand it a system prompt and a user turn, get text back, and know whether the model
refused. Keeping that contract tiny means the channels can be tested with a fake completer and
no network, and no channel ever learns which provider is behind it.

Keys for hosted providers come from environment variables only (Hard Rule 10); nothing in this
module touches them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class Completion:
    """One model answer. ``refused`` is set when the model declined rather than answered.

    Refusals and errors are counted, never dropped (BUILD_SPEC Phase 4.1): a channel that sees
    ``refused`` must still return a score, and must count the refusal.
    """

    text: str
    refused: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""


class Completer(Protocol):
    """A model that answers a (system, user) pair with text."""

    def complete(self, system: str, user: str, *, max_tokens: int) -> Completion: ...


@dataclass(frozen=True, slots=True)
class ModelPin:
    """Which model, exactly. ``revision`` is the hub commit the weights came from, when known.

    A certificate calibrated on scores from one model is not valid for another; the pin is what
    makes "the same model" checkable rather than assumed.
    """

    provider: str
    model: str
    revision: str | None
    dimension: int | None = None

    def to_json(self) -> dict[str, str | int | None]:
        return {
            "provider": self.provider,
            "model": self.model,
            "revision": self.revision,
            "dimension": self.dimension,
        }


class Embedder(Protocol):
    """Sentence embeddings, L2-normalised, one row per text; ``describe`` says which model."""

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]: ...

    def describe(self) -> ModelPin: ...

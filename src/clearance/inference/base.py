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

from dataclasses import dataclass
from typing import Protocol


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

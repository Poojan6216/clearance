"""One place that turns a configured ``ModelSpec`` into a ``ToolProvider`` (Phase 4.1).

The adapters never read configuration themselves; this is the only mapping from the
``inference`` section to a class, so a new provider is one line here and nowhere else.
"""

from __future__ import annotations

from clearance.config import ModelSpec, Provider
from clearance.inference.anthropic import AnthropicProvider
from clearance.inference.base import ChatMessage, Completer, Completion, ToolProvider
from clearance.inference.mlx import MlxCompleter
from clearance.inference.ollama import DEFAULT_HOST, OllamaProvider
from clearance.inference.openai_compat import (
    DEFAULT_BASE_URL,
    DEFAULT_CREDENTIAL_ENV,
    OpenAICompatProvider,
)


def make_provider(spec: ModelSpec) -> ToolProvider:
    """The adapter for ``spec``. Nothing is loaded or contacted until the first call."""
    if spec.provider is Provider.MLX:
        return MlxCompleter(spec)
    if spec.provider is Provider.OLLAMA:
        return OllamaProvider(spec.model, host=spec.endpoint or DEFAULT_HOST)
    if spec.provider is Provider.ANTHROPIC:
        return AnthropicProvider(spec.model)
    return OpenAICompatProvider(
        spec.model,
        base_url=spec.endpoint or DEFAULT_BASE_URL,
        credential_env=spec.credential_env or DEFAULT_CREDENTIAL_ENV,
    )


class ProviderCompleter:
    """A plain ``Completer`` over any ``ToolProvider``: one user turn, no tools, the text back.

    The agreement and verbalized channels ask for text (a JSON object, a number) and never for a
    tool call, so a hosted checker is driven through the same adapter that drives the agent. A
    refusal or a failed turn is a refused ``Completion`` with its token usage; the channel counts
    it and scores the uninformative midpoint, never a pass.
    """

    def __init__(self, provider: ToolProvider) -> None:
        self._provider = provider

    @property
    def provider(self) -> ToolProvider:
        return self._provider

    def complete(self, system: str, user: str, *, max_tokens: int) -> Completion:
        turn = self._provider.complete_with_tools(
            [ChatMessage.user(user)], [], system=system, max_tokens=max_tokens
        )
        return Completion(
            turn.text,
            refused=turn.refused or turn.failed,
            input_tokens=turn.usage.input_tokens,
            output_tokens=turn.usage.output_tokens,
            model=turn.model,
        )


def make_completer(spec: ModelSpec) -> Completer:
    """The text completer for a configured checker. Local MLX models complete directly."""
    if spec.provider is Provider.MLX:
        return MlxCompleter(spec)
    return ProviderCompleter(make_provider(spec))

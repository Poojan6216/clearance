"""One place that turns a configured ``ModelSpec`` into a ``ToolProvider`` (Phase 4.1).

The adapters never read configuration themselves; this is the only mapping from the
``inference`` section to a class, so a new provider is one line here and nowhere else.
"""

from __future__ import annotations

from clearance.config import ModelSpec, Provider
from clearance.inference.anthropic import AnthropicProvider
from clearance.inference.base import ToolProvider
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

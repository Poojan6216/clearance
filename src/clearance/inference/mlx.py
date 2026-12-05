"""Local text generation on Apple Silicon through ``mlx-lm`` (Phase 3.4, extended in 4.1).

``MlxCompleter`` implements the ``Completer`` contract channels need: a system prompt and a user
turn in, text out, with the model's chat template applied and extended thinking disabled so a
short answer stays short. Decoding is greedy, so the same prompt yields the same reply on the
same weights. The snapshot is pinned by commit hash through ``inference.hub``; one model is
resident at a time on the 16 GB reference machine, and ``unload`` gives the memory back.

A refusal is detected by phrase and reported as ``Completion.refused`` so the channel counts it;
it is never dropped.
"""

from __future__ import annotations

import re
from typing import Any

from clearance.config import ModelSpec, Provider
from clearance.inference.base import Completion, ModelPin
from clearance.inference.hub import LOCAL_EXTRA_HINT, InferenceError, resolve_snapshot
from clearance.inference.resident import REGISTRY, ResidentModels
from clearance.logs import get_logger

log = get_logger("inference.mlx")

_THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
_REFUSAL = re.compile(
    r"\b(i can(?:no|')t|i cannot|i am unable|i'm unable|i won't|i will not|as an ai"
    r"|i'm not able to|i am not able to)\b",
    re.IGNORECASE,
)


def looks_like_refusal(text: str) -> bool:
    return _REFUSAL.search(text) is not None


class MlxCompleter:
    """``Completer`` over a chat model served by ``mlx_lm``. Loads lazily, unloads on request."""

    def __init__(
        self,
        spec: ModelSpec,
        *,
        enable_thinking: bool = False,
        resident: ResidentModels = REGISTRY,
    ) -> None:
        if spec.provider is not Provider.MLX:
            raise InferenceError(f"MlxCompleter serves provider 'mlx', not {spec.provider.value!r}")
        self._spec = spec
        self._enable_thinking = enable_thinking
        self._resident = resident
        self._model: Any = None
        self._tokenizer: Any = None
        self._commit: str | None = None
        self.calls = 0

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            from mlx_lm import load as mlx_load
        except ImportError as exc:
            raise InferenceError(f"mlx_lm is not installed; {LOCAL_EXTRA_HINT}") from exc
        path, commit = resolve_snapshot(self._spec.model, self._spec.revision)
        self._resident.acquire(self._spec.model)
        try:
            loaded = mlx_load(str(path))
        except Exception:
            self._resident.release(self._spec.model)
            raise
        self._model, self._tokenizer = loaded[0], loaded[1]
        self._commit = commit
        log.info(
            "checker loaded",
            extra={"event": "inference.mlx.loaded", "model": self._spec.model, "revision": commit},
        )

    def unload(self) -> None:
        """Drop the weights and return the memory. The next ``complete`` reloads."""
        if self._model is None:
            return
        self._model = None
        self._tokenizer = None
        self._resident.release(self._spec.model)
        try:
            import mlx.core as mx

            mx.clear_cache()
        except ImportError:  # pragma: no cover - mlx was importable to load
            pass
        log.info("checker unloaded", extra={"event": "inference.mlx.unloaded"})

    def _prompt(self, system: str, user: str) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt: str = self._tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=self._enable_thinking,
        )
        return prompt

    def complete(self, system: str, user: str, *, max_tokens: int) -> Completion:
        self.load()
        from mlx_lm import generate as mlx_generate
        from mlx_lm.sample_utils import make_sampler

        prompt = self._prompt(system, user)
        budget = max_tokens if not self._enable_thinking else max_tokens + 512
        text: str = mlx_generate(
            self._model,
            self._tokenizer,
            prompt=prompt,
            max_tokens=budget,
            sampler=make_sampler(temp=0.0),
            verbose=False,
        )
        self.calls += 1
        cleaned = _THINK_BLOCK.sub("", text).strip()
        return Completion(
            text=cleaned,
            refused=looks_like_refusal(cleaned),
            input_tokens=len(self._tokenizer.encode(prompt)),
            output_tokens=len(self._tokenizer.encode(text)),
            model=self._spec.model,
        )

    def describe(self) -> ModelPin:
        self.load()
        return ModelPin(self._spec.provider.value, self._spec.model, self._commit)

    @staticmethod
    def peak_memory_gb() -> float:
        """Peak Metal memory this process has used, in GB; 0.0 without mlx."""
        try:
            import mlx.core as mx
        except ImportError:  # pragma: no cover
            return 0.0
        return float(mx.get_peak_memory()) / 1e9

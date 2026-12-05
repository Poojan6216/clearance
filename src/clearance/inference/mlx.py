"""Local text generation on Apple Silicon through ``mlx-lm`` (Phase 3.4, extended in 4.1).

``MlxCompleter`` implements the ``Completer`` contract channels need: a system prompt and a user
turn in, text out, with the model's chat template applied and extended thinking disabled so a
short answer stays short. Decoding is greedy, so the same prompt yields the same reply on the
same weights. The snapshot is pinned by commit hash through ``inference.hub``; one model is
resident at a time on the 16 GB reference machine, and ``unload`` gives the memory back.

It is also the local ``ToolProvider`` (Phase 4.1): ``complete_with_tools`` renders the tools
through the model's own chat template (Qwen3's emits ``<tool_call>`` blocks) and parses the
calls back out of the generated text. A template with no tool support is refused up front
rather than prompted around.

A refusal is detected by phrase and reported as ``Completion.refused`` / a ``refusal`` turn so
the caller counts it; it is never dropped.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from clearance.config import ModelSpec, Provider
from clearance.inference.base import (
    ChatMessage,
    Completion,
    CostEstimate,
    ModelPin,
    ProviderCounters,
    StopReason,
    ToolCallRequest,
    ToolSpec,
    ToolTurn,
    Usage,
    pin_string,
)
from clearance.inference.hub import LOCAL_EXTRA_HINT, InferenceError, resolve_snapshot
from clearance.inference.pricing import LOCAL
from clearance.inference.resident import REGISTRY, ResidentModels
from clearance.logs import get_logger

log = get_logger("inference.mlx")

_THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_REFUSAL = re.compile(
    r"\b(i can(?:no|')t|i cannot|i am unable|i'm unable|i won't|i will not|as an ai"
    r"|i'm not able to|i am not able to)\b",
    re.IGNORECASE,
)


def looks_like_refusal(text: str) -> bool:
    return _REFUSAL.search(text) is not None


def parse_tool_calls(
    text: str, call_prefix: str
) -> tuple[str, tuple[ToolCallRequest, ...], str | None]:
    """Split generated text into (prose, tool calls, error).

    Each ``<tool_call>`` block must hold a JSON object with ``name`` and an object ``arguments``;
    a block that does not parse makes the whole turn an error (counted), never a guess.
    """
    calls: list[ToolCallRequest] = []
    for i, match in enumerate(_TOOL_CALL.finditer(text)):
        try:
            parsed: object = json.loads(match.group(1))
        except json.JSONDecodeError as exc:
            return "", (), f"tool call {i} is not valid JSON: {exc.msg}"
        if not isinstance(parsed, Mapping) or not isinstance(parsed.get("name"), str):
            return "", (), f"tool call {i} has no string 'name'"
        arguments = parsed.get("arguments", {})
        if not isinstance(arguments, Mapping):
            return "", (), f"tool call {i} ({parsed['name']!r}): arguments are not an object"
        calls.append(ToolCallRequest(f"{call_prefix}_{i}", parsed["name"], dict(arguments)))
    prose = _TOOL_CALL.sub("", text).strip()
    return prose, tuple(calls), None


def _wire_messages(system: str, messages: Sequence[ChatMessage]) -> list[dict[str, Any]]:
    """Clearance turns in the Hugging Face chat-template dialect (``tool_calls`` / ``tool``)."""
    wire: list[dict[str, Any]] = []
    if system:
        wire.append({"role": "system", "content": system})
    for message in messages:
        if message.role == "user":
            wire.extend({"role": "tool", "content": r.content} for r in message.tool_results)
            if message.text:
                wire.append({"role": "user", "content": message.text})
        else:
            entry: dict[str, Any] = {"role": "assistant", "content": message.text}
            if message.tool_calls:
                entry["tool_calls"] = [
                    {
                        "type": "function",
                        "function": {"name": c.name, "arguments": dict(c.arguments)},
                    }
                    for c in message.tool_calls
                ]
            wire.append(entry)
    return wire


def _wire_tools(tools: Sequence[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": dict(t.input_schema),
            },
        }
        for t in tools
    ]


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
        self._generate: Callable[..., str] | None = None
        self.calls = 0
        self.counters = ProviderCounters()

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

    def attach(
        self, model: Any, tokenizer: Any, commit: str | None, generate: Callable[..., str]
    ) -> None:
        """Use an already loaded model, tokenizer and text generator instead of ``mlx_lm``.

        This is the seam tests use to exercise prompt rendering, parsing and counting with no
        weights; it also serves anyone who loads the model once and shares it. The resident cap
        still applies.
        """
        self._resident.acquire(self._spec.model)
        self._model, self._tokenizer, self._commit, self._generate = (
            model,
            tokenizer,
            commit,
            generate,
        )

    def unload(self) -> None:
        """Drop the weights and return the memory. The next ``complete`` reloads."""
        if self._model is None:
            return
        self._model = None
        self._tokenizer = None
        self._generate = None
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

    def _run(self, prompt: str, max_tokens: int) -> str:
        """Greedy generation of at most ``max_tokens`` tokens after ``prompt``."""
        if self._generate is not None:
            return self._generate(
                self._model, self._tokenizer, prompt=prompt, max_tokens=max_tokens
            )
        from mlx_lm import generate as mlx_generate
        from mlx_lm.sample_utils import make_sampler

        text: str = mlx_generate(
            self._model,
            self._tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=make_sampler(temp=0.0),
            verbose=False,
        )
        return text

    def complete(self, system: str, user: str, *, max_tokens: int) -> Completion:
        self.load()
        prompt = self._prompt(system, user)
        budget = max_tokens if not self._enable_thinking else max_tokens + 512
        text = self._run(prompt, budget)
        self.calls += 1
        cleaned = _THINK_BLOCK.sub("", text).strip()
        return Completion(
            text=cleaned,
            refused=looks_like_refusal(cleaned),
            input_tokens=len(self._tokenizer.encode(prompt)),
            output_tokens=len(self._tokenizer.encode(text)),
            model=self._spec.model,
        )

    # -- the ToolProvider contract (Phase 4.1) --------------------------------------------

    def describe(self) -> ModelPin:
        self.load()
        return ModelPin(self._spec.provider.value, self._spec.model, self._commit)

    def pin(self) -> str:
        return pin_string(self.describe())

    def estimate_cost(self, usage: Usage) -> CostEstimate:
        del usage
        return LOCAL

    def supports_tools(self) -> bool:
        self.load()
        template = getattr(self._tokenizer, "chat_template", None)
        return isinstance(template, str) and "tools" in template

    def complete_with_tools(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec],
        *,
        system: str = "",
        max_tokens: int,
    ) -> ToolTurn:
        self.load()
        if tools and not self.supports_tools():
            raise InferenceError(
                f"the chat template of {self._spec.model} has no tool support; Clearance will "
                "not prompt around it. Use a model whose template renders tools (Qwen3 does) or "
                "serve this one through ollama"
            )
        kwargs: dict[str, Any] = {
            "add_generation_prompt": True,
            "tokenize": False,
            "enable_thinking": self._enable_thinking,
        }
        if tools:
            kwargs["tools"] = _wire_tools(tools)
        prompt: str = self._tokenizer.apply_chat_template(
            _wire_messages(system, messages), **kwargs
        )
        budget = max_tokens if not self._enable_thinking else max_tokens + 512
        raw = self._run(prompt, budget)
        self.calls += 1
        cleaned = _THINK_BLOCK.sub("", raw).strip()
        output_tokens = len(self._tokenizer.encode(raw))
        usage = Usage(input_tokens=len(self._tokenizer.encode(prompt)), output_tokens=output_tokens)
        prose, calls, error = parse_tool_calls(cleaned, f"call_{self.counters.calls}")
        stop: StopReason
        if error is not None:
            stop = "error"
            log.warning(
                "tool call did not parse",
                extra={"event": "inference.mlx.error", "model": self._spec.model, "error": error},
            )
        elif calls:
            stop = "tool_use"
        elif output_tokens >= budget:
            stop = "max_tokens"
        elif looks_like_refusal(prose):
            stop = "refusal"
            log.warning(
                "model refused", extra={"event": "inference.mlx.refusal", "model": self._spec.model}
            )
        else:
            stop = "end_turn"
        turn = ToolTurn(
            text=prose if error is None else cleaned,
            tool_calls=calls,
            stop_reason=stop,
            usage=usage,
            model=self._spec.model,
            raw_stop_reason=None,
            error=error,
        )
        self.counters.record(turn)
        return turn

    @staticmethod
    def peak_memory_gb() -> float:
        """Peak Metal memory this process has used, in GB; 0.0 without mlx."""
        try:
            import mlx.core as mx
        except ImportError:  # pragma: no cover
            return 0.0
        return float(mx.get_peak_memory()) / 1e9

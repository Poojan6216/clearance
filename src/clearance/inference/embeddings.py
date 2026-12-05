"""Local sentence embeddings on Apple Silicon through ``mlx-embeddings`` (Phase 3.4).

The grounding channel needs one small embedding model, pinned by the hub commit hash of its
weights. ``MlxEmbedder`` resolves the pinned snapshot from the Hugging Face cache (downloading it
once if absent), loads it with ``mlx_embeddings`` and returns L2-normalised rows. ``describe()``
reports the snapshot it actually loaded, so a certificate can record which embedder scored its
calibration set. The optional ``local`` extra provides the dependencies; without it the loader
raises an error that says what to install rather than falling back to anything.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from clearance.config import ModelSpec, Provider
from clearance.inference.base import ModelPin
from clearance.inference.hub import LOCAL_EXTRA_HINT, InferenceError, resolve_snapshot
from clearance.logs import get_logger

log = get_logger("inference.embeddings")


class MlxEmbedder:
    """``Embedder`` over a BERT-family model served by ``mlx_embeddings``. Loads lazily."""

    def __init__(self, spec: ModelSpec, *, max_length: int = 512, batch_size: int = 64) -> None:
        if spec.provider is not Provider.MLX:
            raise InferenceError(
                f"MlxEmbedder serves provider 'mlx', not {spec.provider.value!r}; "
                "no other embedding provider is implemented yet"
            )
        self._spec = spec
        self._max_length = max_length
        self._batch_size = batch_size
        self._model: Any = None
        self._tokenizer: Any = None
        self._commit: str | None = None
        self._dimension: int | None = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            from mlx_embeddings import load as mlx_load
        except ImportError as exc:
            raise InferenceError(f"mlx_embeddings is not installed; {LOCAL_EXTRA_HINT}") from exc
        path, commit = resolve_snapshot(self._spec.model, self._spec.revision)
        model, tokenizer = mlx_load(str(path))
        self._model, self._tokenizer, self._commit = model, tokenizer, commit
        log.info(
            "embedder loaded",
            extra={
                "event": "inference.embedder.loaded",
                "model": self._spec.model,
                "revision": commit,
            },
        )

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        self.load()
        from mlx_embeddings import generate as mlx_generate

        rows: list[NDArray[np.float32]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = [t if t.strip() else " " for t in texts[start : start + self._batch_size]]
            output = mlx_generate(self._model, self._tokenizer, batch, max_length=self._max_length)
            rows.append(np.asarray(output.text_embeds, dtype=np.float32))
        if not rows:
            dim = self._dimension or 0
            return np.zeros((0, dim), dtype=np.float32)
        matrix = np.concatenate(rows, axis=0)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        normalised: NDArray[np.float32] = (matrix / norms).astype(np.float32)
        self._dimension = int(normalised.shape[1])
        return normalised

    def describe(self) -> ModelPin:
        self.load()
        return ModelPin(
            provider=self._spec.provider.value,
            model=self._spec.model,
            revision=self._commit,
            dimension=self._dimension,
        )


def load_embedder(spec: ModelSpec) -> MlxEmbedder:
    """The embedder for a config ``inference.embedder`` entry. MLX is the only provider so far."""
    return MlxEmbedder(spec)

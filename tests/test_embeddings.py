"""Phase 3.4: the MLX embedder against the pinned bge-small snapshot, when it is cached locally."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from clearance.config import ModelSpec, Provider
from clearance.inference.embeddings import MlxEmbedder, load_embedder
from clearance.inference.hub import InferenceError

BGE_SMALL = "mlx-community/bge-small-en-v1.5-bf16"
BGE_SMALL_REVISION = "0e415031434cdf5f1b89d584e11be33b82abfc8d"


def cached(repo_id: str, revision: str) -> bool:
    root = Path.home() / ".cache" / "huggingface" / "hub"
    return (root / f"models--{repo_id.replace('/', '--')}" / "snapshots" / revision).is_dir()


needs_model = pytest.mark.skipif(
    importlib.util.find_spec("mlx_embeddings") is None or not cached(BGE_SMALL, BGE_SMALL_REVISION),
    reason=(
        f"needs the local extra (mlx-embeddings) and {BGE_SMALL}@{BGE_SMALL_REVISION[:7]} in the "
        "local Hugging Face cache"
    ),
)


def test_non_mlx_provider_is_refused_at_construction() -> None:
    with pytest.raises(InferenceError, match="serves provider 'mlx'"):
        MlxEmbedder(ModelSpec(provider=Provider.OLLAMA, model="x"))


@needs_model
@pytest.mark.local_model
def test_embeddings_are_normalised_and_pinned() -> None:
    embedder = load_embedder(
        ModelSpec(provider=Provider.MLX, model=BGE_SMALL, revision=BGE_SMALL_REVISION)
    )
    loaded_before = embedder.loaded
    vectors = embedder.embed(
        [
            "MRI of the lumbar spine without contrast",
            "Lumbar spine MRI, no contrast, requested for radiculopathy",
            "The quarterly budget meeting moved to Thursday.",
        ]
    )
    loaded_after = embedder.loaded
    assert (loaded_before, loaded_after) == (False, True)
    assert vectors.shape == (3, 384)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)
    sims = vectors @ vectors.T
    assert sims[0, 1] > 0.7
    assert sims[0, 2] < 0.5
    assert sims[0, 1] > sims[0, 2]
    pin = embedder.describe()
    assert pin.provider == "mlx"
    assert pin.model == BGE_SMALL
    assert pin.revision == BGE_SMALL_REVISION
    assert pin.dimension == 384
    # determinism: the same text embeds to the same vector
    again = embedder.embed(["MRI of the lumbar spine without contrast"])
    assert np.allclose(again[0], vectors[0], atol=1e-5)
    assert embedder.embed([]).shape == (0, 384)


@needs_model
@pytest.mark.local_model
def test_wrong_pin_is_refused() -> None:
    wrong = "0000000000000000000000000000000000000000"
    embedder = MlxEmbedder(ModelSpec(provider=Provider.MLX, model=BGE_SMALL, revision=wrong))
    with pytest.raises(InferenceError, match=r"could not fetch|not the pinned"):
        embedder.load()

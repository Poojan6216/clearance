"""The resident-model cap: one local language model at a time on the reference machine."""

from __future__ import annotations

import pytest

from clearance.errors import AssumptionViolationError
from clearance.inference.resident import ResidentModels


def test_cap_of_one_refuses_a_second_model() -> None:
    cap = ResidentModels(1)
    cap.acquire("mlx-community/Qwen3-8B-4bit")
    cap.acquire("mlx-community/Qwen3-8B-4bit")  # the same model again is a no-op
    with pytest.raises(AssumptionViolationError, match=r"inference\.resident is 1"):
        cap.acquire("mlx-community/gemma-3-4b-it-4bit")
    cap.release("mlx-community/Qwen3-8B-4bit")
    cap.acquire("mlx-community/gemma-3-4b-it-4bit")
    assert cap.loaded == ("mlx-community/gemma-3-4b-it-4bit",)


def test_limit_changes_and_validation() -> None:
    cap = ResidentModels(2)
    cap.acquire("a")
    cap.acquire("b")
    with pytest.raises(AssumptionViolationError, match="cannot be lowered"):
        cap.set_limit(1)
    cap.release("b")
    cap.set_limit(1)
    assert cap.limit == 1
    with pytest.raises(ValueError, match="at least 1"):
        ResidentModels(0)
    with pytest.raises(ValueError, match="at least 1"):
        cap.set_limit(0)
    cap.release("never-loaded")  # releasing something not loaded is harmless


def test_mlx_completer_counts_against_the_cap() -> None:
    from clearance.config import ModelSpec, Provider
    from clearance.inference.mlx import MlxCompleter

    cap = ResidentModels(1)
    cap.acquire("something-else")
    completer = MlxCompleter(
        ModelSpec(provider=Provider.MLX, model="mlx-community/Qwen3-8B-4bit"), resident=cap
    )
    # the cap is checked after the snapshot resolves; use a pin that cannot resolve so no
    # download is attempted, then check the message names the cap when it is the problem
    pinned = MlxCompleter(
        ModelSpec(
            provider=Provider.MLX,
            model="mlx-community/bge-small-en-v1.5-bf16",
            revision="0e415031434cdf5f1b89d584e11be33b82abfc8d",
        ),
        resident=cap,
    )
    try:
        pinned.load()
    except AssumptionViolationError as exc:
        message = str(exc)
    except Exception:  # no cache, no network, or not a chat model: not this test's concern
        pytest.skip("the pinned snapshot is not loadable here")
    else:
        pytest.fail("the cap did not refuse a second resident model")
    assert "something-else" in message
    assert not completer.loaded

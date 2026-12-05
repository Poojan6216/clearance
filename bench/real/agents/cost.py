"""The cost ledger, ``bench/results/cost.json``: every agent run, every dollar (Phase 6).

Hosted spend is capped at ``BUDGET_USD``; the cap is checked *before* a hosted task runs
(``assert_within_budget``) and the entry is written after, whatever happened. A hosted run whose
model has no list price on file is refused rather than booked at a guess (Hard Rule 5). Local
runs cost nothing per token and are logged all the same, so the file is the complete record.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from clearance.inference.base import CostEstimate, Usage

ROOT = Path(__file__).resolve().parents[3]
COST_PATH = ROOT / "bench" / "results" / "cost.json"
BUDGET_USD = 150.0
LOCAL_PROVIDERS = frozenset({"mlx", "ollama", "fake"})


class CostError(Exception):
    """The cost ledger cannot take this entry as stated."""


class BudgetExceededError(CostError):
    """Hosted spend would pass the budget; nothing was run."""


def empty() -> dict[str, Any]:
    return {
        "study": "cost",
        "format_version": 1,
        "budget_usd": BUDGET_USD,
        "hosted_spent_usd": 0.0,
        "entries": [],
    }


def load(path: Path = COST_PATH) -> dict[str, Any]:
    if not path.exists():
        return empty()
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def save(data: dict[str, Any], path: Path = COST_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def hosted_spent(data: dict[str, Any]) -> float:
    return float(
        sum(
            float(e["usd"] or 0.0)
            for e in data["entries"]
            if e["provider"] not in LOCAL_PROVIDERS and e["usd"] is not None
        )
    )


def remaining(path: Path = COST_PATH) -> float:
    data = load(path)
    return float(data["budget_usd"]) - hosted_spent(data)


def assert_within_budget(provider: str, projected_usd: float, path: Path = COST_PATH) -> None:
    """Refuse a hosted step whose projected spend would pass the budget."""
    if provider in LOCAL_PROVIDERS:
        return
    left = remaining(path)
    if projected_usd > left:
        raise BudgetExceededError(
            f"hosted spend so far leaves ${left:.2f} of the ${load(path)['budget_usd']:.2f} budget;"
            f" the next step is projected at ${projected_usd:.2f}. Stop here."
        )


def record(
    path: Path,
    *,
    run_id: str,
    dataset: str,
    provider: str,
    model: str,
    usage: Usage,
    cost: CostEstimate,
    generated_at: str,
    tasks: int,
) -> dict[str, Any]:
    """Append one run's entry. A hosted run without a price is a ``CostError``, never a guess."""
    if provider not in LOCAL_PROVIDERS and cost.usd is None:
        raise CostError(
            f"run {run_id} on {provider}:{model} has no cost estimate ({cost.basis}); refusing to "
            "log an unpriced hosted run"
        )
    data = load(path)
    data["entries"].append(
        {
            "run_id": run_id,
            "dataset": dataset,
            "provider": provider,
            "model": model,
            "tasks": tasks,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "usd": cost.usd,
            "basis": cost.basis,
            "generated_at": generated_at,
        }
    )
    data["hosted_spent_usd"] = round(hosted_spent(data), 6)
    save(data, path)
    return data

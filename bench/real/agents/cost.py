"""The cost ledger, ``bench/results/cost.json``: every agent run, every dollar (Phase 6).

Hosted spend is capped at ``BUDGET_USD``; the cap is checked *before* a hosted task runs
(``assert_within_budget``) and the entry is written after, whatever happened. A hosted run whose
model has no list price on file is refused rather than booked at a guess (Hard Rule 5). Local
runs cost nothing per token and are logged all the same, so the file is the complete record.

An entry's ``stage`` says what spent the tokens: ``agent`` for an agent run (Phase 6.2; the
entries written before stages were recorded are all agent runs and carry none), ``checker`` for
a hosted checker scoring a run log (Phase 6.5, ``book_scoring``), ``probe`` for prompts sent by
hand to study the checker's replies.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from clearance.inference.base import CostEstimate, Usage
from clearance.inference.pricing import ANTHROPIC_LIST_PRICES, ANTHROPIC_PRICES_DATED, priced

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
    stage: str = "agent",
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
            "stage": stage,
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


def _checker_usage(manifest: dict[str, Any], entry: dict[str, Any]) -> tuple[Usage, int]:
    """The tokens a checker spent on one scored run and the prompts it answered: its provider's
    own count of every turn, or, in a manifest written before turns were recorded, the agreement
    and verbalized channels' counters, the only prompts such a pass sent it."""
    turns = entry.get("turns")
    if turns:
        return Usage(int(turns["input_tokens"]), int(turns["output_tokens"])), int(turns["calls"])
    counted = [c for c in (manifest.get("agreement_counters"), manifest.get("verbalized")) if c]
    usage = Usage(
        sum(int(c.get("input_tokens", 0)) for c in counted),
        sum(int(c.get("output_tokens", 0)) for c in counted),
    )
    return usage, sum(int(c.get("calls", 0)) for c in counted)


def book_scoring(manifest: dict[str, Any], path: Path = COST_PATH) -> list[dict[str, Any]]:
    """Book what a hosted checker spent scoring one run (``bench.real.score_runs``' manifest),
    once: an entry already in the ledger for the same run, model and pass is not written again.
    A local checker costs nothing per token and is left out (the agent run's entry already says
    the machine's time is the cost). Returns the entries written."""
    written: list[dict[str, Any]] = []
    for entry in manifest.get("models", {}).values():
        pin = entry.get("pin") or {}
        provider, model = str(pin.get("provider")), str(pin.get("model"))
        if entry.get("kind") != "checker" or provider in LOCAL_PROVIDERS:
            continue
        booked = any(
            e.get("stage") == "checker"
            and e["run_id"] == manifest["run_id"]
            and e["provider"] == provider
            and e["model"] == model
            and e["generated_at"] == manifest["generated_at"]
            for e in load(path)["entries"]
        )
        if booked:
            continue
        usage, prompts = _checker_usage(manifest, entry)
        prices = ANTHROPIC_LIST_PRICES if provider == "anthropic" else {}
        data = record(
            path,
            run_id=str(manifest["run_id"]),
            dataset=str(manifest["dataset"]),
            provider=provider,
            model=model,
            usage=usage,
            cost=priced(provider, model, usage, prices, ANTHROPIC_PRICES_DATED),
            generated_at=str(manifest["generated_at"]),
            tasks=prompts,
            stage="checker",
        )
        written.append(data["entries"][-1])
    return written

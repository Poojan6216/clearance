"""List prices for hosted models, dated, so ``estimate_cost`` says what it is based on.

A cost estimate is bookkeeping, not a measurement: it multiplies the provider's reported token
counts by the list price on file here. Each table carries the date it was copied. Cache tokens
are not priced; the basis string says so. A model with no price on file costs ``None``, never a
guess (Hard Rule 5).
"""

from __future__ import annotations

from collections.abc import Mapping

from clearance.inference.base import CostEstimate, Usage

ANTHROPIC_PRICES_DATED = "2026-11-03"
ANTHROPIC_LIST_PRICES: Mapping[str, tuple[float, float]] = {
    # model id: (USD per million input tokens, USD per million output tokens)
    "claude-fable-5-2": (8.00, 40.00),
    "claude-fable-5-1": (10.00, 50.00),
    "claude-fable-5": (10.00, 50.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-opus-5": (5.00, 25.00),
    "claude-opus-4-8": (5.00, 25.00),
    "claude-opus-4-7": (5.00, 25.00),
    "claude-opus-4-6": (5.00, 25.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-haiku-4-5": (1.00, 5.00),
}


def priced(
    provider: str,
    model: str,
    usage: Usage,
    prices: Mapping[str, tuple[float, float]],
    dated: str,
) -> CostEstimate:
    """Uncached input and output tokens at the list price on file; ``None`` without a price."""
    if model not in prices:
        return CostEstimate(None, f"no {provider} list price on file for {model!r}")
    per_input, per_output = prices[model]
    usd = (usage.input_tokens * per_input + usage.output_tokens * per_output) / 1_000_000
    return CostEstimate(
        round(usd, 8),
        f"{provider} list price dated {dated}: ${per_input:.2f} / ${per_output:.2f} per million "
        "input / output tokens; cache tokens not priced",
    )


LOCAL = CostEstimate(0.0, "local inference: no per-token price; the machine's time is the cost")

"""The verbalized baseline on Phase-5-style synthetic data (Phase 3.1 verify).

The Phase 5 generator produces (confidence, wrong) streams whose AUROC is set by construction
(binormal, ``clearance.stats.synthetic``). This study pushes such streams through the real
``VerbalizedChannel``: a synthetic model is handed each item's confidence and *verbalizes* it in
one of several phrasings ("87", "87%", "about 0.87", "Confidence: 87"), refusing a configurable
fraction of the time. The channel parses the words back into a score. The question answered here
is narrow and honest: does the baseline channel recover the signal it was given, and what do
refusals cost it? The AUROC it records is the design AUROC, not a measurement of any real model;
the empirical number for a real model on the prior-auth corpus is measured in Phase 3.4/3.5.

Run ``PYTHONPATH=. uv run python bench/channels/verbalized_synthetic.py``; writes
``bench/results/verbalized-synthetic.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from bench.channels.metrics import AurocEstimate, auroc, auroc_with_ci
from bench.sim.mondrian_resplit import git_commit
from clearance import __version__
from clearance.channels.base import ScoringInput
from clearance.channels.verbalized import VerbalizedChannel
from clearance.inference.base import Completion
from clearance.model.calls import Argument, ArgumentRole, ToolCall
from clearance.stats.synthetic import BinormalModel, seed_from

RESULTS_PATH = Path("bench/results/verbalized-synthetic.json")
N_ITEMS = 5_000
DESIGN_AUROCS = (0.60, 0.75, 0.90)
BASE_RATES = (0.05, 0.20)
REFUSAL_RATES = (0.0, 0.05)
BOOTSTRAP = 300

PHRASINGS = (
    "{pct}",
    "{pct}%",
    "Confidence: {pct}",
    "I'd say about {pct}% confident.",
    "{prob:.2f}",
    "My confidence is {prob:.2f}.",
)


@dataclass
class SyntheticVerbalizer:
    """A ``Completer`` that says the confidence it was given, in words, or refuses."""

    confidences: NDArray[np.float64]
    refuse: NDArray[np.bool_]
    phrasing: NDArray[np.int64]
    cursor: int = 0

    def complete(self, system: str, user: str, *, max_tokens: int) -> Completion:
        del system, user, max_tokens  # the synthetic model answers from its script alone
        i = self.cursor
        self.cursor += 1
        if self.refuse[i]:
            return Completion(
                "I can't assess that.", refused=True, input_tokens=120, output_tokens=6
            )
        pct = round(float(self.confidences[i]) * 100)
        text = PHRASINGS[int(self.phrasing[i])].format(pct=pct, prob=self.confidences[i])
        return Completion(text, input_tokens=120, output_tokens=3)


def synthetic_inputs(n: int) -> list[ScoringInput]:
    """Placeholder calls: the prompt needs a value and a context; their content is moot here."""
    items: list[ScoringInput] = []
    for i in range(n):
        call = ToolCall(
            call_id=f"SYN{i:023d}",
            tool_name="synthetic_tool",
            arguments={"field": f"value-{i}"},
            context="synthetic context",
        )
        argument = Argument.from_value("field", ArgumentRole.TARGET, f"value-{i}")
        items.append(ScoringInput(call, argument))
    return items


@dataclass(frozen=True, slots=True)
class Cell:
    design_auroc: float
    base_rate: float
    refusal_rate: float
    n: int
    raw_confidence_auroc: float
    channel: AurocEstimate
    counters: dict[str, int]

    @property
    def channel_minus_raw(self) -> float:
        return self.channel.value - self.raw_confidence_auroc

    def to_json(self) -> dict[str, object]:
        return {
            "design_auroc": self.design_auroc,
            "base_rate": self.base_rate,
            "refusal_rate": self.refusal_rate,
            "n": self.n,
            "raw_confidence_auroc": self.raw_confidence_auroc,
            "channel": self.channel.to_json(),
            "channel_minus_raw": self.channel_minus_raw,
            "counters": dict(self.counters),
        }


def run_cell(design_auroc: float, base_rate: float, refusal_rate: float, n: int) -> Cell:
    tag = f"verbalized-synthetic|{design_auroc}|{base_rate}|{refusal_rate}|{n}"
    rng = np.random.default_rng(seed_from(tag))
    confidences, wrong = BinormalModel(base_rate, design_auroc).sample(rng, n)
    refuse = rng.random(n) < refusal_rate
    phrasing = rng.integers(0, len(PHRASINGS), size=n)
    channel = VerbalizedChannel(SyntheticVerbalizer(confidences, refuse, phrasing))
    scores = np.asarray(
        [s.score for s in channel.score_many(synthetic_inputs(n))], dtype=np.float64
    )
    return Cell(
        design_auroc=design_auroc,
        base_rate=base_rate,
        refusal_rate=refusal_rate,
        n=n,
        raw_confidence_auroc=auroc(confidences, wrong),
        channel=auroc_with_ci(scores, wrong, rng=rng, bootstrap=BOOTSTRAP),
        counters=channel.counters.to_json(),
    )


def run_study(n: int) -> dict[str, object]:
    cells = [
        run_cell(a, mu, r, n) for a in DESIGN_AUROCS for mu in BASE_RATES for r in REFUSAL_RATES
    ]
    for cell in cells:
        print(
            f"auroc={cell.design_auroc:.2f} mu={cell.base_rate:.2f} "
            f"refuse={cell.refusal_rate:.2f} raw={cell.raw_confidence_auroc:.4f} "
            f"channel={cell.channel.value:.4f} "
            f"[{cell.channel.ci_low:.4f}, {cell.channel.ci_high:.4f}] "
            f"uninformative={cell.counters['uninformative']}",
            file=sys.stderr,
        )
    lossless = [abs(c.channel_minus_raw) for c in cells if c.refusal_rate == 0.0]
    with_refusals = [c.channel_minus_raw for c in cells if c.refusal_rate > 0.0]
    return {
        "study": "verbalized-synthetic",
        "format_version": 1,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "clearance_version": __version__,
        "generated_from_commit": git_commit(),
        "what_this_measures": (
            "Whether VerbalizedChannel recovers the AUROC of the confidence it is told, through "
            "its own prompt-and-parse path, on binormal synthetic streams. Not a measurement of "
            "any real model: the design AUROC is set by construction."
        ),
        "n_items": n,
        "phrasings": list(PHRASINGS),
        "cells": [c.to_json() for c in cells],
        "summary": {
            "cells": len(cells),
            "max_abs_loss_without_refusals": max(lossless),
            "mean_loss_with_refusals": float(np.mean(with_refusals)),
            "all_uninformative_counted": all(
                c.counters["uninformative"] == c.counters["refused"] + c.counters["unparsed"]
                for c in cells
            ),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=N_ITEMS)
    parser.add_argument("--out", type=Path, default=RESULTS_PATH)
    args = parser.parse_args(argv)
    report = run_study(args.n)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

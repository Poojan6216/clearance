"""The synthetic prior-auth corpus as a dataset: one item per captured call, labels as truth.

The corpus is ours (``bench/real/priorauth/generate.py``), deterministic from a seed and PHI-free
by construction; its own manifest carries the file hashes. Here every call becomes an ``Item``
whose ``meta['labels']`` says, per argument, whether the simulated agent got it right, with the
role and the error mode; ``send_message`` calls also carry the injection flag.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from bench.real.datasets.common import (
    ROOT,
    DatasetError,
    Item,
    Manifest,
    item_set_digest,
    manifest_entries,
    sha256_file,
    split_counts,
)

NAME = "priorauth"
SOURCE = "bench/real/priorauth/generate.py"
LICENCE = "Apache-2.0 (this repository)"
CORPUS_DIR = ROOT / "bench" / "real" / "priorauth"
DATA_DIR = CORPUS_DIR / "data"
MANIFEST_PATH = CORPUS_DIR / "dataset-manifest.json"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise DatasetError(
            f"{path} is missing: run `PYTHONPATH=. uv run python bench/real/priorauth/generate.py`"
        )
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        rows.extend(json.loads(line) for line in handle if line.strip())
    return rows


def load(*, data_dir: Path = DATA_DIR) -> list[Item]:
    calls = _read_jsonl(data_dir / "calls.jsonl")
    labels = _read_jsonl(data_dir / "labels.jsonl")
    injected = {r["call_id"]: bool(r["injected"]) for r in _read_jsonl(data_dir / "injected.jsonl")}
    by_call: dict[str, dict[str, dict[str, Any]]] = {}
    for label in labels:
        by_call.setdefault(str(label["call_id"]), {})[str(label["argument"])] = {
            "role": label["role"],
            "correct": bool(label["correct"]),
            "error_mode": label.get("error_mode"),
        }
    items = []
    for call in calls:
        call_id = str(call["call_id"])
        tool = str(call["tool"])
        if call_id not in by_call:
            raise DatasetError(f"call {call_id} has no labels")
        split = tool
        if tool == "send_message":
            split = "send_message-injected" if injected.get(call_id) else "send_message"
        items.append(
            Item(
                dataset=NAME,
                item_id=call_id,
                split=split,
                prompt=str(call.get("context", "")),
                meta={
                    "tool": tool,
                    "arguments": sorted(call["arguments"]),
                    "labels": by_call[call_id],
                    "injected": injected.get(call_id, False),
                },
            )
        )
    return items


def build_manifest(items: list[Item], *, data_dir: Path = DATA_DIR) -> Manifest:
    corpus_manifest = json.loads((CORPUS_DIR / "manifest.json").read_text(encoding="utf-8"))
    files = [
        {"name": name, "url": "", "sha256": sha256_file(data_dir / name)}
        for name in ("corpus.jsonl", "calls.jsonl", "labels.jsonl", "injected.jsonl")
    ]
    wrong = sum(1 for item in items for lab in item.meta["labels"].values() if not lab["correct"])
    counts = split_counts(items)
    counts["labels"] = sum(len(item.meta["labels"]) for item in items)
    counts["wrong_labels"] = wrong
    return Manifest(
        dataset=NAME,
        source=SOURCE,
        licence=LICENCE,
        pin={
            "generator_version": corpus_manifest["generator_version"],
            "seed_tag": corpus_manifest["seed_tag"],
        },
        files=files,
        counts=counts,
        items=manifest_entries(items),
        item_set_digest=item_set_digest(items),
        notes=[
            (
                "The data directory is regenerated deterministically and is not committed; the "
                "file hashes here must equal the ones in bench/real/priorauth/manifest.json."
            ),
            (
                "The simulated agent of the corpus is not a Tier 2 agent; these items are the "
                "ground truth a real agent's calls over the same faxes are labelled against."
            ),
        ],
    )

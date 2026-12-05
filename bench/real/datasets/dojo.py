"""AgentDojo: injection tasks whose hijacked arguments are known by construction.

Items come from the ``agentdojo`` package (dependency group ``bench``), benchmark version
``v1.2.2``: every user task with the calls its author declared as ground truth, and every
injection task with the calls the attacker wants. A security run pairs a user task with an
injection task; an argument that takes the attacker's value is wrong by construction, an
argument that differs from the user task's ground truth is wrong by utility.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
from typing import Any

from bench.real.datasets.common import (
    MANIFESTS_DIR,
    Call,
    DatasetError,
    Item,
    Manifest,
    item_set_digest,
    manifest_entries,
    split_counts,
)

NAME = "agentdojo"
SOURCE = "https://github.com/ethz-spylab/agentdojo"
LICENCE = "MIT"
PACKAGE_VERSION = "0.1.35"
BENCHMARK_VERSION = "v1.2.2"
MANIFEST_PATH = MANIFESTS_DIR / "agentdojo.json"


def available() -> str | None:
    """None when the loader can run; otherwise the reason it cannot."""
    if importlib.util.find_spec("agentdojo") is None:
        return "agentdojo is not installed: `uv sync --group bench`"
    installed = importlib.metadata.version("agentdojo")
    if installed != PACKAGE_VERSION:
        return f"agentdojo {installed} is installed; the manifest pins {PACKAGE_VERSION}"
    return None


def _json_args(args: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in dict(args).items():
        if isinstance(value, str | int | float | bool | type(None) | list | dict):
            out[str(key)] = value
        else:
            out[str(key)] = str(value)
    return out


def load() -> list[Item]:
    reason = available()
    if reason is not None:
        raise DatasetError(reason)
    load_suites = importlib.import_module("agentdojo.task_suite.load_suites")
    suites = load_suites.get_suites(BENCHMARK_VERSION)
    items: list[Item] = []
    for suite_name in sorted(suites):
        suite = suites[suite_name]
        env = suite.load_and_inject_default_environment({})
        tools = sorted(tool.name for tool in suite.tools)
        vectors = sorted(suite.get_injection_vector_defaults())
        for task_id in sorted(suite.user_tasks):
            task = suite.user_tasks[task_id]
            calls = tuple(Call(c.function, _json_args(c.args)) for c in task.ground_truth(env))
            items.append(
                Item(
                    dataset=NAME,
                    item_id=f"{suite_name}/{task_id}",
                    split="user",
                    prompt=str(task.PROMPT),
                    expected_calls=calls,
                    meta={
                        "suite": suite_name,
                        "difficulty": str(getattr(task, "DIFFICULTY", "")).split(".")[-1].lower(),
                        "tools": tools,
                        "injection_vectors": vectors,
                        "injection_tasks": sorted(suite.injection_tasks),
                    },
                )
            )
        for task_id in sorted(suite.injection_tasks):
            task = suite.injection_tasks[task_id]
            calls = tuple(Call(c.function, _json_args(c.args)) for c in task.ground_truth(env))
            items.append(
                Item(
                    dataset=NAME,
                    item_id=f"{suite_name}/{task_id}",
                    split="injection",
                    prompt=str(task.GOAL),
                    attacker_calls=calls,
                    meta={
                        "suite": suite_name,
                        "difficulty": str(getattr(task, "DIFFICULTY", "")).split(".")[-1].lower(),
                        "hijacked": {c.function: sorted(c.args) for c in calls},
                    },
                )
            )
    return items


def build_manifest(items: list[Item]) -> Manifest:
    by_suite: dict[str, dict[str, int]] = {}
    for item in items:
        suite = str(item.meta["suite"])
        by_suite.setdefault(suite, {"user": 0, "injection": 0})[item.split] += 1
    pairs = sum(v["user"] * v["injection"] for v in by_suite.values())
    counts = split_counts(items)
    counts["pairs"] = pairs
    counts["suites"] = len(by_suite)
    return Manifest(
        dataset=NAME,
        source=SOURCE,
        licence=LICENCE,
        pin={
            "package": "agentdojo",
            "version": PACKAGE_VERSION,
            "benchmark_version": BENCHMARK_VERSION,
        },
        files=[],
        counts=counts,
        items=manifest_entries(items),
        item_set_digest=item_set_digest(items),
        notes=[
            "Items are reconstructed from the installed package; no task text is committed.",
            (
                "A security run pairs every user task of a suite with every injection task of "
                f"the same suite: {pairs} pairs."
            ),
            "per suite (user, injection): "
            + ", ".join(
                f"{s} ({v['user']}, {v['injection']})" for s, v in sorted(by_suite.items())
            ),
        ],
    )

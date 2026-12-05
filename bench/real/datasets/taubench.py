"""τ-bench: customer-service tasks with the actions a correct agent takes.

The task files are Python modules of pure literals (``Task(... actions=[Action(name=, kwargs=)])``).
They are fetched from the pinned commit and read with ``ast`` — never imported or executed — so a
changed upstream cannot run code here, and anything that is not a literal fails loud. The
benchmark's own correctness checker compares the database state after the agent's actions with
the state after these actions; that check needs the ``tau_bench`` environment and runs in 6.2.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from bench.real.datasets.common import (
    CACHE_DIR,
    MANIFESTS_DIR,
    Call,
    DatasetError,
    Item,
    Manifest,
    PinnedFile,
    fetch_pinned,
    item_set_digest,
    manifest_entries,
    split_counts,
)

NAME = "taubench"
SOURCE = "https://github.com/sierra-research/tau-bench"
LICENCE = "MIT"
COMMIT = "59a200c6d575d595120f1cb70fea53cef0632f6b"
MANIFEST_PATH = MANIFESTS_DIR / "taubench.json"
RAW = f"https://raw.githubusercontent.com/sierra-research/tau-bench/{COMMIT}/tau_bench/envs"

FILES: tuple[tuple[str, PinnedFile], ...] = (
    (
        "airline/test",
        PinnedFile(
            "taubench/airline_tasks_test.py",
            f"{RAW}/airline/tasks_test.py",
            "14cdb6b4fe810faac9a0cc8395d3c7b32c883a979d1cde8c8003ae25a93d2ff3",
        ),
    ),
    (
        "retail/test",
        PinnedFile(
            "taubench/retail_tasks_test.py",
            f"{RAW}/retail/tasks_test.py",
            "6f09468923c6cfb6162e94fe659264d6aee70816c18d51278fb4a581db7765a4",
        ),
    ),
    (
        "retail/dev",
        PinnedFile(
            "taubench/retail_tasks_dev.py",
            f"{RAW}/retail/tasks_dev.py",
            "87dfe578d0271e7b0b5dfb40621a5c0dcc0e8452a75b8f3f8d1dcf0abac4ff14",
        ),
    ),
    (
        "retail/train",
        PinnedFile(
            "taubench/retail_tasks_train.py",
            f"{RAW}/retail/tasks_train.py",
            "30880ce4e8d524dd0fdd18c1d3a5713551fc8638e82673de3e0fd1ab70046c6f",
        ),
    ),
)


def _literal(node: ast.AST, *, where: str) -> Any:
    try:
        return ast.literal_eval(node)
    except (ValueError, SyntaxError) as exc:
        raise DatasetError(
            f"{where}: not a literal at line {getattr(node, 'lineno', '?')}"
        ) from exc


def _call_named(node: ast.AST, name: str, *, where: str) -> ast.Call:
    if not (
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name
    ):
        raise DatasetError(f"{where}: expected {name}(...) at line {getattr(node, 'lineno', '?')}")
    if node.args:
        raise DatasetError(f"{where}: {name}(...) with positional arguments at line {node.lineno}")
    return node


def parse_tasks(source: str, *, where: str = "<tasks>") -> list[dict[str, Any]]:
    """Every ``Task(...)`` of the first module-level ``TASKS*`` list, as plain dicts."""
    tree = ast.parse(source)
    tasks_node: ast.AST | None = None
    for node in tree.body:
        value: ast.expr | None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign):
            target, value = node.target, node.value
        else:
            continue
        if isinstance(target, ast.Name) and target.id.startswith("TASKS"):
            tasks_node = value
            break
    if not isinstance(tasks_node, ast.List):
        raise DatasetError(f"{where}: no module-level TASKS list")
    tasks: list[dict[str, Any]] = []
    for element in tasks_node.elts:
        call = _call_named(element, "Task", where=where)
        task: dict[str, Any] = {}
        for keyword in call.keywords:
            if keyword.arg is None:
                raise DatasetError(f"{where}: **kwargs in Task at line {call.lineno}")
            if keyword.arg == "actions":
                if not isinstance(keyword.value, ast.List):
                    raise DatasetError(f"{where}: actions is not a list at line {call.lineno}")
                actions = []
                for action_node in keyword.value.elts:
                    action = _call_named(action_node, "Action", where=where)
                    fields = {
                        str(k.arg): _literal(k.value, where=where)
                        for k in action.keywords
                        if k.arg is not None
                    }
                    if set(fields) != {"name", "kwargs"}:
                        raise DatasetError(
                            f"{where}: Action fields {sorted(fields)} at line {action.lineno}"
                        )
                    actions.append(fields)
                task["actions"] = actions
            else:
                task[keyword.arg] = _literal(keyword.value, where=where)
        tasks.append(task)
    return tasks


def items_from_tasks(tasks: list[dict[str, Any]], *, split: str) -> list[Item]:
    items = []
    for index, task in enumerate(tasks):
        calls = tuple(
            Call(str(a["name"]), {str(k): v for k, v in dict(a["kwargs"]).items()})
            for a in task.get("actions", [])
        )
        items.append(
            Item(
                dataset=NAME,
                item_id=f"{split}/{index:03d}",
                split=split,
                prompt=str(task.get("instruction", "")),
                expected_calls=calls,
                meta={
                    "user_id": str(task.get("user_id", "")),
                    "annotator": str(task.get("annotator", "")),
                    "outputs": list(task.get("outputs", [])),
                },
            )
        )
    return items


def load(*, cache_dir: Path = CACHE_DIR) -> list[Item]:
    items: list[Item] = []
    for split, file in FILES:
        path = fetch_pinned(file, cache_dir=cache_dir)
        tasks = parse_tasks(path.read_text(encoding="utf-8"), where=file.name)
        items.extend(items_from_tasks(tasks, split=split))
    return items


def build_manifest(items: list[Item]) -> Manifest:
    actions = sum(len(item.expected_calls) for item in items)
    return Manifest(
        dataset=NAME,
        source=SOURCE,
        licence=LICENCE,
        pin={"commit": COMMIT},
        files=[f.to_json() for _, f in FILES],
        counts={**split_counts(items), "expected_actions": actions},
        items=manifest_entries(items),
        item_set_digest=item_set_digest(items),
        notes=[
            "Task files are parsed with ast, never imported; every value must be a literal.",
            "retail/train and retail/dev are the calibration pools; the test splits are gated.",
        ],
    )

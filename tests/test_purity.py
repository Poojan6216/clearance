"""Hard Rules 1 and 7, checked on the source tree.

No model, no prompt, no I/O, no clock and no randomness may live where verdicts and
guarantees are produced: ``src/clearance/stats/`` and ``src/clearance/gate/``.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src" / "clearance"
PURE_TREES = (SRC / "stats", SRC / "gate", SRC / "model" / "verdict.py")

FORBIDDEN_MODULES = {
    "time",
    "datetime",
    "random",
    "secrets",
    "uuid",
    "socket",
    "http",
    "urllib",
    "requests",
    "httpx",
    "aiohttp",
    "subprocess",
    "threading",
    "multiprocessing",
    "asyncio",
    "os",
    "sys",
    "pathlib",
    "io",
    "tempfile",
    "shutil",
    "logging",
    "clearance.inference",
    "clearance.channels",
    "clearance.runtime",
    "clearance.ledger",
    "clearance.adapters",
    "clearance.cli",
    "clearance.logs",
    "mlx",
    "mlx_lm",
    "anthropic",
    "openai",
    "torch",
}
"""Importing any of these inside the gate (directly) would be a side-effect or model path."""

GATE_FILES = [*sorted((SRC / "gate").glob("*.py")), SRC / "model" / "verdict.py"]
PURE_FILES = sorted(
    p for tree in PURE_TREES for p in ([tree] if tree.is_file() else tree.rglob("*.py"))
)


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


@pytest.mark.mandatory
@pytest.mark.parametrize("path", GATE_FILES, ids=lambda p: str(p.relative_to(SRC)))
def test_gate_imports_nothing_with_side_effects(path: Path) -> None:
    offending = {
        name
        for name in _imports(path)
        if name in FORBIDDEN_MODULES or any(name.startswith(f"{m}.") for m in FORBIDDEN_MODULES)
    }
    assert not offending, f"{path.name} imports {sorted(offending)}; decide() must stay pure"


@pytest.mark.mandatory
@pytest.mark.parametrize("path", PURE_FILES, ids=lambda p: str(p.relative_to(SRC)))
def test_no_prompt_in_stats_or_gate(path: Path) -> None:
    text = path.read_text(encoding="utf-8").lower()
    assert "prompt" not in text, f"{path} mentions a prompt; Hard Rule 1 forbids any here"
    imports = _imports(path)
    for forbidden in ("clearance.inference", "clearance.channels", "mlx", "anthropic", "openai"):
        assert not any(name == forbidden or name.startswith(forbidden + ".") for name in imports)


def test_the_pure_trees_are_not_empty() -> None:
    assert len(GATE_FILES) >= 4
    assert len(PURE_FILES) >= 10

"""Regenerate every generated document and fail on any difference (Phase 9.1 Verify).

Each generator exposes ``page() -> str`` (or the entry its registry line names), the document
exactly as its ``main`` writes it, and may expose ``extras() -> dict[str, str]`` for the other
files it writes, keyed by path (RESULTS.md's plots). This script renders every one in memory and
compares it with the committed file byte for byte, printing a unified diff on a mismatch. It writes
no committed file.

One page is not byte-reproducible by design: ``docs/demo.md`` captures real ``clearance`` runs,
whose certificate ids (ULIDs), timestamps and calibration dates change on every run. Those
tokens, and only those, are masked on both sides before its comparison; every verdict, count
and score must still match.

    PYTHONPATH=. uv run python scripts/check_generated.py              # every generated file
    PYTHONPATH=. uv run python scripts/check_generated.py README.md    # one
"""

from __future__ import annotations

import argparse
import difflib
import importlib.util
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ULID = re.compile(r"\b[0-9A-HJKMNP-TV-Z]{26}\b")
"""A certificate id: a fresh ULID per ``clearance certify``."""
TIMESTAMP = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})?"
)
"""An issue, expiry or record time."""
CERT_HASH = re.compile(r"(?<=hash=)[0-9a-f]{12}…")
"""A certificate's content hash as ``clearance report`` prints it: it covers the certificate's id
and issue time, so it is fresh per ``clearance certify`` too."""
CALIBRATION_WINDOW = re.compile(r"(?<=calibrated )\d{4}-\d{2}-\d{2}\.\.\d{4}-\d{2}-\d{2}\b")
"""A certificate's calibration window as ``clearance report`` prints it: the UTC dates of its
calibration records. The demo writes its ledger when it runs, so the window is the day it ran."""
MASK = "<volatile>"
DIFF_LINES = 60


@dataclass(frozen=True, slots=True)
class Generated:
    path: str
    """The committed file, relative to the repository root."""
    generator: str
    """The script that writes it, relative to the repository root."""
    entry: str = "page"
    """The generator's function that returns the page as its ``main`` writes it."""
    volatile: tuple[re.Pattern[str], ...] = ()
    """Tokens that legitimately differ between two runs and are masked before comparing."""


GENERATED: tuple[Generated, ...] = (
    Generated("README.md", "scripts/gen_readme.py"),
    Generated("RESULTS.md", "scripts/gen_results.py"),
    Generated("docs/statistical-guarantees.md", "scripts/gen_statistical_guarantees.py"),
    Generated("docs/local-inference.md", "scripts/gen_local_inference.py"),
    Generated("docs/threat-model.md", "scripts/gen_threat_model.py"),
    Generated(
        "docs/demo.md",
        "bench/demo.py",
        volatile=(ULID, TIMESTAMP, CERT_HASH, CALIBRATION_WINDOW),
    ),
    Generated("docs/guarantee.md", "scripts/gen_docs.py", entry="guarantee_page"),
    Generated("docs/roles.md", "scripts/gen_docs.py", entry="roles_page"),
    Generated("docs/provisioning.md", "scripts/gen_docs.py", entry="provisioning_page"),
    Generated("docs/writeup.md", "scripts/gen_writeup.py"),
)
"""Every generated document. ``scripts/check_numbers.py`` traces the numbers on the same list."""


def masked(text: str, patterns: tuple[re.Pattern[str], ...]) -> str:
    for pattern in patterns:
        text = pattern.sub(MASK, text)
    return text


_MODULES: dict[str, ModuleType] = {}


def load_generator(script: str) -> ModuleType:
    """Import a generator by path, once; its directory goes on ``sys.path`` so that a generator
    importing a sibling script works as it does from the command line."""
    if script in _MODULES:
        return _MODULES[script]
    path = ROOT / script
    name = f"_generated_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot import {script}")
    module = importlib.util.module_from_spec(spec)
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    sys.modules[name] = module
    spec.loader.exec_module(module)
    _MODULES[script] = module
    return module


def render(entry: Generated) -> dict[str, str]:
    """Every file ``entry``'s generator writes, rendered in memory: path -> text."""
    module = load_generator(entry.generator)
    page: Callable[[], str] | None = getattr(module, entry.entry, None)
    if page is None:
        raise SystemExit(f"{entry.generator} has no {entry.entry}() to render {entry.path} with")
    files = {entry.path: page()}
    extras: Callable[[], dict[str, str]] | None = getattr(module, "extras", None)
    if extras is not None:
        files.update(extras())
    return files


def cannot(exc: BaseException) -> str:
    """Why a generator could not render: the missing file, or its own message."""
    if isinstance(exc, FileNotFoundError) and exc.filename:
        return f"{exc.filename} is missing"
    return str(exc) or type(exc).__name__


def differences(entry: Generated, path: str, fresh: str) -> list[str]:
    committed_path = ROOT / path
    if not committed_path.exists():
        return [f"{path}: not generated yet; run {entry.generator}"]
    committed = committed_path.read_text(encoding="utf-8")
    patterns = entry.volatile if path == entry.path else ()
    before, after = masked(committed, patterns), masked(fresh, patterns)
    if before == after:
        return []
    diff = list(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"{path} (committed)",
            tofile=f"{path} (regenerated)",
            n=1,
        )
    )
    shown = [line.rstrip("\n") for line in diff[:DIFF_LINES]]
    if len(diff) > DIFF_LINES:
        shown.append(f"... {len(diff) - DIFF_LINES} more diff lines")
    return [f"{path}: differs from what {entry.generator} writes now", *shown]


def check(entry: Generated) -> tuple[list[str], list[str]]:
    """(problems, the paths that are current)."""
    try:
        files = render(entry)
    except (Exception, SystemExit) as exc:  # one page's missing input must not hide the others
        return [f"{entry.path}: {entry.generator} cannot render it: {cannot(exc)}"], []
    problems: list[str] = []
    current: list[str] = []
    for path, text in files.items():
        found = differences(entry, path, text)
        if found:
            problems.extend(found)
        else:
            current.append(path)
    return problems, current


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="*", help="generated files to check (default: all)")
    args = parser.parse_args(argv)
    known = {g.path for g in GENERATED}
    unknown = sorted(set(args.paths) - known)
    if unknown:
        print(f"not a generated document: {', '.join(unknown)}", file=sys.stderr)
        return 2
    failed = False
    for entry in GENERATED:
        if args.paths and entry.path not in args.paths:
            continue
        problems, current = check(entry)
        for line in problems:
            print(line, file=sys.stderr)
        failed = failed or bool(problems)
        masked_note = " (ids and timestamps masked)" if entry.volatile else ""
        for path in current:
            print(f"{path}: current{masked_note if path == entry.path else ''}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Hard Rule 10: no credentials in the repository, ever. MANDATORY."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

SKIP_DIRS = {
    ".git",
    ".venv",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
    ".hypothesis",
    "__pycache__",
    "node_modules",
    "dist",
    "build",
    ".clearance",
}
SKIP_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".pdf", ".whl", ".pyc", ".so", ".dylib", ".zip"}

# The seeded fixture is key-shaped on purpose; it is the only file allowed to be.
ALLOWED_PATHS = {Path("tests/fixtures/secrets/seeded.json")}

KEY_PATTERNS: dict[str, re.Pattern[str]] = {
    "aws_access_key_id": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "anthropic_api_key": re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}"),
    "openai_or_stripe_key": re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}"),
    "github_token": re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}"),
    "github_fine_grained": re.compile(r"\bgithub_pat_[A-Za-z0-9_]{30,}"),
    "slack_token": re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}"),
    "google_api_key": re.compile(r"\bAIza[0-9A-Za-z_-]{30,}"),
    "huggingface_token": re.compile(r"\bhf_[A-Za-z0-9]{30,}"),
    "jwt": re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    "private_key_pem": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY( BLOCK)?-----"),
    "credentials_in_url": re.compile(r"\b[a-z][a-z0-9+.-]*://[^/\s:@]+:[^@\s/]{3,}@"),
}


def _text_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if any(part in SKIP_DIRS for part in relative.parts):
            continue
        if path.suffix.lower() in SKIP_SUFFIXES:
            continue
        files.append(path)
    return files


@pytest.mark.mandatory
def test_no_key_shaped_strings_in_the_tree(repo_root: Path) -> None:
    hits: list[str] = []
    scanned = 0
    for path in _text_files(repo_root):
        relative = path.relative_to(repo_root)
        if relative in ALLOWED_PATHS:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        scanned += 1
        for number, line in enumerate(text.splitlines(), start=1):
            for name, pattern in KEY_PATTERNS.items():
                if pattern.search(line):
                    hits.append(f"{relative}:{number}: {name}: {line.strip()[:120]}")
    assert scanned > 10, "the scan found almost nothing; is repo_root right?"
    assert not hits, "key-shaped strings in the tree (Hard Rule 10):\n" + "\n".join(hits)


def test_patterns_catch_the_seeded_fixture(repo_root: Path) -> None:
    """Positive control: the scanner must flag the fixture it is allowed to skip."""
    text = (repo_root / "tests/fixtures/secrets/seeded.json").read_text(encoding="utf-8")
    caught = {name for name, pattern in KEY_PATTERNS.items() if pattern.search(text)}
    assert caught == set(KEY_PATTERNS), (
        f"patterns not exercised by the fixture: {set(KEY_PATTERNS) - caught}"
    )

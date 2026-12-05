"""Smoke test: the package imports and its version matches the installed metadata."""

from __future__ import annotations

from importlib.metadata import version

import clearance


def test_version_matches_installed_metadata() -> None:
    assert clearance.__version__ == version("clearance")

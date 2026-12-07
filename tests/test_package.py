"""Smoke test: the package imports, its version matches the installed metadata, and the release
names that version everywhere it is written (Phase 9.4)."""

from __future__ import annotations

import re
import tomllib
from importlib.metadata import version
from pathlib import Path

import clearance

ROOT = Path(__file__).resolve().parent.parent
RELEASE = re.compile(r"^## \[(\d+\.\d+\.\d+)\] - (\d{4}-\d{2}-\d{2})$", re.MULTILINE)
"""A released section of CHANGELOG.md, in the Keep a Changelog form."""


def test_version_matches_installed_metadata() -> None:
    assert clearance.__version__ == version("clearance-gate")


def test_pyproject_the_package_and_the_changelog_name_one_version() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["version"] == clearance.__version__
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    releases = RELEASE.findall(changelog)
    assert releases, "CHANGELOG.md has no released version"
    newest, _date = releases[0]
    assert newest == clearance.__version__, "the newest CHANGELOG release is not the version"
    assert changelog.index("## [Unreleased]") < changelog.index(f"## [{newest}]")

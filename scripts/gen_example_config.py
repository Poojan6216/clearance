"""Regenerate clearance.yaml.example from the template in clearance.project.

Usage: uv run python scripts/gen_example_config.py [--check]
"""

from __future__ import annotations

import sys
from pathlib import Path

from clearance.project import render_config

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "clearance.yaml.example"


def main(argv: list[str]) -> int:
    text = render_config(None)
    if "--check" in argv:
        current = TARGET.read_text(encoding="utf-8") if TARGET.exists() else ""
        if current != text:
            print(
                f"{TARGET.name} is out of date; run scripts/gen_example_config.py", file=sys.stderr
            )
            return 1
        print(f"{TARGET.name} is up to date")
        return 0
    TARGET.write_text(text, encoding="utf-8")
    print(f"wrote {TARGET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

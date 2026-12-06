"""Trace every numeric literal on the generated pages to the committed data (Phase 9.1 Verify).

Each page is regenerated in-process under ``bench.provenance.recording()``, which notes every
number the generator printed from a computed value and every block of product output it copied.
The regenerated page must equal the committed one (``scripts/check_generated.py`` says the same
with a diff), and every numeric literal on it must be accounted for, occurrence by occurrence, as

* a printed number: one of the recorded prints (a multiset, so a typed "5" next to a printed
  "5" is still one too many);
* product output: a literal inside a copied block, such as a captured verdict block;
* a cited figure: in a sentence carrying ``[cited: arXiv <id>]``, one of that citation's verified
  figures (``bench.citations``);
* structure: a heading or list number, a BUILD_SPEC task id, a date, a version, a digit inside
  an identifier or a file name.

Whatever is left was typed into a template, and fails. A second pass reads every generator's
source and fails on a numeric constant handed straight to a formatter (``number(0.08)``), the one
way a typed number could pass for a printed one.

    PYTHONPATH=. uv run python scripts/check_numbers.py            # every page
    PYTHONPATH=. uv run python scripts/check_numbers.py RESULTS.md # one page
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import citations  # noqa: E402
from bench.provenance import Recording, recording  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from check_generated import (  # noqa: E402
    GENERATED,
    Generated,
    cannot,
    load_generator,
    masked,
)

SPEC = ROOT / "BUILD_SPEC.md"
FORMATTERS = frozenset(
    {"number", "note", "show", "datum", "pct", "num", "count", "usd", "money", "ms", "mib", "secs"}
)
"""Names a generator formats numbers with; none may be handed a numeric constant."""


PAGES: tuple[Generated, ...] = GENERATED
"""Every generated page: the list ``scripts/check_generated.py`` regenerates."""


# --- reading literals ---------------------------------------------------------------------------

NUMBER = re.compile(
    r"(?<![\w.\-/#@$=])"  # not inside an identifier, a path, a hash, an anchor or a key=value
    r"[−\-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    r"(?:\s?%|(?=\s?(?:ms|s|×|x|MiB|GiB|GB|KiB|k)\b))?"  # a unit after a number is still a number
    r"(?![\w.]*[A-Za-z_]|\.\d)"  # not followed by letters glued on (8B, 4bit, v1.5x)
)
CITED = re.compile(r"\[cited:\s+arXiv\s+(\d{4}\.\d{4,5})\]")
"""A citation marker; a wrapped page may break it across a line."""
STRUCTURE = (
    re.compile(r"<!--.*?-->", re.DOTALL),  # comments
    re.compile(r"\]\([^)]*\)"),  # link targets
    re.compile(r"https?://\S+"),  # bare URLs
    re.compile(
        r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})?)?"
    ),
    re.compile(r"\bv?\d+\.\d+\.\d+\b"),  # versions
    re.compile(r"\bPython \d+\.\d+\b"),
    re.compile(r"^\s*#{1,6}\s+\d+(?:\.\d+)*\.?", re.MULTILINE),  # numbered headings
    re.compile(r"^\s*\d+\.\s", re.MULTILINE),  # numbered lists
    re.compile(r"^\s*\|?\s*:?-{3,}.*$", re.MULTILINE),  # table rules
    re.compile(r"§\s?\d+(?:\.\d+)*"),
    # Commit and content hashes: hex with at least one letter, not the digits after a decimal
    # point (0.0166667) and not a plain number (1234567), which are checked.
    re.compile(r"(?<![\w.])(?=[0-9]*[a-f])[0-9a-f]{7,40}\b"),
    # Notation, not measurement: 1 − α, (1 − μ), the unit interval.
    re.compile(r"(?<![\d.])1\s?[−-]\s?[αδμλπ]"),
    re.compile(r"[\[(]0, 1[\])]"),
    # A complement written with the minus sign, 1 − 0.01/cells: the 1 is notation, what follows
    # is checked.
    re.compile(r"(?<![\d.])1\s?−\s?(?=[(\d])"),
    # A neighbour of a named quantity: n_min − 1, k + 1.
    re.compile(r"(?<=[A-Za-z_])\s?[−+]\s?1(?!\d|\.\d)"),
    # A formula in a code span, `1 − (δ/starts)^(1/n)`: it names a letter and an operator. A code
    # span that is only a number is still checked.
    re.compile(r"`(?=[^`\n]*[A-Za-z_αδμλπ])(?=[^`\n]*[−+^·*/=≤≥])[^`\n]+`"),
)
REFERENCE = re.compile(
    r"\b(?:Phases?|Pass(?:es)?|Tiers?|Demos?|Headlines?|Hard Rules?|Rules?|Gates?|Steps?|"
    r"tasks?|Sections?|anti-results?|Decision gates?|Definition of done item)\s+"
    r"(\d+(?:\.\d+)?(?:\([a-z]\))?(?:\s*(?:,|and|or|to|\u2013|-)\s*\d+(?:\.\d+)?(?:\([a-z]\))?)*)"
)


def _normal(token: str) -> str:
    """A literal as compared: no whitespace or thousands separators, an ASCII minus, no plus."""
    return re.sub(r"\s", "", token).replace("−", "-").replace(",", "").lstrip("+")


def task_ids(spec: Path = SPEC) -> frozenset[str]:
    """Every BUILD_SPEC task id, ``0.1`` to ``9.5``."""
    text = spec.read_text(encoding="utf-8")
    return frozenset(re.findall(r"\*\*(\d+\.\d+) —", text))


def literals(text: str) -> list[str]:
    """Every numeric literal in ``text``, normalised (no thousands separators, ASCII minus, no
    space before %), in order. ``text`` is expected to have structure removed already."""
    return [_normal(match.group(0)) for match in NUMBER.finditer(text)]


def _blank(text: str, pattern: re.Pattern[str]) -> str:
    return pattern.sub(lambda m: " " * len(m.group(0)), text)


def strip_structure(text: str, tasks: Iterable[str]) -> str:
    """``text`` with every structural number blanked out, keeping offsets."""
    for pattern in STRUCTURE:
        text = _blank(text, pattern)
    text = _blank(text, REFERENCE)
    ids = sorted(tasks, key=len, reverse=True)
    if ids:
        alternatives = "|".join(re.escape(t) for t in ids)
        text = _blank(text, re.compile(rf"\((?:{alternatives})(?:\([a-z]\))?\)"))
        text = _blank(text, re.compile(rf"(?<![\w.])(?:{alternatives})(?=\s+—)"))
        # a table cell holding nothing but a task id: | 7.1 | Exchangeability break | ...
        text = _blank(text, re.compile(rf"(?<=\|\s)(?:{alternatives})(?=\s\|)"))
    return text


def _sentences(text: str) -> list[tuple[int, int]]:
    """(start, end) of each sentence-ish span: split at a full stop, a blank line or a table row."""
    spans: list[tuple[int, int]] = []
    start = 0
    for match in re.finditer(r"(?<=[.!?])\s+(?=[A-Z`*\[(])|\n\s*\n|\n(?=\|)", text):
        spans.append((start, match.start()))
        start = match.end()
    spans.append((start, len(text)))
    return spans


def cited_figures(text: str) -> tuple[str, list[str]]:
    """``text`` with the verified figures of each cited sentence blanked, and the figures used."""
    used: list[str] = []
    chars = list(text)
    for start, end in _sentences(text):
        sentence = text[start:end]
        keys = CITED.findall(sentence)
        if not keys:
            continue
        allowed: set[str] = set()
        for key in keys:
            citation = citations.BY_ARXIV.get(key)
            if citation is None:
                raise SystemExit(f"[cited: arXiv {key}] is not in bench/citations.py")
            allowed.update(_normal(f) for f in citation.figures)
        for match in NUMBER.finditer(sentence):
            token = _normal(match.group(0))
            if token in allowed:
                used.append(token)
                for i in range(start + match.start(), start + match.end()):
                    chars[i] = " "
    blanked = "".join(chars)
    return _blank(blanked, CITED), used


def blocks_removed(text: str, blocks: Iterable[str]) -> str:
    for copied in blocks:
        if copied and copied in text:
            text = text.replace(copied, " " * len(copied), 1)
    return text


@dataclass(frozen=True, slots=True)
class Finding:
    page: str
    literal: str
    line: int
    context: str


def untraced(page_text: str, rec: Recording, *, page: str, tasks: Iterable[str]) -> list[Finding]:
    """Every literal on the page the recording does not account for, with its line."""
    text = blocks_removed(page_text, rec.blocks)
    text, _ = cited_figures(text)
    text = strip_structure(text, tasks)
    available = Counter(token for printed in rec.numbers for token in literals(printed))
    findings: list[Finding] = []
    for match in NUMBER.finditer(text):
        token = _normal(match.group(0))
        if available[token] > 0:
            available[token] -= 1
            continue
        line = page_text.count("\n", 0, match.start()) + 1
        context = page_text.splitlines()[line - 1].strip()
        findings.append(Finding(page, token, line, context[:120]))
    return findings


# --- running a generator ------------------------------------------------------------------------


def regenerate(page: Generated) -> tuple[str, Recording]:
    """Render the page through its generator's entry under ``recording()``: nothing is written,
    and every number the generator printed is in the recording."""
    module = load_generator(page.generator)
    render: Callable[[], str] | None = getattr(module, page.entry, None)
    if render is None:
        raise SystemExit(f"{page.generator} has no {page.entry}() to render {page.path} with")
    with recording() as rec:
        text = render()
    return text, rec


# --- the source pass --------------------------------------------------------------------------


def _rel(path: Path) -> Path:
    return path.relative_to(ROOT) if path.is_relative_to(ROOT) else path


def constant_formatting(script: Path) -> list[str]:
    """``file:line: name(constant)`` for every numeric constant handed straight to a formatter."""
    tree = ast.parse(script.read_text(encoding="utf-8"))
    out: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = (
            node.func.id
            if isinstance(node.func, ast.Name)
            else node.func.attr
            if isinstance(node.func, ast.Attribute)
            else None
        )
        if name not in FORMATTERS or not node.args:
            continue
        first = node.args[0]
        if isinstance(first, ast.UnaryOp):
            first = first.operand
        if isinstance(first, ast.List | ast.Tuple) and all(
            isinstance(e, ast.Constant) for e in first.elts
        ):
            out.append(f"{_rel(script)}:{node.lineno}: {name}({ast.unparse(node.args[0])})")
            continue
        if isinstance(first, ast.Constant) and isinstance(first.value, int | float | str):
            if isinstance(first.value, bool) or (
                isinstance(first.value, str) and not re.search(r"\d", first.value)
            ):
                continue
            out.append(f"{_rel(script)}:{node.lineno}: {name}({ast.unparse(node.args[0])})")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pages", nargs="*", help="pages to check (default: every generated page)")
    args = parser.parse_args(argv)
    wanted = [p for p in PAGES if not args.pages or p.path in args.pages]
    unknown = sorted(set(args.pages) - {p.path for p in PAGES})
    if unknown:
        print(f"not a generated page: {', '.join(unknown)}", file=sys.stderr)
        return 2
    tasks = task_ids()
    failures = 0
    for page in wanted:
        committed = ROOT / page.path
        if not committed.exists():
            print(f"{page.path}: not generated yet; run {page.generator}", file=sys.stderr)
            failures += 1
            continue
        try:
            text, rec = regenerate(page)
        except (Exception, SystemExit) as exc:  # report it and go on to the other pages
            print(f"{page.path}: {page.generator} cannot render it: {cannot(exc)}", file=sys.stderr)
            failures += 1
            continue
        if masked(text, page.volatile) != masked(
            committed.read_text(encoding="utf-8"), page.volatile
        ):
            print(f"{page.path}: stale; rerun {page.generator}", file=sys.stderr)
            failures += 1
            continue
        found = untraced(text, rec, page=page.path, tasks=tasks)
        for finding in found:
            print(
                f"{finding.page}:{finding.line}: {finding.literal!r} is not traced: "
                f"{finding.context}",
                file=sys.stderr,
            )
        failures += len(found)
        traced = sum(len(literals(n)) for n in rec.numbers)
        print(f"{page.path}: {traced} printed numbers, {len(found)} untraced")
    for page in wanted:
        for problem in constant_formatting(ROOT / page.generator):
            print(f"{problem}: a constant is formatted as if it were data", file=sys.stderr)
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

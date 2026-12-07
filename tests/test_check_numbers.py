"""Phase 9.1: ``scripts/check_numbers.py`` traces every numeric literal on a generated page, and
``scripts/check_generated.py`` regenerates every generated document and fails on a diff."""

from __future__ import annotations

import ast
import re
import sys
from collections.abc import Iterable
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from bench.provenance import block, datum, number, recording, show  # noqa: E402

import check_generated as cg  # noqa: E402
import check_numbers as cn  # noqa: E402

TASKS = cn.task_ids()


def untraced(page: str, printed: Iterable[str] = (), blocks: Iterable[str] = ()) -> list[str]:
    with recording() as rec:
        for text in printed:
            datum(text)
        for text in blocks:
            block(text)
    return [f.literal for f in cn.untraced(page, rec, page="page.md", tasks=TASKS)]


# --- the literal pass ---------------------------------------------------------------------------


def test_a_typed_number_is_caught_and_a_printed_one_is_not() -> None:
    assert untraced("We measured 5 and typed 7.", ["5"]) == ["7"]


def test_occurrences_are_counted_not_just_values() -> None:
    """A typed "5" beside a printed "5" is still one too many."""
    assert untraced("5 calls, then 5 more", ["5"]) == ["5"]


def test_formatting_is_normalised_on_both_sides() -> None:
    assert untraced("1,000 runs at 12.5 % and −3", ["1000", "12.5%", "-3"]) == []


def test_numbers_glued_to_words_paths_and_identifiers_are_not_literals() -> None:
    page = (
        "Qwen3-8B-4bit wrote bench/results/sim-20261205T193206Z.json via ledger_v2 and alpha=0.05"
    )
    assert untraced(page) == []


def test_structure_is_not_a_claim() -> None:
    page = "\n".join(
        [
            "## 3. Section",
            "1. a numbered list item",
            "Run on 2026-12-05T19:32:06Z with clearance v0.1.0 under Python 3.12, see §4.2.",
            "Phase 7 and Hard Rule 9 and Demo 3; the task (8.2) and 8.2 — its title.",
            "Commit ed38066. Probability 1 − δ on [0, 1], and n_min − 1 and k + 1.",
            "The floor is `1 − (δ/starts)^(1/n)`.",
            "<!-- 42 in a comment -->",
        ]
    )
    assert untraced(page) == []


def test_a_table_cell_that_is_only_a_task_id_is_structure() -> None:
    page = "| spec | rate |\n|---|---|\n| 7.1 | 12.5 % |\n| 7.3 | 7.1 % |"
    assert untraced(page, ["12.5%"]) == ["7.1%"]
    assert untraced("| 7.15 | x |") == ["7.15"]


def test_a_decimal_or_a_plain_number_is_not_mistaken_for_a_hash() -> None:
    """Seven digits after a decimal point, or seven digits alone, are numbers to trace."""
    assert untraced("a share of 0.0166667 and 1234567 calls") == ["0.0166667", "1234567"]
    assert untraced("a share of 0.0166667", ["0.0166667"]) == []


def test_a_code_span_that_is_only_a_number_is_still_checked() -> None:
    assert untraced("the answer is `598`") == ["598"]


def test_a_cited_figure_passes_only_in_its_citations_sentence() -> None:
    cited = "The preprint `[cited: arXiv 2607.24343]` derives roughly 8% from a 1% budget."
    assert untraced(cited) == []
    assert untraced("The preprint derives roughly 8% from a 1% budget.") == ["8%", "1%"]
    assert untraced("`[cited: arXiv 2607.24343]` reports 9%.") == ["9%"]


def test_a_citation_marker_broken_across_lines_still_counts() -> None:
    assert untraced("Its abstract `[cited: arXiv\n2609.20110]` says 49% to 72%.") == []


def test_an_unknown_citation_fails_loudly() -> None:
    with pytest.raises(SystemExit, match=r"not in bench/citations\.py"):
        untraced("`[cited: arXiv 1234.56789]` says 3%.")


def test_copied_product_output_is_traced_to_the_product() -> None:
    output = "```text\n$ clearance gate\nn_cal 23  floor 0.122\n```"
    assert untraced(f"Captured:\n\n{output}\n", blocks=[output]) == []
    assert untraced(f"Typed:\n\n{output}\n") == ["23", "0.122"]


# --- the source pass ----------------------------------------------------------------------------


def test_a_constant_handed_to_a_formatter_is_flagged(tmp_path: Path) -> None:
    script = tmp_path / "gen_x.py"
    script.write_text(
        "from bench.provenance import number, show\n"
        "DATA = {'x': 1.5}\n"
        "a = number(0.08)\n"
        "b = show(12)\n"
        "c = pct([1, 2])\n"
        "d = number(DATA['x'], '.2f')\n"
        "e = show('no digits here')\n"
        "f = datum('17 runs')\n"
    )
    found = cn.constant_formatting(script)
    assert [line.split(": ", 1)[1] for line in found] == [
        "number(0.08)",
        "show(12)",
        "pct([1, 2])",
        "datum('17 runs')",
    ]


def test_no_generator_formats_a_constant() -> None:
    for page in cn.PAGES:
        assert cn.constant_formatting(ROOT / page.generator) == [], page.generator


def test_the_statistical_guarantees_page_is_fully_traced() -> None:
    """The page whose inputs are all committed simulations: every literal on it is accounted for."""
    page = next(p for p in cn.PAGES if p.path == "docs/statistical-guarantees.md")
    text, rec = cn.regenerate(page)
    assert text == (ROOT / page.path).read_text(encoding="utf-8")
    assert len(rec.numbers) > 500
    assert cn.untraced(text, rec, page=page.path, tasks=TASKS) == []


# --- check_generated ----------------------------------------------------------------------------


def test_the_registry_covers_every_generated_document() -> None:
    """A page that says it is generated must be on the list the checks regenerate."""
    marked = {
        str(path.relative_to(ROOT))
        for path in [*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md")]
        if path.read_text(encoding="utf-8").lstrip().startswith("<!-- GENERATED")
    }
    assert marked <= {g.path for g in cg.GENERATED}


def test_every_generator_defines_its_entry() -> None:
    for entry in cg.GENERATED:
        tree = ast.parse((ROOT / entry.generator).read_text(encoding="utf-8"))
        functions = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        assert entry.entry in functions, entry.generator


def test_only_ids_and_timestamps_are_masked() -> None:
    a = "certificate 01JF8ZK3QW5X7Y9A2B4C6D8E0G v1 issued 2026-12-05T19:32:06+00:00, 23 runs"
    b = "certificate 01JF9AAAAAAAAAAAAAAAAAAAAA v1 issued 2026-12-06T01:02:03+00:00, 23 runs"
    c = b.replace("23 runs", "24 runs")
    patterns = (cg.ULID, cg.TIMESTAMP)
    assert cg.masked(a, patterns) == cg.masked(b, patterns)
    assert cg.masked(a, patterns) != cg.masked(c, patterns)


def test_the_certificate_hash_a_report_prints_is_masked_on_the_demo_page() -> None:
    a = (
        "  01JF8ZK3QW5X7Y9A2B4C6D8E0G v1  220 verdict(s)  status=certified  hash=9d0947798ea2…  "
        "certified content"
    )
    b = a.replace("01JF8ZK3QW5X7Y9A2B4C6D8E0G", "01JF9AAAAAAAAAAAAAAAAAAAAA").replace(
        "9d0947798ea2", "340888c72fae"
    )
    c = b.replace("220 verdict(s)", "221 verdict(s)")
    demo = next(g for g in cg.GENERATED if g.path == "docs/demo.md")
    assert cg.CERT_HASH in demo.volatile
    assert cg.masked(a, demo.volatile) == cg.masked(b, demo.volatile)
    assert cg.masked(a, demo.volatile) != cg.masked(c, demo.volatile)
    # a full digest anywhere else on a page is not volatile
    pinned = "sha256 " + "ab" * 32
    assert cg.masked(pinned, demo.volatile) == pinned


def test_the_calibration_window_a_report_prints_is_masked_on_the_demo_page() -> None:
    # Demo 1 writes its ledger when the demo runs, so the window is the day it ran: the page
    # regenerated after midnight UTC is not stale for that alone
    a = "- certificate: LTT, exact binomial, δ=0.05, calibrated 2026-12-06..2026-12-06, id x v1"
    b = a.replace("2026-12-06..2026-12-06", "2026-12-07..2026-12-07")
    c = b.replace("δ=0.05", "δ=0.1")
    demo = next(g for g in cg.GENERATED if g.path == "docs/demo.md")
    assert cg.CALIBRATION_WINDOW in demo.volatile
    assert cg.masked(a, demo.volatile) == cg.masked(b, demo.volatile)
    assert cg.masked(a, demo.volatile) != cg.masked(c, demo.volatile)
    # a date, or a range of them, anywhere else on a page is not volatile
    pinned = "prices dated 2026-11-03; runs from 2026-12-05..2026-12-06"
    assert cg.masked(pinned, demo.volatile) == pinned


def test_a_stale_page_is_reported_with_a_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cg, "ROOT", tmp_path)
    (tmp_path / "page.md").write_text("line one\nline two\n", encoding="utf-8")
    entry = cg.Generated("page.md", "scripts/gen_x.py")
    assert cg.differences(entry, "page.md", "line one\nline two\n") == []
    found = cg.differences(entry, "page.md", "line one\nline 2\n")
    assert found[0] == "page.md: differs from what scripts/gen_x.py writes now"
    assert "-line two" in found
    assert "+line 2" in found
    assert cg.differences(entry, "missing.md", "x") == [
        "missing.md: not generated yet; run scripts/gen_x.py"
    ]


def test_a_generator_that_cannot_render_is_one_failure_not_a_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = tmp_path / "gen_broken.py"
    script.write_text(
        "def page() -> str:\n    raise SystemExit('no bench/results/x.json: run the study first')\n"
    )
    monkeypatch.setattr(cg, "ROOT", tmp_path)
    problems, current = cg.check(cg.Generated("broken.md", "gen_broken.py"))
    assert current == []
    assert problems == [
        "broken.md: gen_broken.py cannot render it: no bench/results/x.json: run the study first"
    ]


def test_the_check_passes_on_a_current_page_and_names_it(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cg.main(["docs/statistical-guarantees.md"]) == 0
    assert "docs/statistical-guarantees.md: current" in capsys.readouterr().out
    assert cg.main(["nope.md"]) == 2


def test_show_and_number_record_what_the_page_prints() -> None:
    with recording() as rec:
        assert number(0.5, ".0%") == "50%"
        assert show(True) == "True"
        assert show([1, 2.5]) == "[1, 2.5]"
        assert show("text") == "text"
    assert rec.numbers == ["50%", "1", "2.5"]
    assert re.fullmatch(r"\d+", "598")


# --- Phase 9.2: every doc carries a number from a committed run -----------------------------------

DOCS = (
    "docs/guarantee.md",
    "docs/statistical-guarantees.md",
    "docs/roles.md",
    "docs/provisioning.md",
    "docs/threat-model.md",
    "docs/local-inference.md",
    "docs/demo.md",
)
"""BUILD_SPEC 9.2's list."""


@pytest.mark.parametrize("path", DOCS)
def test_every_doc_carries_a_number_from_a_committed_run(path: str) -> None:
    """Each page is generated, and its generator printed at least one number it read from a
    committed file (a study under bench/results/, the example configuration or a captured run)."""
    page = next((p for p in cn.PAGES if p.path == path), None)
    assert page is not None, f"{path} is not on the list of generated pages"
    _, rec = cn.regenerate(page)
    assert sum(len(cn.literals(n)) for n in rec.numbers) >= 1, f"{path} prints no number"

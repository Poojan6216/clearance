"""The committed checker measurements, ``bench/results/local-inference.json`` (Phase 3.5).

The file is produced by ``bench/local/checker_smoke.py`` on the reference machine. These tests
check its shape, its internal consistency, that the memory verdict the spec asks for (the 4B
becomes the default only if pressure leaves green with the 8B resident) is the one the example
configuration encodes, and that nothing identifying the owner or the corpus values is in it.
"""

from __future__ import annotations

import getpass
import json
import re
from collections.abc import Mapping
from pathlib import Path

import pytest

from clearance.config import load_config

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "bench" / "results" / "local-inference.json"
EXAMPLE_CONFIG = ROOT / "clearance.yaml.example"
HEX40 = re.compile(r"^[0-9a-f]{40}$")
GREEN = "normal"


@pytest.fixture(scope="module")
def report() -> Mapping[str, object]:
    loaded: Mapping[str, object] = json.loads(RESULTS.read_text(encoding="utf-8"))
    return loaded


def checkers(report: Mapping[str, object]) -> dict[str, Mapping[str, object]]:
    rows = report["checkers"]
    assert isinstance(rows, list)
    assert rows
    out: dict[str, Mapping[str, object]] = {}
    for row in rows:
        assert isinstance(row, Mapping)
        out[str(row["role"])] = row
    return out


def number(value: object) -> float:
    assert isinstance(value, (int, float)), value
    assert not isinstance(value, bool), value
    return float(value)


def test_report_records_its_provenance_and_the_machine(report: Mapping[str, object]) -> None:
    assert report["study"] == "local-inference"
    assert report["format_version"] == 1
    assert report["generated_at"]
    assert report["clearance_version"]
    assert re.fullmatch(r"[0-9a-f]{7,40}", str(report["generated_from_commit"]))
    machine = report["machine"]
    assert isinstance(machine, Mapping)
    assert machine["chip"]
    assert machine["mlx"]
    assert machine["mlx_lm"]
    assert number(machine["gpu_max_recommended_working_set_gb"]) <= number(
        machine["gpu_memory_size_gb"]
    )
    idle = report["memory_pressure_idle"]
    assert isinstance(idle, Mapping)
    assert idle["level_name"] in ("normal", "warning", "critical")
    corpus = report["corpus"]
    assert isinstance(corpus, Mapping)
    assert corpus["corpus"] == "priorauth-synthetic"


def test_both_pinned_checkers_were_measured_and_are_consistent(
    report: Mapping[str, object],
) -> None:
    rows = checkers(report)
    assert set(rows) == {"checker", "checker_2"}
    calls = int(str(report["calls_per_checker"]))
    assert calls > 0
    for role, row in rows.items():
        assert row["measured"] is True, (role, row.get("why_not"))
        assert HEX40.match(str(row["revision"]))
        pin = row["model_pin"]
        assert isinstance(pin, Mapping)
        assert pin["revision"] == row["revision"]
        assert pin["model"] == row["model"]
        assert row["calls"] == calls
        assert int(str(row["arguments"])) >= calls
        latency = row["latency"]
        assert isinstance(latency, Mapping)
        assert latency["prompts"] == calls
        assert (
            0.0
            < number(latency["p50_seconds"])
            <= number(latency["p95_seconds"])
            <= number(latency["max_seconds"])
        )
        counters = row["counters"]
        assert isinstance(counters, Mapping)
        assert counters["calls"] == calls
        assert int(str(counters["missing_arguments"])) <= int(str(row["arguments"]))
        assert number(row["output_tokens_per_second"]) > 0
        assert number(row["peak_memory_gb"]) >= number(row["memory_after_load_gb"]) * 0.9
        assert number(row["memory_after_unload_gb"]) < number(row["memory_after_load_gb"])
        pressure = row["memory_pressure_while_resident"]
        assert isinstance(pressure, Mapping)
        assert pressure["level_name"] in ("normal", "warning", "critical")
    # the alternative is a different model family on purpose (Phase 7.2)
    assert (
        str(rows["checker"]["model"]).split("/")[-1].split("-")[0].lower()
        != str(rows["checker_2"]["model"]).split("/")[-1].split("-")[0].lower()
    )


def test_the_default_checker_follows_the_memory_verdict(report: Mapping[str, object]) -> None:
    """BUILD_SPEC Phase 3.5: if memory pressure leaves green with the 8B resident, the 4B becomes
    the default and the 8B the opt-in. The example configuration must encode the measured
    verdict, whichever way it went."""
    rows = checkers(report)
    eight_b = rows["checker"]
    four_b = rows["checker_2"]
    pressure = eight_b["memory_pressure_while_resident"]
    assert isinstance(pressure, Mapping)
    config = load_config(EXAMPLE_CONFIG)
    default = config.inference.checker
    alternative = config.inference.checker_2
    assert alternative is not None
    if pressure["level_name"] == GREEN:
        assert default.model == eight_b["model"]
        assert default.revision == eight_b["revision"]
        assert alternative.model == four_b["model"]
    else:
        assert default.model == four_b["model"]
        assert default.revision == four_b["revision"]
        assert alternative.model == eight_b["model"]


def test_no_value_or_owner_name_reached_the_results_file() -> None:
    text = RESULTS.read_text(encoding="utf-8")
    assert "relay.example" not in text
    assert not re.search(r"\bMBR[- ]?\d", text)
    assert not re.search(r"\b15\d{8}\b", text)
    assert "/Users/" not in text
    assert getpass.getuser() not in text

"""Phase 6.4: ``bench/local/two_pass.py`` times the second pass over a scored run and prices the
first; ``scripts/gen_local_inference.py`` renders the result.

The fixture is the demo tests' prior-auth-shaped fake run, scored with the model-free channels,
so pass 1's numbers are whatever that pass recorded and pass 2 is measured here for real.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from bench.local import two_pass
from bench.provenance import recording
from bench.real.score_runs import Scorer, score_run

from clearance.config import load_config
from tests.test_real_study import fake_factory, fake_priorauth_run, model_free_config

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import check_numbers  # noqa: E402
import gen_local_inference  # noqa: E402


@pytest.fixture(scope="module")
def measured(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    tmp_path = tmp_path_factory.mktemp("two-pass")
    config_path = model_free_config(tmp_path)
    run_dir = fake_priorauth_run(tmp_path)
    scorer = Scorer.build(load_config(config_path), completer_factory=fake_factory)
    score_run(
        run_dir,
        scorer,
        out_dir=tmp_path / "scored",
        config_path=config_path,
        progress=lambda _: None,
    )
    return tmp_path, two_pass.measure(tmp_path / "scored", work=tmp_path / "work")


def test_records_its_provenance_and_source(measured: tuple[Path, dict[str, Any]]) -> None:
    _, data = measured
    assert data["study"] == "two-pass"
    assert data["format_version"] == 1
    assert data["generated_at"]
    assert data["clearance_version"]
    assert data["generated_from_commit"]
    assert data["machine"]["chip"]
    assert data["source"]["run_id"] == "priorauth-local-20260101T000000Z"
    assert data["source"]["calls"] == 440
    assert data["source"]["checker"] == "fake:fake-checker"


def test_pass_1_is_read_from_the_scoring_manifest(measured: tuple[Path, dict[str, Any]]) -> None:
    tmp_path, data = measured
    manifest = json.loads(
        (tmp_path / "scored" / "priorauth-local-20260101T000000Z" / "manifest.json").read_text()
    )
    p1 = data["pass_1_capture"]
    assert p1["calls"] == manifest["counters"]["calls"] == 440
    assert p1["arguments"] == manifest["counters"]["arguments"]
    assert p1["wall_seconds"] == round(manifest["wall_seconds"], 6)
    assert set(p1["channels"]) == set(manifest["channels"])
    for channel_id, block in p1["channels"].items():
        # both are rounded to six decimals in the file
        assert block["seconds_per_call"] == pytest.approx(
            block["seconds"] / block["calls"], abs=2e-6
        )
        assert channel_id in manifest["channels"]
    assert p1["tokens"]["agreement"] is None  # the model-free config has no agreement channel
    assert p1["tokens"]["verbalized"]["arguments"] > 0
    assert p1["calls_per_minute"] is None or p1["calls_per_minute"] > 0


def test_pass_2_certifies_gates_and_reports_with_timings(
    measured: tuple[Path, dict[str, Any]],
) -> None:
    _, data = measured
    p2 = data["pass_2_certify"]
    # Demo 1's workload: the intake agent's submissions of the fixture's 240, split by task
    assert p2["calibration_calls"] == 126
    assert p2["calibration_labels"] > 0
    for key in ("ledger_build_seconds", "certify_seconds", "report_seconds", "seconds"):
        assert p2[key] > 0, key
    cert = p2["certificate"]
    assert cert["status"] == "certified"
    assert "credential" in cert["certified_roles"]
    gate = p2["gate"]
    assert gate["test_calls"] == 114
    assert sum(gate["verdicts"].values()) == 114
    assert gate["calls_per_second"] > 0
    assert p2["peak_rss_gb"] > 0
    assert p2["report_records"] > 240
    assert data["two_pass_wall_seconds"] == pytest.approx(
        data["pass_1_capture"]["wall_seconds"] + p2["ledger_build_seconds"] + p2["certify_seconds"],
        abs=1e-5,
    )


def test_cost_is_free_locally_and_unpriced_without_the_agreement_channel(
    measured: tuple[Path, dict[str, Any]],
) -> None:
    _, data = measured
    cost = data["cost"]
    assert cost["runs"] == 1000
    assert cost["local"]["usd"] == 0.0
    assert "machine's time" in cost["local"]["basis"]
    for model in two_pass.HOSTED_MODELS:
        block = cost["hosted"][model]
        assert block["usd_agreement"] is None
        assert "did not run" in block["basis"]
    assert cost["tokens_per_call"]["verbalized_input"] > 0


def test_cost_prices_hosted_runs_at_the_list_price() -> None:
    p1 = {
        "calls": 100,
        "seconds_per_call": 3.0,
        "machine": {"chip": "x"},
        "tokens": {
            "agreement": {"calls": 100, "input": 50_000, "output": 10_000},
            "verbalized": {"arguments": 800, "input": 40_000, "output": 4_000},
        },
    }
    cost = two_pass.cost_per_runs(p1, runs=1000)
    per = cost["tokens_per_call"]
    assert per["agreement_input"] == 500
    assert per["agreement_output"] == 100
    assert per["verbalized_input"] == 400
    assert per["verbalized_output"] == 40
    sonnet = cost["hosted"]["claude-sonnet-5-5"]
    # 1,000 runs: 500k in at $2/M + 100k out at $10/M
    assert sonnet["usd_agreement"] == pytest.approx(0.5 * 2.0 + 0.1 * 10.0)
    assert sonnet["usd_agreement_and_verbalized"] == pytest.approx(
        (0.5 + 0.4) * 2.0 + (0.1 + 0.04) * 10.0
    )
    assert "list price dated" in sonnet["basis"]
    assert cost["local"]["usd"] == 0.0
    assert cost["local"]["machine_minutes"] == pytest.approx(50.0)


def test_ram_tier_names_the_machine_and_the_verdict(measured: tuple[Path, dict[str, Any]]) -> None:
    _, data = measured
    ram = data["ram_tier"]
    assert ram["tier"].endswith(" GB")
    assert ram["pass_2_peak_rss_gb"] > 0
    assert isinstance(ram["fits"], bool)


def test_sections_render_from_the_measurement(measured: tuple[Path, dict[str, Any]]) -> None:
    _, data = measured
    latency = gen_local_inference.section_real_latency(data)
    assert "| Channel |" in latency
    assert "`grounding`" in latency
    assert "did not run" in latency  # the agreement channel, under the model-free config
    passes = gen_local_inference.section_two_pass(data)
    assert "Two-pass total" in passes
    assert "certified content, credential, selector, target" in passes
    cost = gen_local_inference.section_cost(data)
    assert "calls scored per minute" in cost
    assert "$0.00" in cost
    assert "`claude-sonnet-5-5`" in cost
    ram = gen_local_inference.section_ram(data)
    assert "tier.**" in ram
    for text in (latency, passes, cost, ram):
        assert "None" not in text


def test_sections_render_a_linux_runners_machine(measured: tuple[Path, dict[str, Any]]) -> None:
    """Off macOS no pressure level is read, and a CPU name can carry a bare number ("80-Core"):
    the page says the level was not sampled, and the name's digits are traced as data."""
    _, data = measured
    linux = copy.deepcopy(data)
    linux["ram_tier"]["pass_1_pressure_while_resident"] = None
    machine = linux["cost"]["local"].get("machine") or {}
    linux["cost"]["local"]["machine"] = {**machine, "chip": "AMD EPYC 9V74 80-Core Processor"}
    with recording() as rec:
        sections = [gen_local_inference.section_cost(linux), gen_local_inference.section_ram(linux)]
    text = "\n\n".join(sections)
    assert "None" not in text
    flat = " ".join(text.split())  # the page wraps its lines
    assert "memory pressure not sampled on this platform" in flat
    assert "AMD EPYC 9V74 80-Core Processor" in flat
    found = check_numbers.untraced(
        text, rec, page="docs/local-inference.md", tasks=check_numbers.task_ids()
    )
    assert found == [], [(f.line, f.literal, f.context) for f in found]


def test_cli_writes_the_file(tmp_path: Path, measured: tuple[Path, dict[str, Any]]) -> None:
    source_tmp, _ = measured
    out = tmp_path / "two-pass.json"
    code = two_pass.main(
        [
            "--scored-dir",
            str(source_tmp / "scored"),
            "--out",
            str(out),
            "--work",
            str(tmp_path / "w"),
        ]
    )
    assert code == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["study"] == "two-pass"
    assert two_pass.main(["--scored-dir", str(tmp_path / "none"), "--out", str(out)]) == 1


def test_the_cost_section_sets_a_measured_hosted_pass_beside_the_estimate(
    measured: tuple[Path, dict[str, Any]],
) -> None:
    _, data = measured
    run = {
        "run_id": data["source"]["run_id"],
        "hosted": {
            "checker": {
                "model": "claude-sonnet-5-5",
                "latency": {"p50_seconds": 1.9, "p95_seconds": 2.4},
            },
            "agreement_tokens_per_call": {"input": 775.4, "output": 150.2},
            "cost_per_call_usd": 0.003053,
        },
    }
    text = " ".join(gen_local_inference.section_cost(data, run).split())
    assert "Measured since (Phase 6.5)" in text
    assert "`claude-sonnet-5-5`, took 775 input and 150 output tokens per call" in text
    assert "$3.05 for 1,000 runs at the same list price" in text
    assert "median of 1.90 s per prompt (p95 2.40 s)" in text
    assert "None" not in text
    assert "Measured since" not in gen_local_inference.section_cost(data)

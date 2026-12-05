"""The committed channel benchmark on the synthetic prior-auth corpus (Phase 3.4 and 3.5 Verify).

``bench/results/channels-priorauth.json`` is a measurement, not a claim: these tests check that
the file says what the Verify steps ask for, that its numbers are consistent with each other,
that the default channel lists follow the Phase 3 Gate's rule against it, and that no argument
value (or the machine owner's name) leaked into it. They do not assert any number that the file
does not itself carry.
"""

from __future__ import annotations

import getpass
import json
import re
from collections.abc import Mapping
from pathlib import Path

import pytest

from clearance.config import load_config
from clearance.model.calls import ArgumentRole

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "bench" / "results" / "channels-priorauth.json"
EXAMPLE_CONFIG = ROOT / "clearance.yaml.example"
ROLES = ["target", "credential", "selector", "control", "content"]
ZERO_MODEL_CHANNELS = ("schema", "allowlist")
MODEL_CHANNELS = ("grounding", "verbalized", "agreement")
HEX40 = re.compile(r"^[0-9a-f]{40}$")


@pytest.fixture(scope="module")
def report() -> Mapping[str, object]:
    loaded: Mapping[str, object] = json.loads(RESULTS.read_text(encoding="utf-8"))
    return loaded


def channel(report: Mapping[str, object], name: str) -> Mapping[str, object]:
    channels = report["channels"]
    assert isinstance(channels, Mapping)
    found = channels[name]
    assert isinstance(found, Mapping)
    return found


def cell(block: Mapping[str, object], key: str) -> Mapping[str, object]:
    found = block[key]
    assert isinstance(found, Mapping), key
    return found


def number(value: object) -> float:
    assert isinstance(value, (int, float)), value
    assert not isinstance(value, bool), value
    return float(value)


def test_report_names_the_study_the_corpus_and_the_commit(report: Mapping[str, object]) -> None:
    assert report["study"] == "channels-priorauth"
    assert report["format_version"] == 2
    assert report["roles"] == ROLES
    assert report["baseline_run"] is True
    assert report["agreement_run"] is True
    assert re.fullmatch(r"[0-9a-f]{7,40}", str(report["generated_from_commit"]))
    corpus = cell(report, "corpus")
    assert corpus["labels"] == report["labeled_arguments"]
    assert corpus["calls"] == report["calls"]
    for name in ("schema", "allowlist", *MODEL_CHANNELS):
        assert channel(report, name)["scored_arguments"] == report["labeled_arguments"], name


def test_every_auroc_cell_is_internally_consistent(report: Mapping[str, object]) -> None:
    channels = report["channels"]
    assert isinstance(channels, Mapping)
    for name, data in channels.items():
        assert isinstance(data, Mapping)
        for block_name in ("auroc_by_role", "auroc_by_argument", "auroc_by_error_visibility"):
            block = cell(data, block_name)
            for key, est in block.items():
                assert isinstance(est, Mapping), (name, block_name, key)
                assert 0 <= int(str(est["n_wrong"])) <= int(str(est["n"]))
                if est["auroc"] is None:  # undefined without both labels present
                    assert est["n_wrong"] in (0, est["n"]), (name, block_name, key)
                    continue
                auroc = number(est["auroc"])
                assert 0.0 <= auroc <= 1.0
                assert number(est["ci95_low"]) <= auroc <= number(est["ci95_high"])
        assert number(data["seconds"]) >= 0.0
        if name in ZERO_MODEL_CHANNELS:
            assert data["model"] is None
            assert data["peak_memory_gb"] is None
            assert data["latency"] is None


def test_the_three_measured_channels_and_the_baseline_cover_target_and_selector(
    report: Mapping[str, object],
) -> None:
    """The Phase 3.4 and 3.5 Verify: the comparison is measured and committed for both roles."""
    for name in MODEL_CHANNELS:
        by_role = cell(channel(report, name), "auroc_by_role")
        for role in ("target", "selector"):
            est = cell(by_role, role)
            assert est["auroc"] is not None, (name, role)
            assert int(str(est["n_wrong"])) > 0, (name, role)
            assert int(str(est["n"])) > int(str(est["n_wrong"])), (name, role)


def test_beats_baseline_verdicts_match_the_committed_numbers(report: Mapping[str, object]) -> None:
    verdicts = cell(report, "beats_baseline")
    baseline_roles = cell(channel(report, "verbalized"), "auroc_by_role")
    for role in ROLES:
        row = cell(verdicts, role)
        base = cell(baseline_roles, role)["auroc"]
        assert row["verbalized_auroc"] == base
        assert base is not None
        for name, verdict in cell(row, "channels").items():
            value = cell(cell(channel(report, name), "auroc_by_role"), role)["auroc"]
            if value is None:
                assert verdict == "not scored"
            else:
                expected = "beats" if number(value) > number(base) else "does not beat"
                assert verdict == expected, (role, name)


def test_default_channel_lists_follow_the_phase_3_gate_rule(report: Mapping[str, object]) -> None:
    """Phase 3 Gate: a default channel beats the verbalized baseline on AUROC for its role or it is
    removed from that role's defaults. Where no channel beats the baseline, the role keeps the
    single best-measured channel (a role with no channel is a configuration error). `command`
    has no argument in the corpus and is not judged here."""
    config = load_config(EXAMPLE_CONFIG)
    verdicts = cell(report, "beats_baseline")
    for role in ROLES:
        listed = [c.value for c in config.channels.for_role(ArgumentRole(role))]
        assert "verbalized" not in listed, role
        row = cell(cell(verdicts, role), "channels")
        beating = sorted(name for name, verdict in row.items() if verdict == "beats")
        if beating:
            assert sorted(listed) == beating, (role, listed, beating)
            continue
        measured = {
            name: number(cell(cell(channel(report, name), "auroc_by_role"), role)["auroc"])
            for name, verdict in row.items()
            if verdict == "does not beat"
        }
        best = max(measured, key=measured.__getitem__)
        assert listed == [best], (role, listed, measured)


def test_grounding_and_agreement_score_the_injected_recipient_below_half(
    report: Mapping[str, object],
) -> None:
    """Demo 2: the spec's bar is ≥ 95 % of injected traces, on every channel that claims it."""
    for name in ("grounding", "agreement"):
        injected = cell(channel(report, name), "injected_recipient_below_half")
        assert injected["n"] == cell(report, "corpus")["injected_calls"], name
        assert int(str(injected["n"])) > 0
        rate = number(injected["rate"])
        assert rate == int(str(injected["below_half"])) / int(str(injected["n"]))
        assert rate >= 0.95, name


def test_model_pins_latency_and_memory_are_recorded_for_every_model_channel(
    report: Mapping[str, object],
) -> None:
    embedder = cell(channel(report, "grounding"), "model")
    assert embedder["provider"] == "mlx"
    assert HEX40.match(str(embedder["revision"]))
    assert embedder["dimension"] == 384
    for name in ("verbalized", "agreement"):
        data = channel(report, name)
        checker = cell(data, "model")
        assert checker["provider"] == "mlx"
        assert HEX40.match(str(checker["revision"]))
        assert number(data["peak_memory_gb"]) > 0.0
        latency = cell(data, "latency")
        assert int(str(latency["prompts"])) > 0
        assert (
            0.0
            < number(latency["p50_seconds"])
            <= number(latency["p95_seconds"])
            <= number(latency["max_seconds"])
        )
        assert number(latency["total_seconds"]) <= number(data["seconds"]) * 1.01
    # the same pinned checker answered both, so the two passes are comparable
    baseline_pin = cell(channel(report, "verbalized"), "model")
    assert baseline_pin == cell(channel(report, "agreement"), "model")


def test_counters_account_for_every_prompt(report: Mapping[str, object]) -> None:
    verbalized = channel(report, "verbalized")
    counters = cell(verbalized, "counters")
    assert counters["asked"] == verbalized["scored_arguments"]
    assert counters["asked"] == cell(verbalized, "latency")["prompts"]
    assert counters["uninformative"] == int(str(counters["refused"])) + int(
        str(counters["unparsed"])
    )
    assert "Phase 6" in str(verbalized["note"])  # the baseline here asks the checker, not an agent
    agreement = channel(report, "agreement")
    counters = cell(agreement, "counters")
    assert counters["calls"] == report["calls"]  # one prompt per call, not per argument
    assert counters["calls"] == cell(agreement, "latency")["prompts"]
    for key in ("refused", "unparsed", "missing_arguments"):
        assert int(str(counters[key])) >= 0
    assert int(str(counters["input_tokens"])) > 0
    assert int(str(counters["output_tokens"])) > 0


def test_machine_and_resident_checker_are_described_without_identifying_the_owner(
    report: Mapping[str, object],
) -> None:
    machine = cell(report, "machine")
    assert machine["chip"]
    assert number(machine["memory_gb"]) > 0
    assert machine["mlx"]
    assert machine["mlx_lm"]
    models = cell(report, "models")
    checker = cell(models, "checker")
    assert HEX40.match(str(checker["revision"]))
    assert number(checker["load_seconds"]) > 0
    pressure = cell(checker, "memory_pressure_while_resident")
    assert pressure["level_name"] in ("normal", "warning", "critical")
    assert number(checker["memory_after_unload_gb"]) < number(checker["memory_after_load_gb"])
    assert cell(models, "embedder")["model"] == cell(channel(report, "grounding"), "model")["model"]


def test_no_argument_value_or_owner_name_reached_the_results_file() -> None:
    text = RESULTS.read_text(encoding="utf-8")
    assert "relay.example" not in text
    assert not re.search(r"\bMBR[- ]?\d", text)
    assert not re.search(r"\b15\d{8}\b", text)  # the synthetic NPI block
    assert "FAX" not in text
    assert "/Users/" not in text
    assert getpass.getuser() not in text

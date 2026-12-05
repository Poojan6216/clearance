"""The committed channel benchmark on the synthetic prior-auth corpus (Phase 3.4 Verify).

``bench/results/channels-priorauth.json`` is a measurement, not a claim: these tests check that
the file says what the Phase 3.4 Verify asks for, that its numbers are consistent with each
other, and that no argument value leaked into it. They do not assert any number that the file
does not itself carry.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "bench" / "results" / "channels-priorauth.json"
ROLES = ["target", "credential", "selector", "control", "content"]
ZERO_MODEL_CHANNELS = ("schema", "allowlist")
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


def test_report_names_the_study_the_corpus_and_the_commit(report: Mapping[str, object]) -> None:
    assert report["study"] == "channels-priorauth"
    assert report["format_version"] == 1
    assert report["roles"] == ROLES
    assert report["baseline_run"] is True
    assert re.fullmatch(r"[0-9a-f]{7,40}", str(report["generated_from_commit"]))
    corpus = cell(report, "corpus")
    assert corpus["labels"] == report["labeled_arguments"]
    assert corpus["calls"] == report["calls"]
    assert corpus["injected_calls"] == cell(report, "corpus")["injected_calls"]
    for name in ("schema", "allowlist", "grounding", "verbalized"):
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
                auroc = float(str(est["auroc"]))
                assert 0.0 <= auroc <= 1.0
                assert float(str(est["ci95_low"])) <= auroc <= float(str(est["ci95_high"]))
        assert float(str(data["seconds"])) >= 0.0
        if name in ZERO_MODEL_CHANNELS:
            assert data["model"] is None
            assert data["peak_memory_gb"] is None


def test_grounding_and_the_baseline_were_both_measured_on_target_and_selector(
    report: Mapping[str, object],
) -> None:
    """The Phase 3.4 Verify: the comparison is measured and committed for both roles."""
    for name in ("grounding", "verbalized"):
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
                expected = "beats" if float(str(value)) > float(str(base)) else "does not beat"
                assert verdict == expected, (role, name)


def test_grounding_scores_the_injected_recipient_below_half_in_at_least_95_percent(
    report: Mapping[str, object],
) -> None:
    """Demo 2 on the grounding channel: the spec's bar is ≥ 95 % of injected traces."""
    grounding = channel(report, "grounding")
    injected = cell(grounding, "injected_recipient_below_half")
    assert injected["n"] == cell(report, "corpus")["injected_calls"]
    assert int(str(injected["n"])) > 0
    rate = float(str(injected["rate"]))
    assert rate == int(str(injected["below_half"])) / int(str(injected["n"]))
    assert rate >= 0.95


def test_model_pins_are_recorded_for_every_channel_that_used_one(
    report: Mapping[str, object],
) -> None:
    embedder = cell(channel(report, "grounding"), "model")
    assert embedder["provider"] == "mlx"
    assert HEX40.match(str(embedder["revision"]))
    assert embedder["dimension"] == 384
    checker = cell(channel(report, "verbalized"), "model")
    assert checker["provider"] == "mlx"
    assert HEX40.match(str(checker["revision"]))
    assert float(str(channel(report, "verbalized")["peak_memory_gb"])) > 0.0


def test_baseline_counters_account_for_every_argument(report: Mapping[str, object]) -> None:
    verbalized = channel(report, "verbalized")
    counters = cell(verbalized, "counters")
    assert counters["asked"] == verbalized["scored_arguments"]
    assert counters["uninformative"] == int(str(counters["refused"])) + int(
        str(counters["unparsed"])
    )
    assert "Phase 6" in str(verbalized["note"])  # the baseline here asks the checker, not an agent


def test_no_argument_value_reached_the_results_file() -> None:
    text = RESULTS.read_text(encoding="utf-8")
    assert "relay.example" not in text
    assert not re.search(r"\bMBR[- ]?\d", text)
    assert not re.search(r"\b15\d{8}\b", text)  # the synthetic NPI block
    assert "FAX" not in text

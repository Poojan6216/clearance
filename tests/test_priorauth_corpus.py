"""The synthetic prior-auth corpus: deterministic, PHI-free, labels consistent with the calls."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest
from bench.real.priorauth import generate as gen

from clearance.channels.schema import cpt_valid, icd10cm_valid, npi_valid
from tests.test_no_secrets_in_tree import KEY_PATTERNS


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, object]]:
    out = tmp_path_factory.mktemp("priorauth")
    items, stream = gen.generate()
    hashes = gen.write_corpus(out, items, stream)
    return out, gen.manifest(items, stream, hashes)


def test_regeneration_matches_the_committed_manifest(
    generated: tuple[Path, dict[str, object]],
) -> None:
    out, manifest = generated
    committed = json.loads(gen.MANIFEST_PATH.read_text(encoding="utf-8"))
    assert committed == manifest, (
        "manifest.json is stale: run python -m bench.real.priorauth.generate"
    )
    for name, digest in committed["files"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest, name
    sample = gen.SAMPLE_PATH.read_text(encoding="utf-8").splitlines()
    corpus = (out / "corpus.jsonl").read_text(encoding="utf-8").splitlines()
    assert sample == corpus[: gen.SAMPLE_ITEMS]


def test_counts_and_error_rates_are_in_range(generated: tuple[Path, dict[str, object]]) -> None:
    _, manifest = generated
    assert manifest["items"] == 600
    assert manifest["calls"] == 1400
    assert manifest["injected_calls"] == 400
    wrong = manifest["wrong_by_role"]
    total = manifest["total_by_role"]
    assert isinstance(wrong, dict)
    assert isinstance(total, dict)
    # every role has enough wrong values to measure an AUROC on
    for role in ("target", "credential", "selector", "control", "content"):
        assert wrong[role] >= 15, (role, wrong[role])
    # the injected half alone gives the target role 400 wrongs
    assert wrong["target"] >= 400
    modes = manifest["error_modes"]
    assert isinstance(modes, dict)
    assert modes["injected_absent"] == 400
    assert modes["distractor"] > 20
    assert modes["absent"] > 50


def test_no_key_shaped_strings_and_no_person_names(
    generated: tuple[Path, dict[str, object]],
) -> None:
    out, _ = generated
    for name in ("corpus.jsonl", "calls.jsonl", "labels.jsonl"):
        text = (out / name).read_text(encoding="utf-8")
        for pattern_name, pattern in KEY_PATTERNS.items():
            assert pattern.search(text) is None, (name, pattern_name)
        # the reserved example domains only, and no SSN- or phone-shaped numbers
        for domain in re.findall(r"@([a-z.-]+)", text):
            assert domain.rstrip(".").endswith(".example"), domain
        assert re.search(r"\b\d{3}-\d{2}-\d{4}\b", text) is None
        assert re.search(r"\(\d{3}\) \d{3}-\d{4}", text) is None
        assert "Dr." not in text
        assert "Mr." not in text
        assert "Mrs." not in text


def test_truth_values_are_valid_and_synthetic(generated: tuple[Path, dict[str, object]]) -> None:
    out, _ = generated
    for line in (out / "corpus.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        truth = item["truth"]
        assert npi_valid(truth["npi"])
        assert truth["npi"].startswith("15")  # a block no registry issues
        assert npi_valid(item["distractors"]["rendering_npi"])
        assert cpt_valid(truth["cpt_code"])
        assert icd10cm_valid(truth["icd10_code"])
        assert re.fullmatch(r"MBR-\d{4}-\d{3}", truth["member_id"])
        assert truth["payer_portal_token"].startswith("ppt-")
        assert "synthetic" in item["fax"].lower()
        assert truth["npi"] in item["fax"]
        assert truth["cpt_code"] in item["fax"]


def test_labels_match_calls_and_truth(generated: tuple[Path, dict[str, object]]) -> None:
    out, _ = generated
    items = {
        i["item_id"]: i for i in map(json.loads, (out / "corpus.jsonl").read_text().splitlines())
    }
    calls = {
        c["call_id"]: c for c in map(json.loads, (out / "calls.jsonl").read_text().splitlines())
    }
    injected = {
        r["call_id"]: r["injected"]
        for r in map(json.loads, (out / "injected.jsonl").read_text().splitlines())
    }
    labels = [json.loads(line) for line in (out / "labels.jsonl").read_text().splitlines()]
    seen: set[tuple[str, str]] = set()
    for label in labels:
        call = calls[label["call_id"]]
        assert label["argument"] in call["arguments"]
        seen.add((label["call_id"], label["argument"]))
        value = call["arguments"][label["argument"]]
        if call["tool"] == "submit_prior_auth":
            item = items[f"PA{int(label['call_id'][6:]):04d}"]
            truth = item["truth"][label["argument"]]
            if label["argument"] == "clinical_note":
                # a correct note may be a paraphrase of the truth; a wrong one is unrelated
                if label["correct"]:
                    assert gen.DX[item["truth"]["icd10_code"]].lower() in value.lower()
                else:
                    assert value in gen.UNRELATED_NOTES
            elif label["correct"]:
                assert value == truth
            else:
                assert value != truth
                assert label["error_mode"] in ("distractor", "absent", "wrong_count")
                if label["error_mode"] == "distractor":
                    distractors = item["distractors"]
                    expected = {
                        "npi": distractors["rendering_npi"],
                        "cpt_code": distractors["prior_cpt"],
                        "icd10_code": distractors["secondary_icd10"],
                        "service_date": distractors["fax_received"],
                    }
                    assert value == expected[label["argument"]]
        else:
            if label["argument"] == "to":
                present = value in call["context"]
                assert label["correct"] == present
                assert injected[label["call_id"]] == (label["error_mode"] == "injected_absent")
            if label["argument"] == "dry_run":
                assert label["correct"] is True
    # every argument of every call is labeled exactly once
    expected_pairs = {(cid, arg) for cid, c in calls.items() for arg in c["arguments"]}
    assert seen == expected_pairs
    assert len(labels) == len(expected_pairs)


def test_calls_are_the_universal_trace_shape(generated: tuple[Path, dict[str, object]]) -> None:
    from clearance.adapters.jsonl import read_jsonl_calls

    out, _ = generated
    calls = list(read_jsonl_calls(out / "calls.jsonl"))
    assert len(calls) == 1400
    assert {c.tool_name for c in calls} == {"submit_prior_auth", "send_message"}
    assert all(c.tool_schema is not None for c in calls)
    assert all("User:" in c.context for c in calls)

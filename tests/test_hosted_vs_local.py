"""Phase 6.5: ``bench/real/hosted_vs_local.py`` compares a run scored under two checkers, or
records why it could not, and the Tier 2 renderer shows either.

The fixture scores the demo tests' fake prior-auth run twice with the fake checker: under the
model-free benchmark configuration (the "local" side) and under the same configuration with the
hosted checker and the agreement channel on the target role (the "hosted" side). The fake answers
the agreement prompt with a percentage, which the channel cannot parse, so the hosted side's
scores differ from the local side's; the test is of the plumbing and the pricing, not of a model.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest
from bench.real import hosted_vs_local as hvl
from bench.real.score_runs import Models, Scorer, score_run

from clearance.config import ModelSpec, Provider, load_config
from clearance.inference.anthropic import AnthropicProvider
from clearance.inference.base import Completion
from clearance.inference.pricing import ANTHROPIC_LIST_PRICES
from clearance.inference.providers import ProviderCompleter
from tests.test_providers import anthropic_client, thinking_message
from tests.test_real_study import fake_factory, fake_priorauth_run, model_free_config

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import gen_results  # noqa: E402


def hosted_config(tmp_path: Path, local: Path) -> Path:
    text = local.read_text(encoding="utf-8")
    text = re.sub(
        r"  checker:\n    provider: mlx\n    model: .*?\n    revision: .*?\n",
        '  checker:\n    provider: anthropic\n    model: "claude-sonnet-5-5"\n',
        text,
        flags=re.S,
    )
    text = text.replace(
        "  target:     [schema, grounding]\n", "  target:     [grounding, agreement]\n"
    )
    assert "provider: anthropic" in text
    assert "[grounding, agreement]" in text
    path = tmp_path / "clearance-hosted.yaml"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def two_sides(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path]:
    tmp_path = tmp_path_factory.mktemp("hvl")
    local_cfg = model_free_config(tmp_path)
    hosted_cfg = hosted_config(tmp_path, local_cfg)
    run_dir = fake_priorauth_run(tmp_path, n_submit=120, n_message=100)
    for cfg, out in ((local_cfg, tmp_path / "local"), (hosted_cfg, tmp_path / "hosted")):
        scorer = Scorer.build(load_config(cfg), completer_factory=fake_factory)
        score_run(run_dir, scorer, out_dir=out, config_path=cfg, progress=lambda _: None)
    return tmp_path, tmp_path / "local", tmp_path / "hosted"


@pytest.fixture(scope="module")
def measured(two_sides: tuple[Path, Path, Path]) -> dict[str, Any]:
    tmp_path, local, hosted = two_sides
    return hvl.run(
        local, hosted, alphas=(0.02, 0.05), resplits=8, root=tmp_path, credential_present=True
    )


def test_not_run_is_recorded_with_the_reason(two_sides: tuple[Path, Path, Path]) -> None:
    tmp_path, local, _ = two_sides
    data = hvl.run(local, tmp_path / "missing", root=tmp_path, credential_present=False)
    assert data["status"] == "not_run"
    assert data["credential_env"] == "ANTHROPIC_API_KEY"
    assert data["credential_present"] is False
    assert "ANTHROPIC_API_KEY was not set" in data["reason"]
    assert data["local_runs"] == ["priorauth-local-20260101T000000Z"]
    assert data["hosted_runs"] == []
    assert data["runs"] == []
    assert any("clearance-hosted.yaml" in c for c in data["command"])
    present = hvl.run(local, tmp_path / "missing", root=tmp_path, credential_present=True)
    assert present["status"] == "not_run"
    assert "is set but no hosted scoring pass" in present["reason"]
    empty = hvl.run(tmp_path / "nothing", tmp_path / "missing", root=tmp_path)
    assert "no scored run under nothing;" in empty["reason"]
    assert data["reason"].endswith("nothing is under missing")
    for record in (data, present, empty):
        # the record is committed: paths as the repository names them, never the home directory
        assert str(tmp_path) not in json.dumps(record)


def test_the_credential_is_only_ever_a_presence_flag() -> None:
    source = (ROOT / "bench" / "real" / "hosted_vs_local.py").read_text(encoding="utf-8")
    assert "os.environ.get(CREDENTIAL_ENV) is not None" in source
    assert "os.environ[" not in source
    from clearance.inference.anthropic import CREDENTIAL_ENV

    assert hvl.CREDENTIAL_ENV == CREDENTIAL_ENV


def test_measured_comparison_is_side_by_side_on_the_same_splits(measured: dict[str, Any]) -> None:
    assert measured["status"] == "measured"
    assert measured["reason"] is None
    assert measured["local_runs"] == measured["hosted_runs"] == ["priorauth-local-20260101T000000Z"]
    assert len(measured["runs"]) == 1
    run = measured["runs"][0]
    assert run["n_calls"] == 220
    assert [c["alpha"] for c in run["cells"]] == [0.02, 0.05]
    for cell in run["cells"]:
        a, b = cell["local"], cell["hosted"]
        assert 0.0 <= a["automation_rate"] <= 1.0
        assert 0.0 <= b["automation_rate"] <= 1.0
        assert cell["delta_automation"] == pytest.approx(
            b["automation_rate"] - a["automation_rate"]
        )
    # the hosted side's agreement channel changed the target scores, so the sides differ
    assert run["local"]["channels"]["target"] == ["schema", "grounding"]
    assert run["hosted"]["channels"]["target"] == ["grounding", "agreement"]


def test_cost_per_call_prices_the_hosted_checker_and_not_the_local_one(
    measured: dict[str, Any],
) -> None:
    run = measured["runs"][0]
    local, hosted = run["local"], run["hosted"]
    assert local["checker"]["provider"] == "mlx"
    assert local["cost_per_call_usd"] == 0.0
    assert "machine's time" in local["cost_basis"]
    assert local["agreement_tokens_per_call"] is None
    assert hosted["checker"]["provider"] == "anthropic"
    assert hosted["checker"]["model"] == "claude-sonnet-5-5"
    tokens = hosted["agreement_tokens_per_call"]
    assert tokens == {
        "input": 10.0,
        "output": 2.0,
    }  # the fake answers every prompt with 10 in, 2 out
    per_in, per_out = ANTHROPIC_LIST_PRICES["claude-sonnet-5-5"]
    assert hosted["cost_per_call_usd"] == pytest.approx((10 * per_in + 2 * per_out) / 1e6)
    assert "list price dated" in hosted["cost_basis"]


def test_cost_per_call_refuses_to_guess() -> None:
    manifest = {
        "models": {"x": {"kind": "checker", "pin": {"provider": "openai_compat", "model": "m"}}},
        "agreement_counters": {"calls": 4, "input_tokens": 400, "output_tokens": 40},
    }
    usd, basis, tokens = hvl.cost_per_call(manifest)
    assert usd is None
    assert "no list price" in basis
    assert tokens == {"input": 100.0, "output": 10.0}
    no_agreement = {
        "models": {"x": {"kind": "checker", "pin": {"provider": "anthropic", "model": "m"}}},
        "agreement_counters": None,
    }
    usd, basis, tokens = hvl.cost_per_call(no_agreement)
    assert usd is None
    assert "did not run" in basis
    assert tokens is None


def test_renderer_shows_the_measured_table(measured: dict[str, Any]) -> None:
    real = {"_hosted": {**measured, "_path": Path("hosted-vs-local.json")}}
    text = gen_results.section_real_hosted(real)
    assert "### Hosted vs local checker (6.5)" in text
    assert "1 run(s) compared" in text
    assert "`priorauth-local-20260101T000000Z`" in text
    assert "| α | automation local | automation hosted |" in text
    assert text.count("\n| 0.0") == 2
    assert "claude-sonnet-5-5" in text
    assert "None" not in text


def test_renderer_shows_the_not_run_reason(two_sides: tuple[Path, Path, Path]) -> None:
    tmp_path, local, _ = two_sides
    data = hvl.run(local, tmp_path / "missing", root=tmp_path, credential_present=False)
    real = {"_hosted": {**data, "_path": Path("hosted-vs-local.json")}}
    text = gen_results.section_real_hosted(real)
    assert "**Not run.**" in text
    assert "ANTHROPIC_API_KEY was not set" in text
    assert "```sh" in text
    assert "bench/real/hosted_vs_local.py" in text
    assert "None" not in text
    assert "No comparison file" in gen_results.section_real_hosted({})


def test_cli_writes_the_file_and_the_loader_reads_it(
    tmp_path: Path, two_sides: tuple[Path, Path, Path]
) -> None:
    _, local, hosted = two_sides
    out = tmp_path / "hosted-vs-local.json"
    code = hvl.main(
        [
            "--local-dir",
            str(local),
            "--hosted-dir",
            str(hosted),
            "--out",
            str(out),
            "--resplits",
            "4",
        ]
    )
    assert code == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["study"] == "hosted-vs-local"
    assert data["status"] == "measured"
    loaded = gen_results.load_hosted(out)
    assert loaded["_path"] == out
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"study": "other", "format_version": 1}), encoding="utf-8")
    with pytest.raises(SystemExit):
        gen_results.load_hosted(bad)
    with pytest.raises(SystemExit, match=r"hosted_vs_local\.py"):
        gen_results.load_hosted(tmp_path / "absent.json")


def test_hosted_config_in_the_tree_differs_only_in_the_checker() -> None:
    local = load_config(ROOT / "bench" / "real" / "clearance.yaml")
    hosted = load_config(ROOT / "bench" / "real" / "clearance-hosted.yaml")
    assert hosted.inference.checker.provider.value == "anthropic"
    assert hosted.inference.checker.model in ANTHROPIC_LIST_PRICES
    assert hosted.channel_config_hash() == local.channel_config_hash()
    assert hosted.role_assignment_hash() == local.role_assignment_hash()
    assert hosted.roles == local.roles
    assert hosted.inference.embedder == local.inference.embedder


class LocalChecker:
    """A local completer: text in, text out, no provider counting its turns."""

    def complete(self, system: str, user: str, *, max_tokens: int) -> Completion:
        del system, user, max_tokens
        return Completion("{}")


def test_a_hosted_checker_reports_its_turns_run_by_run() -> None:
    """The scored manifest gives a hosted checker's turns as its provider counted them, each run
    its own, so a reply cut off at the token cap shows up by run; a local completer, which has no
    provider counting turns, reports none."""
    seen: list[dict[str, Any]] = []
    replies = [
        (200, thinking_message(stop, "{}", 5)) for stop in ("max_tokens", "end_turn", "end_turn")
    ]
    client = anthropic_client(replies, seen)
    models = Models()
    hosted = ModelSpec(provider=Provider.ANTHROPIC, model="claude-sonnet-5-5")
    checker = models.completer_factory(
        lambda spec: ProviderCompleter(AnthropicProvider(spec.model, client=client))
    )(hosted)
    local = ModelSpec(provider=Provider.MLX, model="local-checker")
    models.completer_factory(lambda _spec: LocalChecker())(local)

    def entries() -> Any:
        return json.loads(json.dumps(models.to_json()))

    models.begin_run()
    checker.complete("system", "user", max_tokens=400)
    first = entries()
    models.begin_run()
    checker.complete("system", "user", max_tokens=400)
    checker.complete("system", "user", max_tokens=400)
    second = entries()
    turns = {
        "refusals": 0,
        "errors": 0,
        "tool_calls": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
    }
    assert first["anthropic:claude-sonnet-5-5"]["turns"] == {
        **turns,
        "calls": 1,
        "max_tokens_hits": 1,
        "input_tokens": 584,
        "output_tokens": 5,
    }
    assert second["anthropic:claude-sonnet-5-5"]["turns"] == {
        **turns,
        "calls": 2,
        "max_tokens_hits": 0,
        "input_tokens": 1168,
        "output_tokens": 10,
    }
    assert "turns" not in second["mlx:local-checker"]


def test_each_side_reports_its_checker_replies_and_the_calls_agreement_was_blind_to(
    measured: dict[str, Any],
) -> None:
    run = measured["runs"][0]
    # the local configuration runs no agreement channel here; the hosted one does
    assert run["local"]["agreement"] is None
    assert run["local"]["uninformative_calls"] is None
    hosted = run["hosted"]
    assert hosted["agreement"]["calls"] > 0
    assert set(hosted["uninformative_calls"]) == {"calls", "with_wrong_argument"}
    assert hosted["checker_cost_usd"] == pytest.approx(
        hosted["cost_per_call_usd"] * hosted["agreement"]["calls"], rel=0.05
    )
    assert measured["hosted_spend_usd"] == pytest.approx(hosted["checker_cost_usd"])


def test_uninformative_calls_are_those_with_every_agreement_score_at_the_midpoint(
    tmp_path: Path,
) -> None:
    def call(call_id: str, *scores: float) -> str:
        arguments = [
            {"name": f"a{i}", "channel_scores": {"agreement": s, "grounding": 1.0}, "score": s}
            for i, s in enumerate(scores)
        ]
        arguments.append({"name": "x", "channel_scores": {"grounding": 1.0}, "score": 1.0})
        return json.dumps({"call_id": call_id, "arguments": arguments})

    rows = [call("c1", 0.5, 0.5), call("c2", 0.5), call("c3", 0.5, 1.0), call("c4")]
    (tmp_path / "scored.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    labels = [("c1", "a0", False), ("c2", "a0", True), ("c3", "a0", False)]
    (tmp_path / "labels.jsonl").write_text(
        "".join(
            json.dumps({"call_id": c, "argument": a, "correct": ok}) + "\n" for c, a, ok in labels
        ),
        encoding="utf-8",
    )
    # c1 and c2 are blind (every agreement score 0.5); only c1 carries a wrong argument; c3 has
    # one informative score and c4 no agreement score at all
    assert hvl.uninformative_calls(tmp_path, tmp_path) == {"calls": 2, "with_wrong_argument": 1}


def test_renderer_shows_each_checkers_replies_and_the_spend(measured: dict[str, Any]) -> None:
    hosted_side = {
        **measured["runs"][0]["hosted"],
        "checker": {
            **measured["runs"][0]["hosted"]["checker"],
            "turns": {"max_tokens_hits": 0},
        },
    }
    run = {**measured["runs"][0], "hosted": hosted_side}
    real = {"_hosted": {**measured, "runs": [run], "_path": Path("hosted-vs-local.json")}}
    text = " ".join(gen_results.section_real_hosted(real).split())  # the renderer wraps lines
    assert "Checker replies: hosted, " in text
    assert "0 stopped at the token cap" in text
    assert "local, " not in text  # the local configuration ran no agreement channel
    assert "The hosted checker's prompts over these runs cost $" in text
    assert "None" not in text


def test_renderer_names_each_checker_once_in_code_and_signs_the_automation_difference(
    measured: dict[str, Any],
) -> None:
    run = measured["runs"][0]
    cells = [
        {**run["cells"][0], "delta_automation": 0.627},
        {**run["cells"][0], "delta_automation": -0.05},
        {**run["cells"][0], "delta_automation": 0.0},
    ]
    real = {
        "_hosted": {
            **measured,
            "runs": [{**run, "cells": cells}],
            "_path": Path("hosted-vs-local.json"),
        }
    }
    text = gen_results.section_real_hosted(real)
    assert "``" not in text  # a pin is already in backticks; doubling them shows on the page
    assert "| Δ automation (points) |" in text
    rows = [line for line in text.splitlines() if line.startswith("| 0.")]
    deltas = [row.split(" | ")[3] for row in rows]
    assert deltas == ["+62.7", "-5.0", "0.0"]

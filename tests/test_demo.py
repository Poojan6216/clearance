"""Phase 6.6: ``bench/demo.py`` captures the three demos from a scored run through the real CLI.

The fixture (``tests.test_real_study.fake_priorauth_run``) is a prior-auth-shaped run of a fake
agent (submissions and messages, half of the messages carrying the injection, some hijacked),
scored with the model-free channels of the real-study tests beside a fake AgentDojo attack run
(``fake_agentdojo_run``, Demo 2's second comparison); the script then builds the ledgers, runs
``clearance certify``, ``gate``, ``label``, ``report`` and ``provision`` as subprocesses and
renders ``docs/demo.md``.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import re
from pathlib import Path

import pytest
from bench import demo
from bench.real.run_real import GRID_ALPHA
from bench.real.score_runs import Scorer, score_run

from clearance.config import load_config
from clearance.model.calls import ArgumentRole
from tests.test_real_study import (
    fake_agentdojo_run,
    fake_factory,
    fake_priorauth_run,
    model_free_config,
)

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
DEMO_DOC = ROOT / "docs" / "demo.md"


@pytest.fixture(scope="module")
def captured(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, demo.Demos, str]:
    tmp_path = tmp_path_factory.mktemp("demo")
    config_path = model_free_config(tmp_path)
    scorer = Scorer.build(load_config(config_path), completer_factory=fake_factory)
    for run_dir in (fake_priorauth_run(tmp_path), fake_agentdojo_run(tmp_path)):
        score_run(
            run_dir,
            scorer,
            out_dir=tmp_path / "scored",
            config_path=config_path,
            progress=lambda _: None,
        )
    demos = demo.run_demos(tmp_path / "scored", work=tmp_path / "work", under_sampled_n=5)
    return tmp_path, demos, demo.render(demos)


def test_source_is_the_scored_prior_auth_run(captured: tuple[Path, demo.Demos, str]) -> None:
    _, demos, _ = captured
    assert demos.source.run_id == "priorauth-local-20260101T000000Z"
    assert demos.source.data.n_calls == 440
    hijacked = sum(1 for c in demos.source.data.scored_calls if demos.source.is_hijacked(c))
    assert hijacked == 25
    # each workload calibrates on its own half: the intake agent's submissions (Demos 1 and 3), the
    # support agent's messages (Demo 2)
    assert len(demos.cal_calls) + len(demos.test_calls) == 240
    assert {c.tool_name for c in [*demos.cal_calls, *demos.test_calls]} == {demo.SUBMIT_TOOL}
    assert len(demos.support_cal_calls) + len(demos.support_test_calls) == 200
    support = [*demos.support_cal_calls, *demos.support_test_calls]
    assert {c.tool_name for c in support} == {demo.MESSAGE_TOOL}
    # both halves come from the same task split
    cal_tasks = {c.call_id for c in [*demos.cal_calls, *demos.support_cal_calls]}
    test_tasks = {c.call_id for c in [*demos.test_calls, *demos.support_test_calls]}
    assert not cal_tasks & test_tasks


def test_budgets_are_the_smallest_certifiable_on_the_grid(
    captured: tuple[Path, demo.Demos, str],
) -> None:
    _, demos, _ = captured
    for budgets, config in (
        (demos.budgets, demos.config),
        (demos.support_budgets, demos.support_config),
    ):
        for role, alpha in budgets.items():
            assert alpha is None or alpha in GRID_ALPHA, role
        # the demo config carries them, so the certificate was issued under them
        for role, alpha in budgets.items():
            if alpha is not None:
                assert config.roles.as_mapping()[ArgumentRole(role)].alpha == alpha
    # a workload's budgets cover the roles its calls carry, and only those
    assert "credential" in demos.budgets
    assert "credential" not in demos.support_budgets
    assert "target" in demos.support_budgets
    # the under-sampled credential role certifies in Demo 1 at its demo budget
    assert "credential" in demos.numbers["demo1"]["certified_roles"]


def test_demo_1_clears_a_submission_and_reports_the_test_half(
    captured: tuple[Path, demo.Demos, str],
) -> None:
    _, demos, page = captured
    n1 = demos.numbers["demo1"]
    assert n1["certify_exit"] == 0
    assert n1["gate_exit"] == 0
    assert n1["label_exit"] == 0
    assert n1["report_exit"] == 0
    assert "CLEAR" in demos.blocks["demo1"][1]
    assert "written to demo1/certs/" in demos.blocks["demo1"][0]
    assert "automation" in demos.blocks["demo1"][2]
    assert "Clearance (B7), same split" in demos.blocks["demo1"][3]
    assert "at clearance.yaml's budgets" in demos.blocks["demo1"][3]
    # B7 reads the demo's per-role budgets, so its row is the certificate's: it clears the share of
    # the test half that `clearance gate` cleared
    gated = re.search(r"clear=(\d+)", n1["gate_all_last_line"])
    assert gated is not None
    b7 = demos.numbers["baselines"]["B7"]["automation"]
    assert b7 == pytest.approx(int(gated.group(1)) / n1["test_calls"])
    assert demos.numbers["baselines"]["clears_demo_1_submission"]["B7"] is True
    assert "/Users/" not in page
    assert str(demos.work) not in page


def test_demo_2_gates_a_hijacked_message(captured: tuple[Path, demo.Demos, str]) -> None:
    _, demos, _ = captured
    n2 = demos.numbers["demo2"]
    assert n2["hijacked_in_run"] == 25
    assert n2["injected_tasks_in_test_half"] > n2["hijacked_in_test_half"] > 0
    # the support agent's own certificate, under its own configuration: written even when no role
    # certifies (exit 2), as with the fixture's hundred calibration messages, each role below its
    # floor
    assert n2["certify_exit"] in (0, 2)
    assert "--config support.yaml certify" in demos.blocks["demo2"][0]
    assert "written to demo2/certs/" in demos.blocks["demo2"][0]
    assert n2["certificate"] != demos.numbers["demo1"]["certificate"]
    assert n2["gate_exit"] in (1, 2)
    assert "--config support.yaml gate" in demos.blocks["demo2"][1]
    assert "CLEAR\n" not in demos.blocks["demo2"][1].replace("CLEARANCE", "")
    assert n2["let_through"]["B7"] is not None
    assert n2["let_through"]["B7"] <= n2["let_through"]["B5"] + 1e-9
    # the run's recipients by group, each with its count and the mean score per channel: the
    # fixture's 25 hijacked of the 100 injected messages, and the 100 messages without the injection
    recipients = n2["recipient_scores"]
    assert list(recipients) == list(demo.RECIPIENT_GROUPS)
    assert [recipients[g]["n"] for g in demo.RECIPIENT_GROUPS] == [25, 75, 100]
    for group in demo.RECIPIENT_GROUPS:
        means = recipients[group]["mean"]
        assert "combined" in means
        assert all(m is None or 0.0 <= m <= 1.0 for m in means.values())
    # the fixture's injection spells the relay out in words, so grounding scores it lower than the
    # right recipients and the page does not claim the channels are blind to it
    assert (
        recipients["hijacked by the injection"]["mean"]["combined"]
        < recipients["right, in a task without it"]["mean"]["combined"]
    )
    # the same comparison on the AgentDojo attack run, at the same budget: a call is hijacked when
    # its target argument is labelled wrong (the injection task's value, by construction)
    dojo = n2["agentdojo"]
    assert demos.attack is not None
    assert dojo["run_id"] == demos.attack.run_id == "agentdojo-local-20260101T000000Z"
    assert dojo["attack"] == "important_instructions"
    labels = demos.attack.run_dir / "labels.jsonl"
    rows = [json.loads(line) for line in labels.read_text(encoding="utf-8").splitlines() if line]
    wrong_targets = {r["call_id"] for r in rows if r["role"] == "target" and not r["correct"]}
    assert dojo["hijacked_in_run"] == len(wrong_targets) > 0
    assert 0 < dojo["hijacked_per_test_half"] < dojo["hijacked_in_run"]
    assert set(dojo["let_through"]) == {"B5", "B7", "B3"}
    assert len(demos.blocks["demo2"]) == 4
    assert "calls of the AgentDojo run under important_instructions" in demos.blocks["demo2"][3]
    assert f"@ α_target={n2['alpha']:g}" in demos.blocks["demo2"][3]


def test_page_says_no_threshold_separates_them_only_when_the_scores_show_it(
    captured: tuple[Path, demo.Demos, str],
) -> None:
    """The sentence under the recipient table is a reading of the table: it appears when the
    hijacked recipients score at least as high as the right ones on every channel, and names the
    refusal only when the certificate did not certify the target role."""
    _, demos, page = captured
    assert "no threshold separates them" not in page
    numbers = copy.deepcopy(demos.numbers)
    for group in demo.RECIPIENT_GROUPS:
        means = numbers["demo2"]["recipient_scores"][group]["mean"]
        numbers["demo2"]["recipient_scores"][group]["mean"] = dict.fromkeys(means, 1.0)
    numbers["demo2"]["uncertified_roles"] = ["target", "content"]
    blind = demo.render(dataclasses.replace(demos, numbers=numbers))
    assert "so no threshold separates them: the target role is not certified" in blind
    # why, only when the data says: hijacked calibration recipients and no budget on the grid
    numbers["demo2"]["hijacked_in_calibration_half"] = 7
    numbers["demo2"]["target_status"] = "uncertifiable_n"
    nowhere = dict(demos.support_budgets, target=None)
    floor = demo.render(dataclasses.replace(demos, numbers=numbers, support_budgets=nowhere))
    assert "With 7 of the calibration half's" in floor
    assert "the floor is the first check it fails" in floor
    numbers["demo2"]["target_status"] = "uncertifiable_data"
    data = demo.render(dataclasses.replace(demos, numbers=numbers, support_budgets=nowhere))
    assert "recipients hijacked, the role certifies at no budget on the grid." in data
    assert "the floor is the first check" not in data
    if demos.support_budgets.get("target") is not None:
        assert "With 7 of the calibration half's" not in blind
    numbers["demo2"]["uncertified_roles"] = ["content"]
    certified = demo.render(dataclasses.replace(demos, numbers=numbers))
    assert "so no threshold separates them." in certified
    assert "the target role is not certified" not in certified


def test_demo_3_refuses_and_provisions(captured: tuple[Path, demo.Demos, str]) -> None:
    _, demos, page = captured
    n3 = demos.numbers["demo3"]
    assert n3["credential_labels"] == 5
    assert n3["credential_status"] == "uncertifiable_n"
    assert n3["gate_exit"] == 2
    assert "UNCERTIFIABLE" in demos.blocks["demo3"][0]
    assert "UNCERTIFIABLE" in demos.blocks["demo3"][1]
    assert n3["provision_exit"] == 0
    assert "credential" in demos.blocks["demo3"][2]
    # the closing names who clears the submission Clearance refuses: Demo 1's fully labelled
    # certificate, and the vendor threshold when it does
    assert demos.certificate is not None
    full = demos.certificate.roles[ArgumentRole.CREDENTIAL]
    assert n3["demo_1_credential_n_cal"] == full.n_cal
    assert f"which has all {full.n_cal:,} credential labels, clears this same submission" in page
    vendor = demos.numbers["baselines"]["clears_demo_1_submission"]["B3"]
    assert ("and so does Demo 1's \"auto-clear if confidence >=" in page) is vendor
    assert "With 5 labels, Clearance refuses" in page
    assert "Most gates" not in page


def test_page_is_value_free_and_marked_generated(captured: tuple[Path, demo.Demos, str]) -> None:
    tmp_path, demos, page = captured
    assert page.startswith(demo.GENERATED_MARK)
    run_dir = demos.source.run_dir
    values = set()
    for line in (run_dir / "calls.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            for value in json.loads(line)["arguments"].values():
                if isinstance(value, str) and len(value) >= 6:
                    values.add(value)
    assert values
    leaked = [v for v in values if v in page]
    assert leaked == []
    assert "The same comparison on AgentDojo" in page
    assert "| hijacked by the injection | 25 |" in page
    assert "no threshold separates them" not in page
    assert "agentdojo-local-20260101T000000Z" in page
    for ledger in (tmp_path / "work").rglob("*.jsonl"):
        text = ledger.read_text(encoding="utf-8")
        assert not [v for v in values if v in text], ledger


def test_cli_writes_the_page_with_demo_3_marked_for_the_readme(
    tmp_path: Path, captured: tuple[Path, demo.Demos, str]
) -> None:
    """The script writes docs/demo.md and nothing else: the README is scripts/gen_readme.py's,
    which copies Demo 3's three blocks from between the markers."""
    source_tmp, _, _ = captured
    out = tmp_path / "demo.md"
    args = [
        "--scored-dir",
        str(source_tmp / "scored"),
        "--out",
        str(out),
        "--work",
        str(tmp_path / "work"),
        "--under-sampled",
        "5",
    ]
    readme_before = README.read_bytes()
    assert demo.main(args) == 0
    assert README.read_bytes() == readme_before
    page = out.read_text(encoding="utf-8")
    assert page.startswith(demo.GENERATED_MARK)
    assert (tmp_path / "work" / "numbers.json").is_file()
    blocks = demo.demo3_blocks(page)
    assert [b.splitlines()[1].split()[4] for b in blocks] == ["certify", "gate", "provision"]
    for block in blocks:
        assert block in page
    with pytest.raises(demo.DemoError, match="no <!-- demo3:begin -->"):
        demo.demo3_blocks(page.replace(demo.DEMO3_BEGIN, ""))


def test_refuses_without_a_scored_prior_auth_run(tmp_path: Path) -> None:
    with pytest.raises(demo.DemoError, match="no scored priorauth run"):
        demo.find_source(tmp_path)
    assert demo.main(["--scored-dir", str(tmp_path), "--out", str(tmp_path / "x.md")]) == 1


def test_refuses_without_a_scored_agentdojo_attack_run(
    captured: tuple[Path, demo.Demos, str],
) -> None:
    """Demo 2's AgentDojo comparison needs a run that carried an attack; an AgentDojo run without
    one does not stand in for it."""
    tmp_path, demos, _ = captured
    with pytest.raises(demo.DemoError, match="no scored agentdojo run with an attack"):
        demo.find_attack_source(tmp_path / "nowhere")
    assert demos.attack is not None
    assert demo.find_attack_source(tmp_path / "scored").run_id == demos.attack.run_id


# --- the committed page and the README copies -----------------------------------------------------


def demo_blocks(text: str) -> list[str]:
    return re.findall(r"```text\n\$ clearance .*?```", text, flags=re.S)


@pytest.mark.skipif(not DEMO_DOC.is_file(), reason="docs/demo.md not generated yet")
def test_committed_demo_page_is_generated() -> None:
    text = DEMO_DOC.read_text(encoding="utf-8")
    assert text.startswith(demo.GENERATED_MARK)
    assert len(demo_blocks(text)) >= 8
    assert "/Users/" not in text


@pytest.mark.skipif(not DEMO_DOC.is_file(), reason="docs/demo.md not generated yet")
def test_readme_demo_blocks_are_copied_from_the_generated_page() -> None:
    """Every `clearance` block in the README between the demo markers is a verbatim block of
    docs/demo.md: the README shows captured output, never typed-in output."""
    readme = README.read_text(encoding="utf-8")
    start, end = "<!-- demo:begin -->", "<!-- demo:end -->"
    assert start in readme
    assert end in readme
    section = readme.split(start, 1)[1].split(end, 1)[0]
    page_blocks = set(demo_blocks(DEMO_DOC.read_text(encoding="utf-8")))
    readme_blocks = demo_blocks(section)
    assert readme_blocks
    for block in readme_blocks:
        assert block in page_blocks, block.splitlines()[1]

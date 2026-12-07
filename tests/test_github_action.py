"""Phase 8.3: the GitHub Action. Its definition is checked, and its body, ``scripts/ci_gate.sh``,
runs here end to end on the committed fixtures exactly as the runner runs it.

The action fails CI when a deciding certificate is EXPIRED or flagged RECERTIFY, when the gate
refuses, or when replay does not reproduce; HOLD and UNCERTIFIABLE verdicts pass. The workflow
gives every mandatory test its own named job; a test here keeps that list complete.
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml

from clearance.config import ChannelId, load_config
from clearance.model.calls import ArgumentRole
from tests.test_first_use_path import without_model_channels

ROOT = Path(__file__).resolve().parent.parent
ACTION = ROOT / "action.yml"
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
RELEASE = ROOT / ".github" / "workflows" / "release.yml"
CI_CONFIG = ROOT / ".github" / "clearance-ci.yaml"
SCRIPT = ROOT / "scripts" / "ci_gate.sh"
FIXTURES = ROOT / "tests" / "fixtures"
GATE_CONFIG = FIXTURES / "gate" / "clearance.yaml"
DEMO1_SCORED = FIXTURES / "traces" / "demo1-scored.jsonl"


def _yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


# --- the definitions ------------------------------------------------------------------------------


def _ignored(path: str) -> bool:
    done = subprocess.run(
        ["git", "check-ignore", "--quiet", path], cwd=ROOT, capture_output=True, check=False
    )
    return done.returncode == 0


def test_action_is_a_composite_whose_defaults_are_fixtures() -> None:
    action = _yaml(ACTION)
    assert action["runs"]["using"] == "composite"
    inputs: Mapping[str, Any] = action["inputs"]
    for name in ("config", "trace"):
        default = inputs[name]["default"]
        assert (ROOT / default).is_file(), f"input {name} defaults to {default}, not in the repo"
        if (ROOT / ".git").exists():
            assert not _ignored(default), f"{default} is git-ignored: the runner would not have it"
    # The calibration set is the generated prior-auth corpus: every CI job that reads it runs
    # the generator first (the generator's hashes are pinned; test_priorauth_corpus checks them).
    for name in ("calls", "labels"):
        default = inputs[name]["default"]
        assert default.startswith("bench/real/priorauth/data/"), default
        assert (ROOT / default).is_file(), f"run python -m bench.real.priorauth.generate ({name})"
    assert inputs["certificate"]["default"] == ""
    steps = action["runs"]["steps"]
    gate = next(s for s in steps if s.get("id") == "gate")
    assert "scripts/ci_gate.sh" in gate["run"]
    assert SCRIPT.is_file()
    assert os.access(SCRIPT, os.X_OK)
    env = gate["env"]
    for variable in ("CONFIG", "CALLS", "LABELS", "TRACE", "CERTIFICATE", "WORKDIR"):
        assert f"CLEARANCE_CI_{variable}" in env
    comment = next(s for s in steps if "comment" in s["name"].lower())
    assert "pull_request" in comment["if"]
    assert "always()" in comment["if"]
    assert "gh pr comment" in comment["run"]
    assert "--body-file" in comment["run"]
    assert set(action["outputs"]) == {"report", "certificate", "gate-exit", "failed"}


def test_ci_config_is_the_example_without_its_models() -> None:
    text = CI_CONFIG.read_text(encoding="utf-8")
    example = (ROOT / "clearance.yaml.example").read_text(encoding="utf-8")
    body = text[text.index("# clearance.yaml") :]
    assert body == without_model_channels(example), "regenerate .github/clearance-ci.yaml"
    config = load_config(CI_CONFIG)
    assert config.inference.embedder is None
    for role in ArgumentRole:
        assert ChannelId.AGREEMENT not in config.channels.for_role(role)


def _mandatory_tests() -> set[str]:
    """Every test id whose function carries ``@pytest.mark.mandatory``, from the source."""
    found: set[str] = set()
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            if any(ast.unparse(d) == "pytest.mark.mandatory" for d in node.decorator_list):
                found.add(f"tests/{path.name}::{node.name}")
    return found


def test_every_mandatory_test_is_its_own_named_ci_job() -> None:
    workflow = _yaml(WORKFLOW)
    jobs = workflow["jobs"]
    for name in ("lint", "types", "tests", "mandatory", "action", "action-refuses-expired"):
        assert name in jobs, f"ci.yml has no {name} job"
    matrix = jobs["mandatory"]["strategy"]["matrix"]["include"]
    listed = {entry["test"] for entry in matrix}
    names = [entry["name"] for entry in matrix]
    assert len(names) == len(set(names))
    expected = _mandatory_tests()
    assert len(expected) >= 15
    assert listed == expected, (
        f"missing from ci.yml: {sorted(expected - listed)}; stale: {sorted(listed - expected)}"
    )
    assert jobs["mandatory"]["strategy"]["fail-fast"] is False
    run = jobs["mandatory"]["steps"][-1]["run"]
    assert "-m mandatory" in run
    assert "pytest.out" in run, "the mandatory job must check pytest's summary, not its exit code"
    assert "pytest" in jobs["tests"]["steps"][-1]["run"]


def _mandatory_check() -> str:
    """The pattern the mandatory job greps pytest's summary line for, as ci.yml has it."""
    run = _yaml(WORKFLOW)["jobs"]["mandatory"]["steps"][-1]["run"]
    found = re.search(r'grep -Eq "([^"]+)" pytest\.out', run)
    assert found is not None, "the mandatory job no longer greps pytest's summary line"
    return found.group(1)


def _passes_check(output: str, tmp_path: Path) -> bool:
    """Whether the mandatory job's own ``grep -Eq`` accepts this pytest output."""
    out = tmp_path / "pytest.out"
    out.write_text(output, encoding="utf-8")
    grep = subprocess.run(["grep", "-Eq", _mandatory_check(), str(out)], check=False)
    return grep.returncode == 0


@pytest.mark.parametrize(
    ("summary", "passes"),
    [
        ("1 passed in 0.10s", True),
        ("13 passed in 0.05s", True),  # a parametrized test counts each of its cases
        ("5 passed, 2 warnings in 0.04s", True),
        ("1 passed, 1 warning in 3.20s", True),
        ("4 passed, 1 skipped in 0.04s", False),
        ("1 passed, 4 deselected in 0.04s", False),
        ("1 passed, 1 xfailed in 0.10s", False),
        ("1 passed, 1 xpassed in 0.10s", False),
        ("1 failed, 4 passed in 0.10s", False),
        ("1 passed, 1 error in 0.10s", False),
        ("4 deselected in 0.01s", False),
        ("no tests ran in 0.01s", False),
    ],
)
def test_the_mandatory_check_accepts_a_full_pass_and_nothing_else(
    summary: str, passes: bool, tmp_path: Path
) -> None:
    assert _passes_check(f"{'.' * 5}{' ' * 20}[100%]\n{summary}\n", tmp_path) is passes


def test_the_mandatory_check_passes_a_parametrized_test_that_passes(tmp_path: Path) -> None:
    """The Phase 8 Gate's run of every job found ``^1 passed`` failing the purity jobs, whose
    tests are parametrized. One of them runs here as the job runs it, and must pass its check."""
    test = "tests/test_purity.py::test_no_prompt_in_stats_or_gate"
    assert test in _mandatory_tests()
    command = [sys.executable, "-m", "pytest", "-q", "-rs", "-m", "mandatory", test]
    run = subprocess.run(
        [*command, "-p", "no:cacheprovider"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    counted = re.search(r"^(\d+) passed", run.stdout, re.MULTILINE)
    assert counted is not None, run.stdout
    assert int(counted.group(1)) > 1, "the test is no longer parametrized; pick one that is"
    assert _passes_check(run.stdout, tmp_path), run.stdout


SPEC_JOBS = {
    "secret-leak (0.4)": ("mandatory", "secret-leak"),
    "key-in-tree (0.4)": ("mandatory", "key-in-tree"),
    "MAPIE differential (1.2)": ("mandatory", "mapie-differential"),
    "floor simulation (1.4)": ("job", "floor simulation (1.4)"),
    "determinism (2.3)": ("mandatory", "determinism"),
    "replay (4.6)": ("mandatory", "replay"),
    "concurrency (8.2)": ("mandatory", "concurrency"),
    "number traceability (9.1)": ("job", "number traceability (9.1)"),
    "generated-doc check (9.1)": ("job", "generated-doc check (9.1)"),
}
"""BUILD_SPEC 9.3's named jobs: a mandatory-matrix entry or a job of its own."""


def test_ci_runs_every_check_the_spec_names() -> None:
    jobs = _yaml(WORKFLOW)["jobs"]
    matrix = {e["name"] for e in jobs["mandatory"]["strategy"]["matrix"]["include"]}
    named = {str(job.get("name", key)) for key, job in jobs.items()}
    for spec_name, (kind, name) in SPEC_JOBS.items():
        assert name in (matrix if kind == "mandatory" else named), f"no CI job for {spec_name}"
    lint = " ".join(str(s.get("run", "")) for s in jobs["lint"]["steps"])
    assert "ruff check" in lint
    assert "ruff format --check" in lint
    assert "mypy" in jobs["types"]["steps"][-1]["run"]
    assert "--cov=clearance" in jobs["tests"]["steps"][-1]["run"]
    for key, script in (
        ("floor-simulation", "bench/sim/floor_frontier.py"),
        ("number-traceability", "scripts/check_numbers.py"),
        ("generated-docs", "scripts/check_generated.py"),
    ):
        assert script in jobs[key]["steps"][-1]["run"], key


def _triggers(workflow: Path) -> dict[str, Any]:
    """A workflow's ``on:`` block; YAML 1.1 reads the bare key ``on`` as ``True``."""
    data: dict[Any, Any] = yaml.safe_load(workflow.read_text(encoding="utf-8"))
    triggers = data.get("on", data.get(True))
    assert isinstance(triggers, dict)
    return triggers


def test_the_nightly_reruns_the_full_study_and_fails_on_a_headline_regression() -> None:
    nightly = ROOT / ".github" / "workflows" / "nightly.yml"
    triggers = _triggers(nightly)
    assert "schedule" in triggers
    assert "workflow_dispatch" in triggers
    steps = [str(s.get("run", "")) for s in _yaml(nightly)["jobs"]["simulation"]["steps"]]
    study = next(i for i, run in enumerate(steps) if "bench/sim/run_sim.py --all" in run)
    check = next(i for i, run in enumerate(steps) if "bench/sim/headline_check.py" in run)
    assert study < check
    assert "--out" in steps[study]
    assert steps[study].split("--out", 1)[1].split()[0] in steps[check]


def test_the_release_publishes_a_tagged_version_through_trusted_publishing() -> None:
    # PyPI trusts exactly this file name and this environment: renaming either stops publishing
    assert _triggers(RELEASE)["push"]["tags"] == ["v*"]
    jobs = _yaml(RELEASE)["jobs"]
    build = [str(s.get("run", "")) for s in jobs["build"]["steps"]]
    tag = next(i for i, run in enumerate(build) if "GITHUB_REF_NAME" in run)
    checked = next(i for i, run in enumerate(build) if "twine check --strict" in run)
    assert tag < build.index("uv build") < checked
    publish = jobs["publish"]
    assert publish["needs"] == "build"
    assert publish["environment"]["name"] == "pypi"
    assert publish["permissions"] == {"id-token": "write"}
    assert publish["steps"][-1] == {"uses": "pypa/gh-action-pypi-publish@release/v1"}
    # the upload is proved by the workflow's identity, not by a stored secret or password
    assert "secrets." not in RELEASE.read_text(encoding="utf-8")


def test_the_release_refuses_a_tag_that_does_not_name_the_version() -> None:
    step = next(
        str(s["run"])
        for s in _yaml(RELEASE)["jobs"]["build"]["steps"]
        if "GITHUB_REF_NAME" in str(s.get("run", ""))
    )
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    version = project["version"]

    def run(tag: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", "-e", "-c", step],
            cwd=ROOT,
            env={**os.environ, "GITHUB_REF_NAME": tag},
            capture_output=True,
            text=True,
            check=False,
        )

    released = run(f"v{version}")
    assert released.returncode == 0, released.stdout
    assert released.stdout.strip() == f"releasing {version}"
    for wrong in ("v0.0.0", version, f"v{version}.1"):
        refused = run(wrong)
        assert refused.returncode == 1, wrong
        assert "does not name the project's version" in refused.stdout


def test_every_job_that_reads_the_corpus_generates_it_first() -> None:
    jobs = _yaml(WORKFLOW)["jobs"]
    for name in ("tests", "mandatory", "action"):
        runs = [str(s.get("run", "")) + str(s.get("uses", "")) for s in jobs[name]["steps"]]
        generate = next(i for i, r in enumerate(runs) if "bench.real.priorauth.generate" in r)
        user = next(i for i, r in enumerate(runs) if "pytest" in r or r == "./")
        assert generate < user, f"job {name} uses the corpus before generating it"


def test_the_action_jobs_use_this_repository_and_check_the_outcome() -> None:
    jobs = _yaml(WORKFLOW)["jobs"]
    ok = jobs["action"]
    assert any(s.get("uses") == "./" for s in ok["steps"])
    assert ok["permissions"]["pull-requests"] == "write"
    expired = jobs["action-refuses-expired"]
    step = next(s for s in expired["steps"] if s.get("uses") == "./")
    assert step["continue-on-error"] is True
    assert (ROOT / step["with"]["certificate"]).is_file()
    assert (ROOT / step["with"]["config"]).is_file()
    assert (ROOT / step["with"]["trace"]).is_file()
    assert "failure" in expired["steps"][-1]["run"]
    for job in jobs.values():
        for s in job["steps"]:
            assert "secrets." not in str(s), "CI needs no secret"


# --- the body, run here as the runner runs it -----------------------------------------------------


def _run(
    tmp_path: Path, *, path_prefix: Path | None = None, **inputs: str
) -> tuple[int, str, dict[str, str], str]:
    """Run the action's script with ``inputs`` over the action's defaults; return (exit code,
    combined output, GITHUB_OUTPUT values, report text)."""
    action = _yaml(ACTION)
    values = {
        k: str(v["default"])
        for k, v in action["inputs"].items()
        if "${{" not in str(v.get("default", ""))
    }
    values.update(inputs)
    outputs = tmp_path / "github_output"
    outputs.write_text("")
    bin_dir = str(Path(sys.executable).parent)
    path = os.pathsep.join(
        [*([str(path_prefix)] if path_prefix is not None else []), bin_dir, os.environ["PATH"]]
    )
    env = {
        **os.environ,
        "PATH": path,
        "GITHUB_OUTPUT": str(outputs),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
        "CLEARANCE_CI_CONFIG": values["config"],
        "CLEARANCE_CI_CALLS": values["calls"],
        "CLEARANCE_CI_LABELS": values["labels"],
        "CLEARANCE_CI_TRACE": values["trace"],
        "CLEARANCE_CI_CERTIFICATE": values["certificate"],
        "CLEARANCE_CI_WORKDIR": str(tmp_path / "work"),
    }
    env.pop("PYTHONPATH", None)
    done = subprocess.run(
        ["bash", str(SCRIPT)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    parsed = dict(line.split("=", 1) for line in outputs.read_text().splitlines() if "=" in line)
    report = Path(parsed["report"]).read_text(encoding="utf-8") if "report" in parsed else ""
    return done.returncode, done.stdout + done.stderr, parsed, report


@pytest.fixture(scope="module")
def default_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[int, str, dict[str, str], str]:
    return _run(tmp_path_factory.mktemp("action"))


def test_default_run_certifies_gates_reports_and_replays(
    default_run: tuple[int, str, dict[str, str], str],
) -> None:
    code, output, outputs, report = default_run
    assert code == 0, output
    assert outputs["failed"] == "false"
    assert int(outputs["gate-exit"]) in (0, 1, 2), "HOLD and UNCERTIFIABLE do not fail CI"
    assert Path(outputs["certificate"]).is_file()
    assert re.search(r"certified", output)
    assert "gated 4 call(s)" in output
    assert "every verdict re-derived identically" in output
    assert report.startswith("## Clearance report")
    assert "| automation rate at certified budgets |" in report
    assert "Clearance CI: passed" in report
    assert "PROBLEM:" not in output
    assert "::group::clearance gate" in output


def test_an_expired_certificate_fails_ci_naming_it(tmp_path: Path) -> None:
    code, output, outputs, report = _run(
        tmp_path,
        config=str(GATE_CONFIG),
        certificate=str(FIXTURES / "certs" / "expired.json"),
        trace=str(DEMO1_SCORED),
    )
    assert code == 1, output
    assert outputs["failed"] == "true"
    assert outputs["gate-exit"] == "1", "an expired certificate holds every call"
    assert "is expired" in report
    assert "Clearance CI: failed" in report
    assert "::error title=Clearance::" in output
    assert "every verdict re-derived identically" in output, "replay itself still passes"


def test_a_recertify_flagged_certificate_fails_ci(tmp_path: Path) -> None:
    code, output, outputs, report = _run(
        tmp_path,
        config=str(GATE_CONFIG),
        certificate=str(FIXTURES / "certs" / "recertify.json"),
        trace=str(DEMO1_SCORED),
    )
    assert code == 1, output
    assert outputs["failed"] == "true"
    assert "is recertify" in report


def test_hold_verdicts_pass_ci(tmp_path: Path) -> None:
    code, output, outputs, report = _run(
        tmp_path,
        config=str(GATE_CONFIG),
        certificate=str(FIXTURES / "certs" / "support.json"),
        trace=str(FIXTURES / "traces" / "demo2-scored.jsonl"),
    )
    assert code == 0, output
    assert outputs["gate-exit"] == "1"
    assert outputs["failed"] == "false"
    assert "Clearance CI: passed" in report


def test_a_gate_refusal_fails_ci(tmp_path: Path) -> None:
    """The whole fixture trace carries ``issue_refund.amount``, a control argument with no
    allow-list: the gate refuses it as a configuration error, and CI fails."""
    code, output, outputs, report = _run(
        tmp_path, trace=str(FIXTURES / "traces" / "priorauth-calls.jsonl")
    )
    assert code == 1, output
    assert outputs["gate-exit"] == "3"
    assert "has no allow-list" in output
    assert "the gate refused or errored" in report


def test_a_replay_that_does_not_reproduce_fails_ci(tmp_path: Path) -> None:
    """A ``clearance`` whose replay reports a divergence, everything else delegated."""
    real = shutil.which("clearance", path=str(Path(sys.executable).parent))
    assert real is not None
    shim = tmp_path / "bin"
    shim.mkdir()
    (shim / "clearance").write_text(
        "#!/usr/bin/env bash\n"
        'for a in "$@"; do if [ "$a" = replay ]; then\n'
        '  echo "replay diverged at call 01JEDIVERGED00000000000001"; exit 3; fi; done\n'
        f'exec "{real}" "$@"\n'
    )
    (shim / "clearance").chmod(0o755)
    code, output, outputs, report = _run(tmp_path, path_prefix=shim)
    assert code == 1, output
    assert outputs["failed"] == "true"
    assert "replay did not reproduce" in report
    assert "01JEDIVERGED00000000000001" in report


def test_a_missing_input_stops_with_a_named_failure(tmp_path: Path) -> None:
    code, output, outputs, report = _run(tmp_path, calls=str(tmp_path / "nope.jsonl"))
    assert code == 1, output
    assert outputs["failed"] == "true"
    assert "capture of" in report
    assert "nope.jsonl" in output

"""Phase 0.2: configuration loading, line-numbered errors, round trips, search order."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from clearance.config import (
    ConfigError,
    ConfigNotFoundError,
    config_search_paths,
    dump_config,
    find_config_path,
    load_config,
    load_config_text,
)

BASE = """\
version: 1
delta: 0.05
risk: selective
min_useful_automation: 0.10
roles:
  target:     { alpha: 0.010 }
  credential: { alpha: 0.005 }
  command:    { alpha: 0.005 }
  selector:   { alpha: 0.020 }
  control:    { alpha: 0.020 }
  content:    { alpha: 0.050 }
role_assignment:
  by_name:
    - { pattern: "(to|recipient)$", role: target }
    - { pattern: "(token|api_key)$", role: credential }
  default: content
channels:
  target:     [schema, grounding, agreement]
  credential: [schema, allowlist, agreement]
  command:    [schema, grounding, agreement]
  selector:   [schema, grounding]
  control:    [allowlist]
  content:    [grounding]
  combine: min
inference:
  checker:   { provider: mlx, model: "mlx-community/Qwen3-8B-4bit" }
  resident: 1
certificate:
  horizon_calls: 5000
  shift_monitor: { enabled: true, window: 200 }
hold:
  mode: exit_code
"""


def line_of(text: str, needle: str) -> int:
    for number, line in enumerate(text.splitlines(), start=1):
        if needle in line:
            return number
    raise AssertionError(f"{needle!r} not found in text")


def replace_line(text: str, old: str, new: str) -> str:
    lines = text.splitlines()
    idx = next(i for i, line in enumerate(lines) if old in line)
    lines[idx] = new
    return "\n".join(lines) + "\n"


def delete_line(text: str, old: str) -> str:
    lines = [line for line in text.splitlines() if old not in line]
    return "\n".join(lines) + "\n"


def insert_after(text: str, anchor: str, new: str) -> str:
    lines = text.splitlines()
    idx = next(i for i, line in enumerate(lines) if anchor in line)
    lines.insert(idx + 1, new)
    return "\n".join(lines) + "\n"


@dataclass(frozen=True, slots=True)
class Case:
    name: str
    text: str
    field: str
    message: str
    line_needle: str


CASES: tuple[Case, ...] = (
    Case(
        "alpha_zero",
        replace_line(BASE, "target:     { alpha: 0.010 }", "  target:     { alpha: 0 }"),
        "roles.target.alpha",
        "strictly between 0 and 1",
        "target:     { alpha: 0 }",
    ),
    Case(
        "alpha_one",
        replace_line(BASE, "target:     { alpha: 0.010 }", "  target:     { alpha: 1.0 }"),
        "roles.target.alpha",
        "strictly between 0 and 1",
        "target:     { alpha: 1.0 }",
    ),
    Case(
        "alpha_above_one",
        replace_line(BASE, "selector:   { alpha: 0.020 }", "  selector:   { alpha: 1.5 }"),
        "roles.selector.alpha",
        "strictly between 0 and 1",
        "selector:   { alpha: 1.5 }",
    ),
    Case(
        "alpha_not_a_number",
        replace_line(BASE, "target:     { alpha: 0.010 }", "  target:     { alpha: high }"),
        "roles.target.alpha",
        "valid number",
        "target:     { alpha: high }",
    ),
    Case(
        "missing_role_budget",
        delete_line(BASE, "credential: { alpha: 0.005 }"),
        "roles.credential",
        "missing required field",
        "roles:",
    ),
    Case(
        "unknown_top_level_key",
        insert_after(BASE, "version: 1", "telemetry: true"),
        "telemetry",
        "unknown field",
        "telemetry: true",
    ),
    Case(
        "unsupported_schema_version",
        replace_line(BASE, "version: 1", "version: 2"),
        "version",
        "unsupported config schema version 2",
        "version: 2",
    ),
    Case(
        "delta_zero",
        replace_line(BASE, "delta: 0.05", "delta: 0"),
        "delta",
        "strictly between 0 and 1",
        "delta: 0",
    ),
    Case(
        "risk_not_an_option",
        replace_line(BASE, "risk: selective", "risk: bayesian"),
        "risk",
        "'selective' or 'marginal'",
        "risk: bayesian",
    ),
    Case(
        "combine_not_an_option",
        replace_line(BASE, "combine: min", "  combine: max"),
        "channels.combine",
        "'min', 'mean' or 'weighted'",
        "combine: max",
    ),
    Case(
        "pattern_not_a_regex",
        replace_line(
            BASE,
            'pattern: "(to|recipient)$"',
            '    - { pattern: "(to|recipient", role: target }',
        ),
        "role_assignment.by_name[0].pattern",
        "not a valid regular expression",
        'pattern: "(to|recipient"',
    ),
    Case(
        "unknown_role_in_pattern",
        replace_line(
            BASE,
            'pattern: "(token|api_key)$"',
            '    - { pattern: "(token|api_key)$", role: owner }',
        ),
        "role_assignment.by_name[1].role",
        "'target'",
        "role: owner",
    ),
    Case(
        "resident_below_one",
        replace_line(BASE, "resident: 1", "  resident: 0"),
        "inference.resident",
        "greater than or equal to 1",
        "resident: 0",
    ),
    Case(
        "negative_horizon",
        replace_line(BASE, "horizon_calls: 5000", "  horizon_calls: -5"),
        "certificate.horizon_calls",
        "greater than or equal to 1",
        "horizon_calls: -5",
    ),
    Case(
        "queue_file_mode_without_path",
        replace_line(BASE, "mode: exit_code", "  mode: queue_file"),
        "hold",
        "hold.queue_file is not set",
        "hold:",
    ),
    Case(
        "channel_typo",
        replace_line(BASE, "content:    [grounding]", "  content:    [grouding]"),
        "channels.content[0]",
        "'schema'",
        "content:    [grouding]",
    ),
    Case(
        "automation_floor_out_of_range",
        replace_line(BASE, "min_useful_automation: 0.10", "min_useful_automation: 1.5"),
        "min_useful_automation",
        "between 0 (inclusive) and 1 (exclusive)",
        "min_useful_automation: 1.5",
    ),
    Case(
        "weighted_without_weights",
        replace_line(BASE, "combine: min", "  combine: weighted"),
        "channels",
        "channels.weights is missing",
        "channels:",
    ),
    Case(
        "empty_channel_list",
        replace_line(BASE, "control:    [allowlist]", "  control:    []"),
        "channels.control",
        "at least one channel",
        "control:    []",
    ),
    Case(
        "duplicate_key",
        insert_after(BASE, "risk: selective", "delta: 0.01"),
        "delta",
        "duplicate key",
        "delta: 0.01",
    ),
    Case(
        "negative_weight",
        replace_line(
            BASE, "target:     { alpha: 0.010 }", "  target:     { alpha: 0.010, weight: -1 }"
        ),
        "roles.target.weight",
        "must be positive",
        "weight: -1",
    ),
    Case(
        "missing_inference",
        delete_line(delete_line(delete_line(BASE, "inference:"), "checker:"), "resident: 1"),
        "inference",
        "missing required field",
        "version: 1",
    ),
)


def test_at_least_twelve_malformed_cases() -> None:
    assert len(CASES) >= 12


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_malformed_config_names_field_and_line(case: Case) -> None:
    with pytest.raises(ConfigError) as excinfo:
        load_config_text(case.text, source="clearance.yaml")
    error = excinfo.value
    issue = next((i for i in error.issues if i.field == case.field), None)
    assert issue is not None, f"no issue for {case.field}; got {[i.field for i in error.issues]}"
    assert case.message in issue.message
    expected_line = line_of(case.text, case.line_needle)
    assert issue.line == expected_line, f"{issue.field}: line {issue.line} != {expected_line}"
    rendered = str(error)
    assert "clearance.yaml" in rendered
    assert case.field in rendered
    assert f"line {expected_line}" in rendered
    assert "clearance init" in rendered


def test_yaml_syntax_error_reports_a_line() -> None:
    broken = replace_line(BASE, "delta: 0.05", "delta: [0.05")
    with pytest.raises(ConfigError) as excinfo:
        load_config_text(broken, source="clearance.yaml")
    (issue,) = excinfo.value.issues
    assert issue.field == "<yaml>"
    assert isinstance(issue.line, int)
    assert "YAML syntax error" in issue.message


def test_top_level_must_be_a_mapping() -> None:
    with pytest.raises(ConfigError) as excinfo:
        load_config_text("- a\n- b\n", source="clearance.yaml")
    (issue,) = excinfo.value.issues
    assert issue.field == "<root>"
    assert issue.line == 1
    assert "must be a mapping" in issue.message


def test_empty_file_is_an_error() -> None:
    with pytest.raises(ConfigError) as excinfo:
        load_config_text("", source="clearance.yaml")
    assert "empty" in excinfo.value.issues[0].message


@pytest.mark.parametrize("bad_alpha", ["0", "0.0", "1", "1.0", "1.5", "-0.01"])
def test_alpha_rejection_explains_what_alpha_means(bad_alpha: str) -> None:
    text = replace_line(
        BASE, "target:     { alpha: 0.010 }", f"  target:     {{ alpha: {bad_alpha} }}"
    )
    with pytest.raises(ConfigError) as excinfo:
        load_config_text(text)
    (issue,) = excinfo.value.issues
    assert issue.field == "roles.target.alpha"
    assert "selective error budget" in issue.message
    assert "strictly between 0 and 1" in issue.message
    assert bad_alpha.rstrip("0").rstrip(".") in issue.message or "0.0" in issue.message


def test_all_issues_reported_at_once() -> None:
    text = replace_line(BASE, "delta: 0.05", "delta: 0")
    text = replace_line(text, "risk: selective", "risk: bayesian")
    text = insert_after(text, "version: 1", "telemetry: true")
    with pytest.raises(ConfigError) as excinfo:
        load_config_text(text)
    fields = {i.field for i in excinfo.value.issues}
    assert fields == {"delta", "risk", "telemetry"}
    lines = [i.line for i in excinfo.value.issues if i.line is not None]
    assert len(lines) == 3
    assert lines == sorted(lines), "issues are reported in file order"


def test_round_trip_is_stable() -> None:
    first = load_config_text(BASE)
    dumped = dump_config(first)
    second = load_config_text(dumped)
    assert first == second
    assert dump_config(second) == dumped


def test_example_config_loads(repo_root: Path) -> None:
    cfg = load_config(repo_root / "clearance.yaml.example")
    assert cfg.version == 1
    assert cfg.delta == 0.05
    assert cfg.roles.target.alpha == 0.010
    assert cfg.inference.resident == 1


def test_hashes_are_stable_and_sensitive() -> None:
    cfg = load_config_text(BASE)
    again = load_config_text(BASE)
    assert cfg.channel_config_hash() == again.channel_config_hash()
    assert cfg.role_assignment_hash() == again.role_assignment_hash()
    changed = load_config_text(replace_line(BASE, "combine: min", "  combine: mean"))
    assert changed.channel_config_hash() != cfg.channel_config_hash()
    assert changed.role_assignment_hash() == cfg.role_assignment_hash()


def test_search_order_cwd_then_xdg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    xdg = tmp_path / "xdg"
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    monkeypatch.chdir(project)

    paths = config_search_paths()
    assert paths == (project / "clearance.yaml", xdg / "clearance" / "config.yaml")
    assert find_config_path() is None

    (xdg / "clearance").mkdir(parents=True)
    (xdg / "clearance" / "config.yaml").write_text(BASE)
    assert find_config_path() == xdg / "clearance" / "config.yaml"

    (project / "clearance.yaml").write_text(BASE)
    assert find_config_path() == project / "clearance.yaml"


def test_missing_config_names_searched_paths_and_init(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ConfigNotFoundError) as excinfo:
        load_config()
    message = str(excinfo.value)
    assert str(tmp_path / "clearance.yaml") in message
    assert "clearance init" in message

    with pytest.raises(ConfigNotFoundError):
        load_config(tmp_path / "nowhere.yaml")

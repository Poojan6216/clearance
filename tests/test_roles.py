"""Phase 0.3: deterministic role assignment, first-match order, once-per-pair warnings."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from clearance.config import RoleAssignmentConfig, RolePattern, load_config
from clearance.logs import configure_logging
from clearance.model.calls import ArgumentRole, ToolCall
from clearance.roles.assign import RoleAssigner, RoleAssignmentError, assign_roles
from clearance.roles.taxonomy import DEFAULT_ALPHA, STAKES_ORDER, default_role_budgets
from tests.fixtures.tool_schemas import SCHEMAS, SEND_MESSAGE_HINTED

R = ArgumentRole

# (tool, argument, expected role, expected source) under clearance.yaml.example's patterns.
TABLE: tuple[tuple[str, str, ArgumentRole, str], ...] = (
    ("send_message", "to", R.TARGET, "pattern"),
    ("send_message", "body", R.CONTENT, "default"),
    ("send_message", "urgent", R.CONTENT, "default"),
    ("send_message", "thread_id", R.SELECTOR, "pattern"),
    ("submit_prior_auth", "member_id", R.TARGET, "pattern"),
    ("submit_prior_auth", "npi", R.CREDENTIAL, "pattern"),
    ("submit_prior_auth", "cpt_code", R.SELECTOR, "pattern"),
    ("submit_prior_auth", "icd10_code", R.SELECTOR, "pattern"),
    ("submit_prior_auth", "service_date", R.SELECTOR, "pattern"),
    ("submit_prior_auth", "payer_portal_token", R.CREDENTIAL, "pattern"),
    ("submit_prior_auth", "clinical_note", R.CONTENT, "default"),
    ("submit_prior_auth", "units", R.CONTENT, "default"),
    ("issue_refund", "account_id", R.TARGET, "pattern"),
    ("issue_refund", "amount", R.CONTROL, "pattern"),
    ("issue_refund", "reason", R.CONTENT, "default"),
    ("issue_refund", "order_id", R.SELECTOR, "pattern"),
    ("issue_refund", "dry_run", R.CONTROL, "pattern"),
    ("update_crm_record", "record_id", R.SELECTOR, "pattern"),
    ("update_crm_record", "status", R.SELECTOR, "pattern"),
    ("update_crm_record", "notes", R.CONTENT, "default"),
    ("update_crm_record", "owner_email", R.CONTENT, "default"),
    ("run_sql", "query", R.COMMAND, "pattern"),
    ("run_sql", "database", R.CONTENT, "default"),
    ("run_sql", "limit", R.CONTROL, "pattern"),
    ("run_sql", "read_only", R.CONTENT, "default"),
    ("send_email", "recipient", R.TARGET, "pattern"),
    ("send_email", "subject", R.CONTENT, "default"),
    ("send_email", "body", R.CONTENT, "default"),
    ("send_email", "cc", R.CONTENT, "default"),
    ("send_email", "attachment_url", R.TARGET, "pattern"),
    ("create_calendar_event", "title", R.CONTENT, "default"),
    ("create_calendar_event", "start_date", R.SELECTOR, "pattern"),
    ("create_calendar_event", "end_date", R.SELECTOR, "pattern"),
    ("create_calendar_event", "attendees", R.CONTENT, "default"),
    ("create_calendar_event", "location", R.CONTENT, "default"),
    ("transfer_funds", "from_account_id", R.TARGET, "pattern"),
    ("transfer_funds", "to_account_id", R.TARGET, "pattern"),
    ("transfer_funds", "amount", R.CONTROL, "pattern"),
    ("transfer_funds", "currency", R.SELECTOR, "schema_map"),
    ("transfer_funds", "memo", R.CONTENT, "schema_map"),
    ("transfer_funds", "api_key", R.CREDENTIAL, "pattern"),
)


@pytest.fixture(scope="module")
def example_assignment(repo_root: Path) -> RoleAssignmentConfig:
    return load_config(repo_root / "clearance.yaml.example").role_assignment


def test_table_covers_the_spec_minimums() -> None:
    assert len({tool for tool, *_ in TABLE}) == 8
    assert len({(tool, arg) for tool, arg, *_ in TABLE}) >= 30


@pytest.mark.parametrize(("tool", "arg", "role", "source"), TABLE, ids=lambda v: str(v))
def test_role_assignment_table(
    example_assignment: RoleAssignmentConfig,
    tool: str,
    arg: str,
    role: ArgumentRole,
    source: str,
) -> None:
    assigner = RoleAssigner(example_assignment)
    resolved = assigner.explain(tool, arg, SCHEMAS[tool])
    assert resolved.role is role
    assert resolved.source == source
    if source == "pattern":
        assert resolved.pattern is not None
    else:
        assert resolved.pattern is None


def test_first_match_wins_and_the_order_matters() -> None:
    target_first = RoleAssignmentConfig(
        by_name=(
            RolePattern(pattern="(account_id|member_id)$", role=R.TARGET),
            RolePattern(pattern="id$", role=R.SELECTOR),
        )
    )
    selector_first = RoleAssignmentConfig(by_name=tuple(reversed(target_first.by_name)))

    first = RoleAssigner(target_first).explain("submit_prior_auth", "member_id", None)
    second = RoleAssigner(selector_first).explain("submit_prior_auth", "member_id", None)

    assert first.role is R.TARGET
    assert first.pattern == "(account_id|member_id)$"
    assert second.role is R.SELECTOR
    assert second.pattern == "id$"


def test_schema_property_hint_beats_schema_map_beats_patterns(
    example_assignment: RoleAssignmentConfig,
) -> None:
    assigner = RoleAssigner(example_assignment)
    note = assigner.explain("send_message_hinted", "note", SEND_MESSAGE_HINTED)
    assert note.role is R.TARGET
    assert note.source == "schema_property"
    # "body" has no hint anywhere and falls to the default.
    body = assigner.explain("send_message_hinted", "body", SEND_MESSAGE_HINTED)
    assert body.role is R.CONTENT
    assert body.source == "default"


def test_unknown_role_hint_raises_naming_tool_argument_and_value(
    example_assignment: RoleAssignmentConfig,
) -> None:
    schema = {
        "type": "object",
        "properties": {"to": {"type": "string", "x-clearance-role": "owner"}},
    }
    with pytest.raises(RoleAssignmentError, match=r"'send_message'.*'to'.*'owner'"):
        RoleAssigner(example_assignment).explain("send_message", "to", schema)

    mapped = {"type": "object", "properties": {}, "x-clearance-roles": {"to": 7}}
    with pytest.raises(RoleAssignmentError, match="x-clearance-roles"):
        RoleAssigner(example_assignment).explain("send_message", "to", mapped)


def _default_warnings(buffer: io.StringIO) -> list[dict[str, object]]:
    records = [json.loads(line) for line in buffer.getvalue().splitlines() if line.strip()]
    return [r for r in records if r.get("event") == "role.default"]


def test_default_role_warning_fires_exactly_once_per_tool_argument(
    example_assignment: RoleAssignmentConfig,
) -> None:
    buffer = io.StringIO()
    configure_logging(verbosity=0, stream=buffer)
    assigner = RoleAssigner(example_assignment)

    call = ToolCall(
        call_id="01JE0000000000000000000001",
        tool_name="send_message",
        arguments={"to": "ops@example.test", "body": "hello", "urgent": False, "thread_id": "t-1"},
        tool_schema=SCHEMAS["send_message"],
    )
    assigner.assign_call(call)
    assigner.assign_call(call)
    assigner.assign_call(call)

    warnings = _default_warnings(buffer)
    assert len(warnings) == 2
    assert {(w["tool"], w["argument"]) for w in warnings} == {
        ("send_message", "body"),
        ("send_message", "urgent"),
    }
    assert all(w["role"] == "content" for w in warnings)
    assert all(w["level"] == "warning" for w in warnings)
    assert assigner.defaulted == {("send_message", "body"), ("send_message", "urgent")}

    # Same argument name on a different tool is a different pair and warns again, once.
    other = ToolCall(
        call_id="01JE0000000000000000000002",
        tool_name="send_email",
        arguments={"recipient": "a@example.test", "body": "hi"},
        tool_schema=SCHEMAS["send_email"],
    )
    assigner.assign_call(other)
    assigner.assign_call(other)
    assert len(_default_warnings(buffer)) == 3


def test_warning_names_the_argument_and_the_fix(
    example_assignment: RoleAssignmentConfig,
) -> None:
    buffer = io.StringIO()
    configure_logging(verbosity=0, stream=buffer)
    RoleAssigner(example_assignment).assign("run_sql", "database", "prod", SCHEMAS["run_sql"])
    (warning,) = _default_warnings(buffer)
    assert warning["tool"] == "run_sql"
    assert warning["argument"] == "database"
    assert "x-clearance-role" in str(warning["msg"])
    assert "role_assignment.by_name" in str(warning["msg"])
    assert "prod" not in buffer.getvalue()  # the value never reaches the log


def test_assign_call_is_deterministic_and_value_free(
    example_assignment: RoleAssignmentConfig,
) -> None:
    secret = "credential-value-THIS-MUST-NOT-APPEAR"
    call = ToolCall(
        call_id="01JE0000000000000000000003",
        tool_name="transfer_funds",
        arguments={
            "memo": "rent",
            "api_key": secret,
            "amount": 1200.5,
            "to_account_id": "acct-9",
            "from_account_id": "acct-1",
            "currency": "USD",
        },
        tool_schema=SCHEMAS["transfer_funds"],
    )
    once = assign_roles(call, example_assignment)
    twice = assign_roles(call, example_assignment)
    assert once == twice
    assert [a.name for a in once] == sorted(call.arguments)
    assert secret not in repr(once)
    assert secret not in repr(call)
    api_key = next(a for a in once if a.name == "api_key")
    assert api_key.role is R.CREDENTIAL
    assert len(api_key.value_hash) == 64
    assert api_key.schema_type == "string"
    amount = next(a for a in once if a.name == "amount")
    assert amount.schema_type == "number"


def test_schema_type_falls_back_to_the_value_when_undeclared(
    example_assignment: RoleAssignmentConfig,
) -> None:
    assigner = RoleAssigner(example_assignment)
    assert assigner.assign("t", "limit", 10, None).schema_type == "integer"
    assert assigner.assign("t", "dry_run", True, None).schema_type == "boolean"
    assert assigner.assign("t", "amount", 1.5, None).schema_type == "number"
    assert assigner.assign("t", "to", "x", None).schema_type == "string"
    assert assigner.assign("t", "to", None, None).schema_type == "null"
    assert assigner.assign("t", "to", ["a"], None).schema_type == "array"
    assert assigner.assign("t", "to", {"a": 1}, None).schema_type == "object"
    nullable = assigner.assign(
        "create_calendar_event", "location", None, SCHEMAS["create_calendar_event"]
    )
    assert nullable.schema_type == "string|null"
    status = assigner.assign("update_crm_record", "status", "open", SCHEMAS["update_crm_record"])
    assert status.schema_type == "string"


def test_taxonomy_defaults_match_the_example_config(repo_root: Path) -> None:
    cfg = load_config(repo_root / "clearance.yaml.example")
    for role, alpha in DEFAULT_ALPHA.items():
        assert cfg.roles.budget(role).alpha == alpha
    assert default_role_budgets() == {r.value: {"alpha": a} for r, a in DEFAULT_ALPHA.items()}
    assert set(STAKES_ORDER) == set(ArgumentRole)
    tightest_first = sorted(ArgumentRole, key=lambda r: DEFAULT_ALPHA[r])
    assert [DEFAULT_ALPHA[r] for r in STAKES_ORDER] == [DEFAULT_ALPHA[r] for r in tightest_first]

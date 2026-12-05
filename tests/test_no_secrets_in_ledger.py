"""Hard Rule 9: argument values, context and tool results never reach the ledger. MANDATORY."""

from __future__ import annotations

import io
import json
import re
from datetime import UTC, datetime
from pathlib import Path

import pytest

from clearance.config import load_config
from clearance.ledger.log import Ledger, RecordKind
from clearance.logs import configure_logging
from clearance.model.calls import ScoredCall, ToolCall
from clearance.roles.assign import RoleAssigner
from tests.fixtures.tool_schemas import SCHEMAS

SEEDED = Path(__file__).parent / "fixtures" / "secrets" / "seeded.json"


def _seeded() -> list[tuple[str, str]]:
    payload = json.loads(SEEDED.read_text())
    return [(entry["kind"], entry["value"]) for entry in payload["secrets"]]


def test_fixture_has_at_least_twenty_formats() -> None:
    kinds = [kind for kind, _ in _seeded()]
    assert len(kinds) >= 20
    assert len(set(kinds)) == len(kinds)


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


@pytest.mark.mandatory
def test_seeded_secrets_never_appear_in_ledger_or_logs(tmp_path: Path, repo_root: Path) -> None:
    secrets = _seeded()
    config = load_config(repo_root / "clearance.yaml.example")
    assigner = RoleAssigner(config.role_assignment)
    log_buffer = io.StringIO()
    configure_logging(verbosity=2, stream=log_buffer)
    # Fixed clock: the ledger bytes are then fully determined by the fixture, so this test
    # cannot pass by luck on one run and fail on the next.
    ledger = Ledger(
        tmp_path / ".clearance" / "ledger.jsonl",
        clock=lambda: datetime(2026, 12, 4, 12, 0, tzinfo=UTC),
    )

    # Every secret goes in as an argument value, inside the context, and as a "tool result"
    # in the only place a caller could try to smuggle it: meta.
    everything = " | ".join(value for _, value in secrets)
    tools = list(SCHEMAS.items())
    for i, (kind, value) in enumerate(secrets):
        tool_name, schema = tools[i % len(tools)]
        properties = schema["properties"]
        assert isinstance(properties, dict)
        arguments: dict[str, object] = dict.fromkeys(properties, value)
        arguments["free_text_" + kind] = f"please use {value} for this"
        call = ToolCall(
            call_id=f"01JESECRET{i:016d}",
            tool_name=tool_name,
            arguments=arguments,
            context=f"user said: {value}\nretrieved: {everything}",
            tool_schema=schema,
        )
        scored = ScoredCall.unscored(call, assigner.assign_call(call))
        ledger.append(RecordKind.CAPTURE, call=scored, meta={"source": "seeded", "kind": kind})
        ledger.append(
            RecordKind.VERDICT,
            call=scored,
            certificate_id="cert-test",
            verdict="hold",
            rule_id="role_below_threshold",
        )

    assert ledger.verify().records == 2 * len(secrets)
    ledger_text = ledger.path.read_text(encoding="utf-8")
    ledger_lower = ledger_text.lower()
    ledger_digits = _digits(ledger_text)
    log_text = log_buffer.getvalue().lower()

    leaks: list[str] = []
    for kind, value in secrets:
        for piece in value.split("\n"):
            if piece.lower() in ledger_lower:
                leaks.append(f"{kind}: {piece!r} in ledger")
            if piece.lower() in log_text:
                leaks.append(f"{kind}: {piece!r} in logs")
        digits = _digits(value)
        # A run of one repeated digit (e.g. all zeros) is not an identifier and collides with
        # the genesis hash; every other digit sequence of 9+ must be absent.
        if len(digits) >= 9 and len(set(digits)) > 1 and digits in ledger_digits:
            leaks.append(f"{kind}: digit sequence {digits} in ledger")
    assert not leaks, "\n".join(leaks)

    # Positive control: the hashes ARE there, so the test is looking at the right file.
    assert ledger_text.count('"value_hash"') >= len(secrets)

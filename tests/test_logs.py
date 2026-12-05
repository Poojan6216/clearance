"""Phase 0.2: structured JSON logs."""

from __future__ import annotations

import io
import json

from clearance.logs import configure_logging, get_logger


def test_records_are_json_lines_with_extras() -> None:
    buffer = io.StringIO()
    configure_logging(verbosity=1, stream=buffer)
    log = get_logger("test")
    log.info("hello", extra={"call_id": "01J0", "n": 3})
    record = json.loads(buffer.getvalue().strip())
    assert record["msg"] == "hello"
    assert record["level"] == "info"
    assert record["logger"] == "clearance.test"
    assert record["call_id"] == "01J0"
    assert record["n"] == 3
    assert record["ts"].endswith("+00:00")


def test_default_level_is_warning() -> None:
    buffer = io.StringIO()
    configure_logging(verbosity=0, stream=buffer)
    log = get_logger("test")
    log.info("quiet")
    assert buffer.getvalue() == ""
    log.warning("loud")
    assert json.loads(buffer.getvalue())["msg"] == "loud"


def test_exceptions_are_serialized() -> None:
    buffer = io.StringIO()
    configure_logging(verbosity=0, stream=buffer)
    log = get_logger("test")
    try:
        raise ZeroDivisionError("boom")
    except ZeroDivisionError:
        log.exception("failed")
    record = json.loads(buffer.getvalue())
    assert record["level"] == "error"
    assert "ZeroDivisionError: boom" in record["exc"]


def test_get_logger_does_not_double_prefix() -> None:
    assert get_logger("clearance.ledger").name == "clearance.ledger"
    assert get_logger("ledger").name == "clearance.ledger"
    assert get_logger("clearance").name == "clearance"

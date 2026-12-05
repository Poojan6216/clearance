"""Structured JSON logging to stderr.

One JSON object per line. Fields: ``ts`` (UTC ISO-8601), ``level``, ``logger``, ``msg``, plus
anything passed through ``extra=``. Log records never carry tool-argument values; callers
pass hashes and ids (Hard Rule 9).
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import IO

ROOT_LOGGER_NAME = "clearance"

_STANDARD_ATTRS: frozenset[str] = frozenset(logging.makeLogRecord({}).__dict__) | {
    "message",
    "asctime",
    "taskName",
}


class JsonFormatter(logging.Formatter):
    """Render a log record as one JSON line."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "logger": record.name,
            "msg": record.getMessage(),
        }
        payload.update(
            {
                key: value
                for key, value in record.__dict__.items()
                if key not in _STANDARD_ATTRS and not key.startswith("_")
            }
        )
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


class _CurrentStderrHandler(logging.StreamHandler[IO[str]]):
    """Writes to whatever ``sys.stderr`` is when a record is emitted, not when logging was set
    up, so a stream swapped afterwards (a test runner, a redirect) receives the lines and a
    stream closed afterwards is never written to."""

    def __init__(self) -> None:
        super().__init__(sys.stderr)

    @property
    def stream(self) -> IO[str]:
        return sys.stderr

    @stream.setter
    def stream(self, value: IO[str]) -> None:
        del value  # always the current sys.stderr


def configure_logging(verbosity: int = 0, stream: IO[str] | None = None) -> None:
    """Install the JSON handler on the ``clearance`` logger.

    ``verbosity`` 0 logs warnings and above, 1 adds info, 2 or more adds debug.
    """
    level = {0: logging.WARNING, 1: logging.INFO}.get(verbosity, logging.DEBUG)
    root = logging.getLogger(ROOT_LOGGER_NAME)
    root.handlers.clear()
    handler: logging.Handler = (
        logging.StreamHandler(stream) if stream is not None else _CurrentStderrHandler()
    )
    handler.setFormatter(JsonFormatter())
    root.addHandler(handler)
    root.setLevel(level)
    root.propagate = False


def get_logger(name: str) -> logging.Logger:
    """A child of the ``clearance`` logger, e.g. ``get_logger("config")``."""
    if name == ROOT_LOGGER_NAME or name.startswith(ROOT_LOGGER_NAME + "."):
        return logging.getLogger(name)
    return logging.getLogger(f"{ROOT_LOGGER_NAME}.{name}")

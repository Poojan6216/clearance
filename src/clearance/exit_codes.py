"""Process exit codes for the ``clearance`` CLI (BUILD_SPEC Phase 2.6)."""

from __future__ import annotations

from enum import IntEnum


class ExitCode(IntEnum):
    """0 CLEAR, 1 HOLD, 2 UNCERTIFIABLE, 3 error (configuration, assumption violation, raise)."""

    CLEAR = 0
    HOLD = 1
    UNCERTIFIABLE = 2
    ERROR = 3

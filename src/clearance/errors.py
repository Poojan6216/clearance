"""Exception hierarchy."""

from __future__ import annotations

from typing import ClassVar


class ClearanceError(Exception):
    """Base class for every error Clearance raises on purpose."""


class AssumptionViolationError(ClearanceError):
    """Hard Rule 11: an assumption the guarantee rests on was violated.

    Unknown role, score outside [0, 1], certificate hash mismatch, role present at runtime that
    was absent at calibration. These raise; none silently continue.
    """


class LatticeError(AssumptionViolationError):
    """A verdict-lattice rule that raises instead of deciding (BUILD_SPEC §7, rules 1-3).

    ``rule_id`` names the rule, exactly as a returned ``Decision`` would, so the ledger and the
    verdict block can report which precondition failed.
    """

    rule_id: ClassVar[str] = ""

"""Exception hierarchy."""

from __future__ import annotations


class ClearanceError(Exception):
    """Base class for every error Clearance raises on purpose."""


class AssumptionViolationError(ClearanceError):
    """Hard Rule 11: an assumption the guarantee rests on was violated.

    Unknown role, score outside [0, 1], certificate hash mismatch, role present at runtime that
    was absent at calibration. These raise; none silently continue.
    """

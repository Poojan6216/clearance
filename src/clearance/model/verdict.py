"""Verdicts, evidence and decisions (BUILD_SPEC §7).

``Evidence`` is everything ``decide()`` looked at, laid out per role: what the call carried, what
the certificate says about that role, and the two integrity facts (hash verified, configuration
drift). The lattice reads ``Evidence`` and nothing else, so a ``Decision`` can always be explained
from its own evidence and re-derived from the ledger (Hard Rule 7). None of these types holds an
argument value or any context text (Hard Rule 9).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType

from clearance.errors import AssumptionViolationError
from clearance.model.calls import ArgumentRole
from clearance.model.certificate import UNCERTIFIABLE_STATUSES, CertStatus, RoleCertificate


class Verdict(StrEnum):
    CLEAR = "clear"
    HOLD = "hold"
    UNCERTIFIABLE = "uncertifiable"
    """A HOLD whose reason is the certificate, not the score."""


@dataclass(frozen=True, slots=True)
class WeakestChannel:
    """The lowest channel score behind a role's combined score: the first thing to look at."""

    argument: str
    channel: str
    score: float

    def to_json(self) -> dict[str, object]:
        return {"argument": self.argument, "channel": self.channel, "score": self.score}


@dataclass(frozen=True, slots=True)
class RoleEvidence:
    """One role, as the call carried it and as the certificate covers it."""

    role: ArgumentRole
    arguments: tuple[str, ...]
    """Argument names on the call with this role, sorted. Empty when the role is absent."""

    score: float | None
    """The role's score on this call: the minimum combined score over its arguments."""

    weakest: WeakestChannel | None
    certificate: RoleCertificate | None
    """``None`` when the role was absent at calibration (rule 3 raises on that)."""

    def __post_init__(self) -> None:
        if (self.score is None) != (not self.arguments):
            raise AssumptionViolationError(
                f"role {self.role.value!r}: a score is present iff arguments are present"
            )
        if self.certificate is not None and self.certificate.role is not self.role:
            raise AssumptionViolationError(
                f"role {self.role.value!r} evidence holds a certificate for "
                f"{self.certificate.role.value!r}"
            )
        object.__setattr__(self, "arguments", tuple(sorted(self.arguments)))

    @property
    def present(self) -> bool:
        """The role appears on the call."""
        return bool(self.arguments)

    @property
    def known(self) -> bool:
        """The certificate has an entry for the role."""
        return self.certificate is not None

    @property
    def status(self) -> CertStatus | None:
        return self.certificate.status if self.certificate is not None else None

    @property
    def threshold(self) -> float | None:
        return self.certificate.threshold if self.certificate is not None else None

    @property
    def certified(self) -> bool:
        return self.certificate is not None and self.certificate.certified

    @property
    def uncertifiable(self) -> bool:
        return self.status in UNCERTIFIABLE_STATUSES

    @property
    def cleared(self) -> bool:
        """Present, certified, and scored at or above the threshold (Hard Rule 4)."""
        return (
            self.present
            and self.certified
            and self.score is not None
            and self.threshold is not None
            and self.score >= self.threshold
        )

    @property
    def below_threshold(self) -> bool:
        """Present and certified, but scored under the threshold."""
        return self.present and self.certified and not self.cleared

    def to_json(self) -> dict[str, object]:
        return {
            "role": self.role.value,
            "arguments": list(self.arguments),
            "score": self.score,
            "weakest": self.weakest.to_json() if self.weakest is not None else None,
            "certificate": self.certificate.to_json() if self.certificate is not None else None,
            "cleared": self.cleared,
        }


@dataclass(frozen=True, slots=True)
class ConfigDrift:
    """One hashed configuration section that differs between certificate and gate."""

    field: str
    certificate_value: str
    gate_value: str

    def to_json(self) -> dict[str, object]:
        return {
            "field": self.field,
            "certificate_value": self.certificate_value,
            "gate_value": self.gate_value,
        }


@dataclass(frozen=True, slots=True)
class Evidence:
    """Everything ``decide()`` looked at. The lattice is a function of this and nothing else."""

    per_role: Mapping[ArgumentRole, RoleEvidence]
    """Every role on the call or in the certificate, in role-name order."""

    action_level_bound: float | None
    """The action-level error bound when every role on the call is certified; else ``None``."""

    action_level_source: str | None
    """``"union"`` (Σ α_r over the roles on the call) or ``"action_certificate"``."""

    union_bound: float | None
    """Σ α_r over the roles on the call, reported beside any action-level certificate."""

    certificate_id: str
    certificate_version: int
    certificate_hash: str
    certificate_status: CertStatus
    certificate_status_reason: str | None
    certificate_hash_verified: bool
    config_drift: tuple[ConfigDrift, ...]
    shift_flag: bool
    """The certificate is marked RECERTIFY: the shift monitor fired."""

    reasons: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        for role, evidence in self.per_role.items():
            if evidence.role is not role:
                raise AssumptionViolationError(
                    f"per_role[{role.value!r}] holds evidence for {evidence.role.value!r}"
                )
        ordered = sorted(self.per_role.items(), key=lambda kv: kv[0].value)
        object.__setattr__(self, "per_role", MappingProxyType(dict(ordered)))
        object.__setattr__(self, "config_drift", tuple(self.config_drift))
        object.__setattr__(self, "reasons", tuple(self.reasons))

    @property
    def roles_on_call(self) -> tuple[ArgumentRole, ...]:
        return tuple(role for role, e in self.per_role.items() if e.present)

    @property
    def unknown_roles(self) -> tuple[ArgumentRole, ...]:
        return tuple(role for role, e in self.per_role.items() if e.present and not e.known)

    @property
    def uncertifiable_roles(self) -> tuple[ArgumentRole, ...]:
        return tuple(role for role, e in self.per_role.items() if e.present and e.uncertifiable)

    @property
    def below_threshold_roles(self) -> tuple[ArgumentRole, ...]:
        return tuple(role for role, e in self.per_role.items() if e.below_threshold)

    @property
    def cleared_roles(self) -> tuple[ArgumentRole, ...]:
        return tuple(role for role, e in self.per_role.items() if e.cleared)

    def to_json(self) -> dict[str, object]:
        return {
            "per_role": {role.value: e.to_json() for role, e in self.per_role.items()},
            "action_level_bound": self.action_level_bound,
            "action_level_source": self.action_level_source,
            "union_bound": self.union_bound,
            "certificate_id": self.certificate_id,
            "certificate_version": self.certificate_version,
            "certificate_hash": self.certificate_hash,
            "certificate_status": self.certificate_status.value,
            "certificate_status_reason": self.certificate_status_reason,
            "certificate_hash_verified": self.certificate_hash_verified,
            "config_drift": [d.to_json() for d in self.config_drift],
            "shift_flag": self.shift_flag,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True, slots=True)
class Decision:
    """A verdict, the lattice rule that produced it, and the evidence it was produced from."""

    verdict: Verdict
    rule_id: str
    evidence: Evidence

    def __post_init__(self) -> None:
        if not self.rule_id:
            raise AssumptionViolationError("a decision must name the rule that produced it")

    def to_json(self) -> dict[str, object]:
        return {
            "verdict": self.verdict.value,
            "rule_id": self.rule_id,
            "evidence": self.evidence.to_json(),
        }

"""Certificates: the calibrated thresholds, hashed and versioned (BUILD_SPEC §7, Phase 2.1).

A certificate is what ``clearance certify`` writes and ``decide()`` consumes. It records, per
role present at calibration, the error budget α_r, the share δ_r of the global δ, the sample
size, the certified threshold (or why there is none), and the two numbers a refusal needs:
the certifiability floor and the feasibility frontier. It also records the hash of the channel
configuration and of the role-assignment rules it was calibrated under; a gate running under
different ones refuses it (Hard Rule 8). ``content_hash`` is the SHA-256 of everything else, so
an edited certificate is detected on load and again in the lattice (Hard Rule 11).

Statuses. A *role* is ``CERTIFIED`` or one of three uncertifiable states:

* ``UNCERTIFIABLE_N``: fewer calibration pairs than the floor needs for α_r at δ_r;
* ``UNCERTIFIABLE_RATE``: the observed base error rate puts the frontier's automation ceiling
  below ``min_useful_automation``, so no amount of data reaches the budget;
* ``UNCERTIFIABLE_DATA``: above the floor and within the frontier, but Learn-Then-Test rejected
  no threshold: the observed errors among the cleared calls are too many for this n. More
  labeled runs from the same scorer may fix it; ``clearance provision`` says how many.

The *certificate* as a whole is ``CERTIFIED`` while it is in force, ``EXPIRED`` past its horizon,
or ``RECERTIFY`` after the shift monitor fired. The runtime makes those transitions explicitly
with ``with_status`` and a reason; ``decide()`` never does, because it has no clock and no
stream (Hard Rule 7). A status change keeps ``cert_id`` and ``version`` and changes the hash;
only recalibration produces a new version.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import ClassVar

from ulid import ULID

from clearance.config import ClearanceConfig, DeltaAllocation, RiskDefinition
from clearance.errors import AssumptionViolationError, ClearanceError, LatticeError
from clearance.hashing import canonical_json, hash_json
from clearance.model.calls import ArgumentRole
from clearance.model.jsonio import StrictReader
from clearance.stats.floor import describe_floor, max_automation_rate, min_hold_fraction
from clearance.stats.ltt import LTTResult, PValueKind
from clearance.stats.mondrian import MondrianResult

CERTIFICATE_FORMAT_VERSION = 1
DEFAULT_CERTS_DIR = Path(".clearance") / "certs"
_HEX64 = 64


class CertStatus(StrEnum):
    """Role-level and certificate-level statuses (BUILD_SPEC §7)."""

    CERTIFIED = "certified"
    UNCERTIFIABLE_N = "uncertifiable_n"
    """Below the certifiability floor."""

    UNCERTIFIABLE_RATE = "uncertifiable_rate"
    """Feasibility frontier: α unreachable at the observed base rate."""

    UNCERTIFIABLE_DATA = "uncertifiable_data"
    """Enough calls, reachable budget, but the observed errors certified no threshold."""

    EXPIRED = "expired"
    RECERTIFY = "recertify"
    """The shift monitor fired."""


UNCERTIFIABLE_STATUSES: frozenset[CertStatus] = frozenset(
    {CertStatus.UNCERTIFIABLE_N, CertStatus.UNCERTIFIABLE_RATE, CertStatus.UNCERTIFIABLE_DATA}
)
ROLE_STATUSES: frozenset[CertStatus] = UNCERTIFIABLE_STATUSES | {CertStatus.CERTIFIED}
CERTIFICATE_STATUSES: frozenset[CertStatus] = frozenset(
    {CertStatus.CERTIFIED, CertStatus.EXPIRED, CertStatus.RECERTIFY}
)


class CertificateError(ClearanceError):
    """A certificate file or object is not a shape this build understands."""


class CertificateHashError(LatticeError):
    """``content_hash`` does not match the content: the certificate was altered (rule 1)."""

    rule_id: ClassVar[str] = "cert_hash_mismatch"


class ConfigDriftError(LatticeError):
    """The gate's channel or role-assignment configuration differs from the certificate's."""

    rule_id: ClassVar[str] = "config_drift"

    def __init__(self, cert_id: str, fields: Sequence[tuple[str, str, str]]) -> None:
        self.cert_id = cert_id
        self.fields: tuple[tuple[str, str, str], ...] = tuple(fields)
        names = ", ".join(name for name, _, _ in self.fields)
        details = "; ".join(
            f"{name}: certificate {_short(theirs)}, this gate {_short(ours)}"
            for name, theirs, ours in self.fields
        )
        super().__init__(
            f"certificate {cert_id} was calibrated under a different configuration "
            f"({names}). {details}. A certificate is only valid for the channels, combination "
            "rule and role-assignment rules it was calibrated under (Hard Rule 8): run the gate "
            "with that configuration, or recertify under this one with "
            "`clearance recertify --reason ...`"
        )


def _short(value: str) -> str:
    """A hash is shown by its first twelve characters; a field value is shown whole."""
    return f"{value[:12]}…" if len(value) == _HEX64 else value


def channel_config_drift(
    certificate: Mapping[str, object] | None,
    certificate_hash: str,
    gate: Mapping[str, object] | None,
    gate_hash: str,
) -> list[tuple[str, str, str]]:
    """The hashed channel fields that differ, named one by one when both snapshots are known
    (``channels.combine``: ``min`` vs ``mean``), else the two hashes. Empty when they agree."""
    if certificate_hash == gate_hash:
        return []
    if certificate is None or gate is None:
        return [("channel_config_hash", certificate_hash, gate_hash)]
    drift: list[tuple[str, str, str]] = []
    for key in sorted(set(certificate) | set(gate)):
        theirs, ours = certificate.get(key), gate.get(key)
        if theirs != ours:
            drift.append((f"channels.{key}", canonical_json(theirs), canonical_json(ours)))
    return drift or [("channel_config_hash", certificate_hash, gate_hash)]


class UnknownRoleError(LatticeError):
    """A role on the call has no entry in the certificate at all (rule 3, Hard Rule 11)."""

    rule_id: ClassVar[str] = "unknown_role"

    def __init__(self, cert_id: str, roles: Sequence[ArgumentRole]) -> None:
        self.cert_id = cert_id
        self.roles: tuple[ArgumentRole, ...] = tuple(roles)
        names = ", ".join(role.value for role in self.roles)
        super().__init__(
            f"role(s) {names} appear on the call but were absent when certificate {cert_id} was "
            "calibrated. Clearance has no evidence about them and will not guess (Hard Rule 11): "
            "capture and label calls carrying these roles, then recertify"
        )


def new_cert_id() -> str:
    """A fresh ULID for a certificate."""
    return str(ULID())


def _check_unit(label: str, value: float, *, closed: bool = True) -> None:
    ok = (0.0 <= value <= 1.0) if closed else (0.0 < value < 1.0)
    if isinstance(value, bool) or not math.isfinite(value) or not ok:
        bounds = "[0, 1]" if closed else "(0, 1)"
        raise AssumptionViolationError(f"{label} must be in {bounds}, got {value!r}")


def _check_hex(label: str, value: str) -> None:
    if len(value) != _HEX64 or any(c not in "0123456789abcdef" for c in value):
        raise AssumptionViolationError(f"{label} must be a 64-character hex SHA-256, got {value!r}")


@dataclass(frozen=True, slots=True)
class CalibrationRecord:
    """What one Learn-Then-Test run says about one stratum: a role, or the whole action."""

    alpha: float
    """Selective error budget for this stratum."""

    delta_share: float
    """This stratum's share of the global δ."""

    n_cal: int
    n_cleared_at_threshold: int
    errors_at_threshold: int
    threshold: float | None
    """``None`` iff ``status`` is not ``CERTIFIED``."""

    status: CertStatus
    floor_alpha: float
    """Smallest α certifiable with ``n_cal`` calls at ``delta_share`` (the status reason)."""

    n_needed: int
    """Smallest calibration size at which ``alpha`` becomes certifiable at ``delta_share``."""

    base_error_rate: float
    """Observed error rate over the calibration pairs, for the frontier."""

    min_hold_fraction: float
    """(μ − α) / (1 − α): the frontier."""

    risk_definition: RiskDefinition

    @property
    def label(self) -> str:
        return "action"

    def __post_init__(self) -> None:
        label = self.label
        if self.status not in ROLE_STATUSES:
            raise AssumptionViolationError(
                f"{label}: status {self.status.value!r} is a certificate-level status, "
                "not a stratum status"
            )
        _check_unit(f"{label} alpha", self.alpha, closed=False)
        _check_unit(f"{label} delta_share", self.delta_share, closed=False)
        if self.n_cal < 0:
            raise AssumptionViolationError(f"{label}: n_cal must be non-negative")
        if not 0 <= self.n_cleared_at_threshold <= self.n_cal:
            raise AssumptionViolationError(f"{label}: n_cleared_at_threshold must be in [0, n_cal]")
        if not 0 <= self.errors_at_threshold <= self.n_cleared_at_threshold:
            raise AssumptionViolationError(
                f"{label}: errors_at_threshold must be in [0, n_cleared_at_threshold]"
            )
        if (self.threshold is None) != (self.status is not CertStatus.CERTIFIED):
            raise AssumptionViolationError(
                f"{label}: threshold must be present iff status is certified "
                f"(status {self.status.value!r}, threshold {self.threshold!r})"
            )
        if self.threshold is not None:
            _check_unit(f"{label} threshold", self.threshold)
        _check_unit(f"{label} floor_alpha", self.floor_alpha)
        if self.n_needed < 1:
            raise AssumptionViolationError(f"{label}: n_needed must be at least 1")
        _check_unit(f"{label} base_error_rate", self.base_error_rate)
        _check_unit(f"{label} min_hold_fraction", self.min_hold_fraction)
        # Numbers are stored as floats so that an integer spelling (0 for 0.0) can never make the
        # sealed hash differ from the hash of the same certificate read back from JSON.
        for name in ("alpha", "delta_share", "floor_alpha", "base_error_rate", "min_hold_fraction"):
            object.__setattr__(self, name, float(getattr(self, name)))
        if self.threshold is not None:
            object.__setattr__(self, "threshold", float(self.threshold))

    @property
    def certified(self) -> bool:
        return self.status is CertStatus.CERTIFIED

    @property
    def more_needed(self) -> int:
        """Calibration pairs still missing before the floor is met; 0 once it is."""
        return max(0, self.n_needed - self.n_cal)

    @property
    def clear_rate(self) -> float:
        """Fraction of calibration calls at or above the threshold; 0 when uncertified."""
        return self.n_cleared_at_threshold / self.n_cal if self.n_cal else 0.0

    def _numbers_json(self) -> dict[str, object]:
        return {
            "alpha": self.alpha,
            "delta_share": self.delta_share,
            "n_cal": self.n_cal,
            "n_cleared_at_threshold": self.n_cleared_at_threshold,
            "errors_at_threshold": self.errors_at_threshold,
            "threshold": self.threshold,
            "status": self.status.value,
            "floor_alpha": self.floor_alpha,
            "n_needed": self.n_needed,
            "base_error_rate": self.base_error_rate,
            "min_hold_fraction": self.min_hold_fraction,
            "risk_definition": self.risk_definition.value,
        }

    def to_json(self) -> dict[str, object]:
        return self._numbers_json()

    @staticmethod
    def _numbers_from(reader: StrictReader, where: str) -> dict[str, object]:
        status = _enum(CertStatus, reader.string("status"), f"{where}.status")
        risk = _enum(RiskDefinition, reader.string("risk_definition"), f"{where}.risk_definition")
        return {
            "alpha": _number(reader, "alpha"),
            "delta_share": _number(reader, "delta_share"),
            "n_cal": reader.integer("n_cal"),
            "n_cleared_at_threshold": reader.integer("n_cleared_at_threshold"),
            "errors_at_threshold": reader.integer("errors_at_threshold"),
            "threshold": reader.optional_number("threshold"),
            "status": status,
            "floor_alpha": _number(reader, "floor_alpha"),
            "n_needed": reader.integer("n_needed"),
            "base_error_rate": _number(reader, "base_error_rate"),
            "min_hold_fraction": _number(reader, "min_hold_fraction"),
            "risk_definition": risk,
        }


@dataclass(frozen=True, slots=True)
class ActionCertificate(CalibrationRecord):
    """The optional action-level stratum: score = min over the action's arguments, error = any
    argument wrong. Calibrated separately, it bounds P(any wrong | action cleared) directly and
    so does not depend on how the roles' errors co-occur (see ``gate/compose.py``)."""

    @classmethod
    def from_json(cls, obj: object, where: str) -> ActionCertificate:
        reader = StrictReader(obj, where)
        numbers = cls._numbers_from(reader, where)
        reader.done()
        return cls(**numbers)  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True)
class RoleCertificate(CalibrationRecord):
    """One role's calibration outcome, with everything a refusal has to say about it."""

    role: ArgumentRole

    @property
    def label(self) -> str:
        return f"role {self.role.value!r}"

    def to_json(self) -> dict[str, object]:
        return {"role": self.role.value, **self._numbers_json()}

    @classmethod
    def from_json(cls, obj: object, where: str) -> RoleCertificate:
        reader = StrictReader(obj, where)
        role = _enum(ArgumentRole, reader.string("role"), f"{where}.role")
        numbers = cls._numbers_from(reader, where)
        reader.done()
        return cls(role=role, **numbers)  # type: ignore[arg-type]


def _number(reader: StrictReader, key: str) -> float:
    value = reader.optional_number(key)
    if value is None:
        raise ValueError(f"{key} must be a number, got null")
    return value


def _enum[E: StrEnum](kind: type[E], raw: str, where: str) -> E:
    try:
        return kind(raw)
    except ValueError:
        valid = ", ".join(member.value for member in kind)
        raise ValueError(f"{where} {raw!r} is not one of {valid}") from None


@dataclass(frozen=True, slots=True)
class Certificate:
    """The whole certificate. ``content_hash`` covers every other field (Hard Rule 8)."""

    cert_id: str
    version: int
    status: CertStatus
    status_reason: str | None
    delta: float
    delta_allocation: DeltaAllocation
    starts: int
    """Fixed-sequence walk origins used by Learn-Then-Test; the floor depends on it."""

    pvalue_kind: PValueKind
    roles: Mapping[ArgumentRole, RoleCertificate]
    channel_config_hash: str
    """The channels and combination rule. A change invalidates the certificate."""

    role_assignment_hash: str
    """The role-assignment rules. A change invalidates the certificate."""

    calibration_window: tuple[str, str]
    """First and last calibration call, as ISO-8601 strings."""

    horizon_calls: int
    """Expires after this many gated calls, or on shift."""

    action_level_bound: float
    """Σ α_r over the certified roles: the union bound when all of them appear on an action."""

    content_hash: str
    action: ActionCertificate | None = None
    """The optional separately calibrated action-level certificate (BUILD_SPEC §7)."""

    channel_config: Mapping[str, object] | None = None
    """The channel configuration ``channel_config_hash`` is the hash of, so a drift can be named
    field by field. Certificates written before Phase 3.6 do not carry it."""

    def __post_init__(self) -> None:
        if not self.cert_id:
            raise AssumptionViolationError("cert_id must be non-empty")
        if self.version < 1:
            raise AssumptionViolationError(f"version must be at least 1, got {self.version!r}")
        if self.status not in CERTIFICATE_STATUSES:
            raise AssumptionViolationError(
                f"status {self.status.value!r} is a role status, not a certificate status"
            )
        if self.status is not CertStatus.CERTIFIED and not self.status_reason:
            raise AssumptionViolationError(
                f"a certificate marked {self.status.value} must carry a status_reason"
            )
        _check_unit("delta", self.delta, closed=False)
        if self.starts < 1:
            raise AssumptionViolationError(f"starts must be at least 1, got {self.starts!r}")
        if not self.roles:
            raise AssumptionViolationError("a certificate must cover at least one role")
        for role, cert in self.roles.items():
            if cert.role is not role:
                raise AssumptionViolationError(
                    f"roles[{role.value!r}] holds a certificate for {cert.role.value!r}"
                )
        allocated = sum(cert.delta_share for cert in self.roles.values())
        if self.action is not None:
            allocated += self.action.delta_share
        if allocated > self.delta * (1.0 + 1e-9):
            raise AssumptionViolationError(
                f"the δ shares sum to {allocated:.6g}, more than δ = {self.delta:.6g}; "
                "the union bound would not hold"
            )
        _check_hex("channel_config_hash", self.channel_config_hash)
        _check_hex("role_assignment_hash", self.role_assignment_hash)
        if len(self.calibration_window) != 2 or not all(self.calibration_window):
            raise AssumptionViolationError(
                "calibration_window must be two non-empty ISO-8601 strings (first, last)"
            )
        if self.horizon_calls < 1:
            raise AssumptionViolationError(
                f"horizon_calls must be at least 1, got {self.horizon_calls!r}"
            )
        _check_unit("action_level_bound", self.action_level_bound)
        object.__setattr__(self, "delta", float(self.delta))
        object.__setattr__(self, "action_level_bound", float(self.action_level_bound))
        frozen = MappingProxyType(dict(sorted(self.roles.items(), key=lambda kv: kv[0].value)))
        object.__setattr__(self, "roles", frozen)
        object.__setattr__(self, "calibration_window", tuple(self.calibration_window))

    # -- roles ---------------------------------------------------------------------

    @property
    def roles_present(self) -> tuple[ArgumentRole, ...]:
        return tuple(self.roles)

    @property
    def certified_roles(self) -> tuple[ArgumentRole, ...]:
        return tuple(role for role, cert in self.roles.items() if cert.certified)

    @property
    def uncertified_roles(self) -> tuple[ArgumentRole, ...]:
        return tuple(role for role, cert in self.roles.items() if not cert.certified)

    @property
    def in_force(self) -> bool:
        """``True`` unless the certificate is EXPIRED or RECERTIFY."""
        return self.status is CertStatus.CERTIFIED

    def __contains__(self, role: object) -> bool:
        return role in self.roles

    def role_certificate(self, role: ArgumentRole) -> RoleCertificate:
        """The role's entry, or ``UnknownRoleError`` if it was absent at calibration."""
        try:
            return self.roles[role]
        except KeyError:
            raise UnknownRoleError(self.cert_id, (role,)) from None

    def missing_roles(self, roles: Sequence[ArgumentRole]) -> tuple[ArgumentRole, ...]:
        """Those of ``roles`` that have no entry, in stakes-neutral (name) order."""
        return tuple(sorted((r for r in set(roles) if r not in self.roles), key=lambda r: r.value))

    # -- integrity -------------------------------------------------------------------

    def content(self) -> dict[str, object]:
        """Everything that is hashed: the JSON form without ``content_hash``."""
        return {
            "format_version": CERTIFICATE_FORMAT_VERSION,
            "cert_id": self.cert_id,
            "version": self.version,
            "status": self.status.value,
            "status_reason": self.status_reason,
            "delta": self.delta,
            "delta_allocation": self.delta_allocation.value,
            "starts": self.starts,
            "pvalue_kind": self.pvalue_kind,
            "roles": {role.value: cert.to_json() for role, cert in self.roles.items()},
            "channel_config_hash": self.channel_config_hash,
            "role_assignment_hash": self.role_assignment_hash,
            "calibration_window": list(self.calibration_window),
            "horizon_calls": self.horizon_calls,
            "action_level_bound": self.action_level_bound,
            "action": self.action.to_json() if self.action is not None else None,
            **({"channel_config": self.channel_config} if self.channel_config is not None else {}),
        }

    def expected_hash(self) -> str:
        return hash_json(self.content())

    def verify_hash(self) -> bool:
        return self.content_hash == self.expected_hash()

    def check_hash(self) -> None:
        """Raise ``CertificateHashError`` unless ``content_hash`` matches the content."""
        if not self.verify_hash():
            raise CertificateHashError(
                f"certificate {self.cert_id} v{self.version}: content_hash "
                f"{self.content_hash[:12]}… does not match its content "
                f"({self.expected_hash()[:12]}…). The certificate was altered after it was "
                "written, or built without seal(); Clearance will not decide under it (Hard Rule 8)"
            )

    def seal(self) -> Certificate:
        """A copy whose ``content_hash`` matches its content."""
        return replace(self, content_hash=self.expected_hash())

    def check_config(self, config: ClearanceConfig) -> None:
        """Raise ``ConfigDriftError`` naming every hashed config field that differs (rule 2)."""
        drift = channel_config_drift(
            self.channel_config,
            self.channel_config_hash,
            config.channel_config_snapshot(),
            config.channel_config_hash(),
        )
        ours_roles = config.role_assignment_hash()
        if ours_roles != self.role_assignment_hash:
            drift.append(("role_assignment_hash", self.role_assignment_hash, ours_roles))
        if drift:
            raise ConfigDriftError(self.cert_id, drift)

    # -- lifecycle -------------------------------------------------------------------

    def with_status(self, status: CertStatus, reason: str) -> Certificate:
        """Mark the certificate EXPIRED or RECERTIFY, with a reason, and reseal it.

        Never back to CERTIFIED: that is recalibration, which writes a new version
        (Hard Rule 8).
        """
        if status not in CERTIFICATE_STATUSES or status is CertStatus.CERTIFIED:
            raise AssumptionViolationError(
                f"a certificate can be marked expired or recertify, not {status.value!r}; "
                "a new certificate comes from `clearance recertify`"
            )
        if not reason.strip():
            raise AssumptionViolationError("a status change needs a reason")
        return replace(self, status=status, status_reason=reason.strip()).seal()

    # -- serialization ----------------------------------------------------------------

    def to_json(self) -> dict[str, object]:
        return {**self.content(), "content_hash": self.content_hash}

    def dumps(self) -> str:
        """Pretty JSON with sorted keys. The hash is over the canonical form, not this text."""
        return json.dumps(self.to_json(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.dumps(), encoding="utf-8")
        return path

    def default_path(self, certs_dir: Path = DEFAULT_CERTS_DIR) -> Path:
        return Path(certs_dir) / f"{self.cert_id}.v{self.version}.json"

    @classmethod
    def from_json(cls, obj: object, where: str = "certificate") -> Certificate:
        """Strict inverse of ``to_json``. The hash is checked first, then every field."""
        if not isinstance(obj, Mapping):
            raise CertificateError(f"{where} must be a JSON object, got {type(obj).__name__}")
        stored = obj.get("content_hash")
        if not isinstance(stored, str):
            raise CertificateError(f"{where}.content_hash is missing or not a string")
        content = {k: v for k, v in obj.items() if k != "content_hash"}
        recomputed = hash_json(content)
        if recomputed != stored:
            raise CertificateHashError(
                f"{where}: content_hash {stored[:12]}… does not match the content "
                f"({recomputed[:12]}…). The certificate was altered after it was written; "
                "Clearance will not decide under it (Hard Rule 8)"
            )
        try:
            return cls._parse(content, stored, where)
        except (ValueError, AssumptionViolationError) as exc:
            raise CertificateError(f"{where}: {exc}") from exc

    @classmethod
    def _parse(cls, content: Mapping[str, object], stored: str, where: str) -> Certificate:
        reader = StrictReader(content, where)
        fmt = reader.integer("format_version")
        if fmt != CERTIFICATE_FORMAT_VERSION:
            raise ValueError(
                f"format_version is {fmt}; this build reads version {CERTIFICATE_FORMAT_VERSION}"
            )
        status = _enum(CertStatus, reader.string("status"), f"{where}.status")
        allocation = _enum(
            DeltaAllocation, reader.string("delta_allocation"), f"{where}.delta_allocation"
        )
        pvalue_raw = reader.string("pvalue_kind")
        if pvalue_raw not in ("exact", "hoeffding_bentkus"):
            raise ValueError(f"pvalue_kind {pvalue_raw!r} is not exact or hoeffding_bentkus")
        pvalue_kind: PValueKind = "exact" if pvalue_raw == "exact" else "hoeffding_bentkus"
        roles: dict[ArgumentRole, RoleCertificate] = {}
        for key, raw in reader.mapping("roles").items():
            role = _enum(ArgumentRole, key, f"{where}.roles key")
            roles[role] = RoleCertificate.from_json(raw, f"{where}.roles[{key!r}]")
        window_raw = reader.array("calibration_window")
        if len(window_raw) != 2 or not all(isinstance(w, str) for w in window_raw):
            raise ValueError("calibration_window must be two strings")
        window = (str(window_raw[0]), str(window_raw[1]))
        action_raw = reader.raw("action")
        action = (
            ActionCertificate.from_json(action_raw, f"{where}.action")
            if action_raw is not None
            else None
        )
        snapshot_raw = reader.raw("channel_config") if "channel_config" in content else None
        if snapshot_raw is not None and not isinstance(snapshot_raw, Mapping):
            raise ValueError("channel_config must be an object")
        snapshot: Mapping[str, object] | None = (
            {str(k): v for k, v in snapshot_raw.items()} if snapshot_raw is not None else None
        )
        if snapshot is not None and hash_json(snapshot) != reader.string("channel_config_hash"):
            raise ValueError(
                "channel_config does not hash to channel_config_hash; the certificate is "
                "inconsistent with itself"
            )
        cert = cls(
            cert_id=reader.string("cert_id"),
            version=reader.integer("version"),
            status=status,
            status_reason=reader.optional_string("status_reason"),
            delta=_number(reader, "delta"),
            delta_allocation=allocation,
            starts=reader.integer("starts"),
            pvalue_kind=pvalue_kind,
            roles=roles,
            channel_config_hash=reader.string("channel_config_hash"),
            role_assignment_hash=reader.string("role_assignment_hash"),
            calibration_window=window,
            horizon_calls=reader.integer("horizon_calls"),
            action_level_bound=_number(reader, "action_level_bound"),
            content_hash=stored,
            action=action,
            channel_config=snapshot,
        )
        reader.done()
        return cert

    @classmethod
    def loads(cls, text: str, where: str = "certificate") -> Certificate:
        try:
            obj: object = json.loads(text)
        except json.JSONDecodeError as exc:
            raise CertificateError(f"{where} is not valid JSON: {exc}") from exc
        return cls.from_json(obj, where)

    @classmethod
    def load(cls, path: Path) -> Certificate:
        path = Path(path)
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            raise CertificateError(
                f"no certificate at {path}; `clearance certify` writes one to "
                "<certs-dir>/<id>.v1.json (default .clearance/certs) and prints the path"
            ) from None
        return cls.loads(text, where=str(path))


# -----------------------------------------------------------------------------------
# Building from Learn-Then-Test output
# -----------------------------------------------------------------------------------


def observed_base_rate(result: LTTResult) -> float:
    """μ_r from the LTT path: errors over everything at the grid point that clears every call."""
    if result.n == 0:
        raise AssumptionViolationError("no calibration pairs: the base error rate is undefined")
    everything = [point for point in result.path if point.cleared == result.n]
    if not everything:
        raise AssumptionViolationError(
            "the threshold grid never clears every calibration call, so the base error rate "
            "cannot be read off the Learn-Then-Test path; the committed grid ends at 0.00"
        )
    return everything[-1].errors / result.n


def role_status(
    *, certified: bool, below_floor: bool, automation_ceiling: float, min_useful_automation: float
) -> CertStatus:
    """The role-level status, in the order the Hard Rules give it.

    The frontier comes first because no amount of data changes it; then a certified threshold;
    then the floor; what remains is a budget the observed errors did not support at this n.
    """
    if automation_ceiling < min_useful_automation:
        return CertStatus.UNCERTIFIABLE_RATE
    if certified:
        return CertStatus.CERTIFIED
    if below_floor:
        return CertStatus.UNCERTIFIABLE_N
    return CertStatus.UNCERTIFIABLE_DATA


def _record_numbers(
    ltt: LTTResult,
    *,
    alpha: float,
    delta_share: float,
    starts: int,
    min_useful_automation: float,
) -> dict[str, object]:
    """The ``CalibrationRecord`` fields one Learn-Then-Test result supports."""
    mu = observed_base_rate(ltt)
    floor = describe_floor(ltt.n, alpha, delta_share, starts)
    status = role_status(
        certified=ltt.certified,
        below_floor=not floor.certifiable,
        automation_ceiling=max_automation_rate(mu, alpha),
        min_useful_automation=min_useful_automation,
    )
    certified = status is CertStatus.CERTIFIED
    return {
        "alpha": alpha,
        "delta_share": delta_share,
        "n_cal": ltt.n,
        "n_cleared_at_threshold": ltt.cleared_at_threshold if certified else 0,
        "errors_at_threshold": ltt.errors_at_threshold if certified else 0,
        "threshold": ltt.threshold if certified else None,
        "status": status,
        "floor_alpha": floor.floor_alpha,
        "n_needed": floor.n_needed,
        "base_error_rate": mu,
        "min_hold_fraction": min_hold_fraction(mu, alpha),
        "risk_definition": ltt.risk,
    }


def build_certificate(
    result: MondrianResult,
    config: ClearanceConfig,
    *,
    calibration_window: tuple[str, str],
    cert_id: str | None = None,
    version: int = 1,
) -> Certificate:
    """Turn a Mondrian calibration into a sealed certificate under ``config``.

    The calibration must have been run with this config's δ, risk, allocation and budgets, and
    with an action-level stratum iff the config asks for one; anything else raises, because the
    certificate would attest to numbers the config did not ask for.
    """
    if result.delta != config.delta:
        raise AssumptionViolationError(
            f"calibration used δ = {result.delta!r} but the config says {config.delta!r}"
        )
    if result.risk is not config.risk:
        raise AssumptionViolationError(
            f"calibration used {result.risk.value} risk but the config says {config.risk.value}"
        )
    if result.allocation is not config.delta_allocation:
        raise AssumptionViolationError(
            f"calibration allocated δ by {result.allocation.value} but the config says "
            f"{config.delta_allocation.value}"
        )
    if (result.action is None) != (config.action_level is None):
        raise AssumptionViolationError(
            "the calibration has an action-level stratum but the config has no action_level "
            "section, or the other way round"
        )
    budgets = config.roles.as_mapping()
    roles: dict[ArgumentRole, RoleCertificate] = {}
    pvalue_kinds: set[PValueKind] = set()
    for role, cert in result.roles.items():
        budget_alpha = budgets[role].alpha
        if cert.alpha != budget_alpha:
            raise AssumptionViolationError(
                f"role {role.value!r} was calibrated at α = {cert.alpha!r} but the config "
                f"says {budget_alpha!r}"
            )
        pvalue_kinds.add(cert.result.pvalue_kind)
        numbers = _record_numbers(
            cert.result,
            alpha=cert.alpha,
            delta_share=cert.delta,
            starts=result.starts,
            min_useful_automation=config.min_useful_automation,
        )
        roles[role] = RoleCertificate(role=role, **numbers)  # type: ignore[arg-type]
    action: ActionCertificate | None = None
    if result.action is not None and config.action_level is not None:
        if result.action.alpha != config.action_level.alpha:
            raise AssumptionViolationError(
                f"the action level was calibrated at α = {result.action.alpha!r} but the config "
                f"says {config.action_level.alpha!r}"
            )
        pvalue_kinds.add(result.action.result.pvalue_kind)
        numbers = _record_numbers(
            result.action.result,
            alpha=result.action.alpha,
            delta_share=result.action.delta,
            starts=result.starts,
            min_useful_automation=config.min_useful_automation,
        )
        action = ActionCertificate(**numbers)  # type: ignore[arg-type]
    if len(pvalue_kinds) != 1:
        raise AssumptionViolationError(
            f"strata were calibrated with different p-value kinds: {sorted(pvalue_kinds)}"
        )
    bound = min(1.0, sum((rc.alpha for rc in roles.values() if rc.certified), 0.0))
    unsealed = Certificate(
        cert_id=cert_id if cert_id is not None else new_cert_id(),
        version=version,
        status=CertStatus.CERTIFIED,
        status_reason=None,
        delta=result.delta,
        delta_allocation=result.allocation,
        starts=result.starts,
        pvalue_kind=pvalue_kinds.pop(),
        roles=roles,
        channel_config_hash=config.channel_config_hash(),
        role_assignment_hash=config.role_assignment_hash(),
        calibration_window=calibration_window,
        horizon_calls=config.certificate.horizon_calls,
        action_level_bound=bound,
        content_hash="",
        action=action,
        channel_config=config.channel_config_snapshot(),
    )
    return unsealed.seal()

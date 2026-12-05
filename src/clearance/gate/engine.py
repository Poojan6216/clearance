"""``decide()``: the pure decision function (BUILD_SPEC §7, Phase 2.3).

No I/O, no clock, no randomness, no network, no LLM. Same (call, certificate, config) yields the
same ``Decision``, forever (Hard Rule 7). ``decide`` assembles ``Evidence`` from its three inputs
and hands it to the lattice; everything the verdict rests on is in the returned evidence.

Hard Rule 2: a role on the call with any uncertifiable status makes the verdict UNCERTIFIABLE.
Hard Rule 4: CLEAR iff every role on the call is CERTIFIED with score at or above its threshold.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from clearance.config import ClearanceConfig
from clearance.errors import AssumptionViolationError
from clearance.gate import lattice
from clearance.gate.compose import action_bound, action_score
from clearance.model.calls import ArgumentRole, ScoredArgument, ScoredCall
from clearance.model.certificate import Certificate, CertStatus, channel_config_drift
from clearance.model.verdict import (
    ConfigDrift,
    Decision,
    Evidence,
    RoleEvidence,
    WeakestChannel,
)


@dataclass(frozen=True, slots=True)
class GateConfig:
    """What ``decide()`` reads from the configuration: the two hashes a certificate is bound to."""

    channel_config_hash: str
    role_assignment_hash: str
    channel_config: Mapping[str, object] | None = None
    """The snapshot behind ``channel_config_hash``, so a drift can be named field by field."""

    @classmethod
    def from_config(cls, config: ClearanceConfig) -> GateConfig:
        return cls(
            channel_config_hash=config.channel_config_hash(),
            role_assignment_hash=config.role_assignment_hash(),
            channel_config=config.channel_config_snapshot(),
        )

    @classmethod
    def of(cls, config: GateConfig | ClearanceConfig) -> GateConfig:
        return config if isinstance(config, GateConfig) else cls.from_config(config)


def _weakest(arguments: list[ScoredArgument]) -> WeakestChannel | None:
    best: WeakestChannel | None = None
    for argument in sorted(arguments, key=lambda a: a.name):
        for channel, value in argument.channel_scores.items():
            if best is None or value < best.score:
                best = WeakestChannel(argument.name, channel, value)
    return best


def assemble(
    call: ScoredCall, certificate: Certificate, config: GateConfig | ClearanceConfig
) -> Evidence:
    """Lay out everything the lattice will read. Pure."""
    gate = GateConfig.of(config)
    by_role: dict[ArgumentRole, list[ScoredArgument]] = {}
    for argument in call.arguments:
        if argument.score is None:
            raise AssumptionViolationError(
                f"argument {argument.name!r} on call {call.call_id} has no combined score; "
                "score the call before gating it (Hard Rule 11)"
            )
        by_role.setdefault(argument.role, []).append(argument)

    per_role: dict[ArgumentRole, RoleEvidence] = {}
    for role in sorted(set(by_role) | set(certificate.roles), key=lambda r: r.value):
        arguments = by_role.get(role, [])
        scores = [a.score for a in arguments if a.score is not None]
        per_role[role] = RoleEvidence(
            role=role,
            arguments=tuple(a.name for a in arguments),
            score=min(scores) if scores else None,
            weakest=_weakest(arguments),
            certificate=certificate.roles.get(role),
        )

    drift: list[ConfigDrift] = [
        ConfigDrift(field, theirs, ours)
        for field, theirs, ours in channel_config_drift(
            certificate.channel_config,
            certificate.channel_config_hash,
            gate.channel_config,
            gate.channel_config_hash,
        )
    ]
    if gate.role_assignment_hash != certificate.role_assignment_hash:
        drift.append(
            ConfigDrift(
                "role_assignment_hash", certificate.role_assignment_hash, gate.role_assignment_hash
            )
        )

    roles_on_call = tuple(by_role)
    bound = (
        action_bound(certificate, roles_on_call, action_score(call))
        if roles_on_call and all(r in certificate for r in roles_on_call)
        else None
    )
    return Evidence(
        per_role=per_role,
        action_level_bound=bound.bound if bound is not None else None,
        action_level_source=bound.source if bound is not None else None,
        union_bound=bound.union if bound is not None else None,
        certificate_id=certificate.cert_id,
        certificate_version=certificate.version,
        certificate_hash=certificate.content_hash,
        certificate_status=certificate.status,
        certificate_status_reason=certificate.status_reason,
        certificate_hash_verified=certificate.verify_hash(),
        config_drift=tuple(drift),
        shift_flag=certificate.status is CertStatus.RECERTIFY,
    )


def decide(
    call: ScoredCall, certificate: Certificate, config: GateConfig | ClearanceConfig
) -> Decision:
    """Pure function. No I/O, no clock, no randomness, no network, no LLM.

    Hard Rule 7: same (call, certificate, config) MUST yield the same Decision, forever.
    Hard Rule 2: if any role present on the call has an uncertifiable status, the verdict is
    UNCERTIFIABLE. Never CLEAR.
    Hard Rule 4: CLEAR iff every role present on the call is CERTIFIED and its score is at or
    above its threshold.
    """
    return lattice.apply(assemble(call, certificate, config))

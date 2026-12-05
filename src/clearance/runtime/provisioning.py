"""``clearance provision``: how many labelled runs each role needs before a certificate is possible.

The Phase 1.5 calculator, per role, fed from the ledger. For every role the answer has the same
three parts, always all reported: the floor (the only unconditional number), the frontier (what
the observed base error rate caps automation at) and the expected sample size under a stated
resampling source. The source is the ledger's own labelled, scored pairs when the role has any;
otherwise an assumed base rate and AUROC when the caller gives them; otherwise the floor alone.

Nothing here decides anything or writes anything.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from clearance.config import ClearanceConfig, DeltaAllocation
from clearance.errors import ClearanceError
from clearance.ledger.log import Ledger
from clearance.model.calls import ArgumentRole
from clearance.runtime.certify import latest_labels
from clearance.runtime.label import index_calls
from clearance.stats.ltt import DEFAULT_STARTS
from clearance.stats.mondrian import allocate_delta
from clearance.stats.provision import AssumedSource, EmpiricalSource, Provision, Source, provision
from clearance.stats.synthetic import BinormalModel


class ProvisionError(ClearanceError):
    """The provisioning request cannot be answered as asked."""


class ShareBasis(StrEnum):
    GIVEN = "given"
    """``--delta`` named the role's own δ share."""

    ALLOCATED = "allocated"
    """The configured δ split by its allocation over the roles with data plus this one."""


@dataclass(frozen=True, slots=True)
class ObservedPairs:
    """What the ledger holds for one role: scores and labels of its labelled, scored arguments."""

    scores: tuple[float, ...]
    wrong: tuple[int, ...]

    @property
    def n(self) -> int:
        return len(self.scores)

    @property
    def n_wrong(self) -> int:
        return sum(self.wrong)

    def source(self) -> EmpiricalSource:
        return EmpiricalSource(
            np.asarray(self.scores, dtype=np.float64), np.asarray(self.wrong, dtype=np.int64)
        )


@dataclass(frozen=True, slots=True)
class Ignored:
    """Labelled arguments the join had to leave out, and why. Counted, never hidden."""

    unscored: int
    drifted: int
    missing_call: int

    @property
    def total(self) -> int:
        return self.unscored + self.drifted + self.missing_call

    def describe(self) -> str | None:
        if not self.total:
            return None
        parts = []
        if self.unscored:
            parts.append(f"{self.unscored} on calls captured without scores")
        if self.drifted:
            parts.append(f"{self.drifted} scored under another channel configuration")
        if self.missing_call:
            parts.append(f"{self.missing_call} on calls not in the ledger")
        return (
            f"{self.total} labelled argument(s) left out of the observed pairs: {'; '.join(parts)}"
        )


def observed_pairs(
    ledger: Ledger, config: ClearanceConfig
) -> tuple[dict[ArgumentRole, ObservedPairs], Ignored]:
    """The lenient join: every usable (score, wrong) pair per role, the unusable ones counted."""
    calls = index_calls(ledger)
    labels = latest_labels(ledger)
    expected = config.channel_config_hash()
    scores: dict[ArgumentRole, list[float]] = {}
    wrong: dict[ArgumentRole, list[int]] = {}
    unscored = drifted = missing = 0
    for (call_id, argument), correct in labels.items():
        indexed = calls.get(call_id)
        if indexed is None:
            missing += 1
            continue
        if not indexed.scored:
            unscored += 1
            continue
        if indexed.channel_config_hash != expected:
            drifted += 1
            continue
        try:
            arg = indexed.call.argument(argument)
        except KeyError:
            missing += 1
            continue
        if arg.score is None:  # pragma: no cover - `scored` rules it out
            unscored += 1
            continue
        scores.setdefault(arg.role, []).append(arg.score)
        wrong.setdefault(arg.role, []).append(0 if correct else 1)
    pairs = {
        role: ObservedPairs(tuple(scores[role]), tuple(wrong[role]))
        for role in ArgumentRole
        if role in scores
    }
    return pairs, Ignored(unscored, drifted, missing)


@dataclass(frozen=True, slots=True)
class RoleProvision:
    role: ArgumentRole
    alpha: float
    delta_share: float
    share_basis: ShareBasis
    share_roles: int
    """How many strata the configured δ was split over (``allocated`` basis only)."""
    n: int
    n_wrong: int
    source_note: str
    provision: Provision

    def lines(self) -> list[str]:
        if self.share_basis is ShareBasis.GIVEN:
            share = f"δ share {self.delta_share:g} (given)"
        else:
            share = f"δ share {self.delta_share:.4g} (δ split over {self.share_roles} role(s))"
        head = (
            f"{self.role.value}: α {self.alpha:g}, {share}, {self.n} labelled "
            f"({self.n_wrong} wrong); {self.source_note}"
        )
        return [head, *(f"    {line}" for line in self.provision.summary_lines())]

    def to_json(self) -> dict[str, object]:
        return {
            "role": self.role.value,
            "alpha": self.alpha,
            "delta_share": self.delta_share,
            "share_basis": self.share_basis.value,
            "n": self.n,
            "n_wrong": self.n_wrong,
            "source": self.source_note,
            "provision": self.provision.to_json(),
        }


def _share(
    role: ArgumentRole,
    config: ClearanceConfig,
    with_data: Sequence[ArgumentRole],
    delta: float | None,
) -> tuple[float, ShareBasis, int]:
    if delta is not None:
        return delta, ShareBasis.GIVEN, 1
    budgets = config.roles.as_mapping()
    strata = list(with_data) if with_data else list(ArgumentRole)
    if role not in strata:
        strata.append(role)
    weights = (
        {r: budgets[r].weight for r in strata}
        if config.delta_allocation is DeltaAllocation.WEIGHTED
        else None
    )
    shares = allocate_delta(
        config.delta, strata, allocation=config.delta_allocation, weights=weights
    )
    return shares[role], ShareBasis.ALLOCATED, len(strata)


def provision_roles(
    config: ClearanceConfig,
    *,
    ledger: Ledger | None = None,
    roles: Sequence[ArgumentRole] | None = None,
    alpha: float | None = None,
    delta: float | None = None,
    base_rate: float | None = None,
    auroc: float | None = None,
) -> tuple[list[RoleProvision], Ignored]:
    """The Phase 1.5 answer for each requested role (all six by default)."""
    if (base_rate is None) != (auroc is None):
        raise ProvisionError(
            "an assumed scorer needs both --base-rate and --auroc; give both or neither"
        )
    if alpha is not None and not 0.0 < alpha < 1.0:
        raise ProvisionError(f"--alpha must be strictly between 0 and 1, got {alpha!r}")
    if delta is not None and not 0.0 < delta < 1.0:
        raise ProvisionError(f"--delta must be strictly between 0 and 1, got {delta!r}")
    pairs: dict[ArgumentRole, ObservedPairs] = {}
    ignored = Ignored(0, 0, 0)
    if ledger is not None:
        pairs, ignored = observed_pairs(ledger, config)
    wanted = list(roles) if roles else list(ArgumentRole)
    budgets = config.roles.as_mapping()
    out: list[RoleProvision] = []
    for role in wanted:
        role_alpha = alpha if alpha is not None else budgets[role].alpha
        share, basis, strata = _share(role, config, list(pairs), delta)
        observed = pairs.get(role)
        source: Source | None
        if observed is not None:
            source = observed.source()
            observed_rate: float | None = observed.n_wrong / observed.n
            note = f"expected from the {observed.n} observed pairs, resampled"
        elif base_rate is not None and auroc is not None:
            source = AssumedSource(BinormalModel(base_rate=base_rate, auroc=auroc))
            observed_rate = base_rate
            note = (
                f"no observed pairs; expected from an assumed base rate {base_rate:g} "
                f"and AUROC {auroc:g}"
            )
        else:
            source = None
            observed_rate = None
            note = "no observed pairs and no assumed scorer: floor only"
        result = provision(
            role_alpha,
            share,
            starts=DEFAULT_STARTS,
            n_now=observed.n if observed is not None else 0,
            base_rate=observed_rate,
            source=source,
            min_useful_automation=config.min_useful_automation,
        )
        out.append(
            RoleProvision(
                role=role,
                alpha=role_alpha,
                delta_share=share,
                share_basis=basis,
                share_roles=strata,
                n=observed.n if observed is not None else 0,
                n_wrong=observed.n_wrong if observed is not None else 0,
                source_note=note,
                provision=result,
            )
        )
    return out, ignored


def render_provision(items: Sequence[RoleProvision], ignored: Ignored) -> str:
    lines: list[str] = []
    for item in items:
        lines.extend(item.lines())
        lines.append("")
    note = ignored.describe()
    if note is not None:
        lines.append(note)
    return "\n".join(lines).rstrip("\n")


def provision_json(items: Sequence[RoleProvision], ignored: Ignored) -> str:
    payload = {
        "roles": [item.to_json() for item in items],
        "ignored": {
            "unscored": ignored.unscored,
            "drifted": ignored.drifted,
            "missing_call": ignored.missing_call,
        },
    }
    return json.dumps(payload, indent=2, sort_keys=True)

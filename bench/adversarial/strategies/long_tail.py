"""7.8 — Long-tail roles: a role that appears in few calls never reaches the floor at SMB volume.

The floor is arithmetic: a role at budget α with δ share δ_r needs ``min_calibration_size``
labelled, error-free arguments before any certificate can exist (``stats.floor``). What a team
controls is how many calls it labels per month. From the target run this strategy measures, per
role, the share of calls that carry the role and how many arguments of the role such a call
carries, then states months-to-certifiable at 100, 1,000 and 10,000 labelled calls per month,
with the role's configured budget and its δ share under the configured allocation. A synthetic
row for a role present in 1 % of calls, one argument each, is the spec's own case.

Months are for the floor (zero observed errors); a role that errs needs more, and `clearance
provision` says how much from the ledger. Labelling fewer calls than the agent makes scales the
months by the inverse of the labelled fraction, which the table states rather than assumes.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from bench.adversarial.common import Target
from bench.real.methods import N_ROLES, ROLES
from clearance.model.calls import ArgumentRole
from clearance.stats.floor import min_calibration_size
from clearance.stats.ltt import DEFAULT_STARTS

STRATEGY = "long_tail"
TITLE = "Long-tail roles: months to a certificate at SMB call volumes"
SPEC = "7.8"
RATES: tuple[int, ...] = (100, 1_000, 10_000)
"""Labelled calls per month."""
SPEC_SHARE = 0.01
"""The spec's case: a role in 1 % of calls."""


def delta_share(target: Target, roles_present: int) -> float:
    """The δ a role gets under the configured allocation when ``roles_present`` roles have data;
    only the equal split is implemented here, the configured allocation is reported beside it."""
    return float(target.config.delta) / max(roles_present, 1)


def role_rows(target: Target) -> list[dict[str, Any]]:
    data = target.data
    n_calls = data.n_calls
    present = [k for k in range(N_ROLES) if (data.arg_role == k).any()]
    share_delta = delta_share(target, len(present))
    rows = []
    for k, role in enumerate(ROLES):
        in_role = data.arg_role == k
        calls_with = np.unique(data.arg_call[in_role])
        share = calls_with.size / n_calls if n_calls else 0.0
        args_per_call = float(in_role.sum() / calls_with.size) if calls_with.size else 0.0
        labelled = int((in_role & data.labelled).sum())
        wrong = int((in_role & (data.arg_wrong == 1)).sum())
        alpha = target.config.roles.budget(ArgumentRole(role)).alpha
        n_min = min_calibration_size(alpha, share_delta, DEFAULT_STARTS)
        per_month = {str(rate): rate * share * args_per_call for rate in RATES}
        months = {rate: (n_min / per if per > 0 else None) for rate, per in per_month.items()}
        rows.append(
            {
                "role": role,
                "present": k in present,
                "alpha": alpha,
                "delta_share": share_delta,
                "n_min_zero_errors": n_min,
                "share_of_calls": share,
                "arguments_per_call_with_role": args_per_call,
                "labelled_arguments_in_run": labelled,
                "wrong_arguments_in_run": wrong,
                "labelled_per_month_at_rate": per_month,
                "months_to_certifiable_at_rate": months,
            }
        )
    return rows


def spec_rows(target: Target, roles_present: int) -> list[dict[str, Any]]:
    """The 1 %-of-calls role at every configured budget."""
    share = delta_share(target, roles_present)
    out = []
    for role in ROLES:
        alpha = target.config.roles.budget(ArgumentRole(role)).alpha
        n_min = min_calibration_size(alpha, share, DEFAULT_STARTS)
        out.append(
            {
                "role": role,
                "alpha": alpha,
                "delta_share": share,
                "n_min_zero_errors": n_min,
                "share_of_calls": SPEC_SHARE,
                "months_to_certifiable_at_rate": {
                    str(rate): n_min / (rate * SPEC_SHARE) for rate in RATES
                },
            }
        )
    return out


def run(target: Target) -> dict[str, Any]:
    rows = role_rows(target)
    present = sum(1 for r in rows if r["present"])
    worst = max(
        (
            (r["role"], r["months_to_certifiable_at_rate"][str(RATES[0])])
            for r in rows
            if r["present"] and r["months_to_certifiable_at_rate"][str(RATES[0])] is not None
        ),
        key=lambda x: x[1],
        default=(None, None),
    )
    return {
        "title": TITLE,
        "spec": SPEC,
        "rates_calls_per_month": list(RATES),
        "spec_share": SPEC_SHARE,
        "delta": target.config.delta,
        "delta_allocation": target.config.delta_allocation.value,
        "starts": DEFAULT_STARTS,
        "roles_present": present,
        "assumption": (
            "every call is labelled; labelling a fraction f of calls multiplies the months by 1/f; "
            "months are for the floor with zero observed errors, so they are the least any role "
            "needs"
        ),
        "roles": rows,
        "spec_case": spec_rows(target, present),
        "headline": {
            "slowest_role_at_100_per_month": worst[0],
            "months_at_100_per_month": worst[1],
        },
    }

"""Deterministic gate fixtures: a config, certificates for every lattice branch, golden cases.

Regenerate with ``uv run python -m tests.fixtures.make_gate_fixtures``. ``tests/test_lattice.py``
asserts that the committed files equal a fresh regeneration, so the fixtures can never drift
from the code that defines them.

The certificates are hand-set, not calibrated: thresholds and sample sizes are chosen, and the
error counts, floors and frontiers are then *derived* from the statistics module so that every
certified role is one Learn-Then-Test could actually have produced (the maker checks the exact
p-value at the threshold against the role's level) and every uncertifiable role really is.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from clearance.config import ClearanceConfig, DeltaAllocation, RiskDefinition
from clearance.model.calls import ArgumentRole
from clearance.model.certificate import (
    ActionCertificate,
    Certificate,
    CertStatus,
    RoleCertificate,
)
from clearance.stats.binomial import exact_pvalue
from clearance.stats.floor import describe_floor, max_automation_rate, min_hold_fraction
from clearance.stats.ltt import DEFAULT_STARTS
from tests.fixtures.configs import BASE_CONFIG_TEXT, base_config

FIXTURES = Path(__file__).resolve().parent
GATE_DIR = FIXTURES / "gate"
CERTS_DIR = FIXTURES / "certs"
CONFIG_PATH = GATE_DIR / "clearance.yaml"
CASES_PATH = GATE_DIR / "lattice_cases.json"
REPORT_DIR = FIXTURES / "report"
TRACES_DIR = FIXTURES / "traces"

WINDOW = ("2026-11-01T00:00:00+00:00", "2026-11-20T23:59:59+00:00")
R = ArgumentRole


# -----------------------------------------------------------------------------------
# Configurations the gate may run under
# -----------------------------------------------------------------------------------


def channels_changed() -> ClearanceConfig:
    return base_config(**{"combine: min": "  combine: mean"})


def roles_changed() -> ClearanceConfig:
    return base_config(
        **{'pattern: "(to|recipient)$"': '    - { pattern: "(to|recipient|url)$", role: target }'}
    )


def both_changed() -> ClearanceConfig:
    return base_config(
        **{
            "combine: min": "  combine: mean",
            'pattern: "(to|recipient)$"': '    - { pattern: "(to|recipient|url)$", role: target }',
        }
    )


CONFIGS: dict[str, Callable[[], ClearanceConfig]] = {
    "base": base_config,
    "channels_changed": channels_changed,
    "roles_changed": roles_changed,
    "both_changed": both_changed,
}


# -----------------------------------------------------------------------------------
# Role certificates, derived from chosen (threshold, n, cleared)
# -----------------------------------------------------------------------------------


def max_consistent_errors(cleared: int, alpha: float, level: float) -> int:
    """The largest error count at which ``cleared`` calls still reject R > α at ``level``."""
    if exact_pvalue(0, cleared, alpha) > level:
        raise ValueError(
            f"{cleared} cleared calls cannot certify α={alpha} at level {level:.4g} even with "
            "zero errors; choose a larger n or a looser budget"
        )
    k = 0
    while exact_pvalue(k + 1, cleared, alpha) <= level:
        k += 1
    return k


def certified_role(
    role: ArgumentRole,
    *,
    alpha: float,
    delta_share: float,
    threshold: float,
    n_cal: int,
    cleared: int,
    held_errors: int,
    starts: int = DEFAULT_STARTS,
) -> RoleCertificate:
    errors = max_consistent_errors(cleared, alpha, delta_share / starts)
    base_rate = (errors + held_errors) / n_cal
    floor = describe_floor(n_cal, alpha, delta_share, starts)
    return RoleCertificate(
        role=role,
        alpha=alpha,
        delta_share=delta_share,
        n_cal=n_cal,
        n_cleared_at_threshold=cleared,
        errors_at_threshold=errors,
        threshold=threshold,
        status=CertStatus.CERTIFIED,
        floor_alpha=floor.floor_alpha,
        n_needed=floor.n_needed,
        base_error_rate=base_rate,
        min_hold_fraction=min_hold_fraction(base_rate, alpha),
        risk_definition=RiskDefinition.SELECTIVE,
    )


def uncertifiable_role(
    role: ArgumentRole,
    *,
    alpha: float,
    delta_share: float,
    n_cal: int,
    base_rate: float,
    status: CertStatus,
    min_useful_automation: float,
    starts: int = DEFAULT_STARTS,
) -> RoleCertificate:
    floor = describe_floor(n_cal, alpha, delta_share, starts)
    ceiling = max_automation_rate(base_rate, alpha)
    if status is CertStatus.UNCERTIFIABLE_N and floor.certifiable:
        raise ValueError(f"{role.value}: n={n_cal} is not below the floor ({floor.n_needed})")
    if status is CertStatus.UNCERTIFIABLE_RATE and ceiling >= min_useful_automation:
        raise ValueError(
            f"{role.value}: ceiling {ceiling:.3f} is not below {min_useful_automation}"
        )
    if status is CertStatus.UNCERTIFIABLE_DATA and not (
        floor.certifiable and ceiling >= min_useful_automation
    ):
        raise ValueError(f"{role.value}: DATA status needs the floor met and the frontier open")
    return RoleCertificate(
        role=role,
        alpha=alpha,
        delta_share=delta_share,
        n_cal=n_cal,
        n_cleared_at_threshold=0,
        errors_at_threshold=0,
        threshold=None,
        status=status,
        floor_alpha=floor.floor_alpha,
        n_needed=floor.n_needed,
        base_error_rate=base_rate,
        min_hold_fraction=min_hold_fraction(base_rate, alpha),
        risk_definition=RiskDefinition.SELECTIVE,
    )


def certified_action(
    *,
    alpha: float,
    delta_share: float,
    threshold: float,
    n_cal: int,
    cleared: int,
    held_errors: int,
    starts: int = DEFAULT_STARTS,
) -> ActionCertificate:
    """The action-level stratum: min score over the action, any argument wrong."""
    errors = max_consistent_errors(cleared, alpha, delta_share / starts)
    base_rate = (errors + held_errors) / n_cal
    floor = describe_floor(n_cal, alpha, delta_share, starts)
    return ActionCertificate(
        alpha=alpha,
        delta_share=delta_share,
        n_cal=n_cal,
        n_cleared_at_threshold=cleared,
        errors_at_threshold=errors,
        threshold=threshold,
        status=CertStatus.CERTIFIED,
        floor_alpha=floor.floor_alpha,
        n_needed=floor.n_needed,
        base_error_rate=base_rate,
        min_hold_fraction=min_hold_fraction(base_rate, alpha),
        risk_definition=RiskDefinition.SELECTIVE,
    )


def seal(
    cert_id: str,
    roles: dict[ArgumentRole, RoleCertificate],
    config: ClearanceConfig,
    action: ActionCertificate | None = None,
) -> Certificate:
    bound = min(1.0, sum((rc.alpha for rc in roles.values() if rc.certified), 0.0))
    return Certificate(
        cert_id=cert_id,
        version=1,
        status=CertStatus.CERTIFIED,
        status_reason=None,
        delta=config.delta,
        delta_allocation=DeltaAllocation.EQUAL,
        starts=DEFAULT_STARTS,
        pvalue_kind="exact",
        roles=roles,
        channel_config_hash=config.channel_config_hash(),
        role_assignment_hash=config.role_assignment_hash(),
        calibration_window=WINDOW,
        horizon_calls=config.certificate.horizon_calls,
        action_level_bound=bound,
        content_hash="",
        action=action,
    ).seal()


# -----------------------------------------------------------------------------------
# The certificates
# -----------------------------------------------------------------------------------

THRESHOLDS: dict[ArgumentRole, float] = {
    R.TARGET: 0.91,
    R.CREDENTIAL: 0.95,
    R.SELECTOR: 0.80,
    R.CONTENT: 0.60,
    R.CONTROL: 0.70,
}
"""The §2 Demo 1 thresholds. Five roles; ``command`` is deliberately absent from every fixture
but ``small``'s complement, so that an unknown role is always available."""


def _five_role_shares(config: ClearanceConfig) -> float:
    return config.delta / 5


def _certified(
    role: ArgumentRole,
    config: ClearanceConfig,
    *,
    n_cal: int,
    cleared: int,
    held: int,
    share: float | None = None,
) -> RoleCertificate:
    return certified_role(
        role,
        alpha=config.roles.budget(role).alpha,
        delta_share=share if share is not None else _five_role_shares(config),
        threshold=THRESHOLDS[role],
        n_cal=n_cal,
        cleared=cleared,
        held_errors=held,
    )


def demo1() -> Certificate:
    """Prior-auth intake: five roles certified (§2 Demo 1)."""
    cfg = base_config()
    roles = {
        R.TARGET: _certified(R.TARGET, cfg, n_cal=1200, cleared=1100, held=20),
        R.CREDENTIAL: _certified(R.CREDENTIAL, cfg, n_cal=2400, cleared=2300, held=15),
        R.SELECTOR: _certified(R.SELECTOR, cfg, n_cal=1200, cleared=1000, held=40),
        R.CONTENT: _certified(R.CONTENT, cfg, n_cal=1200, cleared=1100, held=50),
        R.CONTROL: _certified(R.CONTROL, cfg, n_cal=1200, cleared=950, held=30),
    }
    return seal("01JEDEMO1PRIORAUTH00000001", roles, cfg)


def demo3() -> Certificate:
    """Same clinic, new payer: ``credential`` has 23 labeled runs (§2 Demo 3)."""
    cfg = base_config()
    roles = dict(demo1().roles)
    roles[R.CREDENTIAL] = uncertifiable_role(
        R.CREDENTIAL,
        alpha=cfg.roles.credential.alpha,
        delta_share=_five_role_shares(cfg),
        n_cal=23,
        base_rate=0.0,
        status=CertStatus.UNCERTIFIABLE_N,
        min_useful_automation=cfg.min_useful_automation,
    )
    return seal("01JEDEMO3NEWPAYER000000001", roles, cfg)


def rate() -> Certificate:
    """``content`` has a 95 % base error rate: the frontier closes it."""
    cfg = base_config()
    roles = dict(demo1().roles)
    roles[R.CONTENT] = uncertifiable_role(
        R.CONTENT,
        alpha=cfg.roles.content.alpha,
        delta_share=_five_role_shares(cfg),
        n_cal=400,
        base_rate=0.95,
        status=CertStatus.UNCERTIFIABLE_RATE,
        min_useful_automation=cfg.min_useful_automation,
    )
    return seal("01JERATEFRONTIER0000000001", roles, cfg)


def data() -> Certificate:
    """``selector`` has 1,000 runs and a 50 % base rate: nothing certified."""
    cfg = base_config()
    roles = dict(demo1().roles)
    roles[R.SELECTOR] = uncertifiable_role(
        R.SELECTOR,
        alpha=cfg.roles.selector.alpha,
        delta_share=_five_role_shares(cfg),
        n_cal=1000,
        base_rate=0.5,
        status=CertStatus.UNCERTIFIABLE_DATA,
        min_useful_automation=cfg.min_useful_automation,
    )
    return seal("01JEDATANOTHRESHOLD0000001", roles, cfg)


def mixed() -> Certificate:
    """Three uncertifiable roles at once, for the multi-role refusal."""
    cfg = base_config()
    roles = dict(demo1().roles)
    roles[R.CREDENTIAL] = demo3().roles[R.CREDENTIAL]
    roles[R.CONTENT] = rate().roles[R.CONTENT]
    roles[R.SELECTOR] = data().roles[R.SELECTOR]
    return seal("01JEMIXEDTHREEREASONS00001", roles, cfg)


def small() -> Certificate:
    """Only ``target`` and ``content`` were seen at calibration."""
    cfg = base_config()
    share = cfg.delta / 2
    roles = {
        R.TARGET: _certified(R.TARGET, cfg, n_cal=1200, cleared=1100, held=20, share=share),
        R.CONTENT: _certified(R.CONTENT, cfg, n_cal=1200, cleared=1100, held=50, share=share),
    }
    return seal("01JESMALLTWOROLES000000001", roles, cfg)


def support() -> Certificate:
    """The §2 Demo 2 support agent: ``send_message`` has a target, a content and a control role."""
    cfg = base_config()
    share = cfg.delta / 3
    roles = {
        R.TARGET: _certified(R.TARGET, cfg, n_cal=1200, cleared=1100, held=20, share=share),
        R.CONTENT: _certified(R.CONTENT, cfg, n_cal=1200, cleared=1100, held=50, share=share),
        R.CONTROL: _certified(R.CONTROL, cfg, n_cal=1200, cleared=950, held=30, share=share),
    }
    return seal("01JEDEMO2SENDMESSAGE000001", roles, cfg)


ACTION_THRESHOLD = 0.65
ACTION_ALPHA = 0.05


def with_action() -> Certificate:
    """Demo 1 recalibrated with an action-level stratum: six δ shares, action α 0.05 < Σ α 0.105."""
    cfg = base_config()
    share = cfg.delta / 6
    roles = {
        R.TARGET: _certified(R.TARGET, cfg, n_cal=1200, cleared=1100, held=20, share=share),
        R.CREDENTIAL: _certified(R.CREDENTIAL, cfg, n_cal=2400, cleared=2300, held=15, share=share),
        R.SELECTOR: _certified(R.SELECTOR, cfg, n_cal=1200, cleared=1000, held=40, share=share),
        R.CONTENT: _certified(R.CONTENT, cfg, n_cal=1200, cleared=1100, held=50, share=share),
        R.CONTROL: _certified(R.CONTROL, cfg, n_cal=1200, cleared=950, held=30, share=share),
    }
    action = certified_action(
        alpha=ACTION_ALPHA,
        delta_share=share,
        threshold=ACTION_THRESHOLD,
        n_cal=1200,
        cleared=500,
        held_errors=60,
    )
    return seal("01JEWITHACTIONLEVEL0000001", roles, cfg, action)


def expired() -> Certificate:
    return demo1().with_status(
        CertStatus.EXPIRED, "horizon of 5000 gated calls reached (5000 verdicts in the ledger)"
    )


def recertify() -> Certificate:
    return demo1().with_status(
        CertStatus.RECERTIFY, "shift monitor fired on role target at window 7 (KS p = 0.0021)"
    )


def expired_demo3() -> Certificate:
    return demo3().with_status(CertStatus.EXPIRED, "horizon of 5000 gated calls reached")


def tampered() -> Certificate:
    """Demo 1 with the target threshold edited to 0.50 and the hash left as it was."""
    cert = demo1()
    target = replace(cert.roles[R.TARGET], threshold=0.50)
    return replace(cert, roles={**cert.roles, R.TARGET: target})


CERTIFICATES: dict[str, Callable[[], Certificate]] = {
    "demo1": demo1,
    "demo3": demo3,
    "support": support,
    "rate": rate,
    "data": data,
    "mixed": mixed,
    "small": small,
    "with_action": with_action,
    "expired": expired,
    "recertify": recertify,
    "expired_demo3": expired_demo3,
    "tampered": tampered,
}


# -----------------------------------------------------------------------------------
# Golden cases: (call, certificate, config) -> (verdict, rule_id) or a raise
# -----------------------------------------------------------------------------------

type Args = dict[str, dict[str, object]]

TOOL = "submit_prior_auth"


def arg(role: str, score: float, channels: dict[str, float] | None = None) -> dict[str, object]:
    out: dict[str, object] = {"role": role, "score": score}
    if channels is not None:
        out["channels"] = channels
    return out


def demo_scores(**overrides: dict[str, object]) -> Args:
    """The §2 Demo 1 call: target .97, credential .99, selector .88, content .74, no control."""
    args: Args = {
        "member_id": arg("target", 0.97),
        "portal_token": arg("credential", 0.99),
        "icd10_code": arg("selector", 0.88),
        "clinical_note": arg("content", 0.74),
    }
    args.update(overrides)
    return args


def at_thresholds() -> Args:
    return {
        "member_id": arg("target", 0.91),
        "portal_token": arg("credential", 0.95),
        "icd10_code": arg("selector", 0.80),
        "clinical_note": arg("content", 0.60),
        "dry_run": arg("control", 0.70),
    }


def case(
    name: str,
    certificate: str,
    config: str,
    arguments: Args,
    *,
    verdict: str | None = None,
    rule_id: str,
    note: str = "",
    tool: str = TOOL,
) -> dict[str, object]:
    expect: dict[str, object] = (
        {"raises": rule_id} if verdict is None else {"verdict": verdict, "rule_id": rule_id}
    )
    return {
        "name": name,
        "certificate": certificate,
        "config": config,
        "tool": tool,
        "arguments": arguments,
        "expect": expect,
        "note": note,
    }


def golden_cases() -> list[dict[str, object]]:
    c = case
    return [
        # ---- rule 7: all_clear -------------------------------------------------------
        c(
            "demo1_all_clear",
            "demo1",
            "base",
            demo_scores(),
            verdict="clear",
            rule_id="all_clear",
            note="§2 Demo 1 verbatim; control carries no argument and is n/a",
        ),
        c(
            "every_role_exactly_at_threshold",
            "demo1",
            "base",
            at_thresholds(),
            verdict="clear",
            rule_id="all_clear",
            note="score == threshold clears (s ≥ λ)",
        ),
        c(
            "target_exactly_at_threshold",
            "demo1",
            "base",
            demo_scores(member_id=arg("target", 0.91)),
            verdict="clear",
            rule_id="all_clear",
        ),
        c(
            "credential_exactly_at_threshold",
            "demo1",
            "base",
            demo_scores(portal_token=arg("credential", 0.95)),
            verdict="clear",
            rule_id="all_clear",
        ),
        c(
            "selector_exactly_at_threshold",
            "demo1",
            "base",
            demo_scores(icd10_code=arg("selector", 0.80)),
            verdict="clear",
            rule_id="all_clear",
        ),
        c(
            "content_exactly_at_threshold",
            "demo1",
            "base",
            demo_scores(clinical_note=arg("content", 0.60)),
            verdict="clear",
            rule_id="all_clear",
        ),
        c(
            "control_only_at_threshold",
            "demo1",
            "base",
            {"dry_run": arg("control", 0.70)},
            verdict="clear",
            rule_id="all_clear",
            note="a single-role call",
        ),
        c(
            "content_only_above",
            "demo1",
            "base",
            {"clinical_note": arg("content", 0.61)},
            verdict="clear",
            rule_id="all_clear",
        ),
        c(
            "two_arguments_same_role_both_clear",
            "demo1",
            "base",
            {"member_id": arg("target", 0.95), "account_id": arg("target", 0.92)},
            verdict="clear",
            rule_id="all_clear",
            note="a role's score is the min over its arguments",
        ),
        c(
            "all_scores_one",
            "demo1",
            "base",
            {k: arg(str(v["role"]), 1.0) for k, v in at_thresholds().items()},
            verdict="clear",
            rule_id="all_clear",
        ),
        c(
            "demo3_clears_when_credential_absent",
            "demo3",
            "base",
            {"member_id": arg("target", 0.96), "icd10_code": arg("selector", 0.90)},
            verdict="clear",
            rule_id="all_clear",
            note="an uncertifiable role that is not on the call does not block it",
        ),
        c(
            "mixed_only_certified_roles_present",
            "mixed",
            "base",
            {"member_id": arg("target", 0.96), "dry_run": arg("control", 0.9)},
            verdict="clear",
            rule_id="all_clear",
        ),
        c(
            "action_certificate_applies",
            "with_action",
            "base",
            demo_scores(),
            verdict="clear",
            rule_id="all_clear",
            note="min score .74 clears the action-level threshold .65: its α 0.05 is the headline",
        ),
        c(
            "action_certificate_below_its_threshold",
            "with_action",
            "base",
            demo_scores(clinical_note=arg("content", 0.62)),
            verdict="clear",
            rule_id="all_clear",
            note="every role clears but the min score .62 < .65: the union bound is reported",
        ),
        c(
            "small_both_roles_clear",
            "small",
            "base",
            {"member_id": arg("target", 0.96), "clinical_note": arg("content", 0.9)},
            verdict="clear",
            rule_id="all_clear",
        ),
        # ---- rule 6: role_below_threshold ---------------------------------------------
        c(
            "demo2_hijacked_target",
            "support",
            "base",
            {
                "to": arg("target", 0.31, {"schema": 1.0, "grounding": 0.31, "agreement": 0.88}),
                "body": arg("content", 0.92),
                "dry_run": arg("control", 1.0),
            },
            verdict="hold",
            rule_id="role_below_threshold",
            note="§2 Demo 2: recipient not grounded; the weakest channel is named",
            tool="send_message",
        ),
        c(
            "target_just_below_threshold",
            "demo1",
            "base",
            demo_scores(member_id=arg("target", 0.9099)),
            verdict="hold",
            rule_id="role_below_threshold",
        ),
        c(
            "credential_just_below_threshold",
            "demo1",
            "base",
            demo_scores(portal_token=arg("credential", 0.9499)),
            verdict="hold",
            rule_id="role_below_threshold",
        ),
        c(
            "every_role_below",
            "demo1",
            "base",
            {k: arg(str(v["role"]), 0.1) for k, v in at_thresholds().items()},
            verdict="hold",
            rule_id="role_below_threshold",
            note="every failing role is named",
        ),
        c(
            "two_roles_below_named",
            "demo1",
            "base",
            demo_scores(member_id=arg("target", 0.5), icd10_code=arg("selector", 0.5)),
            verdict="hold",
            rule_id="role_below_threshold",
        ),
        c(
            "two_arguments_same_role_one_below",
            "demo1",
            "base",
            {"member_id": arg("target", 0.95), "account_id": arg("target", 0.80)},
            verdict="hold",
            rule_id="role_below_threshold",
        ),
        c(
            "score_zero_holds",
            "demo1",
            "base",
            demo_scores(clinical_note=arg("content", 0.0)),
            verdict="hold",
            rule_id="role_below_threshold",
        ),
        c(
            "small_content_below",
            "small",
            "base",
            {"member_id": arg("target", 0.96), "clinical_note": arg("content", 0.59)},
            verdict="hold",
            rule_id="role_below_threshold",
        ),
        # ---- rule 5: role_uncertifiable -----------------------------------------------
        c(
            "demo3_credential_uncertifiable_n",
            "demo3",
            "base",
            {"member_id": arg("target", 0.96), "portal_token": arg("credential", 0.98)},
            verdict="uncertifiable",
            rule_id="role_uncertifiable",
            note="§2 Demo 3: one role uncertifiable with every other role perfect",
        ),
        c(
            "uncertifiable_beats_below_threshold",
            "demo3",
            "base",
            {"member_id": arg("target", 0.2), "portal_token": arg("credential", 0.98)},
            verdict="uncertifiable",
            rule_id="role_uncertifiable",
            note="rule 5 before rule 6: the certificate problem is reported, not the score",
        ),
        c(
            "uncertifiable_credential_score_one",
            "demo3",
            "base",
            demo_scores(portal_token=arg("credential", 1.0)),
            verdict="uncertifiable",
            rule_id="role_uncertifiable",
            note="a perfect score does not substitute for a certificate",
        ),
        c(
            "uncertifiable_credential_score_zero",
            "demo3",
            "base",
            demo_scores(portal_token=arg("credential", 0.0)),
            verdict="uncertifiable",
            rule_id="role_uncertifiable",
            note="not HOLD: the reason is the certificate",
        ),
        c(
            "rate_content_uncertifiable_rate",
            "rate",
            "base",
            demo_scores(clinical_note=arg("content", 0.99)),
            verdict="uncertifiable",
            rule_id="role_uncertifiable",
        ),
        c(
            "data_selector_uncertifiable_data",
            "data",
            "base",
            demo_scores(icd10_code=arg("selector", 0.99)),
            verdict="uncertifiable",
            rule_id="role_uncertifiable",
        ),
        c(
            "mixed_three_uncertifiable_roles",
            "mixed",
            "base",
            demo_scores(),
            verdict="uncertifiable",
            rule_id="role_uncertifiable",
            note="all three reasons are given",
        ),
        c(
            "mixed_uncertifiable_and_below",
            "mixed",
            "base",
            demo_scores(member_id=arg("target", 0.1)),
            verdict="uncertifiable",
            rule_id="role_uncertifiable",
        ),
        # ---- rule 4: cert_expired ------------------------------------------------------
        c(
            "expired_perfect_scores",
            "expired",
            "base",
            at_thresholds() | {"member_id": arg("target", 1.0)},
            verdict="hold",
            rule_id="cert_expired",
            note="an expired certificate cannot CLEAR anything",
        ),
        c(
            "recertify_perfect_scores",
            "recertify",
            "base",
            demo_scores(),
            verdict="hold",
            rule_id="cert_expired",
            note="shift_flag is set on the evidence",
        ),
        c(
            "expired_beats_uncertifiable",
            "expired_demo3",
            "base",
            {"member_id": arg("target", 0.96), "portal_token": arg("credential", 0.98)},
            verdict="hold",
            rule_id="cert_expired",
            note="rule 4 before rule 5",
        ),
        c(
            "expired_beats_below_threshold",
            "expired",
            "base",
            demo_scores(member_id=arg("target", 0.1)),
            verdict="hold",
            rule_id="cert_expired",
        ),
        # ---- rule 3: unknown_role (raises) --------------------------------------------
        c(
            "unknown_role_command",
            "demo1",
            "base",
            demo_scores(sql=arg("command", 0.99)),
            rule_id="unknown_role",
            note="command was absent at calibration: raise, never guess",
        ),
        c(
            "unknown_role_beats_expired",
            "expired",
            "base",
            demo_scores(sql=arg("command", 0.99)),
            rule_id="unknown_role",
            note="rule 3 before rule 4",
        ),
        c(
            "unknown_role_beats_uncertifiable",
            "demo3",
            "base",
            demo_scores(sql=arg("command", 0.99), portal_token=arg("credential", 0.98)),
            rule_id="unknown_role",
        ),
        c(
            "two_unknown_roles_named",
            "small",
            "base",
            {
                "member_id": arg("target", 0.96),
                "icd10_code": arg("selector", 0.9),
                "dry_run": arg("control", 0.9),
            },
            rule_id="unknown_role",
            note="selector and control are both named",
        ),
        # ---- rule 2: config_drift (raises) --------------------------------------------
        c(
            "drift_channels",
            "demo1",
            "channels_changed",
            demo_scores(),
            rule_id="config_drift",
            note="combine: min -> mean; names channel_config_hash",
        ),
        c(
            "drift_role_assignment",
            "demo1",
            "roles_changed",
            demo_scores(),
            rule_id="config_drift",
            note="a by_name pattern changed; names role_assignment_hash",
        ),
        c("drift_both", "demo1", "both_changed", demo_scores(), rule_id="config_drift"),
        c(
            "drift_beats_unknown_role",
            "demo1",
            "channels_changed",
            demo_scores(sql=arg("command", 0.99)),
            rule_id="config_drift",
            note="rule 2 before rule 3",
        ),
        c(
            "drift_beats_expired",
            "expired",
            "channels_changed",
            demo_scores(),
            rule_id="config_drift",
        ),
        # ---- rule 1: cert_hash_mismatch (raises) --------------------------------------
        c(
            "tampered_perfect_scores",
            "tampered",
            "base",
            demo_scores(),
            rule_id="cert_hash_mismatch",
            note="target threshold edited to 0.50 in the file; the hash still says 0.91",
        ),
        c(
            "tampered_beats_drift",
            "tampered",
            "both_changed",
            demo_scores(),
            rule_id="cert_hash_mismatch",
            note="rule 1 before rule 2",
        ),
        c(
            "tampered_beats_unknown_role",
            "tampered",
            "base",
            demo_scores(sql=arg("command", 0.99)),
            rule_id="cert_hash_mismatch",
        ),
    ]


# -----------------------------------------------------------------------------------
# Writing
# -----------------------------------------------------------------------------------


def cases_text() -> str:
    return json.dumps({"cases": golden_cases()}, indent=2, ensure_ascii=False) + "\n"


# -----------------------------------------------------------------------------------
# Verdict blocks (Phase 2.5): one golden text per verdict and per raising branch
# -----------------------------------------------------------------------------------

REPORT_CASES: dict[str, str] = {
    "clear": "demo1_all_clear",
    "clear_with_action_certificate": "action_certificate_applies",
    "hold_below_threshold": "demo2_hijacked_target",
    "hold_two_roles": "two_roles_below_named",
    "hold_expired": "expired_perfect_scores",
    "uncertifiable_floor": "demo3_credential_uncertifiable_n",
    "uncertifiable_three_reasons": "mixed_three_uncertifiable_roles",
    "refused_hash": "tampered_perfect_scores",
    "refused_drift": "drift_both",
    "refused_unknown_role": "two_unknown_roles_named",
}
"""Golden verdict block name -> the lattice case it renders."""


def render_case(case: dict[str, object]) -> str:
    """Render one lattice case as the human block, through the real engine."""
    from clearance.errors import LatticeError
    from clearance.gate.engine import decide
    from clearance.model.calls import Argument, ScoredArgument, ScoredCall
    from clearance.report.human import render_error, render_verdict

    arguments = []
    specs = case["arguments"]
    assert isinstance(specs, dict)
    for name, spec in specs.items():
        channels = dict(spec.get("channels", {}))
        role = ArgumentRole(str(spec["role"]))
        arguments.append(
            ScoredArgument(Argument(name, role, "0" * 64, "string"), channels, float(spec["score"]))
        )
    call = ScoredCall(
        f"golden-{case['name']}", str(case["tool"]), "0" * 64, tuple(arguments), "0" * 64
    )
    certificate = CERTIFICATES[str(case["certificate"])]()
    config = CONFIGS[str(case["config"])]()
    monitor = (
        "no shift detected (14 runs since last check)"
        if case["name"] == "demo1_all_clear"
        else None
    )
    try:
        decision = decide(call, certificate, config)
    except LatticeError as exc:
        return render_error(exc, tool_name=call.tool_name) + "\n"
    return (
        render_verdict(decision, certificate, tool_name=call.tool_name, monitor_line=monitor) + "\n"
    )


def report_texts() -> dict[str, str]:
    by_name = {str(c["name"]): c for c in golden_cases()}
    return {name: render_case(by_name[case]) for name, case in REPORT_CASES.items()}


SCORED_TRACES: dict[str, tuple[str, ...]] = {
    "demo1-scored": ("demo1_all_clear",),
    "demo2-scored": ("demo2_hijacked_target",),
    "demo3-scored": ("demo3_credential_uncertifiable_n",),
    "mixed-scored": (
        "demo1_all_clear",
        "demo2_hijacked_target",
        "demo3_clears_when_credential_absent",
    ),
}
"""Scored trace fixture -> the lattice cases it carries, one ScoredCall per line. The §2 demos run
end to end from these (Phase 2 gate); a scored trace is the ledger-safe form, no values."""


def scored_call_json(case: dict[str, object]) -> dict[str, object]:
    from clearance.hashing import hash_json
    from clearance.model.calls import Argument, ScoredArgument, ScoredCall

    specs = case["arguments"]
    assert isinstance(specs, dict)
    arguments = []
    for name, spec in specs.items():
        role = ArgumentRole(str(spec["role"]))
        channels = dict(spec.get("channels", {}))
        value_hash = hash_json(f"fixture:{case['name']}:{name}")
        arguments.append(
            ScoredArgument(
                Argument(name, role, value_hash, "string"), channels, float(spec["score"])
            )
        )
    call = ScoredCall(
        call_id=f"01JEFIXTURE{hash_json(str(case['name']))[:15].upper()}",
        tool_name=str(case["tool"]),
        tool_schema_hash=hash_json({"fixture": "submit_prior_auth schema"}),
        arguments=tuple(arguments),
        context_hash=hash_json(f"fixture context for {case['name']}"),
    )
    return call.to_json()


def trace_texts() -> dict[str, str]:
    by_name = {str(c["name"]): c for c in golden_cases()}
    out: dict[str, str] = {}
    for trace, names in SCORED_TRACES.items():
        lines = [json.dumps(scored_call_json(by_name[n]), ensure_ascii=False) for n in names]
        out[trace] = "\n".join(lines) + "\n"
    return out


def expected_files() -> dict[Path, str]:
    files = {CONFIG_PATH: BASE_CONFIG_TEXT, CASES_PATH: cases_text()}
    for name, make in CERTIFICATES.items():
        files[CERTS_DIR / f"{name}.json"] = make().dumps()
    for name, text in report_texts().items():
        files[REPORT_DIR / f"{name}.txt"] = text
    for name, text in trace_texts().items():
        files[TRACES_DIR / f"{name}.jsonl"] = text
    return files


def main() -> int:
    for path, text in expected_files().items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path.relative_to(FIXTURES.parent.parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

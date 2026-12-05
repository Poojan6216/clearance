"""Phase 2.3: decide() is pure and deterministic.

5,000 random (call, certificate, config) triples are decided twice with the clock, the network,
the filesystem and every source of randomness patched to raise; the two decisions must be
byte-identical, and every decision must satisfy Hard Rules 2 and 4 by construction.
"""

from __future__ import annotations

import builtins
import contextlib
import io
import json
import os
import pathlib
import random
import socket
import subprocess
import time
from collections.abc import Iterator
from dataclasses import replace
from typing import Any
from unittest import mock

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from clearance.config import ClearanceConfig
from clearance.errors import AssumptionViolationError, LatticeError
from clearance.gate.compose import action_level_bound
from clearance.gate.engine import GateConfig, assemble, decide
from clearance.hashing import canonical_json
from clearance.model.calls import ALL_ROLES, Argument, ArgumentRole, ScoredArgument, ScoredCall
from clearance.model.certificate import (
    Certificate,
    CertificateHashError,
    CertStatus,
    ConfigDriftError,
    RoleCertificate,
    UnknownRoleError,
)
from clearance.model.verdict import Verdict
from clearance.stats.floor import describe_floor, min_hold_fraction
from clearance.stats.ltt import GRID
from clearance.stats.synthetic import seed_from
from tests.fixtures import make_gate_fixtures as fx
from tests.fixtures.configs import base_config

TRIPLES = 5000
CHANNELS = ("schema", "allowlist", "grounding", "agreement")


# -----------------------------------------------------------------------------------
# Nothing outside the function may be touched while it runs
# -----------------------------------------------------------------------------------


class SideEffectError(RuntimeError):
    """Raised by any patched clock, socket, file or random call made inside decide()."""


def _forbidden(name: str) -> Any:
    def call(*_: object, **__: object) -> None:
        raise SideEffectError(f"{name} was called inside decide()")

    return call


@contextlib.contextmanager
def forbid_side_effects() -> Iterator[None]:
    """Clock, network, filesystem, subprocesses and randomness all raise."""
    targets: dict[Any, tuple[str, ...]] = {
        time: ("time", "time_ns", "monotonic", "monotonic_ns", "perf_counter", "sleep"),
        socket: ("socket", "create_connection", "getaddrinfo", "gethostbyname"),
        random: ("random", "randint", "choice", "uniform", "seed"),
        os: ("urandom", "listdir", "getcwd"),
        builtins: ("open",),
        io: ("open",),
        subprocess: ("Popen", "run"),
        pathlib.Path: ("open", "read_text", "write_text", "read_bytes", "write_bytes", "exists"),
        np.random: ("default_rng", "random", "seed"),
    }
    with contextlib.ExitStack() as stack:
        for module, names in targets.items():
            for name in names:
                stack.enter_context(
                    mock.patch.object(module, name, _forbidden(f"{module.__name__}.{name}"))
                )
        yield


@pytest.fixture(autouse=True)
def _no_network() -> Iterator[None]:
    """The network raises for the whole module, not only inside decide()."""
    with (
        mock.patch.object(socket, "create_connection", _forbidden("socket.create_connection")),
        mock.patch.object(socket, "getaddrinfo", _forbidden("socket.getaddrinfo")),
    ):
        yield


def test_the_guard_itself_fires() -> None:
    with forbid_side_effects(), pytest.raises(SideEffectError, match=r"time\.time"):
        time.time()
    with forbid_side_effects(), pytest.raises(SideEffectError, match=r"builtins\.open"):
        builtins.open("/dev/null")  # noqa: SIM115
    with forbid_side_effects(), pytest.raises(SideEffectError, match=r"numpy\.random\.default_rng"):
        np.random.default_rng(1)
    with pytest.raises(SideEffectError, match=r"socket\.create_connection"):
        socket.create_connection(("127.0.0.1", 9))


# -----------------------------------------------------------------------------------
# Random triples
# -----------------------------------------------------------------------------------

BASE = base_config()
CONFIGS: tuple[ClearanceConfig, ...] = tuple(make() for make in fx.CONFIGS.values())


def random_role_certificate(
    rng: np.random.Generator, role: ArgumentRole, alpha: float, share: float
) -> RoleCertificate:
    kind = rng.choice(["certified", "certified", "certified", "n", "rate", "data"])
    n_cal = int(rng.integers(1, 4000))
    floor = describe_floor(n_cal, alpha, share, 4)
    base_rate = float(rng.random())
    if kind == "certified":
        cleared = int(rng.integers(0, n_cal + 1))
        errors = int(rng.integers(0, cleared + 1))
        threshold: float | None = float(rng.choice(GRID))
        status = CertStatus.CERTIFIED
    else:
        cleared = errors = 0
        threshold = None
        status = {
            "n": CertStatus.UNCERTIFIABLE_N,
            "rate": CertStatus.UNCERTIFIABLE_RATE,
            "data": CertStatus.UNCERTIFIABLE_DATA,
        }[str(kind)]
    return RoleCertificate(
        role=role,
        alpha=alpha,
        delta_share=share,
        n_cal=n_cal,
        n_cleared_at_threshold=cleared,
        errors_at_threshold=errors,
        threshold=threshold,
        status=status,
        floor_alpha=floor.floor_alpha,
        n_needed=floor.n_needed,
        base_error_rate=base_rate,
        min_hold_fraction=min_hold_fraction(base_rate, alpha),
        risk_definition=BASE.risk,
    )


def random_certificate(rng: np.random.Generator, index: int) -> Certificate:
    count = int(rng.integers(1, len(ALL_ROLES) + 1))
    picked = sorted(int(i) for i in rng.choice(len(ALL_ROLES), size=count, replace=False))
    roles = [ALL_ROLES[i] for i in picked]
    share = BASE.delta / count
    budgets = BASE.roles.as_mapping()
    entries = {r: random_role_certificate(rng, r, budgets[r].alpha, share) for r in roles}
    cert = fx.seal(f"01RANDOM{index:018d}", entries, BASE)
    lifecycle = rng.random()
    if lifecycle < 0.15:
        cert = cert.with_status(CertStatus.EXPIRED, "horizon reached")
    elif lifecycle < 0.30:
        cert = cert.with_status(CertStatus.RECERTIFY, "shift on a role")
    if rng.random() < 0.05:
        cert = replace(cert, content_hash="f" * 64)
    return cert


def random_call(rng: np.random.Generator, cert: Certificate, index: int) -> ScoredCall:
    count = int(rng.integers(1, 5))
    arguments: list[ScoredArgument] = []
    for i in range(count):
        role = ALL_ROLES[int(rng.integers(0, len(ALL_ROLES)))]
        entry = cert.roles.get(role)
        draw = rng.random()
        if entry is not None and entry.threshold is not None and draw < 0.30:
            score = entry.threshold
        elif entry is not None and entry.threshold is not None and draw < 0.45:
            score = max(0.0, entry.threshold - 1e-9)
        elif draw < 0.60:
            score = float(rng.choice(GRID))
        else:
            score = float(rng.random())
        channel_count = int(rng.integers(0, 4))
        chosen = sorted(
            int(j) for j in rng.choice(len(CHANNELS), size=channel_count, replace=False)
        )
        channels = {CHANNELS[j]: float(rng.random()) for j in chosen}
        arguments.append(
            ScoredArgument(Argument(f"arg{i}", role, "0" * 64, "string"), channels, score)
        )
    return ScoredCall(
        call_id=f"01RANDOMCALL{index:014d}",
        tool_name="random_tool",
        tool_schema_hash="0" * 64,
        arguments=tuple(arguments),
        context_hash="0" * 64,
    )


def random_triples(count: int) -> list[tuple[ScoredCall, Certificate, ClearanceConfig]]:
    rng = np.random.default_rng(seed_from("test_engine determinism"))
    triples: list[tuple[ScoredCall, Certificate, ClearanceConfig]] = []
    for index in range(count):
        cert = random_certificate(rng, index)
        call = random_call(rng, cert, index)
        config = CONFIGS[0] if rng.random() < 0.7 else CONFIGS[int(rng.integers(1, len(CONFIGS)))]
        triples.append((call, cert, config))
    return triples


def decide_bytes(call: ScoredCall, cert: Certificate, config: ClearanceConfig) -> tuple[str, bytes]:
    """('ok', decision json) or ('raise', type and message)."""
    try:
        decision = decide(call, cert, config)
    except LatticeError as exc:
        return "raise", f"{type(exc).__name__}:{exc.rule_id}:{exc}".encode()
    return "ok", canonical_json(decision.to_json()).encode()


def check_hard_rules(call: ScoredCall, cert: Certificate, config: ClearanceConfig) -> None:
    """Hard Rules 2 and 4, and the raise preconditions, checked independently of the lattice."""
    gate = GateConfig.from_config(config)
    present = sorted(call.roles_present, key=lambda r: r.value)
    unknown = [r for r in present if r not in cert]
    drift = (
        gate.channel_config_hash != cert.channel_config_hash
        or gate.role_assignment_hash != cert.role_assignment_hash
    )
    try:
        decision = decide(call, cert, config)
    except CertificateHashError:
        assert not cert.verify_hash()
        return
    except ConfigDriftError:
        assert cert.verify_hash()
        assert drift
        return
    except UnknownRoleError:
        assert cert.verify_hash()
        assert not drift
        assert unknown
        return
    assert cert.verify_hash()
    assert not drift
    assert not unknown
    entries = [cert.roles[r] for r in present]
    uncertifiable = [e for e in entries if not e.certified]
    scores = {
        r: min(a.score for a in call.arguments if a.role is r and a.score is not None)
        for r in present
    }
    all_clear = all(
        e.certified and e.threshold is not None and scores[e.role] >= e.threshold for e in entries
    )
    if not cert.in_force:
        assert decision.verdict is Verdict.HOLD
        assert decision.rule_id == "cert_expired"
    elif uncertifiable:
        assert decision.verdict is Verdict.UNCERTIFIABLE  # Hard Rule 2
        assert decision.rule_id == "role_uncertifiable"
    elif all_clear:
        assert decision.verdict is Verdict.CLEAR  # Hard Rule 4
        assert decision.rule_id == "all_clear"
    else:
        assert decision.verdict is Verdict.HOLD
        assert decision.rule_id == "role_below_threshold"
    if decision.verdict is Verdict.CLEAR:
        assert all_clear
        assert cert.in_force
        assert not uncertifiable


@pytest.mark.mandatory
def test_five_thousand_random_triples_decide_identically_with_no_side_effects() -> None:
    triples = random_triples(TRIPLES)
    outcomes: dict[str, int] = {}
    with forbid_side_effects():
        for call, cert, config in triples:
            first = decide_bytes(call, cert, config)
            second = decide_bytes(call, cert, config)
            assert first == second
            # a structurally equal but distinct certificate object decides identically too
            clone = Certificate.from_json(cert.to_json()) if cert.verify_hash() else cert
            assert decide_bytes(call, clone, config) == first
            if first[0] == "ok":
                key = str(json.loads(first[1])["rule_id"])
            else:
                key = first[1].split(b":")[1].decode()
            outcomes[key] = outcomes.get(key, 0) + 1
    for call, cert, config in triples:
        check_hard_rules(call, cert, config)
    assert len(triples) == TRIPLES
    assert set(outcomes) == {
        "cert_hash_mismatch",
        "config_drift",
        "unknown_role",
        "cert_expired",
        "role_uncertifiable",
        "role_below_threshold",
        "all_clear",
    }, outcomes
    assert all(n >= 50 for n in outcomes.values()), outcomes


# -----------------------------------------------------------------------------------
# Hypothesis over the demo certificate
# -----------------------------------------------------------------------------------

DEMO1 = fx.demo1()
ROLE_NAMES = sorted(r.value for r in DEMO1.roles)


@st.composite
def demo_calls(draw: st.DrawFn) -> ScoredCall:
    count = draw(st.integers(min_value=1, max_value=5))
    arguments = []
    for i in range(count):
        role = ArgumentRole(draw(st.sampled_from(ROLE_NAMES)))
        threshold = DEMO1.roles[role].threshold
        assert threshold is not None
        score = draw(
            st.one_of(
                st.just(threshold),
                st.just(0.0),
                st.just(1.0),
                st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
            )
        )
        arguments.append(ScoredArgument(Argument(f"a{i}", role, "0" * 64, "string"), {}, score))
    return ScoredCall("01HYPOTHESIS", "tool", "0" * 64, tuple(arguments), "0" * 64)


@given(call=demo_calls())
@settings(max_examples=300, deadline=None)
def test_hypothesis_decisions_are_deterministic_and_obey_the_rules(call: ScoredCall) -> None:
    with forbid_side_effects():
        first = decide(call, DEMO1, BASE)
        second = decide(call, DEMO1, BASE)
    assert first == second
    assert canonical_json(first.to_json()) == canonical_json(second.to_json())
    expected_clear = all(
        a.score is not None and a.score >= (DEMO1.roles[a.role].threshold or 2.0)
        for a in call.arguments
    )
    assert (first.verdict is Verdict.CLEAR) == expected_clear
    assert first.rule_id == ("all_clear" if expected_clear else "role_below_threshold")


# -----------------------------------------------------------------------------------
# assemble() and compose
# -----------------------------------------------------------------------------------


def _call(*args: tuple[str, ArgumentRole, float | None, dict[str, float]]) -> ScoredCall:
    return ScoredCall(
        "01CALL",
        "tool",
        "0" * 64,
        tuple(ScoredArgument(Argument(n, r, "0" * 64, "string"), ch, s) for n, r, s, ch in args),
        "0" * 64,
    )


def test_unscored_argument_raises_instead_of_counting_as_zero() -> None:
    call = _call(("to", ArgumentRole.TARGET, None, {}))
    with pytest.raises(AssumptionViolationError, match="no combined score"):
        decide(call, DEMO1, BASE)


def test_weakest_channel_is_the_lowest_score_first_by_name_on_ties() -> None:
    call = _call(
        ("b_arg", ArgumentRole.TARGET, 0.5, {"schema": 0.2, "grounding": 0.9}),
        ("a_arg", ArgumentRole.TARGET, 0.6, {"agreement": 0.2, "schema": 1.0}),
    )
    ev = assemble(call, DEMO1, BASE).per_role[ArgumentRole.TARGET]
    assert ev.score == 0.5
    assert ev.arguments == ("a_arg", "b_arg")
    assert ev.weakest is not None
    assert (ev.weakest.argument, ev.weakest.channel, ev.weakest.score) == (
        "a_arg",
        "agreement",
        0.2,
    )
    none = assemble(_call(("x", ArgumentRole.CONTENT, 0.7, {})), DEMO1, BASE)
    assert none.per_role[ArgumentRole.CONTENT].weakest is None


def test_gate_config_coercion() -> None:
    gate = GateConfig.from_config(BASE)
    assert GateConfig.of(gate) is gate
    assert GateConfig.of(BASE) == gate
    assert gate.channel_config_hash == BASE.channel_config_hash()


def test_action_level_bound() -> None:
    assert action_level_bound(DEMO1, [ArgumentRole.TARGET]) == pytest.approx(0.010)
    assert action_level_bound(
        DEMO1, [ArgumentRole.TARGET, ArgumentRole.CONTENT, ArgumentRole.TARGET]
    ) == pytest.approx(0.060)
    demo3 = fx.demo3()
    assert action_level_bound(demo3, [ArgumentRole.TARGET, ArgumentRole.CREDENTIAL]) is None
    with pytest.raises(UnknownRoleError):
        action_level_bound(DEMO1, [ArgumentRole.COMMAND])
    with pytest.raises(AssumptionViolationError, match="no roles"):
        action_level_bound(DEMO1, [])
    # the union bound is capped at 1
    loose = {role: replace(rc, alpha=0.6) for role, rc in DEMO1.roles.items()}
    capped = replace(DEMO1, roles=loose).seal()
    assert action_level_bound(capped, list(loose)) == 1.0

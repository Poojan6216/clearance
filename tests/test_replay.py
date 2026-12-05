"""Phase 4.6: replay re-derives every verdict; a changed lattice is caught on the first call."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from clearance.cli import app
from clearance.config import ClearanceConfig
from clearance.exit_codes import ExitCode
from clearance.gate import lattice
from clearance.ledger.log import Ledger, LedgerRecord, RecordKind
from clearance.ledger.replay import (
    CertificateStore,
    ReplayDivergenceError,
    ReplayError,
    replay_ledger,
)
from clearance.model.certificate import Certificate, CertStatus, new_cert_id
from clearance.model.verdict import Verdict
from clearance.roles.assign import RoleAssigner
from clearance.runtime.capture import capture_file
from clearance.runtime.certify import certify_ledger
from clearance.runtime.gate_run import GateOutcome, gate_trace
from clearance.runtime.label import label_ledger, read_labels
from tests.fixtures.configs import base_config
from tests.test_label_certify import FIXED, synthetic_trace, value_channels, write_labels

runner = CliRunner()
CUTOFFS = {"to": 0.30, "token": 0.35, "body": 0.25}
"""Below these an argument is wrong; above, right. Clean separation, so every role certifies."""


def separable_config() -> ClearanceConfig:
    """The base configuration with a credential budget 2,000 calibration runs can reach."""
    return base_config(**{"credential: { alpha: 0.005 }": "  credential: { alpha: 0.020 }"})


@dataclass
class GatedLedger:
    ledger: Ledger
    config: ClearanceConfig
    certs_dir: Path
    certificate_path: Path
    certificate: Certificate
    outcomes: tuple[GateOutcome, ...]
    live_labels: Path
    n_calibration: int


def build_gated_ledger(
    root: Path,
    *,
    n_gated: int,
    n_calibration: int = 2000,
    clock: Callable[[], datetime] | None = None,
) -> GatedLedger:
    """Capture (scored) → label → certify → gate ``n_gated`` fresh calls, all into one ledger."""
    config = separable_config()
    root.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(root / "ledger.jsonl", clock=clock or (lambda: FIXED))
    assigner = RoleAssigner(config.role_assignment)
    calibration = root / "calibration.jsonl"
    labels = synthetic_trace(calibration, n_calibration, seed=0, prefix="01JCAL", cutoffs=CUTOFFS)
    capture_file(
        calibration, ledger=ledger, assigner=assigner, channels=value_channels(), config=config
    )
    label_ledger(
        read_labels(write_labels(root / "calibration-labels.jsonl", labels)),
        ledger,
        source="calibration-labels.jsonl",
    )
    certs_dir = root / "certs"
    cert_id = new_cert_id()
    certified = certify_ledger(
        ledger, config, out=certs_dir / f"{cert_id}.v1.json", cert_id=cert_id
    )
    live = root / "live.jsonl"
    live_labels = synthetic_trace(live, n_gated, seed=1, prefix="01JLIV", cutoffs=CUTOFFS)
    summary = gate_trace(
        live,
        certified.path,
        config,
        ledger=ledger,
        write=lambda _: None,
        channels=value_channels,
    )
    return GatedLedger(
        ledger=ledger,
        config=config,
        certs_dir=certs_dir,
        certificate_path=certified.path,
        certificate=certified.certificate,
        outcomes=summary.outcomes,
        live_labels=write_labels(root / "live-labels.jsonl", live_labels),
        n_calibration=n_calibration,
    )


@pytest.fixture(scope="module")
def gated(tmp_path_factory: pytest.TempPathFactory) -> GatedLedger:
    return build_gated_ledger(tmp_path_factory.mktemp("replay"), n_gated=2000)


def verdict_records(ledger: Ledger) -> list[LedgerRecord]:
    return [r for r in ledger if r.kind is RecordKind.VERDICT]


def test_the_fixture_certifies_every_role_and_decides_both_ways(gated: GatedLedger) -> None:
    assert all(rc.certified for rc in gated.certificate.roles.values())
    counts = Counter(o.verdict for o in gated.outcomes)
    assert set(counts) == {"clear", "hold"}, counts
    assert counts["clear"] > 100
    assert counts["hold"] > 100


@pytest.mark.mandatory
def test_replay_reproduces_every_verdict_on_a_2000_call_ledger(gated: GatedLedger) -> None:
    started = time.perf_counter()
    summary = replay_ledger(gated.ledger, certs_dir=gated.certs_dir)
    elapsed = time.perf_counter() - started
    assert summary.verdicts == 2000
    assert dict(summary.by_verdict) == dict(Counter(o.verdict for o in gated.outcomes))
    assert summary.certificates == ((gated.certificate.cert_id, 1),)
    assert summary.rebuilt_from_certificate == 0
    assert "every verdict re-derived identically" in summary.describe()
    print(f"\nreplay of 2000 verdicts: {elapsed:.2f}s")


@pytest.mark.mandatory
def test_a_changed_lattice_constant_fails_naming_the_first_divergent_call(
    gated: GatedLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rule 6 (below threshold → HOLD) is flipped to CLEAR: the first recorded HOLD diverges."""
    flipped = tuple(
        replace(rule, outcome=Verdict.CLEAR) if rule.rule_id == "role_below_threshold" else rule
        for rule in lattice.RULES
    )
    monkeypatch.setattr(lattice, "RULES", flipped)
    first_hold = next(r for r in verdict_records(gated.ledger) if r.verdict == "hold")
    assert first_hold.call is not None
    with pytest.raises(ReplayDivergenceError) as info:
        replay_ledger(gated.ledger, certs_dir=gated.certs_dir)
    exc = info.value
    assert exc.seq == first_hold.seq
    assert exc.call_id == first_hold.call.call_id
    assert exc.recorded == ("hold", "role_below_threshold", 1)
    assert exc.derived == ("clear", "role_below_threshold", 0)
    assert first_hold.call.call_id in str(exc)
    assert "Hard Rule 7" in str(exc)


def test_replay_refuses_a_certificate_file_that_is_not_the_one_that_decided(
    gated: GatedLedger, tmp_path: Path
) -> None:
    altered_dir = tmp_path / "certs"
    altered_dir.mkdir()
    altered = gated.certificate.with_status(CertStatus.EXPIRED, "edited after the fact")
    altered.save(altered_dir / gated.certificate_path.name)
    with pytest.raises(ReplayError, match="not the one that decided"):
        replay_ledger(gated.ledger, store=CertificateStore(altered_dir, {}))
    with pytest.raises(ReplayError, match="not on disk"):
        replay_ledger(gated.ledger, store=CertificateStore(tmp_path / "empty", {}))
    # The recorded path is tried after --certs-dir, so a wrong directory still replays when the
    # file the ledger named is where it said.
    summary = replay_ledger(gated.ledger, certs_dir=tmp_path / "elsewhere")
    assert summary.verdicts == 2000


def test_replay_cli(gated: GatedLedger, monkeypatch: pytest.MonkeyPatch, repo_root: Path) -> None:
    args = [
        "--config",
        str(repo_root / "clearance.yaml.example"),
        "replay",
        "--ledger",
        str(gated.ledger.path),
        "--certs-dir",
        str(gated.certs_dir),
    ]
    ok = runner.invoke(app, args)
    assert ok.exit_code == 0, ok.output
    assert "replayed 2000 verdict(s)" in ok.output

    flipped = tuple(
        replace(rule, outcome=Verdict.CLEAR) if rule.rule_id == "role_below_threshold" else rule
        for rule in lattice.RULES
    )
    monkeypatch.setattr(lattice, "RULES", flipped)
    bad = runner.invoke(app, args)
    assert bad.exit_code == ExitCode.ERROR
    assert "replay diverged at ledger record" in bad.output


def test_replay_without_configuration_hashes_falls_back_to_the_certificate(tmp_path: Path) -> None:
    """A verdict recorded before the hashes were part of the record replays under the
    certificate's own binding, and the summary says so."""
    gated_small = build_gated_ledger(tmp_path / "small", n_gated=5, n_calibration=2000)
    stripped = Ledger(tmp_path / "stripped.jsonl", clock=lambda: datetime(2026, 12, 5, tzinfo=UTC))
    from clearance.ledger.log import LedgerEntry

    entries = []
    for record in gated_small.ledger:
        meta = {
            k: v
            for k, v in record.meta.items()
            if k not in ("channel_config_hash", "role_assignment_hash")
        }
        entries.append(
            LedgerEntry(
                record.kind,
                record.call,
                record.certificate_id,
                record.verdict,
                record.rule_id,
                meta,
            )
        )
    stripped.append_many(entries)
    summary = replay_ledger(stripped, certs_dir=gated_small.certs_dir)
    assert summary.verdicts == 5
    assert summary.rebuilt_from_certificate == 5
    assert "replayed under the certificate's own binding" in summary.describe()

"""Phase 4.6: recertify needs a reason and writes the next version; provision answers per role."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from clearance.cli import app
from clearance.exit_codes import ExitCode
from clearance.ledger.log import RecordKind
from clearance.model.calls import ArgumentRole
from clearance.model.certificate import Certificate
from clearance.runtime.certify import (
    CertifyError,
    certify_ledger,
    latest_certificate_record,
    load_recorded_certificate,
    recertify_ledger,
)
from clearance.runtime.label import label_ledger, read_labels
from clearance.runtime.provisioning import (
    ProvisionError,
    ShareBasis,
    provision_roles,
    render_provision,
)
from tests.fixtures.configs import base_config
from tests.test_replay import GatedLedger, build_gated_ledger

runner = CliRunner()


@pytest.fixture
def gated(tmp_path: Path) -> GatedLedger:
    return build_gated_ledger(tmp_path / "g", n_gated=40, n_calibration=2000)


def cli(gated: GatedLedger, *args: str, config: Path) -> list[str]:
    return [
        "--config",
        str(config),
        *args,
        "--ledger",
        str(gated.ledger.path),
        "--certs-dir",
        str(gated.certs_dir),
    ]


# --- recertify --------------------------------------------------------------------------------


def test_certify_twice_is_refused_and_points_at_recertify(gated: GatedLedger) -> None:
    with pytest.raises(CertifyError, match=r"already holds certificate .*recertify --reason"):
        certify_ledger(gated.ledger, gated.config, out=gated.certs_dir / "again.json")
    assert not (gated.certs_dir / "again.json").exists()


def test_recertify_needs_a_reason(gated: GatedLedger) -> None:
    with pytest.raises(CertifyError, match="needs --reason"):
        recertify_ledger(gated.ledger, gated.config, reason="   ", certs_dir=gated.certs_dir)
    before = gated.ledger.verify().records
    assert gated.ledger.verify().records == before
    assert sorted(p.name for p in gated.certs_dir.iterdir()) == [gated.certificate_path.name]


def test_recertify_writes_the_next_version_and_records_the_supersession(
    gated: GatedLedger,
) -> None:
    v1_bytes = gated.certificate_path.read_bytes()
    # The gated calls get audited: their labels join the calibration data for v2.
    label_ledger(read_labels(gated.live_labels), gated.ledger, source="live-labels.jsonl")
    certified = recertify_ledger(
        gated.ledger, gated.config, reason="40 gated calls audited", certs_dir=gated.certs_dir
    )
    v2 = certified.certificate
    assert v2.cert_id == gated.certificate.cert_id
    assert v2.version == 2
    assert v2.content_hash != gated.certificate.content_hash
    assert certified.path == gated.certs_dir / f"{v2.cert_id}.v2.json"
    assert certified.data.n_calls == gated.n_calibration + 40
    assert gated.certificate_path.read_bytes() == v1_bytes, "v1 was rewritten"
    assert Certificate.load(gated.certificate_path).status.value == "certified"

    record = latest_certificate_record(gated.ledger)
    assert record is not None
    assert record.kind is RecordKind.CERTIFICATE
    assert record.certificate_id == v2.cert_id
    assert record.meta["version"] == 2
    assert record.meta["reason"] == "40 gated calls audited"
    assert record.meta["supersedes_version"] == 1
    assert record.meta["supersedes_hash"] == gated.certificate.content_hash
    assert load_recorded_certificate(record, certs_dir=gated.certs_dir).content_hash == (
        v2.content_hash
    )
    from clearance.runtime.certify import render_certify_table

    assert "supersedes v1" in render_certify_table(certified)

    # a third version chains from the second
    certified3 = recertify_ledger(
        gated.ledger, gated.config, reason="again", certs_dir=gated.certs_dir
    )
    assert certified3.certificate.version == 3
    assert certified3.record.meta["supersedes_hash"] == v2.content_hash


def test_recertify_refuses_to_overwrite_an_existing_file(gated: GatedLedger) -> None:
    target = gated.certs_dir / "taken.json"
    target.write_text("{}", encoding="utf-8")
    with pytest.raises(CertifyError, match="never overwritten"):
        recertify_ledger(
            gated.ledger, gated.config, reason="x", out=target, certs_dir=gated.certs_dir
        )
    assert target.read_text(encoding="utf-8") == "{}"


def test_load_recorded_certificate_checks_the_recorded_hash(gated: GatedLedger) -> None:
    record = latest_certificate_record(gated.ledger)
    assert record is not None
    altered = gated.certificate.with_status(gated.certificate.status.__class__.EXPIRED, "edited")
    other_dir = gated.certs_dir.parent / "other"
    other_dir.mkdir()
    altered.save(other_dir / gated.certificate_path.name)
    # the record's own path still points at the untouched v1, so that wins
    assert load_recorded_certificate(record, certs_dir=other_dir).content_hash == (
        gated.certificate.content_hash
    )
    gated.certificate_path.unlink()
    with pytest.raises(CertifyError, match="not the one that was certified"):
        load_recorded_certificate(record, certs_dir=other_dir)


def test_recertify_cli_requires_reason_and_then_supersedes(
    gated: GatedLedger, repo_root: Path, tmp_path: Path
) -> None:
    config = tmp_path / "clearance.yaml"
    from tests.fixtures.configs import BASE_CONFIG_TEXT

    config.write_text(
        BASE_CONFIG_TEXT.replace("credential: { alpha: 0.005 }", "credential: { alpha: 0.020 }"),
        encoding="utf-8",
    )
    missing = runner.invoke(app, cli(gated, "recertify", config=config))
    assert missing.exit_code == ExitCode.ERROR, missing.output
    assert "needs --reason" in missing.output
    assert sorted(p.name for p in gated.certs_dir.iterdir()) == [gated.certificate_path.name]

    done = runner.invoke(app, cli(gated, "recertify", "--reason", "quarterly", config=config))
    assert done.exit_code == 0, done.output
    assert "supersedes v1" in done.output
    assert (gated.certs_dir / f"{gated.certificate.cert_id}.v2.json").exists()


# --- provision --------------------------------------------------------------------------------


def test_provision_answers_per_role_from_the_ledger(gated: GatedLedger) -> None:
    items, ignored = provision_roles(gated.config, ledger=gated.ledger)
    assert [item.role for item in items] == list(ArgumentRole)
    by_role = {item.role: item for item in items}
    for role in (ArgumentRole.TARGET, ArgumentRole.CREDENTIAL, ArgumentRole.CONTENT):
        item = by_role[role]
        assert item.n == gated.n_calibration
        assert item.n_wrong > 0
        assert item.share_basis is ShareBasis.ALLOCATED
        assert item.share_roles == 3
        assert item.delta_share == pytest.approx(gated.config.delta / 3)
        assert "observed pairs" in item.source_note
        assert item.provision.n_now == gated.n_calibration
    for role in (ArgumentRole.COMMAND, ArgumentRole.SELECTOR, ArgumentRole.CONTROL):
        item = by_role[role]
        assert item.n == 0
        assert item.share_roles == 4, "the role joins the three with data"
        assert item.delta_share == pytest.approx(gated.config.delta / 4)
        assert "floor only" in item.source_note
        assert item.provision.more_needed_floor == item.provision.n_floor
    assert ignored.total == 0
    text = render_provision(items, ignored)
    assert "Floor: minimum" in text
    assert text.count("\n\n") >= 5


def test_provision_with_given_alpha_delta_and_an_assumed_scorer(tmp_path: Path) -> None:
    config = base_config()
    items, _ = provision_roles(
        config,
        roles=[ArgumentRole.CREDENTIAL],
        alpha=0.005,
        delta=0.05,
        base_rate=0.02,
        auroc=0.9,
    )
    (item,) = items
    assert item.alpha == 0.005
    assert item.delta_share == 0.05
    assert item.share_basis is ShareBasis.GIVEN
    assert "assumed base rate 0.02" in item.source_note
    assert item.provision.n_floor > 0
    assert item.provision.n_expected is None or item.provision.n_expected >= item.provision.n_floor
    with pytest.raises(ProvisionError, match="both --base-rate and --auroc"):
        provision_roles(config, base_rate=0.02)
    with pytest.raises(ProvisionError, match="--alpha must be"):
        provision_roles(config, alpha=1.5)


def test_provision_counts_what_it_had_to_leave_out(tmp_path: Path) -> None:
    from clearance.ledger.log import Ledger
    from clearance.roles.assign import RoleAssigner
    from clearance.runtime.capture import capture_file
    from tests.test_label_certify import synthetic_trace, write_labels

    config = base_config()
    trace = tmp_path / "t.jsonl"
    labels = synthetic_trace(trace, 4)
    ledger = Ledger(tmp_path / "ledger.jsonl")
    capture_file(trace, ledger=ledger, assigner=RoleAssigner(config.role_assignment))  # unscored
    label_ledger(read_labels(write_labels(tmp_path / "l.jsonl", labels)), ledger, source="l")
    items, ignored = provision_roles(config, ledger=ledger)
    assert ignored.unscored == 12
    assert all(item.n == 0 for item in items)
    assert "12 labelled argument(s) left out" in render_provision(items, ignored)


def test_provision_cli(gated: GatedLedger, repo_root: Path, tmp_path: Path) -> None:
    example = repo_root / "clearance.yaml.example"
    no_ledger = runner.invoke(
        app,
        [
            "--config",
            str(example),
            "provision",
            "--role",
            "credential",
            "--alpha",
            "0.005",
            "--delta",
            "0.05",
            "--ledger",
            str(tmp_path / "absent.jsonl"),
        ],
    )
    assert no_ledger.exit_code == 0, no_ledger.output
    assert (
        "credential: α 0.005, δ share 0.05 (given), 0 labelled (0 wrong); no observed pairs "
        "and no assumed scorer: floor only"
    ) in no_ledger.output
    assert "Floor: minimum" in no_ledger.output
    assert "no ledger at" in no_ledger.output

    as_json = runner.invoke(
        app,
        ["--config", str(example), "provision", "--json", "--ledger", str(gated.ledger.path)],
    )
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output[as_json.output.index("{") :])
    assert [r["role"] for r in payload["roles"]] == [r.value for r in ArgumentRole]
    assert payload["roles"][0]["provision"]["floor"]["n_floor"] > 0

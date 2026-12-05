"""Phase 4.6: the report counts what the ledger says and renders it three ways."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from clearance.cli import app
from clearance.report.markdown import render_markdown, render_results_fragment, render_text
from clearance.runtime.certify import recertify_ledger
from clearance.runtime.label import label_ledger, read_labels
from clearance.runtime.report_run import ReportError, parse_window, summarize_ledger
from tests.test_replay import GatedLedger, build_gated_ledger

runner = CliRunner()


@pytest.fixture
def gated(tmp_path: Path) -> GatedLedger:
    return build_gated_ledger(tmp_path / "g", n_gated=60, n_calibration=2000)


def test_parse_window() -> None:
    assert parse_window("all") is None
    assert parse_window("30d") == timedelta(days=30)
    assert parse_window("24h") == timedelta(hours=24)
    assert parse_window("2w") == timedelta(weeks=2)
    for bad in ("30", "3m", "0d", "yesterday"):
        with pytest.raises(ReportError):
            parse_window(bad)


def test_report_counts_verdicts_holds_and_audits(gated: GatedLedger) -> None:
    counts = Counter(o.verdict for o in gated.outcomes)
    report = summarize_ledger(gated.ledger, certs_dir=gated.certs_dir)
    assert dict(report.verdicts) == dict(counts)
    assert report.decided == 60
    assert report.refused == 0
    assert report.automation_rate == pytest.approx(counts["clear"] / 60)
    assert report.review_load == pytest.approx(counts["hold"] / 60)
    assert report.held_by_rule == {"role_below_threshold": counts["hold"]}
    assert report.held_by_role is not None
    assert set(report.held_by_role) <= {"target", "credential", "content"}
    assert sum(report.held_by_role.values()) >= counts["hold"]
    assert report.captures == gated.n_calibration
    assert report.labels == gated.n_calibration * 3
    assert report.audited_cleared == 0
    assert report.unaudited_cleared == counts["clear"]
    assert report.realized_error is None
    (use,) = report.certificates
    assert use.cert_id == gated.certificate.cert_id
    assert use.version == 1
    assert use.verdicts == 60
    assert use.status == "certified"
    assert set(use.certified_roles) == {"target", "credential", "content"}
    assert use.superseded_by is None
    assert report.problems == ()
    (certification,) = report.certifications
    assert certification.reason == "initial certification"

    # The gated calls get audited. Target and credential certified at thresholds at or above
    # their clean cutoffs, so no CLEARed action has either wrong; content certified at α = 0.05
    # with a threshold a little below its cutoff (the budget tolerates that), so the only wrong
    # CLEARed actions are wrong in the body. The held actions carry the rest of the errors.
    labels = read_labels(gated.live_labels)
    label_ledger(labels, gated.ledger, source="live")
    audited = summarize_ledger(gated.ledger, certs_dir=gated.certs_dir)
    assert audited.audited_cleared == counts["clear"]
    assert audited.unaudited_cleared == 0
    assert audited.realized_error is not None
    assert audited.audited_decided == 60
    truth = {(label.call_id, label.argument): label.correct for label in labels}
    cleared_ids = [o.call_id for o in gated.outcomes if o.verdict == "clear"]
    assert all(truth[(cid, "to")] and truth[(cid, "token")] for cid in cleared_ids)
    wrong_bodies = sum(not truth[(cid, "body")] for cid in cleared_ids)
    assert audited.cleared_wrong == wrong_bodies
    assert audited.decided_wrong > audited.cleared_wrong
    assert audited.base_error_among_audited is not None
    assert audited.base_error_among_audited > audited.realized_error


def test_report_flags_a_superseded_certificate(gated: GatedLedger) -> None:
    recertify_ledger(gated.ledger, gated.config, reason="routine", certs_dir=gated.certs_dir)
    report = summarize_ledger(gated.ledger, certs_dir=gated.certs_dir)
    (use,) = report.certificates
    assert use.superseded_by == 2
    assert any("superseded by v2" in problem for problem in report.problems)
    assert len(report.certifications) == 2
    assert report.certifications[1].supersedes_version == 1
    assert report.certifications[1].reason == "routine"
    text = render_text(report)
    assert "PROBLEM: certificate" in text
    assert "supersedes v1; routine" in text


def test_report_window_is_relative_to_the_newest_record(tmp_path: Path) -> None:
    ticks = iter(range(100_000))
    start = datetime(2026, 12, 1, tzinfo=UTC)

    def clock() -> datetime:
        return start + timedelta(minutes=next(ticks))

    gated = build_gated_ledger(tmp_path / "g", n_gated=30, n_calibration=2000, clock=clock)
    everything = summarize_ledger(gated.ledger, window="all", certs_dir=gated.certs_dir)
    recent = summarize_ledger(gated.ledger, window="1h", certs_dir=gated.certs_dir)
    assert everything.records_in_window == everything.records_total
    assert recent.records_in_window < everything.records_total
    assert recent.records_in_window <= 61
    assert recent.window.since is not None
    assert recent.window.until == everything.window.until
    assert recent.decided <= 30
    assert recent.captures == 0, "the captures are hours older than the newest verdict"
    with pytest.raises(ReportError, match="--window must be"):
        summarize_ledger(gated.ledger, window="soon", certs_dir=gated.certs_dir)


def test_renderers(gated: GatedLedger) -> None:
    report = summarize_ledger(gated.ledger, certs_dir=gated.certs_dir)
    text = render_text(report)
    assert text.startswith("clearance report — ")
    assert "automation rate at certified budgets:" in text
    assert "held below threshold, by role:" in text
    assert "certificates that decided:" in text
    assert 'baseline "review everything"' in text
    markdown = render_markdown(report)
    assert markdown.startswith("## Clearance report")
    assert "| metric | value |" in markdown
    assert f"`{gated.certificate.cert_id} v1`" in markdown
    assert "nothing is estimated" in markdown
    fragment = render_results_fragment(report)
    assert fragment.count("\n") == 2
    assert fragment.splitlines()[0].startswith("| ledger | window | decided |")
    assert f"| {report.decided} | {report.cleared} | {report.held} |" in fragment


def test_report_cli_writes_markdown(gated: GatedLedger, repo_root: Path, tmp_path: Path) -> None:
    out = tmp_path / "report.md"
    result = runner.invoke(
        app,
        [
            "--config",
            str(repo_root / "clearance.yaml.example"),
            "report",
            "--ledger",
            str(gated.ledger.path),
            "--certs-dir",
            str(gated.certs_dir),
            "--format",
            "markdown",
            "--window",
            "7d",
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert f"wrote {out}" in result.output
    assert out.read_text(encoding="utf-8").startswith("## Clearance report")
    bad = runner.invoke(
        app,
        [
            "--config",
            str(repo_root / "clearance.yaml.example"),
            "report",
            "--ledger",
            str(gated.ledger.path),
            "--format",
            "pdf",
        ],
    )
    assert bad.exit_code == 3
    assert "--format must be one of" in bad.output
    empty = runner.invoke(
        app,
        [
            "--config",
            str(repo_root / "clearance.yaml.example"),
            "report",
            "--ledger",
            str(tmp_path / "nothing.jsonl"),
        ],
    )
    assert empty.exit_code == 3
    assert "nothing to report" in empty.output

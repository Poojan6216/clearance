"""Phase 4.5 Verify: ``init → capture → label → certify → gate`` completes on the fixture data.

The whole path runs through the CLI in a fresh directory, exactly as a first user would run it,
against the prior-auth corpus (1,400 calls, 7,200 labels) and the fixture trace. Wall-clock is
measured and must stay under ten minutes. The spec excludes model latency, so the generated
configuration is edited the way a user without a local model would edit it: the agreement
channel is dropped and the embedder is removed, which leaves schema, allowlist and exact-match
grounding. Nothing else about the generated configuration changes.
"""

from __future__ import annotations

import re
import time
from collections import Counter
from pathlib import Path

import pytest
from typer.testing import CliRunner

from clearance.cli import app
from clearance.exit_codes import ExitCode
from clearance.ledger.log import Ledger, RecordKind
from clearance.model.certificate import Certificate

runner = CliRunner()
TRACE = Path(__file__).parent / "fixtures" / "traces" / "priorauth-calls.jsonl"
BUDGET_SECONDS = 600.0


def without_model_channels(text: str) -> str:
    """Drop what needs a local model from a generated ``clearance.yaml``."""
    text = re.sub(r",\s*agreement\]", "]", text)
    # Roles whose only default channel needs the checker (Phase 3 Gate): control keeps the
    # model-free allow-list channel so the configuration-error step below is still exercised.
    text = re.sub(r"control:(\s*)\[agreement\]", r"control:\1[allowlist]", text)
    text = re.sub(r"\[agreement\]", "[schema]", text)
    text = re.sub(r"\n  embedder:\n(?:    .*\n)+", "\n", text)
    assert "agreement" not in re.sub(r"#.*", "", text)
    assert "embedder" not in re.sub(r"#.*", "", text)
    return text


@pytest.mark.mandatory
def test_first_use_path_completes_within_ten_minutes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, repo_root: Path
) -> None:
    corpus = repo_root / "bench" / "real" / "priorauth" / "data"
    monkeypatch.chdir(tmp_path)
    started = time.perf_counter()
    laps: dict[str, float] = {}

    def lap(name: str) -> None:
        laps[name] = time.perf_counter() - started - sum(laps.values())

    init = runner.invoke(app, ["init", "--dir", str(tmp_path)])
    assert init.exit_code == 0, init.output
    config_path = tmp_path / "clearance.yaml"
    config_path.write_text(without_model_channels(config_path.read_text()), encoding="utf-8")
    cfg = ["--config", str(config_path)]
    lap("init")

    capture = runner.invoke(app, [*cfg, "capture", str(corpus / "calls.jsonl")])
    assert capture.exit_code == 0, capture.output
    assert "captured 1400 calls" in capture.output
    assert "scored by schema, allowlist, grounding" in capture.output  # defaults, less agreement
    lap("capture")

    label = runner.invoke(app, [*cfg, "label", str(corpus / "labels.jsonl")])
    assert label.exit_code == 0, label.output
    assert "labelled 7200 argument(s) on 1400 call(s)" in label.output
    lap("label")

    certify = runner.invoke(app, [*cfg, "certify"])
    assert certify.exit_code in (ExitCode.CLEAR, ExitCode.UNCERTIFIABLE), certify.output
    assert "written to" in certify.output
    cert_path = next((tmp_path / ".clearance" / "certs").glob("*.v1.json"))
    certificate = Certificate.load(cert_path)
    for role in certificate.roles.values():
        line = f"{role.role.value:<11}{'certified' if role.certified else 'UNCERTIFIABLE'}"
        assert line in certify.output, f"the table has no row for {role.role.value}"
    lap("certify")

    # The fixture trace's prior-auth and messaging calls are the tools the corpus certified.
    covered = tmp_path / "covered.jsonl"
    covered.write_text("".join(TRACE.read_text(encoding="utf-8").splitlines(True)[:4]))
    gate = runner.invoke(
        app, [*cfg, "gate", "--certificate", str(cert_path), "--trace", str(covered)]
    )
    assert "gated 4 call(s)" in gate.output, gate.output
    assert gate.exit_code in (
        ExitCode.CLEAR,
        ExitCode.HOLD,
        ExitCode.UNCERTIFIABLE,
        ExitCode.ERROR,  # a refusal (a role the certificate never saw) is reported as 3
    )
    lap("gate")

    # The whole fixture trace also carries issue_refund.amount, a control argument with no
    # allow-list. That is a configuration error, and the gate says so instead of scoring 0.5.
    whole = runner.invoke(
        app, [*cfg, "gate", "--certificate", str(cert_path), "--trace", str(TRACE)]
    )
    assert whole.exit_code == ExitCode.ERROR
    assert "has no allow-list" in whole.output
    assert "gated" not in whole.output
    elapsed = time.perf_counter() - started

    ledger = Ledger(tmp_path / ".clearance" / "ledger.jsonl")
    kinds = Counter(record.kind for record in ledger)
    assert kinds[RecordKind.CAPTURE] == 1400
    assert kinds[RecordKind.LABEL] == 7200
    assert kinds[RecordKind.CERTIFICATE] == 1
    assert kinds[RecordKind.VERDICT] == 4
    text = ledger.path.read_text(encoding="utf-8")
    assert "MBR-2231-884" not in text, "a fixture value reached the ledger"
    assert "ppt-synthetic-0001" not in text
    assert "Lumbar radiculopathy" not in text

    timing = ", ".join(f"{name} {seconds:.1f}s" for name, seconds in laps.items())
    print(certify.output)
    print(f"\nfirst-use path: {elapsed:.1f}s total ({timing}); certify exit {certify.exit_code}")
    assert elapsed < BUDGET_SECONDS, f"first-use path took {elapsed:.1f}s"

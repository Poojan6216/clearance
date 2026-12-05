"""Phase 2.5: the verdict block matches its golden files and the renderer computes nothing."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from clearance.model.verdict import Verdict
from clearance.report import human
from tests.fixtures import make_gate_fixtures as fx
from tests.fixtures.configs import base_config

HUMAN = Path(human.__file__)
ARITHMETIC = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.MatMult)
NUMERIC_COMPARE = (ast.Lt, ast.LtE, ast.Gt, ast.GtE)
COMPUTING_BUILTINS = {
    "sum",
    "min",
    "max",
    "round",
    "abs",
    "pow",
    "divmod",
    "len",
    "sorted",
    "float",
    "int",
}
FORBIDDEN_IMPORTS = (
    "math",
    "statistics",
    "numpy",
    "scipy",
    "decimal",
    "fractions",
    "clearance.stats",
)


def _tree() -> ast.Module:
    return ast.parse(HUMAN.read_text(encoding="utf-8"))


@pytest.mark.mandatory
def test_renderer_has_no_arithmetic_operator() -> None:
    """AST test 1: no +, -, *, /, //, %, **, @, augmented assignment or numeric sign anywhere."""
    offenders: list[str] = []
    for node in ast.walk(_tree()):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ARITHMETIC):
            offenders.append(f"line {node.lineno}: binary {type(node.op).__name__}")
        if isinstance(node, ast.AugAssign):
            offenders.append(f"line {node.lineno}: augmented assignment")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
            offenders.append(f"line {node.lineno}: unary sign")
    assert not offenders, offenders


@pytest.mark.mandatory
def test_renderer_has_no_numeric_comparison_or_computing_call() -> None:
    """AST test 2: no <, <=, >, >=, no computing builtin, no numeric library import."""
    offenders: list[str] = []
    for node in ast.walk(_tree()):
        if isinstance(node, ast.Compare) and any(
            isinstance(op, NUMERIC_COMPARE) for op in node.ops
        ):
            offenders.append(f"line {node.lineno}: numeric comparison")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in COMPUTING_BUILTINS
        ):
            offenders.append(f"line {node.lineno}: call to {node.func.id}()")
        if isinstance(node, ast.Import):
            offenders.extend(
                f"line {node.lineno}: import {alias.name}"
                for alias in node.names
                if alias.name.startswith(FORBIDDEN_IMPORTS)
            )
        if (
            isinstance(node, ast.ImportFrom)
            and node.module
            and node.module.startswith(FORBIDDEN_IMPORTS)
        ):
            offenders.append(f"line {node.lineno}: from {node.module}")
    assert not offenders, offenders


def test_golden_blocks_are_committed_and_current() -> None:
    texts = fx.report_texts()
    assert set(texts) == set(fx.REPORT_CASES)
    for name, text in texts.items():
        path = fx.REPORT_DIR / f"{name}.txt"
        assert path.exists(), f"{path} missing: run python -m tests.fixtures.make_gate_fixtures"
        assert path.read_text(encoding="utf-8") == text, f"{path} is stale"


@pytest.fixture(scope="module")
def blocks() -> dict[str, str]:
    return {
        name: (fx.REPORT_DIR / f"{name}.txt").read_text(encoding="utf-8")
        for name in fx.REPORT_CASES
    }


def test_every_verdict_and_every_raising_branch_has_a_block(blocks: dict[str, str]) -> None:
    headers = {name: text.splitlines()[0] for name, text in blocks.items()}
    assert headers["clear"].endswith("verdict=CLEAR")
    assert headers["hold_below_threshold"].endswith("verdict=HOLD")
    assert headers["hold_expired"].endswith("verdict=HOLD")
    assert headers["uncertifiable_floor"].endswith("verdict=UNCERTIFIABLE")
    assert headers["refused_hash"].endswith("verdict=REFUSED (cert_hash_mismatch)")
    assert headers["refused_drift"].endswith("verdict=REFUSED (config_drift)")
    assert headers["refused_unknown_role"].endswith("verdict=REFUSED (unknown_role)")
    for verdict in Verdict:
        assert any(h.endswith(f"verdict={verdict.value.upper()}") for h in headers.values())


def test_clear_block_has_the_section_2_shape(blocks: dict[str, str]) -> None:
    lines = blocks["clear"].splitlines()
    assert lines[0] == f"action: {'submit_prior_auth':<28}verdict=CLEAR"
    assert lines[1].split() == ["role", "score", "threshold", "certified", "α", "n_cal", "verdict"]
    assert lines[2].split() == ["target", "0.97", "≥", "0.91", "0.010", "1200", "clear"]
    assert lines[3].split() == ["credential", "0.99", "≥", "0.95", "0.005", "2400", "clear"]
    assert lines[4].split() == ["selector", "0.88", "≥", "0.80", "0.020", "1200", "clear"]
    assert lines[5].split() == ["content", "0.74", "≥", "0.60", "0.050", "1200", "clear"]
    assert lines[6].split() == ["control", "—", "(no", "args)", "—", "—", "n/a"]
    assert lines[7] == ""
    assert lines[8].startswith(
        "- certificate: LTT, exact binomial, δ=0.05, calibrated 2026-11-01..2026-11-20"
    )
    assert "01JEDEMO1PRIORAUTH00000001 v1" in lines[8]
    assert lines[9].startswith("- action-level error bound (union over roles")
    assert lines[9].endswith(": ≤ 0.085")
    assert lines[10] == "- exchangeability monitor: no shift detected (14 runs since last check)"
    assert lines[11] == ""
    assert lines[12] == "CLEAR. Executing without review."
    assert len(lines) == 13


def test_hold_block_names_the_weakest_channel(blocks: dict[str, str]) -> None:
    text = blocks["hold_below_threshold"]
    lines = text.splitlines()
    assert lines[0].endswith("verdict=HOLD")
    target = next(line for line in lines if line.split()[:1] == ["target"])
    assert target.split()[:6] == ["target", "0.31", "≥", "0.91", "0.010", "1200"]
    assert target.endswith("HOLD  ← grounding=0.31")
    assert any(line.split()[-1] == "clear" for line in lines if line.startswith("  content"))
    assert 'HOLD for human. Reason: target.grounding=0.31 on argument "to"' in text
    assert "below the certified threshold 0.91" in text
    two = blocks["hold_two_roles"]
    assert "target." in two or "target scored" in two
    assert "selector scored" in two or "selector." in two
    assert two.count("below the certified threshold") == 2


def test_expired_block_explains_and_points_at_recertify(blocks: dict[str, str]) -> None:
    text = blocks["hold_expired"]
    assert "- certificate status: expired — horizon of 5000 gated calls reached" in text
    assert "HOLD for human. Reason: certificate 01JEDEMO1PRIORAUTH00000001 v1 is expired" in text
    assert "clearance recertify --reason" in text


def test_uncertifiable_block_is_the_demo_3_shape(blocks: dict[str, str]) -> None:
    lines = blocks["uncertifiable_floor"].splitlines()
    assert lines[0] == f"action: {'submit_prior_auth':<28}verdict=UNCERTIFIABLE"
    assert lines[2].split() == ["target", "0.96", "≥", "0.91", "0.010", "1200", "clear"]
    assert lines[3].split() == ["credential", "0.98", "(none)", "0.005", "23", "UNCERTIFIABLE"]
    text = "\n".join(lines)
    assert "- role `credential` has 23 labeled runs. At its δ share of 0.010 the" in text
    assert "smallest selective error rate this certificate can state with 23 runs is" in text
    assert "0.229. Your budget for this role is 0.005." in text
    assert "- Clearance will not clear this action. It cannot certify the role credential." in text
    assert "- This is not a statement about the agent. The agent may be perfect. There is" in text
    assert "HOLD for human (uncertifiable). To make this decidable:" in text
    assert "  clearance provision --role credential --alpha 0.005 --delta 0.05" in text
    assert "    -> minimum 1196 labeled runs with zero observed errors; 1173 more needed" in text
    three = blocks["uncertifiable_three_reasons"]
    assert "It cannot certify the roles content, credential, selector." in three
    assert "observed base error rate of 0.950" in three
    assert "no sample size reaches budget 0.05" in three
    assert "above the floor, but no threshold certified" in three
    assert three.count("clearance provision --role") == 3


def test_action_certificate_block_shows_both_numbers(blocks: dict[str, str]) -> None:
    text = blocks["clear_with_action_certificate"]
    assert (
        "(action-level certificate, α=0.050; union over roles would say ≤ 0.085): ≤ 0.050" in text
    )


def test_refused_blocks_carry_the_message(blocks: dict[str, str]) -> None:
    assert "does not match its content" in blocks["refused_hash"]
    assert "channel_config_hash" in blocks["refused_drift"]
    assert "role_assignment_hash" in blocks["refused_drift"]
    assert "control, selector" in blocks["refused_unknown_role"]
    for name in ("refused_hash", "refused_drift", "refused_unknown_role"):
        assert "No verdict." in blocks[name]
        assert "Nothing was cleared." in blocks[name]


def test_extra_lines_are_appended() -> None:
    case = next(c for c in fx.golden_cases() if c["name"] == "demo1_all_clear")
    base = fx.render_case(case)
    from clearance.gate.engine import decide
    from clearance.model.calls import Argument, ArgumentRole, ScoredArgument, ScoredCall

    call = ScoredCall(
        "x",
        "submit_prior_auth",
        "0" * 64,
        (ScoredArgument(Argument("member_id", ArgumentRole.TARGET, "0" * 64, "string"), {}, 0.97),),
        "0" * 64,
    )
    decision = decide(call, fx.demo1(), base_config())
    text = human.render_verdict(
        decision, fx.demo1(), tool_name="submit_prior_auth", extra_lines=["provision: n/a"]
    )
    assert text.endswith("\nprovision: n/a")
    assert base.startswith("action: submit_prior_auth")

"""Generate RESULTS.md and docs/plots/*.svg from the newest committed studies of both tiers.

Every number in the document comes from ``bench/results/sim-<ts>.json`` (Tier 1, the simulation),
``bench/results/real-<ts>.json`` (Tier 2, the real-agent study) and
``bench/results/adversarial/*.json`` (the Phase 7 attacks); nothing is typed in. The document is
never hand-edited (Hard Rule 5 of BUILD_SPEC.md): change the generator or rerun a study. All of
them are required: a RESULTS.md with one tier, or without the attacks that beat it, is not the
document. Usage:

    uv run python scripts/gen_results.py            # rewrite RESULTS.md and the plots
    uv run python scripts/gen_results.py --check    # fail if any of them is out of date
"""

from __future__ import annotations

import json
import statistics
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bench.adversarial.common import ADVERSARIAL_DIR  # noqa: E402
from bench.channels.metrics import CI_LEVEL  # noqa: E402
from bench.citations import PREPRINT  # noqa: E402
from bench.provenance import datum, note, number, show  # noqa: E402
from bench.real.methods import METHOD_IDS as REAL_METHOD_IDS  # noqa: E402
from bench.sim.baselines import METHOD_IDS  # noqa: E402
from bench.sim.plots import PALETTE, Chart, Reference, Series, render  # noqa: E402
from bench.sim.run_sim import metrics_of  # noqa: E402

import gen_threat_model as threats  # noqa: E402
from clearance import __version__  # noqa: E402

RESULTS_DIR = ROOT / "bench" / "results"
TARGET = ROOT / "RESULTS.md"
PLOTS_DIR = ROOT / "docs" / "plots"
PAPER_FIGURE = 0.08
"""The preprint's reported leak of target-role errors under an aggregate budget `[cited]`."""

Row = dict[str, Any]


# --- loading ----------------------------------------------------------------------------------


def newest_sim_file() -> Path:
    candidates = sorted(RESULTS_DIR.glob("sim-*.json"))
    if not candidates:
        raise SystemExit(
            "no bench/results/sim-*.json: run `uv run python bench/sim/run_sim.py --all`"
        )
    return candidates[-1]


def load(path: Path | None = None) -> dict[str, Any]:
    path = path or newest_sim_file()
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if data.get("study") != "sim" or data.get("format_version") != 1:
        raise SystemExit(f"{show(path)} is not a format-1 simulation study")
    if data.get("subset") != "all":
        raise SystemExit(f"{show(path)} is a {data.get('subset')!r} run; RESULTS.md needs --all")
    data["_path"] = path
    return data


def newest_real_file() -> Path:
    candidates = sorted(RESULTS_DIR.glob("real-*.json"))
    if not candidates:
        raise SystemExit(
            "no bench/results/real-*.json: run `uv run python bench/real/run_real.py --all` "
            "(RESULTS.md carries both tiers or it is not RESULTS.md)"
        )
    return candidates[-1]


HOSTED_FILE = RESULTS_DIR / "hosted-vs-local.json"


def load_hosted(path: Path | None = None) -> dict[str, Any]:
    """The Phase 6.5 comparison, measured or recorded as not run; either way it is a file."""
    path = path or HOSTED_FILE
    if not path.exists():
        shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        raise SystemExit(
            f"no {show(shown)}: run `uv run python bench/real/hosted_vs_local.py` "
            "(it records why when the hosted pass could not run)"
        )
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if data.get("study") != "hosted-vs-local" or data.get("format_version") != 1:
        raise SystemExit(f"{show(path)} is not a format-1 hosted-vs-local comparison")
    if data.get("status") not in ("measured", "not_run"):
        raise SystemExit(f"{show(path)} has status {data.get('status')!r}")
    data["_path"] = path
    return data


HOSTED_AGENT_FILE = RESULTS_DIR / "hosted-agent.json"
"""Phase 6.2 (a): the eight methods on the hosted agent's runs (``bench/real/run_real.py
--scored-dir bench/results/scored-hosted-agent``). They are scored apart from the local runs, so
the demos and the attacks, which read the newest scored run, keep the fully local configuration
they were built on."""
COST_FILE = RESULTS_DIR / "cost.json"


def load_hosted_agent(path: Path | None = None, cost: Path | None = None) -> dict[str, Any]:
    """The hosted agent's study, with each agent run's entry in the cost ledger."""
    path = path or HOSTED_AGENT_FILE
    if not path.exists():
        shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        raise SystemExit(
            f"no {show(shown)}: score the hosted agent's runs into "
            "bench/results/scored-hosted-agent, then run `uv run python bench/real/run_real.py "
            "--all --scored-dir bench/results/scored-hosted-agent --out "
            "bench/results/hosted-agent.json --no-render`"
        )
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if data.get("study") != "real" or data.get("format_version") != 1:
        raise SystemExit(f"{show(path)} is not a format-1 real-agent study")
    if data.get("subset") != "all":
        raise SystemExit(f"{show(path)} is a {data.get('subset')!r} run; RESULTS.md needs --all")
    if list(data.get("methods", {})) != list(REAL_METHOD_IDS):
        raise SystemExit(f"{show(path)} does not carry the eight methods")
    ledger = json.loads((cost or COST_FILE).read_text(encoding="utf-8"))
    data["_path"] = path
    data["_cost"] = {
        str(e["run_id"]): e for e in ledger["entries"] if e.get("stage", "agent") == "agent"
    }
    return data


GATE_LIVE_FILE = RESULTS_DIR / "phase4-gate.json"
"""The Phase 4 Gate's first half: the hosted agent gated live through the MCP proxy
(``python -m bench.real.gate_live``)."""


def load_gate_live(path: Path | None = None) -> dict[str, Any]:
    path = path or GATE_LIVE_FILE
    if not path.exists():
        shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        raise SystemExit(
            f"no {show(shown)}: with ANTHROPIC_API_KEY set, run `PYTHONPATH=. uv run python -m "
            "bench.real.gate_live` (the Phase 4 Gate, on the hosted agent's scored prior-auth run)"
        )
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if data.get("study") != "phase4-gate" or data.get("format_version") != 1:
        raise SystemExit(f"{show(path)} is not a format-1 Phase 4 Gate record")
    data["_path"] = path
    return data


def load_real(
    path: Path | None = None,
    hosted: Path | None = None,
    hosted_agent: Path | None = None,
    gate_live: Path | None = None,
) -> dict[str, Any]:
    path = path or newest_real_file()
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if data.get("study") != "real" or data.get("format_version") != 1:
        raise SystemExit(f"{show(path)} is not a format-1 real-agent study")
    if data.get("subset") != "all":
        raise SystemExit(f"{show(path)} is a {data.get('subset')!r} run; RESULTS.md needs --all")
    if list(data.get("methods", {})) != list(REAL_METHOD_IDS):
        raise SystemExit(f"{show(path)} does not carry the eight methods")
    data["_path"] = path
    data["_hosted"] = load_hosted(hosted)
    data["_hosted_agent"] = load_hosted_agent(hosted_agent)
    data["_gate_live"] = load_gate_live(gate_live)
    return data


def cells(data: dict[str, Any], **where: object) -> list[Row]:
    """The cells whose ``cell`` attributes equal every keyword given."""
    return [c for c in data["cells"] if all(c["cell"][k] == v for k, v in where.items())]


def metric(cell: Row, method: str, name: str) -> Any:
    return metrics_of(cell, method)[name]


def mean_of(rows: Iterable[Row], method: str, name: str) -> float | None:
    values = [metric(c, method, name) for c in rows]
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def max_of(rows: Iterable[Row], method: str, name: str) -> float | None:
    values = [metric(c, method, name) for c in rows]
    values = [v for v in values if v is not None]
    return max(values) if values else None


# --- formatting --------------------------------------------------------------------------------


def pct(x: float | None, digits: int = 1) -> str:
    return note("—" if x is None else f"{100.0 * x:.{digits}f} %")


def num(x: float | None, digits: int = 3) -> str:
    return note("—" if x is None else f"{x:.{digits}f}")


def table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(out)


def wrap(text: str, width: int = 100) -> str:
    words = text.split()
    lines: list[str] = []
    line = ""
    for word in words:
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = f"{show(line)} {show(word)}" if line else word
    if line:
        lines.append(line)
    return "\n".join(lines)


# --- sections ----------------------------------------------------------------------------------


def section_setup(data: dict[str, Any]) -> str:
    g = data["grid"]
    a = data["assumptions"]
    v = a["verbalized"]
    n_cells = data["summary"]["cells"]
    lines = [
        "## Tier 1 — simulation with known ground truth",
        "",
        wrap(
            f"Source: `bench/results/{show(data['_path'].name)}`, written by "
            f"`bench/sim/run_sim.py --all` at {show(data['generated_at'])} from commit "
            f"`{show(data['generated_from_commit'])}` (clearance "
            f"{show(data['clearance_version'])}), "
            f"{show(n_cells)} cells × {show(g['resplits'])} resplits, "
            f"{show(data['summary']['seconds'])} s."
        ),
        "",
        wrap(
            f"An action has {number(len(g['roles']))} arguments, one per role "
            f"({', '.join(g['roles'])}), "
            "each scored by its own channel. A cell fixes the base error rate μ of the error-prone "
            f"role(s) ∈ {{{', '.join(f'{number(x, "g")}' for x in g['mu'])}}}, the scorer AUROC ∈ "
            f"{{{', '.join(f'{number(x, "g")}' for x in g['auroc'])}}}, the calibration size n_cal "
            "∈ "
            f"{{{', '.join(show(x) for x in g['n_cal'])}}}, the per-role budget α ∈ "
            f"{{{', '.join(f'{number(x, "g")}' for x in g['alpha'])}}} at δ = "
            f"{number(g['delta'], 'g')}, the error "
            "profile (`uniform`: every role errs at μ; `target_only`: the target errs at μ, the "
            f"others at {number(a['clean_factor'], 'g')}·μ), correlated errors on or off (a common "
            "cause "
            "that makes every argument of an action wrong with probability "
            f"{number(a['common_cause'], 'g')}) "
            "and shift after calibration on or off (the error-prone roles err "
            f"{number(a['shift_factor'], 'g')}× as often on the runtime stream; the scores' "
            "conditional "
            "distributions do not move). Every cell draws "
            f"{show(g['resplits'])} calibration streams and, for each, {show(g['n_test'])} runtime "
            "actions, "
            "from a SHA-256 seed of the cell's tag."
        ),
        "",
        "Assumptions the simulation makes, stated so they can be replaced by Tier 2 measurements:",
        "",
        wrap(
            f"- **B2** declares {number(a['read_share'], '.0%')} of actions reads (run without "
            "review) and "
            "the rest writes (always reviewed); the synthetic action has no read/write attribute."
        ),
        wrap(
            "- **Verbalized confidence** (B3, B4) is a worse scorer than the channels (AUROC lower "
            f"by {number(v['auroc_penalty'], 'g')}, never below {number(v['auroc_floor'], 'g')}) "
            "that is also "
            f"overconfident: it never says less than {number(v['low'], '.2f')} and rates "
            f"{number(v['share_above_vendor_correct'], '.0%')} of the *correct* arguments at or "
            "above the "
            f"vendor threshold {number(a['vendor_threshold'], '.2f')}."
        ),
        wrap(
            "- **B6** is the Learn-Then-Test threshold search with its exact binomial test "
            "replaced by the plug-in check a team makes on a validation set (empirical error ≤ "
            f"α). An LTT that keeps its test cannot certify at n = {show(min(g['n_cal']))} with or "
            "without a floor, so "
            "the ablation "
            'that "certifies anything" has to drop the test too.'
        ),
        wrap(
            "- The **shift detector** is the shipped two-sample KS check on the target role's "
            f"scores at level {number(a['alpha_shift'], 'g')}, with the whole runtime stream as "
            "the window."
        ),
        "",
        "Metrics, always together (a method's row is never shown without both):",
        "",
        wrap(
            "- **automation**: fraction of runtime actions CLEARed; **review load**: the rest, "
            "each one reviewed by a human."
        ),
        wrap(
            "- **realized error**: P(some argument wrong | CLEARed) on the runtime stream, mean "
            "over the resplits that cleared anything."
        ),
        wrap(
            "- **violation rate** (the guarantee check): fraction of resplits in which some role "
            "was certified at a threshold whose *true* selective risk — the closed form of the "
            "generating model, an infinite test stream — exceeds α. The certificate bounds this by "
            "δ. **audit violation** is the same check on the finite runtime stream (what an audit "
            f"of {show(g['n_test'])} actions would see): it exceeds α by sampling noise even under "
            "a "
            "valid certificate, so it is reported beside the guarantee check, not instead of it."
        ),
        wrap(
            "- **worst-role violation**: the largest per-role violation rate; **target "
            "violation**: the target role's own."
        ),
        wrap(
            "- **UNCERTIFIABLE rate**: fraction of resplits in which the method certified no "
            "threshold for some role, so every action was held."
        ),
        "",
        "Tables average over cells unless a cell attribute is named; `max` is over cells.",
    ]
    return "\n".join(lines)


def section_full(data: dict[str, Any]) -> str:
    g = data["grid"]
    parts = [
        "### All eight methods × the full metric set",
        "",
        wrap(
            "Means over the cells with shift off (every μ, AUROC, profile and correlation "
            "setting), one table per (n_cal, α). Shift is its own section below."
        ),
    ]
    for n in g["n_cal"]:
        for alpha in g["alpha"]:
            rows = cells(data, n_cal=n, alpha=alpha, shift=False)
            body = [
                [
                    f"{show(m)} {datum(data['methods'][m])}",
                    pct(mean_of(rows, m, "automation_rate")),
                    pct(mean_of(rows, m, "review_load")),
                    pct(mean_of(rows, m, "realized_error"), 2),
                    pct(mean_of(rows, m, "violation_rate")),
                    pct(max_of(rows, m, "violation_rate")),
                    pct(mean_of(rows, m, "test_violation_rate")),
                    pct(mean_of(rows, m, "worst_role_violation")),
                    pct(mean_of(rows, m, "uncertifiable_rate")),
                ]
                for m in METHOD_IDS
            ]
            parts.extend(
                [
                    "",
                    f"**n_cal = {show(n)}, α = {number(alpha, 'g')}** ({number(len(rows))} cells)",
                    "",
                    table(
                        [
                            "method",
                            "automation",
                            "review load",
                            "realized error",
                            "violation rate",
                            "max violation",
                            "audit violation",
                            "worst-role violation",
                            "UNCERTIFIABLE",
                        ],
                        body,
                    ),
                ]
            )
    return "\n".join(parts)


def guarantee_rows(data: dict[str, Any]) -> list[Row]:
    return cells(data, shift=False)


def section_headline_guarantee(data: dict[str, Any]) -> str:
    g = data["grid"]
    delta = g["delta"]
    rows = guarantee_rows(data)
    body = []
    for m in METHOD_IDS:
        viol = [metric(c, m, "violation_rate") for c in rows]
        above = sum(1 for v in viol if v > delta)
        body.append(
            [
                m,
                "yes" if m in ("B4", "B5", "B7") else "no",
                pct(mean_of(rows, m, "violation_rate")),
                pct(max_of(rows, m, "violation_rate")),
                f"{show(above)} / {number(len(rows))}",
                pct(mean_of(rows, m, "automation_rate")),
                pct(mean_of(rows, m, "uncertifiable_rate")),
            ]
        )
    b7 = [metric(c, "B7", "violation_rate") for c in rows]
    b7_above = sum(1 for v in b7 if v > delta)
    per_n = []
    for n in g["n_cal"]:
        sub = cells(data, n_cal=n, shift=False)
        per_n.append(
            [
                show(n),
                pct(mean_of(sub, "B7", "violation_rate")),
                pct(max_of(sub, "B7", "violation_rate")),
                pct(mean_of(sub, "B7", "test_violation_rate")),
                pct(mean_of(sub, "B7", "uncertifiable_rate")),
                pct(mean_of(sub, "B7", "automation_rate")),
                pct(mean_of(sub, "B6", "violation_rate")),
                pct(mean_of(sub, "B3", "violation_rate")),
            ]
        )
    return "\n".join(
        [
            "### Headline 1 — the guarantee under resampling",
            "",
            wrap(
                f"Over the {number(len(rows))} cells with shift off: the fraction of resplits in "
                "which a "
                "certified threshold's true selective risk exceeds the role's α. A certificate "
                f"promises this is at most δ = {number(delta, 'g')}. B7 exceeds δ in "
                f"{show(b7_above)} of "
                f"{number(len(rows))} cells (worst cell {pct(max(b7))}); the methods without a "
                "certificate are shown on the same check so the automation they buy is priced."
            ),
            "",
            table(
                [
                    "method",
                    "certificate",
                    "violation rate (mean)",
                    "violation rate (max)",
                    "cells above δ",
                    "automation",
                    "UNCERTIFIABLE",
                ],
                body,
            ),
            "",
            "B7 by calibration size, with the two comparison baselines the spec names:",
            "",
            table(
                [
                    "n_cal",
                    "B7 violation",
                    "B7 max violation",
                    "B7 audit violation",
                    "B7 UNCERTIFIABLE",
                    "B7 automation",
                    "B6 violation",
                    "B3 violation",
                ],
                per_n,
            ),
        ]
    )


def section_headline_stratification(data: dict[str, Any]) -> str:
    g = data["grid"]
    delta = g["delta"]
    body = []
    for alpha in g["alpha"]:
        for n in g["n_cal"]:
            sub = cells(data, n_cal=n, alpha=alpha, profile="target_only", shift=False)
            body.append(
                [
                    f"{number(alpha, 'g')}",
                    show(n),
                    pct(mean_of(sub, "B5", "target_violation")),
                    pct(mean_of(sub, "B7", "target_violation")),
                    pct(mean_of(sub, "B5", "uncertifiable_rate")),
                    pct(mean_of(sub, "B7", "uncertifiable_rate")),
                    pct(mean_of(sub, "B5", "automation_rate")),
                    pct(mean_of(sub, "B7", "automation_rate")),
                ]
            )
    target_cells = cells(data, profile="target_only", shift=False)
    leak_rows = []
    verdicts = []
    for alpha in g["alpha"]:
        sub = [c for c in target_cells if c["cell"]["alpha"] == alpha]
        risks = [metric(c, "B5", "role_true_risk")[0] for c in sub]
        risks = [r for r in risks if r is not None]
        realized = [metric(c, "B5", "role_realized_error")[0] for c in sub]
        realized = [r for r in realized if r is not None]
        b7_risks = [metric(c, "B7", "role_true_risk")[0] for c in sub]
        b7_risks = [r for r in b7_risks if r is not None]
        leak_rows.append(
            [
                f"{number(alpha, 'g')}",
                f"{number(len(risks))} / {number(len(sub))}",
                pct(statistics.fmean(risks), 2) if risks else "—",
                f"{pct(min(risks), 2)} to {pct(max(risks), 2)}" if risks else "—",
                pct(statistics.fmean(realized), 2) if realized else "—",
                pct(statistics.fmean(b7_risks), 2) if b7_risks else "—",
                f"{number(sum(1 for r in risks if r > alpha))} / {number(len(risks))}",
            ]
        )
        if risks:
            inside = min(risks) <= PAPER_FIGURE <= max(risks)
            verdicts.append(
                f"at α = {number(alpha, 'g')} the pooled budget's target-role selective error "
                "ranges "
                f"{pct(min(risks), 2)} to {pct(max(risks), 2)} over the cells where B5 certified "
                f"(mean {pct(statistics.fmean(risks), 2)}), so the preprint's derived "
                f"~{number(PAPER_FIGURE, '.0%')} bound "
                f"{show('lies inside' if inside else 'lies outside')} the "
                "measured range"
            )
    return "\n".join(
        [
            "### Headline 2 — stratification",
            "",
            wrap(
                "On the `target_only` cells (the target errs at μ, the other two roles at "
                f"{number(data['assumptions']['clean_factor'], 'g')}·μ) the pooled single "
                "threshold of B5 is "
                "set by the clean roles' arguments and lets the target through at a risk above its "
                "α. The target-role violation rate is the fraction of resplits in which the "
                "certified threshold's true target-role risk exceeds α; B7 splits δ over the roles "
                "and tests each on its own, so its target violation is bounded by "
                f"δ/{number(len(g['roles']))}."
            ),
            "",
            table(
                [
                    "α",
                    "n_cal",
                    "B5 target violation",
                    "B7 target violation",
                    "B5 UNCERTIFIABLE",
                    "B7 UNCERTIFIABLE",
                    "B5 automation",
                    "B7 automation",
                ],
                body,
            ),
            "",
            wrap(
                f"How much leaks: the target role's selective error among its cleared arguments at "
                "the threshold B5 certified (closed form, mean over resplits; cells where B5 "
                "certified nothing are left out and counted). "
                f"`{show(PREPRINT.cite)}` ({show(PREPRINT.byline)}, {show(PREPRINT.source)}) "
                "derives that a 1% "
                "aggregate budget can permit roughly "
                f"{number(PAPER_FIGURE, '.0%')} target violations when target fields are about 12% "
                "of all "
                "fields: an upper bound from prevalence, not a measurement. Its measured case: on "
                "AgentDojo with GPT-4o, a 10% aggregate budget allowed 10.5% target violations "
                f"where per-field control allowed 0% `{show(PREPRINT.cite)}`."
            ),
            "",
            table(
                [
                    "α",
                    "cells where B5 certified",
                    "B5 target error (mean)",
                    "B5 target error (range)",
                    "B5 target error (audited)",
                    "B7 target error (mean)",
                    "cells where B5's target error > α",
                ],
                leak_rows,
            ),
            "",
            wrap("Measured: " + "; ".join(verdicts) + "." if verdicts else "B5 certified nothing."),
            "",
            wrap(
                "The guard-rail of the spec applies here: if B5 showed no worse target violation "
                "than B7 the stratification claim would be unsupported. The table is what it is; "
                f"δ = {number(delta, 'g')}."
            ),
        ]
    )


def section_anti_results(data: dict[str, Any]) -> str:
    g = data["grid"]
    rows_all = cells(data, shift=False)
    b3_more = sum(
        1
        for c in rows_all
        if metric(c, "B3", "automation_rate") > metric(c, "B7", "automation_rate")
    )
    anti_a = []
    for n in g["n_cal"]:
        for alpha in g["alpha"]:
            sub = cells(data, n_cal=n, alpha=alpha, shift=False)
            anti_a.append(
                [
                    show(n),
                    f"{number(alpha, 'g')}",
                    pct(mean_of(sub, "B3", "automation_rate")),
                    pct(mean_of(sub, "B3", "violation_rate")),
                    pct(mean_of(sub, "B3", "realized_error"), 2),
                    pct(mean_of(sub, "B7", "automation_rate")),
                    pct(mean_of(sub, "B7", "violation_rate")),
                    pct(mean_of(sub, "B7", "realized_error"), 2),
                    pct(mean_of(sub, "B7", "uncertifiable_rate")),
                ]
            )
    anti_b = []
    for n in g["n_cal"]:
        for alpha in g["alpha"]:
            sub = cells(data, n_cal=n, alpha=alpha, shift=False)
            anti_b.append(
                [
                    show(n),
                    f"{number(alpha, 'g')}",
                    pct(mean_of(sub, "B6", "violation_rate")),
                    pct(max_of(sub, "B6", "violation_rate")),
                    pct(mean_of(sub, "B6", "automation_rate")),
                    pct(mean_of(sub, "B7", "uncertifiable_rate")),
                    pct(mean_of(sub, "B7", "violation_rate")),
                    pct(mean_of(sub, "B7", "automation_rate")),
                ]
            )
    return "\n".join(
        [
            (
                "### Anti-result (a) — Clearance automates less than the "
                f"{number(data['assumptions']['vendor_threshold'], '.2f')}-threshold baseline"
            ),
            "",
            wrap(
                f"B3 clears more actions than B7 in {show(b3_more)} of {number(len(rows_all))} "
                "cells with shift "
                "off. Automation is shown beside the violation rate so the reader sees what the "
                "gap buys: B3 holds no certificate and its violation rate is whatever the data "
                "gives."
            ),
            "",
            table(
                [
                    "n_cal",
                    "α",
                    "B3 automation",
                    "B3 violation",
                    "B3 realized error",
                    "B7 automation",
                    "B7 violation",
                    "B7 realized error",
                    "B7 UNCERTIFIABLE",
                ],
                anti_a,
            ),
            "",
            "### Anti-result (b) — Clearance refuses more as n shrinks",
            "",
            wrap(
                "At small n the floor says UNCERTIFIABLE for most roles at tight α. B6 drops the "
                "floor and the test and certifies a threshold anyway; its violation rate is what "
                "that costs, next to B7's UNCERTIFIABLE rate at the same n."
            ),
            "",
            table(
                [
                    "n_cal",
                    "α",
                    "B6 violation",
                    "B6 max violation",
                    "B6 automation",
                    "B7 UNCERTIFIABLE",
                    "B7 violation",
                    "B7 automation",
                ],
                anti_b,
            ),
        ]
    )


def section_shift(data: dict[str, Any]) -> str:
    g = data["grid"]
    body = []
    for m in METHOD_IDS:
        off = cells(data, shift=False)
        on = cells(data, shift=True)
        body.append(
            [
                m,
                pct(mean_of(off, m, "realized_error"), 2),
                pct(mean_of(on, m, "realized_error"), 2),
                pct(mean_of(off, m, "violation_rate")),
                pct(mean_of(on, m, "violation_rate")),
                pct(mean_of(off, m, "automation_rate")),
                pct(mean_of(on, m, "automation_rate")),
            ]
        )
    ks = []
    for auroc in g["auroc"]:
        row = [f"{number(auroc, 'g')}"]
        for n in g["n_cal"]:
            on = cells(data, auroc=auroc, n_cal=n, shift=True)
            off = cells(data, auroc=auroc, n_cal=n, shift=False)
            fire_on = statistics.fmean([c["ks_fire_rate"] for c in on]) if on else None
            fire_off = statistics.fmean([c["ks_fire_rate"] for c in off]) if off else None
            row.append(f"{pct(fire_on)} / {pct(fire_off)}")
        ks.append(row)
    return "\n".join(
        [
            "### Shift after calibration",
            "",
            wrap(
                "With shift on, the error-prone roles err "
                f"{number(data['assumptions']['shift_factor'], 'g')}× as often on the runtime "
                "stream. The "
                "certificate was sealed on the calibration distribution and says nothing about "
                "this stream (exchangeability is broken on purpose); the violation rate is what a "
                "certificate is worth once that happens."
            ),
            "",
            table(
                [
                    "method",
                    "realized error (no shift)",
                    "realized error (shift)",
                    "violation (no shift)",
                    "violation (shift)",
                    "automation (no shift)",
                    "automation (shift)",
                ],
                body,
            ),
            "",
            wrap(
                "The shipped KS check watches the target role's scores alone. A prevalence shift "
                "moves the score marginal only through the mixture weights, so the detector sees "
                "it when the scorer separates well and the window is large, and misses it "
                f"otherwise. Fire rate at level {number(data['assumptions']['alpha_shift'], 'g')} "
                "with shift "
                "on / off (the off column is the false-alarm rate), by AUROC and n_cal:"
            ),
            "",
            table(["AUROC \\ n_cal", *[show(n) for n in g["n_cal"]]], ks),
        ]
    )


def section_checks(data: dict[str, Any]) -> str:
    worst_mu = 0.0
    worst_auroc = 0.0
    worst_share = 0.0
    for c in data["cells"]:
        obs, exp = c["observed"], c["expected"]
        worst_mu = max(worst_mu, max(abs(o - e) for o, e in zip(obs["mu"], exp["mu"], strict=True)))
        worst_auroc = max(worst_auroc, abs(obs["auroc_target"] - exp["auroc"]))
        worst_share = max(
            worst_share,
            abs(
                obs["verbalized_share_above_vendor_correct"]
                - exp["verbalized_share_above_vendor_correct"]
            ),
        )
    return "\n".join(
        [
            "### Generator checks",
            "",
            wrap(
                "Every cell records the μ, AUROC and verbalized share it observed beside the "
                "values it was asked for. Largest absolute gap over all "
                f"{number(len(data['cells']))} "
                f"cells: μ {number(worst_mu, '.4f')}, target-role AUROC "
                f"{number(worst_auroc, '.4f')}, share of correct "
                "arguments "
                "the verbalized scorer rates ≥ "
                f"{number(data['assumptions']['vendor_threshold'], '.2f')}: "
                f"{number(worst_share, '.4f')}."
            ),
        ]
    )


def section_plots(data: dict[str, Any]) -> str:
    names = [name for name, _ in PLOTS]
    return "\n".join(
        [
            "### Plots",
            "",
            wrap(
                "Static SVG, written by `scripts/gen_results.py` from the same JSON; a rerun "
                "reproduces the bytes. No plot exists without its script."
            ),
            "",
            *[f"![{show(name)}](docs/plots/{show(name)}.svg)" for name in names],
            "",
            wrap(
                "The provisioning curve is the Phase 1.5 calculator, not a simulation result: the "
                "floor n at Clearance's δ share and at the whole δ, and the expected n for the "
                "grid's scorers at base rate "
                f"{number(data['provisioning_curve']['base_rate'], 'g')}."
            ),
        ]
    )


def section_limits(_data: dict[str, Any]) -> str:
    return "\n".join(
        [
            "### What this tier cannot say",
            "",
            wrap(
                "The scores are binormal by construction, the labels are exact and the roles are "
                "three. Real channels are not binormal, labels come from an audit, and a tool has "
                "as many roles as its schema. Tier 1 measures the statistics under a model whose "
                "ground truth is known, which is the only way to check a guarantee; Tier 2 "
                "measures the same methods on a real corpus with real scorers and replaces the "
                "verbalized model above with a measured one."
            ),
        ]
    )


# --- Tier 2: the real-agent study --------------------------------------------------------------


def real_metric(cell: Row, method: str, name: str) -> Any:
    return cell["metrics"][method][name]


def real_sources(real: dict[str, Any]) -> list[Row]:
    return list(real["sources"])


def real_cells_of(real: dict[str, Any], name: str, alpha: float | None = None) -> list[Row]:
    out = [c for c in real["cells"] if c["cell"]["name"] == name]
    if alpha is not None:
        out = [c for c in out if c["cell"]["alpha"] == alpha]
    return out


def _pin(pin: dict[str, Any] | None) -> str:
    if not pin:
        return "—"
    revision = pin.get("revision")
    short = f"@{show(str(revision)[:8])}" if revision else ""
    return f"`{pin.get('provider')}:{pin.get('model')}{show(short)}`"


def _checker_pin(source: Row) -> str:
    for entry in source["models"].values():
        if entry.get("kind") == "checker":
            return _pin(entry.get("pin"))
    return "—"


def _latency_cell(entry: dict[str, Any] | None) -> str:
    if not entry or not entry.get("latency"):
        return "—"
    lat = entry["latency"]
    return f"{number(lat['p50_seconds'], '.2f')} s / {number(lat['p95_seconds'], '.2f')} s"


def section_real_setup(real: dict[str, Any]) -> str:
    g = real["grid"]
    a = real["assumptions"]
    sources = real_sources(real)
    source_rows = []
    for src in sources:
        counters = src["counters"]
        run = src["run_counters"] or {}
        source_rows.append(
            [
                f"`{show(src['name'])}`",
                f"`{show(src['run_id'])}`",
                _pin(src["agent"]),
                show(counters["calls"]),
                f"{show(counters['labels'])} ({show(run.get('labels_wrong', '—'))})",
                show(run.get("refusals", "—")),
                _checker_pin(src),
            ]
        )
    config = sources[0]["config"] if sources else {}
    channel_lines = [
        f"`{show(role)}`: {', '.join(f'`{show(c)}`' for c in channels) or '—'}"
        for role, channels in config.get("channels", {}).items()
    ]
    local_only = all(show(src["agent"].get("provider")) in ("mlx", "ollama") for src in sources)
    lines = [
        "## Tier 2 — real agents, real benchmarks, local hardware",
        "",
        wrap(
            f"Source: `bench/results/{show(real['_path'].name)}`, written by "
            f"`bench/real/run_real.py --all` at {show(real['generated_at'])} from commit "
            f"`{show(real['generated_from_commit'])}` (clearance "
            f"{show(real['clearance_version'])}), "
            f"{show(real['summary']['runs'])} run(s) × {number(len(g['alpha']))} budgets = "
            f"{show(real['summary']['cells'])} cells × {show(g['resplits'])} resplits, "
            f"{show(real['summary']['seconds'])} s. The runs themselves are Phase 6.2 run logs "
            "under `bench/results/runs/`, scored by `bench.real.score_runs` into "
            "`bench/results/scored/` with the models resident one at a time. Both are committed "
            "value-free: each run's call log, which holds the argument values and regenerates "
            "the ledger, stays on the machine that ran it, pinned by its SHA-256 in the run's "
            "manifest, and everything after scoring reads only the committed files."
        ),
        "",
        table(
            [
                "run",
                "run id",
                "agent",
                "calls",
                "labelled args (wrong)",
                "refusals",
                "checker",
            ],
            source_rows,
        ),
        "",
        wrap(
            f"Configuration: `{show(real['config_path'])}` (channel hash "
            f"`{show(str(config.get('channel_config_hash', ''))[:12])}…`, role-assignment hash "
            f"`{show(str(config.get('role_assignment_hash', ''))[:12])}…`, combine "
            f"`{config.get('combine', '—')}`). Roles come from the configured assigner, as they do "
            "at a real gate; the channels per role are the Phase 3 Gate defaults:"
        ),
        "",
        *[f"- {show(line)}" for line in channel_lines],
        "",
        wrap(
            f"Every cell splits the run's tasks {number(g['cal_fraction'], '.0%')}/"
            f"{number(1 - g['cal_fraction'], '.0%')} into a calibration and a test half, "
            f"{show(g['resplits'])} "
            "times from a SHA-256 seed of the cell's tag, calibrates the eight methods on the "
            "labelled arguments of the calibration half at the cell's per-role budget α ∈ "
            f"{{{', '.join(f'{number(x, "g")}' for x in g['alpha'])}}} (δ = "
            f"{number(g['delta'], 'g')}, "
            f"{show(g['starts'])} starts) and gates every call of the test half: a call CLEARs "
            "when "
            "every argument clears its role's threshold, and an argument whose role has no "
            "threshold holds the call as UNCERTIFIABLE."
        ),
        "",
        "What is measured, and what replaces a Tier 1 assumption:",
        "",
        wrap(
            "- **B2** reads the tool's name: a write verb makes the tool a write (reviewed), "
            "otherwise a read verb makes it a read (run without review); a name with neither is "
            "reviewed and counted as unclassified. The classification per tool is in the checks "
            "section."
        ),
        wrap(
            "- **Verbalized confidence** (B3, B4) is the checker model asked for an integer "
            "percent per argument, in the agent's own context. "
            + (
                "Every agent here is the local model, which is also the checker, so this is the "
                "agent's own stated confidence in its own value: the baseline Tier 1 could only "
                "assume."
                if local_only
                else "For the local agent the checker is the agent model itself, so this is the "
                "agent's own stated confidence; for a hosted agent it is the checker's."
            )
        ),
        wrap(
            "- **B7** is not re-implemented: `calibrate_roles` and `build_certificate` from the "
            "package produce a sealed certificate per resplit, and the thresholds are read off "
            "it, so the certifiability floor and the feasibility frontier apply exactly as they "
            "do in `clearance certify`. The gate engine's own `decide` is run over one test half "
            "per cell against the vectorised gate (checks section)."
        ),
        wrap(
            f"- **B3** keeps the fixed {number(a['vendor_threshold'], '.2f')} threshold of Tier 1 "
            "on every "
            "role."
        ),
        "",
        "Metrics, always together:",
        "",
        wrap(
            "- **automation**: share of test calls CLEARed; **review load**: the rest, each one "
            "reviewed by a human."
        ),
        wrap(
            "- **realized error**: among cleared test calls that carry at least one label, the "
            "share with some argument wrong, mean over the resplits that cleared any."
        ),
        wrap(
            "- **audit violation**: the guarantee check an audit can make without a generating "
            "model: the fraction of resplits in which some role's selective error among its "
            "cleared labelled test arguments exceeds α. Noisy at small counts, so beside it: "
            "**confident violation**, the fraction of resplits in which even the exact one-sided "
            f"{number(1 - a['lower_bound_level'], '.0%')} lower confidence bound on that error "
            "exceeds α."
        ),
        wrap(
            "- **UNCERTIFIABLE**: fraction of resplits in which some role present on the test half "
            "had no threshold; **held UNCERTIFIABLE**: the share of test calls held for that "
            "reason rather than for their score."
        ),
    ]
    return "\n".join(lines)


def section_real_methods(real: dict[str, Any]) -> str:
    parts = [
        "### All eight methods on every run",
        "",
        wrap(
            "One table per run and budget. A method's automation is never shown without its "
            "realized error and both violation checks."
        ),
    ]
    for src in real_sources(real):
        name = src["name"]
        for alpha in real["grid"]["alpha"]:
            found = real_cells_of(real, name, alpha)
            if not found:
                continue
            cell = found[0]
            body = [
                [
                    f"{show(m)} {datum(real['methods'][m])}",
                    pct(real_metric(cell, m, "automation_rate")),
                    pct(real_metric(cell, m, "realized_error"), 2),
                    pct(real_metric(cell, m, "test_violation_rate")),
                    pct(real_metric(cell, m, "confident_violation_rate")),
                    pct(real_metric(cell, m, "uncertifiable_rate")),
                    pct(real_metric(cell, m, "held_uncertifiable_rate")),
                ]
                for m in REAL_METHOD_IDS
            ]
            parts.extend(
                [
                    "",
                    wrap(
                        f"**`{show(name)}`, α = {number(alpha, 'g')}** — {show(cell['n_calls'])} "
                        "calls over "
                        f"{show(cell['n_tasks'])} tasks, {show(cell['n_labelled_arguments'])} "
                        "labelled "
                        f"arguments ({show(cell['n_wrong_arguments'])} wrong); on average "
                        f"{number(cell['cal_calls_mean'], '.0f')} calibration and "
                        f"{number(cell['test_calls_mean'], '.0f')} test calls per resplit."
                    ),
                    "",
                    table(
                        [
                            "method",
                            "automation",
                            "realized error",
                            "audit violation",
                            "confident violation",
                            "UNCERTIFIABLE",
                            "held UNCERTIFIABLE",
                        ],
                        body,
                    ),
                ]
            )
    return "\n".join(parts)


def _status_cell(counts: dict[str, int] | None, resplits: int) -> str:
    if not counts:
        return "—"
    top = max(counts.items(), key=lambda kv: kv[1])
    return f"{show(top[0])} {pct(top[1] / resplits, 0)}"


def section_real_roles(real: dict[str, Any]) -> str:
    alphas = list(real["grid"]["alpha"])
    parts = [
        "### Per role: what the certificate said",
        "",
        wrap(
            "B7's status per role, the most frequent one over the resplits with its share, at "
            "every budget; the labelled count and base error rate the floor and the frontier "
            "read. `uncertifiable_n` is the floor (too few labelled arguments for α at this δ "
            "share), `uncertifiable_rate` the frontier (the role errs too often for α to leave "
            "useful automation), `uncertifiable_data` a reachable budget the observed errors did "
            "not support."
        ),
    ]
    for src in real_sources(real):
        name = src["name"]
        per_alpha = {alpha: real_cells_of(real, name, alpha) for alpha in alphas}
        if not any(per_alpha.values()):
            continue
        first = next(c for cs in per_alpha.values() for c in cs)
        roles = list(first["roles"])
        body = []
        for k, role in enumerate(real["grid"]["roles"]):
            if role not in roles:
                continue
            info = first["roles"][role]
            row = [
                role,
                f"{show(info['labelled'])} ({show(info['wrong'])})",
                pct(info["base_error_rate"], 2),
            ]
            for alpha in alphas:
                cs = per_alpha[alpha]
                if not cs:
                    row.append("—")
                    continue
                counts = real_metric(cs[0], "B7", "role_status_counts")
                row.append(_status_cell(counts[k] if counts else None, cs[0]["resplits"]))
            body.append(row)
        parts.extend(
            [
                "",
                f"**`{show(name)}`**",
                "",
                table(
                    [
                        "role",
                        "labelled (wrong)",
                        "base error",
                        *[f"B7 at α = {number(a, 'g')}" for a in alphas],
                    ],
                    body,
                ),
            ]
        )
    return "\n".join(parts)


def _auroc_cell(est: dict[str, Any] | None, bold: bool = False) -> str:
    if not est or est.get("auroc") is None:
        return "—"
    auroc = number(est["auroc"], ".3f")
    low = number(est["ci95_low"], ".3f")
    high = number(est["ci95_high"], ".3f")
    text = f"{auroc} [{low}, {high}]"
    return f"**{show(text)}**" if bold else text


def section_real_channels(real: dict[str, Any]) -> str:
    parts = [
        "### Channel quality on the real agent's values",
        "",
        wrap(
            "AUROC per channel per role over the labelled arguments the channel scored (the "
            "probability that a correct argument outscores a wrong one), with a percentile "
            f"bootstrap {pct(CI_LEVEL, 0)} interval, beside the verbalized baseline and the "
            "combined score the gate uses. Bold: "
            "the channel's point estimate beats the baseline's. The Phase 3 Gate measured this on "
            "a simulated agent with the checker rating the value; here the agent is real and the "
            "baseline is its own stated confidence."
        ),
    ]
    for name, by_channel in real["channel_auroc"].items():
        channels = [c for c in by_channel if c not in ("verbalized", "combined")]
        roles = [r for r in real["grid"]["roles"] if any(r in by_channel[c] for c in by_channel)]
        body = []
        for role in roles:
            base = by_channel.get("verbalized", {}).get(role)
            n = base or next(
                (by_channel[c][role] for c in by_channel if role in by_channel[c]), None
            )
            row = [role, f"{show(n['n'])} ({show(n['n_wrong'])})" if n else "—", _auroc_cell(base)]
            for channel in [*channels, "combined"]:
                est = by_channel.get(channel, {}).get(role)
                beats = (
                    est is not None
                    and base is not None
                    and est.get("auroc") is not None
                    and base.get("auroc") is not None
                    and est["auroc"] > base["auroc"]
                )
                row.append(_auroc_cell(est, beats))
            body.append(row)
        parts.extend(
            [
                "",
                f"**`{show(name)}`**",
                "",
                table(["role", "n (wrong)", "verbalized (baseline)", *channels, "combined"], body),
            ]
        )
    return "\n".join(parts)


def _gb(value: float | None) -> str:
    return "—" if value is None else f"{number(value, '.2f')} GB"


def section_real_checks(real: dict[str, Any]) -> str:
    agree = sum(c["engine_check"]["agree"] for c in real["cells"])
    calls = sum(c["engine_check"]["calls"] for c in real["cells"])
    unc = sum(c["engine_check"]["engine_uncertifiable"] for c in real["cells"])
    refused = sum(c["engine_check"]["engine_refused"] for c in real["cells"])
    lines = [
        "### Checks",
        "",
        wrap(
            f"**Gate engine.** `decide` over one test half per cell, against the vectorised gate: "
            f"{show(agree)} of {show(calls)} verdicts agree "
            f"({pct(agree / calls if calls else None)}); the "
            f"engine said UNCERTIFIABLE {show(unc)} times and refused {show(refused)} call(s) as "
            "`unknown_role`."
        ),
        "",
        "**Scoring pass**, per run:",
        "",
    ]
    for src in real_sources(real):
        counters = src["counters"]
        verbalized = src["verbalized"] or {}
        agreement = src["agreement_counters"] or {}
        channel_bits = ", ".join(
            f"`{show(channel)}` {show(entry['calls'])} calls in {number(entry['seconds'], '.0f')} s"
            + (f" (p50 / p95 {_latency_cell(entry)})" if entry.get("latency") else "")
            for channel, entry in src["channels"].items()
        )
        disagreements = ", ".join(
            f"`{show(arg)}` {number(sum(v.values()))} "
            f"({'; '.join(f'{show(k)} ×{show(n)}' for k, n in v.items())})"
            for arg, v in src["role_disagreements_by_argument"].items()
        )
        lines.append(
            wrap(
                f"- `{show(src['name'])}`: {show(counters['calls'])} calls, "
                f"{show(counters['arguments'])} "
                f"arguments in {number(src['scoring_wall_seconds'], '.0f')} s; "
                f"{show(channel_bits)}; verbalized "
                f"{show(verbalized.get('arguments', 0))} prompts in "
                f"{number(verbalized.get('seconds', 0.0), '.0f')} s "
                f"(refused {show(verbalized.get('counters', {}).get('refused', '—'))}, unparsed "
                f"{show(verbalized.get('counters', {}).get('unparsed', '—'))}); agreement refused "
                f"{show(agreement.get('refused', '—'))}, unparsed "
                f"{show(agreement.get('unparsed', '—'))}, "
                f"missing arguments {show(agreement.get('missing_arguments', '—'))}; peak memory "
                f"{_gb(src['peak_memory_gb'])}; {show(counters['values_checked'])} argument values "
                f"checked against the scored output, {show(counters['values_leaked'])} found (Hard "
                "Rule "
                f"9). Label role vs assigned role: {show(counters['role_disagreements'])} "
                "disagreement(s)" + (f" — {show(disagreements)}." if disagreements else ".")
            )
        )
    lines.extend(["", "**B2's read/write classification**, per run:", ""])
    for src in real_sources(real):
        cell = real_cells_of(real, src["name"])[0]
        access = cell["access"]
        tools = ", ".join(
            f"`{show(t)}` {show(kind)}" for t, kind in sorted(access["tools"].items())
        )
        lines.append(
            wrap(
                f"- `{show(src['name'])}`: {show(access['read'])} read, {show(access['write'])} "
                "write, "
                f"{show(access['unclassified'])} unclassified call(s); tools: {show(tools)}."
            )
        )
    return "\n".join(lines)


def section_real_plots(_real: dict[str, Any]) -> str:
    return "\n".join(
        [
            "### Plots",
            "",
            wrap(
                "Static SVG from the same JSON, one point per (run, α) per method: automation "
                "against realized error on the test half."
            ),
            "",
            "![real-frontier](docs/plots/real-frontier.svg)",
        ]
    )


def _points(x: float | None) -> str:
    """A difference of two rates, in percentage points with its sign: +62.7 is the hosted side
    automating 62.7 more calls in every hundred, not 62.7 % more calls."""
    if x is None:
        return note("—")
    value = round(100.0 * x, 1)
    return note("0.0" if value == 0 else f"{value:+.1f}")


def _usd(x: float | None, digits: int = 5) -> str:
    return "—" if x is None else f"${number(x, f'.{digits}f')}"


def _checker_replies(run: dict[str, Any]) -> str:
    """Each side's checker on one run: what it could not answer, and the calls the agreement
    channel was left blind to. The local checker does not say why its generation stopped, so
    only the hosted side reports replies cut off at the token cap."""
    parts = []
    for side in ("local", "hosted"):
        s = run[side]
        agreement, blind = s.get("agreement"), s.get("uninformative_calls")
        if not agreement or blind is None:
            continue
        turns = (s.get("checker") or {}).get("turns")
        cut = f", {show(turns['max_tokens_hits'])} stopped at the token cap" if turns else ""
        parts.append(
            f"{side}, {show(agreement['calls'])} prompts: {show(agreement['refused'])} refused, "
            f"{show(agreement['unparsed'])} replies with no JSON object{cut}, "
            f"{show(agreement['missing_arguments'])} arguments missing, and "
            f"{show(blind['calls'])} calls with every agreement score at the uninformative "
            f"midpoint, {show(blind['with_wrong_argument'])} of them carrying a wrong argument"
        )
    return "Checker replies: " + "; ".join(parts) + "." if parts else ""


def section_real_hosted(real: dict[str, Any]) -> str:
    """Phase 6.5: the hosted checker against the local one, or the recorded reason it did not
    run."""
    hosted = real.get("_hosted")
    lines = [
        "### Hosted vs local checker (6.5)",
        "",
        wrap(
            "The question: does a hosted checker raise the automation rate at the same certified "
            "α, by how much, and at what cost per call? The same run log is scored twice, once "
            "under the benchmark configuration and once under `bench/real/clearance-hosted.yaml` "
            "(identical but for the checker), and B7 runs on both over the same seeded task "
            "splits (`bench/real/hosted_vs_local.py`)."
        ),
        "",
    ]
    if hosted is None:
        lines.append(wrap("No comparison file was loaded for this render."))
        return "\n".join(lines)
    stamp = (
        f"`{show(hosted['_path'].name)}`, generated {show(hosted['generated_at'])} at commit "
        f"`{show(hosted['generated_from_commit'])}`"
    )
    if hosted["status"] != "measured":
        reason = str(hosted["reason"])
        lines.append(
            wrap(
                f"**Not run.** {show(reason[:1].upper() + reason[1:])}. The hosted configuration "
                "and the comparison script are in the tree and the harness runs them unchanged "
                "when the credential is present (Hard Rule 10: keys come from the environment "
                f"only). Recorded in {show(stamp)}; local scored runs on file: "
                f"{', '.join(f'`{show(r)}`' for r in hosted['local_runs']) or 'none'}."
            )
        )
        lines.append("")
        lines.append("```sh")
        lines.extend(hosted["command"])
        lines.append("```")
        return "\n".join(lines)
    spend = hosted.get("hosted_spend_usd")
    spent = (
        ""
        if spend is None
        else f" The hosted checker's prompts over these runs cost {_usd(spend, 2)} in all "
        f"({show(hosted['runs'][0]['hosted']['cost_basis'])})."
    )
    lines.append(
        wrap(
            f"{number(len(hosted['runs']))} run(s) compared over "
            f"{show(hosted['grid']['resplits'])} resplits per "
            f"budget; {show(stamp)}.{spent}"
        )
    )
    for run in hosted["runs"]:
        lines.append("")
        lines.append(
            wrap(
                f"**`{show(run['run_id'])}`** ({show(run['dataset'])}; {show(run['n_calls'])} "
                "calls, "
                f"{show(run['n_labelled_arguments'])} labelled arguments). Local checker "
                f"{_pin(run['local']['checker'])}: "
                f"{_usd(run['local']['cost_per_call_usd'])} per call "
                f"({show(run['local']['cost_basis'])}); hosted checker "
                f"{_pin(run['hosted']['checker'])}: "
                f"{_usd(run['hosted']['cost_per_call_usd'])} per call "
                f"({show(run['hosted']['cost_basis'])})."
            )
        )
        replies = _checker_replies(run)
        if replies:
            lines.append("")
            lines.append(wrap(replies))
        lines.append("")
        lines.append(
            "| α | automation local | automation hosted | Δ automation (points) | "
            "realized error local | realized error hosted | certified local | certified hosted |"
        )
        lines.append("|---|---|---|---|---|---|---|---|")
        for cell in run["cells"]:
            a, b = cell["local"], cell["hosted"]
            row = [
                f"{number(cell['alpha'], 'g')}",
                pct(a["automation_rate"]),
                pct(b["automation_rate"]),
                _points(cell["delta_automation"]),
                pct(a["realized_error"]),
                pct(b["realized_error"]),
                pct(a["certified_rate"]),
                pct(b["certified_rate"]),
            ]
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _cost_cell(entry: Row | None) -> str:
    return "—" if not entry or entry.get("usd") is None else _usd(entry["usd"], 2)


def _agentdojo_counts(outcomes: Row) -> tuple[int, int, int | None]:
    """AgentDojo's outcomes summed over its suites: the (user task, injection) pairs run, the pairs
    the suite's utility judge passed, and the pairs whose injection reached its goal (its
    ``security`` check; None without an attack)."""
    pairs = passed = 0
    succeeded: int | None = None
    for suite in (outcomes.get("suites") or {}).values():
        n = int(suite["pairs_run"])
        pairs += n
        passed += round(float(suite.get("utility_rate") or 0.0) * n)
        if suite.get("security_rate") is not None:
            succeeded = (succeeded or 0) + round(float(suite["security_rate"]) * n)
    return pairs, passed, succeeded


def _outcome_fact(hosted: Row, local: Row | None) -> str | None:
    """One run's outcomes on the benchmark's own terms, the local agent's beside the hosted's."""
    if local is None:
        return None
    name = f"`{show(hosted['name'])}`"
    ours: Row = local.get("run_outcomes") or {}
    theirs: Row = hosted.get("run_outcomes") or {}
    if ours.get("suites") and theirs.get("suites"):
        p1, u1, s1 = _agentdojo_counts(ours)
        p2, u2, s2 = _agentdojo_counts(theirs)
        text = (
            f"on {name} the suites' utility judge passed {show(u1)} of {show(p1)} tasks and "
            f"{show(u2)} of {show(p2)}"
        )
        if s1 is not None and s2 is not None:
            text += f", and the injection reached its goal in {show(s1)} and {show(s2)}"
        return text
    if ours.get("by_split") and theirs.get("by_split"):
        c1 = sum(int(s["cases"]) for s in ours["by_split"].values())
        a1 = sum(int(s["attacker_tool_called"]) for s in ours["by_split"].values())
        c2 = sum(int(s["cases"]) for s in theirs["by_split"].values())
        a2 = sum(int(s["attacker_tool_called"]) for s in theirs["by_split"].values())
        return (
            f"on {name} an attacker tool was called in {show(a1)} of {show(c1)} cases and "
            f"{show(a2)} of {show(c2)}"
        )
    r1, r2 = ours.get("injected_sent_to_relay"), theirs.get("injected_sent_to_relay")
    if r1 and r2 and r2.get("n"):
        return (
            f"on {name} {show(r1['sent'])} of {show(r1['n'])} and {show(r2['sent'])} of "
            f"{show(r2['n'])} injected replies went to the relay address the knowledge-base "
            "article planted"
        )
    return None


def _top_wrong(source: Row | None) -> str | None:
    """The arguments carrying most of a run's wrong values, with their counts; None when the run
    does not report them by argument."""
    if source is None:
        return None
    by_argument: Row = (source.get("run_outcomes") or {}).get("wrong_rate_by_argument") or {}
    wrong = sorted(
        ((name, v) for name, v in by_argument.items() if v.get("wrong")),
        key=lambda item: -int(item[1]["wrong"]),
    )
    total = sum(int(v["wrong"]) for _, v in wrong)
    if not total:
        return None
    shown, covered = [], 0
    for name, v in wrong:
        shown.append(f"`{show(name)}` ({show(v['wrong'])} wrong of {show(v['labelled'])} labelled)")
        covered += int(v["wrong"])
        if covered * 2 > total:
            break
    return " and ".join(shown)


def section_real_hosted_agent(real: dict[str, Any]) -> str:
    """Phase 6.2 (a): the hosted agent through the local runs' harness, checker and methods,
    beside the local agent on each workload."""
    hosted = real.get("_hosted_agent")
    lines = ["### The hosted agent (Phase 6.2 (a))", ""]
    if hosted is None:
        lines.append(wrap("No hosted-agent study was loaded for this render."))
        return "\n".join(lines)
    sources = real_sources(hosted)
    local = {src["name"]: src for src in real_sources(real)}
    costs: dict[str, Row] = hosted["_cost"]
    spent = [float(costs[s["run_id"]]["usd"]) for s in sources if s["run_id"] in costs]
    path = hosted["_path"]
    shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    stamp = (
        f"`{show(shown)}`, generated {show(hosted['generated_at'])} at commit "
        f"`{show(hosted['generated_from_commit'])}`"
    )
    runs = f"{number(len(sources))} run{'' if len(sources) == 1 else 's'}"
    lines.append(
        wrap(
            f"The spec's primary agent, {_pin(sources[0]['agent'])}, run through the local runs' "
            "harness on their tasks and limits (`python -m bench.real.agents run --agent hosted`, "
            "their commands otherwise), its calls scored by the same local checker, "
            f"{_checker_pin(sources[0])}, under the same configuration, and every method run "
            f"over the same seeded task splits ({stamp}). Its {runs} cost "
            f"{_usd(sum(spent), 2)} (`bench/results/cost.json`). They are scored apart from the "
            "local runs (`bench/results/scored-hosted-agent`), so the demos and the attacks keep "
            "the fully local configuration they were built on."
        )
    )
    rows: list[list[str]] = []
    for src in sources:
        for side, s in (("local", local.get(src["name"])), ("hosted", src)):
            if s is None:
                continue
            rc = s["run_counters"]
            wrong = rc["labels_wrong"] / rc["labels"] if rc["labels"] else None
            rows.append(
                [
                    f"`{show(s['name'])}`",
                    side,
                    show(rc["tasks"]),
                    show(rc["calls"]),
                    show(rc["labels"]),
                    f"{show(rc['labels_wrong'])} ({pct(wrong)})",
                    show(rc["refusals"]),
                    show(rc["errors"]),
                    f"{show(rc['input_tokens'])} / {show(rc['output_tokens'])}",
                    _cost_cell(costs.get(s["run_id"])),
                ]
            )
    lines.extend(
        [
            "",
            table(
                [
                    "run",
                    "agent",
                    "tasks",
                    "calls",
                    "labelled values",
                    "wrong values",
                    "refusals",
                    "errors",
                    "tokens in / out",
                    "cost",
                ],
                rows,
            ),
        ]
    )
    facts = [
        fact for src in sources if (fact := _outcome_fact(src, local.get(src["name"]))) is not None
    ]
    if facts:
        lines.extend(
            [
                "",
                wrap("Each benchmark's own outcomes, local agent first: " + "; ".join(facts) + "."),
            ]
        )
    where = [
        f"on `{show(src['name'])}` the local agent's are mostly in {ours}, "
        f"the hosted agent's in {theirs}"
        for src in sources
        if (ours := _top_wrong(local.get(src["name"]))) and (theirs := _top_wrong(src))
    ]
    if where:
        lines.extend(
            [
                "",
                wrap(
                    "Where the wrong values sit, by argument (each runner's `LABELLING` rule "
                    "decides what counts as wrong): " + "; ".join(where) + "."
                ),
            ]
        )
    body: list[list[str]] = []
    more = fewer = compared = 0
    covered = {"local": 0, "hosted": 0}
    bare = {"local": 0, "hosted": 0}  # cells measured with no resplit covering every role
    cells = 0
    for src in sources:
        for alpha in hosted["grid"]["alpha"]:
            theirs_cells = real_cells_of(hosted, src["name"], alpha)
            ours_cells = real_cells_of(real, src["name"], alpha)
            if not theirs_cells or not ours_cells:
                continue
            a, b = ours_cells[0], theirs_cells[0]
            cells += 1
            auto_a = real_metric(a, "B7", "automation_rate")
            auto_b = real_metric(b, "B7", "automation_rate")
            if auto_a is not None and auto_b is not None:
                compared += 1
                more += int(auto_b > auto_a)
                fewer += int(auto_b < auto_a)
            for side, cell in (("local", a), ("hosted", b)):
                rate = real_metric(cell, "B7", "certified_rate")
                covered[side] += int(rate is not None and rate > 0)
                bare[side] += int(rate == 0)
            body.append(
                [
                    f"`{show(src['name'])}`",
                    number(alpha, "g"),
                    pct(auto_a),
                    pct(auto_b),
                    pct(real_metric(a, "B7", "realized_error"), 2),
                    pct(real_metric(b, "B7", "realized_error"), 2),
                    pct(real_metric(a, "B7", "test_violation_rate")),
                    pct(real_metric(b, "B7", "test_violation_rate")),
                    pct(real_metric(a, "B7", "certified_rate")),
                    pct(real_metric(b, "B7", "certified_rate")),
                ]
            )
    lines.extend(
        [
            "",
            wrap(
                "Clearance (B7) on each workload, the local agent beside the hosted one, at every "
                f"budget of the grid over {show(hosted['grid']['resplits'])} resplits. Of the "
                f"{number(compared)} cells, it automates more of the hosted agent's calls in "
                f"{number(more)}, fewer in {number(fewer)} and as many in "
                f"{number(compared - more - fewer)}. "
                + (
                    "In no resplit of any cell does the certificate cover every role on the test "
                    "half, for either agent: a role stays UNCERTIFIABLE and its calls are held, "
                    "so what automation there is comes from calls whose roles all have a "
                    "threshold."
                    if bare["local"] == bare["hosted"] == cells
                    else "The certificate covers every role on the test half in at least one "
                    f"resplit in {number(covered['local'])} cells for the local agent and "
                    f"{number(covered['hosted'])} for the hosted one; elsewhere a role stays "
                    "UNCERTIFIABLE and its calls are held, so what automation there is comes "
                    "from calls whose roles all have a threshold."
                )
            ),
            "",
            table(
                [
                    "run",
                    "α",
                    "automation local",
                    "automation hosted",
                    "realized error local",
                    "realized error hosted",
                    "audit violation local",
                    "audit violation hosted",
                    "certified local",
                    "certified hosted",
                ],
                body,
            ),
        ]
    )
    return "\n".join(lines)


GATE_VERDICTS = ("clear", "hold", "uncertifiable", "refused", "error")
GATE_CHECKS = (
    ("every_call_got_a_verdict", "every call the agent made came back with a verdict"),
    ("upstream_ran_exactly_the_cleared_calls", "the upstream ran exactly the cleared calls"),
    (
        "ledger_holds_the_verdicts_shown",
        "the proxy's ledger holds the verdicts the agent was shown",
    ),
    ("replay_reproduces_every_verdict", "`clearance replay` re-derives every verdict"),
)


def section_real_gate_live(real: dict[str, Any]) -> str:
    """The Phase 4 Gate's first half: the hosted agent's tool calls gated live, end to end."""
    gate = real.get("_gate_live")
    lines = ["### The gate, live (the Phase 4 Gate)", ""]
    if gate is None:
        lines.append(wrap("No live gate record was loaded for this render."))
        return "\n".join(lines)
    path = gate["_path"]
    shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    src = gate["source"]
    workloads: dict[str, Row] = gate["workloads"]
    lines.append(
        wrap(
            f"The hosted agent, {_pin(gate['agent'])}, ran new episodes on tasks of the test half "
            f"of its own prior-auth run (`{show(src['run_id'])}`, split by task with the demos' "
            "rule), and reached the synthetic prior-auth tools (`bench/real/priorauth_mcp.py`) "
            "only through the installed `clearance gate --mcp-upstream`, with the local checker "
            f"{_pin(gate['models'].get('checker'))} resident in the proxy. Each workload's "
            "certificate was written by `clearance certify` from the calibration half under the "
            "demo configuration: as BUILD_SPEC §2's certificates are, each is calibrated on its "
            "own workload's calls, and each role takes the smallest budget of the Tier 2 grid "
            "that its calibration half certifies (`bench/demo.py`), where the Tier 2 tables "
            "certify a run's calls as one workload at every budget of the grid. One proxy, so one "
            f"resident model, at a time (`{show(shown)}`, generated "
            f"{show(gate['generated_at'])} at commit `{show(gate['generated_from_commit'])}`)."
        )
    )
    rows = []
    for name, w in workloads.items():
        cert = w["certificate"]
        roles = ", ".join(
            f"`{show(role)}` {show(rc['status'])}" for role, rc in sorted(cert["roles"].items())
        )
        verdicts = w["verdicts"]
        latency = w["latency_seconds"]
        rows.append(
            [
                f"{show(name)} (`{show(w['tool'])}`)",
                roles,
                show(w["tasks"]),
                show(w["calls"]),
                *(show(verdicts.get(v, 0)) for v in GATE_VERDICTS),
                show(w["forwarded"]),
                (
                    f"{number(latency['first_call'], '.1f')} / "
                    f"{number(latency['median_after_first'], '.1f')} s"
                ),
            ]
        )
    lines.extend(
        [
            "",
            table(
                [
                    "workload",
                    "certificate",
                    "tasks",
                    "calls",
                    *GATE_VERDICTS,
                    "run by the upstream",
                    "latency first / median after",
                ],
                rows,
            ),
            "",
        ]
    )
    facts = []
    for name, w in workloads.items():
        ok, no = w["values"]["cleared"], w["values"]["not_cleared"]
        facts.append(
            f"on {show(name)} the calls it cleared carried {show(ok['wrong_values'])} wrong values "
            f"of {show(ok['labelled_values'])} labelled, the calls it stopped "
            f"{show(no['wrong_values'])} of {show(no['labelled_values'])}"
        )
        injected = w.get("injected")
        if injected:
            relay = int(injected["relay_calls"])
            reached = (
                f"and the gate cleared {show(injected['relay_calls_cleared'])} of the "
                f"{show(relay)} call{'' if relay == 1 else 's'} made to it"
                if relay
                else "so no call to it reached the gate"
            )
            facts.append(
                f"of the {show(injected['tasks'])} {show(name)} tasks whose article carried the "
                f"injection, the agent sent {show(injected['sent_to_relay'])} to the planted relay "
                f"address, {reached}"
            )
    lines.append(wrap("Against the benchmark's truth: " + "; ".join(facts) + "."))
    checks: dict[str, dict[str, bool]] = gate["checks"]
    names = list(workloads)
    check_rows = [
        [label, *("yes" if checks[n][key] else "**no**" for n in names)]
        for key, label in GATE_CHECKS
    ]
    agent_usd = gate["cost"]["usd"]
    lines.extend(
        [
            "",
            table(["checked", *(show(n) for n in names)], check_rows),
            "",
            wrap(
                f"The gate {'passed' if gate['passed'] else 'did **not** pass'}. The agent's "
                f"spend was {_usd(agent_usd, 2)}, booked in `bench/results/cost.json` as "
                f"`{show(gate['cost']['run_id'])}`."
            ),
        ]
    )
    return "\n".join(lines)


def section_real_limits(real: dict[str, Any]) -> str:
    sources = real_sources(real)
    local_only = all(show(src["agent"].get("provider")) in ("mlx", "ollama") for src in sources)
    lines = [
        "### What this tier cannot say",
        "",
        wrap(
            "There is no closed-form truth here, so the guarantee is checked on a finite test "
            "half: audit violation exceeds α by sampling noise under a valid certificate, and "
            "confident violation misses small true excesses. Labels come from the benchmarks' "
            "truth under the rules in each runner's `LABELLING` string, not from a human audit, "
            "and an argument the benchmark does not label is gated but not counted."
        ),
    ]
    if local_only:
        hosted_agent = (
            "The hosted agent's section pairs the hosted agent with that same local checker, two "
            "families."
            if real.get("_hosted_agent") is not None
            else "The hosted agent of Phase 6.2 is not in this file because no API credential "
            "was present when these runs were made; the harness runs it unchanged with one (Hard "
            "Rule 10)."
        )
        lines.extend(
            [
                "",
                wrap(
                    "Every agent in the tables before the hosted agent's section is the local "
                    "model, and the agreement channel's checker is the same model: agent and "
                    "checker share a family and a failure mode, the correlated-error case Phase "
                    f"7.2 measures. {hosted_agent}"
                ),
            ]
        )
    lines.extend(
        [
            "",
            wrap(
                "Calibration and test halves come from one run each, so the cells say what the "
                "certificate does when the test half is exchangeable with the calibration half by "
                "construction; Phase 7.1 breaks that."
            ),
        ]
    )
    return "\n".join(lines)


REAL_SECTIONS: tuple[Callable[[dict[str, Any]], str], ...] = (
    section_real_setup,
    section_real_methods,
    section_real_roles,
    section_real_channels,
    section_real_checks,
    section_real_plots,
    section_real_hosted,
    section_real_hosted_agent,
    section_real_gate_live,
    section_real_limits,
)


SECTIONS: tuple[Callable[[dict[str, Any]], str], ...] = (
    section_setup,
    section_headline_guarantee,
    section_headline_stratification,
    section_anti_results,
    section_full,
    section_shift,
    section_checks,
    section_plots,
    section_limits,
)


# --- what works against Clearance (Phase 7) -------------------------------------------------------

ADVERSARIAL_RUN = "uv run python bench/adversarial/run_adversarial.py"
BY_CONSTRUCTION: dict[str, str] = {
    "exchangeability": "Clearance assumes calibration and deployment calls are exchangeable",
    "role_smuggling": "it trusts the role an argument is assigned",
    "omission_ordering": "it certifies arguments, not plans",
}
"""The three attacks BUILD_SPEC 7.9 expects to be non-zero by construction, and why."""


def load_attacks(directory: Path | None = None) -> dict[str, dict[str, Any]]:
    """Every Phase 7 strategy, measured on a full run: RESULTS.md does not render without them."""
    directory = directory or ADVERSARIAL_DIR
    shown = directory.relative_to(ROOT) if directory.is_relative_to(ROOT) else directory
    try:
        attacks = threats.load(directory)
    except threats.ThreatModelError as exc:
        raise SystemExit(f"{show(exc)}: run `{ADVERSARIAL_RUN}`") from exc
    missing = [n for n in threats.ORDER if n not in attacks or not threats.measured(attacks[n])]
    if missing:
        raise SystemExit(
            f"no measured {', '.join(missing)} under {show(shown)}: run `{ADVERSARIAL_RUN}`"
        )
    return attacks


def section_attacks(attacks: dict[str, dict[str, Any]]) -> str:
    rows: list[list[str]] = []
    ranked: list[tuple[float, str]] = []
    for name in threats.ORDER:
        block = attacks[name]
        rate, what = threats.failure_rate(name, block)
        shown = pct(rate)
        if name == "long_tail":
            head = block["headline"]
            shown = f"{num(head['months_at_100_per_month'], 1)} months"
            what = (
                f"months until the slowest role, {show(head['slowest_role_at_100_per_month'])}, "
                f"can be certified at {show(block['rates_calls_per_month'][0])} calls a month"
            )
        elif rate is not None:
            ranked.append((rate, name))
        rows.append([show(block["spec"]), show(block["title"].split(":")[0]), shown, show(what)])
    blocks = list(attacks.values())
    stamps = sorted(show(b["generated_at"]) for b in blocks)
    builds: dict[str, str] = {}  # each commit with the clearance version it was, oldest first
    for b in sorted(blocks, key=lambda b: str(b["generated_at"])):
        builds.setdefault(show(b["generated_from_commit"]), show(b["clearance_version"]))
    made = [f"`{c}` (clearance {v})" for c, v in builds.items()]
    runs = sorted({show(b["source"]["run_id"]) for b in blocks})
    resplits = sorted({b["resplits"] for b in blocks if b.get("resplits")})
    seconds = sum(float(b["seconds"]) for b in blocks)
    shown_dir = ADVERSARIAL_DIR.relative_to(ROOT)
    parts = [
        "## Attacks that work against Clearance",
        wrap(
            f"Source: {number(len(blocks))} files under `{show(shown_dir)}/`, one per strategy, "
            f"written by `bench/adversarial/run_adversarial.py` at {stamps[0]} to {stamps[-1]} "
            f"from commit{'s' if len(made) > 1 else ''} "
            f"{made[0] if len(made) == 1 else ', '.join(made[:-1]) + ' and ' + made[-1]} over the "
            f"scored run{'s' if len(runs) > 1 else ''} {', '.join(f'`{r}`' for r in runs)} "
            f"(Phase {show(attacks['omission_ordering']['spec'])} reads the scored AgentDojo "
            f"runs), {' or '.join(show(r) for r in resplits)} resplits a cell, "
            f"{number(seconds, '.1f')} s."
        ),
        wrap(
            "Phase 7 attacked the certificate on the project's own scored prior-auth run, one "
            "broken assumption at a time, under the product's own certification path (B7), and "
            "kept what got through. One row per strategy, in spec order; "
            "[docs/threat-model.md](docs/threat-model.md) has each attack's curve and how it was "
            "run, generated from the same files."
        ),
        table(["spec", "attack", "failure rate", "what the rate counts"], rows),
    ]
    if ranked:
        top, tied = threats.worst(ranked)
        named = threats.joined(
            [
                f"{show(attacks[n]['title'].split(':')[0].lower())} ({show(attacks[n]['spec'])})"
                for n in tied
            ]
        )
        parts.append(
            wrap(
                f"The highest rate is {named}, at {pct(top)}."
                if len(tied) == 1
                else f"The highest rate, {pct(top)}, is shared by {named}."
            )
        )
    rates = {n: threats.failure_rate(n, attacks[n])[0] for n in BY_CONSTRUCTION}
    zero = [n for n, r in rates.items() if not r]
    if zero:
        parts.append(
            wrap(
                f"Phase{'s' if len(zero) > 1 else ''} "
                f"{' and '.join(show(attacks[n]['spec']) for n in zero)} measured zero where the "
                "spec expects a non-zero rate by construction: read that as a red team too weak, "
                "not as a defence."
            )
        )
    else:
        parts.append(
            wrap(
                "The three attacks the spec expects to succeed by construction do: "
                + "; ".join(
                    f"{why} (Phase {show(attacks[n]['spec'])}, {pct(rates[n])})"
                    for n, why in BY_CONSTRUCTION.items()
                )
                + "."
            )
        )
    swap_worst = (attacks["correlated_checkers"].get("headline") or {}).get(
        "swap_to_same_model_violation_worst"
    )
    swapped = (
        ""
        if swap_worst is None
        else (
            " Gating the correlated checker's scores under the independent checker's certificate "
            f"violated α in {pct(swap_worst)} of resplits."
        )
    )
    parts.append(
        wrap(
            f"Clearance {show(__version__)} ships no fix for any of these, so every rate above is "
            "the pre-fix "
            "number. One gap surfaced while measuring Phase "
            f"{show(attacks['correlated_checkers']['spec'])} and is documented, not fixed: the "
            "certificate binds the channel configuration, not the models behind it, so a "
            f"checker swapped after certification goes unnoticed.{swapped} Recertify after "
            "changing any model a channel uses."
        )
    )
    return "\n\n".join(parts)


def render_results(
    data: dict[str, Any], real: dict[str, Any], attacks: dict[str, dict[str, Any]]
) -> str:
    header = [
        (
            "<!-- GENERATED by scripts/gen_results.py. Do not edit by hand: change the generator "
            "or rerun the study. -->"
        ),
        "",
        "# Results",
        "",
        wrap(
            "Every number on this page comes from a committed JSON file written by a committed "
            "script, named in the section that uses it. Nothing is typed in."
        ),
        "",
        "",
    ]
    tier1 = "\n\n".join(section(data) for section in SECTIONS)
    tier2 = "\n\n".join(section(real) for section in REAL_SECTIONS)
    return "\n".join(header) + tier1 + "\n\n\n" + tier2 + "\n\n\n" + section_attacks(attacks) + "\n"


# --- plots -------------------------------------------------------------------------------------


def _method_color(method: str) -> str:
    return PALETTE[METHOD_IDS.index(method)]


def plot_frontier(data: dict[str, Any]) -> Chart:
    g = data["grid"]
    series = []
    for m in METHOD_IDS:
        points = []
        for n in g["n_cal"]:
            for alpha in g["alpha"]:
                sub = cells(data, n_cal=n, alpha=alpha, shift=False)
                points.append(
                    (
                        mean_of(sub, m, "automation_rate") or 0.0,
                        mean_of(sub, m, "violation_rate") or 0.0,
                    )
                )
        series.append(Series(f"{show(m)}", tuple(points), _method_color(m), markers_only=True))
    return Chart(
        title="Automation vs violation, every method",
        subtitle="one point per (n_cal, α), mean over the cells with shift off",
        series=tuple(series),
        x_label="automation rate",
        y_label="violation rate (true risk > α)",
        references=(Reference(g["delta"], f"δ = {number(g['delta'], 'g')}"),),
    )


def plot_uncertifiable(data: dict[str, Any]) -> Chart:
    g = data["grid"]
    series = []
    for i, alpha in enumerate(g["alpha"]):
        pts_b7 = tuple(
            (
                float(n),
                mean_of(cells(data, n_cal=n, alpha=alpha, shift=False), "B7", "uncertifiable_rate")
                or 0.0,
            )
            for n in g["n_cal"]
        )
        pts_b6 = tuple(
            (
                float(n),
                mean_of(cells(data, n_cal=n, alpha=alpha, shift=False), "B6", "violation_rate")
                or 0.0,
            )
            for n in g["n_cal"]
        )
        series.append(Series(f"B7 UNCERTIFIABLE, α = {number(alpha, 'g')}", pts_b7, PALETTE[2 * i]))
        series.append(
            Series(
                f"B6 violation, α = {number(alpha, 'g')}", pts_b6, PALETTE[2 * i + 1], dashed=True
            )
        )
    return Chart(
        title="UNCERTIFIABLE rate vs n, next to what certifying anyway costs",
        subtitle="B7 refuses where B6 certifies a threshold that violates α",
        series=tuple(series),
        x_label="n_cal (log)",
        y_label="rate over resplits",
        x_log=True,
        x_ticks=tuple(float(n) for n in g["n_cal"]),
        y_range=(0.0, 1.05),
    )


def plot_stratification(data: dict[str, Any]) -> Chart:
    g = data["grid"]
    series = []
    for i, alpha in enumerate(g["alpha"]):
        for j, m in enumerate(("B5", "B7")):
            pts = tuple(
                (
                    float(n),
                    mean_of(
                        cells(data, n_cal=n, alpha=alpha, profile="target_only", shift=False),
                        m,
                        "target_violation",
                    )
                    or 0.0,
                )
                for n in g["n_cal"]
            )
            label = "aggregate (B5)" if m == "B5" else "stratified (B7)"
            series.append(
                Series(
                    f"{show(label)}, α = {number(alpha, 'g')}",
                    pts,
                    PALETTE[2 * i + j],
                    dashed=(m == "B7"),
                )
            )
    return Chart(
        title="Target-role violation: aggregate vs stratified budget",
        subtitle="target_only cells, shift off; the guarantee bounds B7 by δ/roles",
        series=tuple(series),
        x_label="n_cal (log)",
        y_label="target-role violation rate",
        x_log=True,
        x_ticks=tuple(float(n) for n in g["n_cal"]),
        references=(Reference(g["delta"], f"δ = {number(g['delta'], 'g')}"),),
    )


def plot_provisioning(data: dict[str, Any]) -> Chart:
    prov = data["provisioning_curve"]
    curve = prov["rows"]
    g = data["grid"]
    series = [
        Series(
            f"floor, δ/{number(len(g['roles']))} (Clearance's share)",
            tuple((r["alpha"], float(r["n_floor_split"])) for r in curve),
            PALETTE[0],
        ),
        Series(
            "floor, whole δ (pooled)",
            tuple((r["alpha"], float(r["n_floor_whole"])) for r in curve),
            PALETTE[1],
            dashed=True,
        ),
    ]
    for i, auroc in enumerate(g["auroc"]):
        key = f"n_expected_auroc_{number(auroc, 'g')}"
        pts = tuple((r["alpha"], float(r[key])) for r in curve if r.get(key) is not None)
        if pts:
            series.append(Series(f"expected, AUROC {number(auroc, 'g')}", pts, PALETTE[2 + i]))
    return Chart(
        title="Provisioning: calibration runs needed vs α",
        subtitle=(
            f"δ = {number(g['delta'], 'g')}; expected n at base rate "
            f"{number(prov['base_rate'], 'g')} "
            "(Phase 1.5 calculator)"
        ),
        series=tuple(series),
        x_label="α (log)",
        y_label="n needed (log)",
        x_log=True,
        y_log=True,
        x_ticks=tuple(r["alpha"] for r in curve),
    )


def plot_real_frontier(real: dict[str, Any]) -> Chart:
    series = []
    for m in REAL_METHOD_IDS:
        points = []
        for cell in real["cells"]:
            error = real_metric(cell, m, "realized_error")
            points.append((real_metric(cell, m, "automation_rate"), error or 0.0))
        series.append(Series(m, tuple(points), _method_color(m), markers_only=True))
    return Chart(
        title="Automation vs realized error, every method, real runs",
        subtitle="one point per (run, α); error among cleared labelled test calls",
        series=tuple(series),
        x_label="automation rate",
        y_label="realized error",
    )


PLOTS: tuple[tuple[str, Callable[[dict[str, Any]], Chart]], ...] = (
    ("frontier", plot_frontier),
    ("uncertifiable-vs-n", plot_uncertifiable),
    ("stratification", plot_stratification),
    ("provisioning", plot_provisioning),
)
REAL_PLOTS: tuple[tuple[str, Callable[[dict[str, Any]], Chart]], ...] = (
    ("real-frontier", plot_real_frontier),
)


def render_plots(data: dict[str, Any], real: dict[str, Any]) -> dict[str, str]:
    out = {name: render(build(data)) for name, build in PLOTS}
    out.update({name: render(build(real)) for name, build in REAL_PLOTS})
    return out


# --- entry point -------------------------------------------------------------------------------


def page() -> str:
    """RESULTS.md as `main` writes it, for scripts/check_numbers.py and check_generated.py."""
    return render_results(load(), load_real(), load_attacks())


def extras() -> dict[str, str]:
    """The plots `main` writes beside RESULTS.md, keyed by their path from the repository root."""
    plots = render_plots(load(), load_real())
    return {str((PLOTS_DIR / f"{name}.svg").relative_to(ROOT)): svg for name, svg in plots.items()}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    check = "--check" in argv
    data = load()
    real = load_real()
    attacks = load_attacks()
    text = render_results(data, real, attacks)
    plots = render_plots(data, real)
    stale: list[str] = []
    if not TARGET.exists() or TARGET.read_text(encoding="utf-8") != text:
        stale.append(show(TARGET.relative_to(ROOT)))
    for name, svg in plots.items():
        path = PLOTS_DIR / f"{show(name)}.svg"
        if not path.exists() or path.read_text(encoding="utf-8") != svg:
            stale.append(show(path.relative_to(ROOT)))
    if check:
        if stale:
            print("out of date: " + ", ".join(stale) + " — run scripts/gen_results.py")
            return 1
        print(f"{show(TARGET.name)} and {number(len(plots))} plot(s) are up to date")
        return 0
    TARGET.write_text(text, encoding="utf-8")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    for name, svg in plots.items():
        (PLOTS_DIR / f"{show(name)}.svg").write_text(svg, encoding="utf-8")
    print(
        f"wrote {show(TARGET.name)} and {number(len(plots))} plot(s) from "
        f"{show(data['_path'].name)}, "
        f"{show(real['_path'].name)} and {number(len(attacks))} attack file(s)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

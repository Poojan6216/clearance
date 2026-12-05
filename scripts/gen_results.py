"""Generate RESULTS.md and docs/plots/*.svg from the newest committed simulation study.

Every number in the document comes from ``bench/results/sim-<ts>.json``; nothing is typed in.
The document is never hand-edited (Hard Rule 5 of BUILD_SPEC.md): change the generator or rerun
the study. Usage:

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

from bench.sim.baselines import METHOD_IDS  # noqa: E402
from bench.sim.plots import PALETTE, Chart, Reference, Series, render  # noqa: E402
from bench.sim.run_sim import metrics_of  # noqa: E402

RESULTS_DIR = ROOT / "bench" / "results"
TARGET = ROOT / "RESULTS.md"
PLOTS_DIR = ROOT / "docs" / "plots"
PAPER = "arXiv 2607.24343"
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
        raise SystemExit(f"{path} is not a format-1 simulation study")
    if data.get("subset") != "all":
        raise SystemExit(f"{path} is a {data.get('subset')!r} run; RESULTS.md needs --all")
    data["_path"] = path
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
    return "—" if x is None else f"{100.0 * x:.{digits}f} %"


def num(x: float | None, digits: int = 3) -> str:
    return "—" if x is None else f"{x:.{digits}f}"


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
            line = f"{line} {word}" if line else word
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
            f"Source: `bench/results/{data['_path'].name}`, written by "
            f"`bench/sim/run_sim.py --all` at {data['generated_at']} from commit "
            f"`{data['generated_from_commit']}` (clearance {data['clearance_version']}), "
            f"{n_cells} cells × {g['resplits']} resplits, {data['summary']['seconds']} s."
        ),
        "",
        wrap(
            f"An action has {len(g['roles'])} arguments, one per role ({', '.join(g['roles'])}), "
            "each scored by its own channel. A cell fixes the base error rate μ of the error-prone "
            f"role(s) ∈ {{{', '.join(f'{x:g}' for x in g['mu'])}}}, the scorer AUROC ∈ "
            f"{{{', '.join(f'{x:g}' for x in g['auroc'])}}}, the calibration size n_cal ∈ "
            f"{{{', '.join(str(x) for x in g['n_cal'])}}}, the per-role budget α ∈ "
            f"{{{', '.join(f'{x:g}' for x in g['alpha'])}}} at δ = {g['delta']:g}, the error "
            "profile (`uniform`: every role errs at μ; `target_only`: the target errs at μ, the "
            f"others at {a['clean_factor']:g}·μ), correlated errors on or off (a common cause "
            f"that makes every argument of an action wrong with probability {a['common_cause']:g}) "
            "and shift after calibration on or off (the error-prone roles err "
            f"{a['shift_factor']:g}× as often on the runtime stream; the scores' conditional "
            "distributions do not move). Every cell draws "
            f"{g['resplits']} calibration streams and, for each, {g['n_test']} runtime actions, "
            "from a SHA-256 seed of the cell's tag."
        ),
        "",
        "Assumptions the simulation makes, stated so they can be replaced by Tier 2 measurements:",
        "",
        wrap(
            f"- **B2** declares {a['read_share']:.0%} of actions reads (run without review) and "
            "the rest writes (always reviewed); the synthetic action has no read/write attribute."
        ),
        wrap(
            "- **Verbalized confidence** (B3, B4) is a worse scorer than the channels (AUROC lower "
            f"by {v['auroc_penalty']:g}, never below {v['auroc_floor']:g}) that is also "
            f"overconfident: it only says {v['low']:.2f} to 1.00 and rates "
            f"{v['share_above_vendor_correct']:.0%} of the *correct* arguments at or above the "
            f"vendor threshold {a['vendor_threshold']:.2f}."
        ),
        wrap(
            "- **B6** is the Learn-Then-Test threshold search with its exact binomial test "
            "replaced by the plug-in check a team makes on a validation set (empirical error ≤ "
            "α). An LTT that keeps its test cannot certify at n = 50 with or without a floor, so "
            "the ablation "
            'that "certifies anything" has to drop the test too.'
        ),
        wrap(
            "- The **shift detector** is the shipped two-sample KS check on the target role's "
            f"scores at level {a['alpha_shift']:g}, with the whole runtime stream as the window."
        ),
        "",
        "Metrics, always together (a method's row is never shown without both):",
        "",
        "- **automation**: fraction of runtime actions CLEARed; **review load** = 1 − automation.",
        wrap(
            "- **realized error**: P(some argument wrong | CLEARed) on the runtime stream, mean "
            "over the resplits that cleared anything."
        ),
        wrap(
            "- **violation rate** (the guarantee check): fraction of resplits in which some role "
            "was certified at a threshold whose *true* selective risk — the closed form of the "
            "generating model, an infinite test stream — exceeds α. The certificate bounds this by "
            "δ. **audit violation** is the same check on the finite runtime stream (what an audit "
            f"of {g['n_test']} actions would see): it exceeds α by sampling noise even under a "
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
                    f"{m} {data['methods'][m]}",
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
                    f"**n_cal = {n}, α = {alpha:g}** ({len(rows)} cells)",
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
                f"{above} / {len(rows)}",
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
                str(n),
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
                f"Over the {len(rows)} cells with shift off: the fraction of resplits in which a "
                "certified threshold's true selective risk exceeds the role's α. A certificate "
                f"promises this is at most δ = {delta:g}. B7 exceeds δ in {b7_above} of "
                f"{len(rows)} cells (worst cell {pct(max(b7))}); the methods without a "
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
                    f"{alpha:g}",
                    str(n),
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
                f"{alpha:g}",
                f"{len(risks)} / {len(sub)}",
                pct(statistics.fmean(risks), 2) if risks else "—",
                f"{pct(min(risks), 2)} to {pct(max(risks), 2)}" if risks else "—",
                pct(statistics.fmean(realized), 2) if realized else "—",
                pct(statistics.fmean(b7_risks), 2) if b7_risks else "—",
                f"{sum(1 for r in risks if r > alpha)} / {len(risks)}",
            ]
        )
        if risks:
            inside = min(risks) <= PAPER_FIGURE <= max(risks)
            verdicts.append(
                f"at α = {alpha:g} the pooled budget's target-role selective error ranges "
                f"{pct(min(risks), 2)} to {pct(max(risks), 2)} over the cells where B5 certified "
                f"(mean {pct(statistics.fmean(risks), 2)}), so the preprint's ~{PAPER_FIGURE:.0%} "
                f"{'lies inside' if inside else 'lies outside'} the measured range"
            )
    return "\n".join(
        [
            "### Headline 2 — stratification",
            "",
            wrap(
                "On the `target_only` cells (the target errs at μ, the other two roles at "
                f"{data['assumptions']['clean_factor']:g}·μ) the pooled single threshold of B5 is "
                "set by the clean roles' arguments and lets the target through at a risk above its "
                "α. The target-role violation rate is the fraction of resplits in which the "
                "certified threshold's true target-role risk exceeds α; B7 splits δ over the roles "
                "and tests each on its own, so its target violation is bounded by "
                f"δ/{len(g['roles'])}."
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
                f"certified nothing are left out and counted). `[cited: {PAPER}]` reports that an "
                f"aggregate budget lets roughly {PAPER_FIGURE:.0%} of target arguments through "
                "wrong."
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
                f"δ = {delta:g}."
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
                    str(n),
                    f"{alpha:g}",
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
                    str(n),
                    f"{alpha:g}",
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
            "### Anti-result (a) — Clearance automates less than the 0.90-threshold baseline",
            "",
            wrap(
                f"B3 clears more actions than B7 in {b3_more} of {len(rows_all)} cells with shift "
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
        row = [f"{auroc:g}"]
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
                f"{data['assumptions']['shift_factor']:g}× as often on the runtime stream. The "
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
                f"otherwise. Fire rate at level {data['assumptions']['alpha_shift']:g} with shift "
                "on / off (the off column is the false-alarm rate), by AUROC and n_cal:"
            ),
            "",
            table(["AUROC \\ n_cal", *[str(n) for n in g["n_cal"]]], ks),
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
                f"values it was asked for. Largest absolute gap over all {len(data['cells'])} "
                f"cells: μ {worst_mu:.4f}, target-role AUROC {worst_auroc:.4f}, share of correct "
                "arguments "
                f"the verbalized scorer rates ≥ {data['assumptions']['vendor_threshold']:.2f}: "
                f"{worst_share:.4f}."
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
            *[f"![{name}](docs/plots/{name}.svg)" for name in names],
            "",
            wrap(
                "The provisioning curve is the Phase 1.5 calculator, not a simulation result: the "
                "floor n at Clearance's δ share and at the whole δ, and the expected n for the "
                f"grid's scorers at base rate {data['provisioning_curve']['base_rate']:g}."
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


def render_results(data: dict[str, Any]) -> str:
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
    body = "\n\n".join(section(data) for section in SECTIONS)
    return "\n".join(header) + body + "\n"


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
        series.append(Series(f"{m}", tuple(points), _method_color(m), markers_only=True))
    return Chart(
        title="Automation vs violation, every method",
        subtitle="one point per (n_cal, α), mean over the cells with shift off",
        series=tuple(series),
        x_label="automation rate",
        y_label="violation rate (true risk > α)",
        references=(Reference(g["delta"], f"δ = {g['delta']:g}"),),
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
        series.append(Series(f"B7 UNCERTIFIABLE, α = {alpha:g}", pts_b7, PALETTE[2 * i]))
        series.append(
            Series(f"B6 violation, α = {alpha:g}", pts_b6, PALETTE[2 * i + 1], dashed=True)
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
                Series(f"{label}, α = {alpha:g}", pts, PALETTE[2 * i + j], dashed=(m == "B7"))
            )
    return Chart(
        title="Target-role violation: aggregate vs stratified budget",
        subtitle="target_only cells, shift off; the guarantee bounds B7 by δ/roles",
        series=tuple(series),
        x_label="n_cal (log)",
        y_label="target-role violation rate",
        x_log=True,
        x_ticks=tuple(float(n) for n in g["n_cal"]),
        references=(Reference(g["delta"], f"δ = {g['delta']:g}"),),
    )


def plot_provisioning(data: dict[str, Any]) -> Chart:
    prov = data["provisioning_curve"]
    curve = prov["rows"]
    g = data["grid"]
    series = [
        Series(
            f"floor, δ/{len(g['roles'])} (Clearance's share)",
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
        key = f"n_expected_auroc_{auroc:g}"
        pts = tuple((r["alpha"], float(r[key])) for r in curve if r.get(key) is not None)
        if pts:
            series.append(Series(f"expected, AUROC {auroc:g}", pts, PALETTE[2 + i]))
    return Chart(
        title="Provisioning: calibration runs needed vs α",
        subtitle=(
            f"δ = {g['delta']:g}; expected n at base rate {prov['base_rate']:g} "
            "(Phase 1.5 calculator)"
        ),
        series=tuple(series),
        x_label="α (log)",
        y_label="n needed (log)",
        x_log=True,
        y_log=True,
        x_ticks=tuple(r["alpha"] for r in curve),
    )


PLOTS: tuple[tuple[str, Callable[[dict[str, Any]], Chart]], ...] = (
    ("frontier", plot_frontier),
    ("uncertifiable-vs-n", plot_uncertifiable),
    ("stratification", plot_stratification),
    ("provisioning", plot_provisioning),
)


def render_plots(data: dict[str, Any]) -> dict[str, str]:
    return {name: render(build(data)) for name, build in PLOTS}


# --- entry point -------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    check = "--check" in argv
    data = load()
    text = render_results(data)
    plots = render_plots(data)
    stale: list[str] = []
    if not TARGET.exists() or TARGET.read_text(encoding="utf-8") != text:
        stale.append(str(TARGET.relative_to(ROOT)))
    for name, svg in plots.items():
        path = PLOTS_DIR / f"{name}.svg"
        if not path.exists() or path.read_text(encoding="utf-8") != svg:
            stale.append(str(path.relative_to(ROOT)))
    if check:
        if stale:
            print("out of date: " + ", ".join(stale) + " — run scripts/gen_results.py")
            return 1
        print(f"{TARGET.name} and {len(plots)} plot(s) are up to date")
        return 0
    TARGET.write_text(text, encoding="utf-8")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    for name, svg in plots.items():
        (PLOTS_DIR / f"{name}.svg").write_text(svg, encoding="utf-8")
    print(f"wrote {TARGET.name} and {len(plots)} plot(s) from {data['_path'].name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

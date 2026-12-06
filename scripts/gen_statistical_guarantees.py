"""Generate docs/statistical-guarantees.md from the committed study results in bench/results/.

Every number in the document comes from one of the JSON files named at the top of the generated
page; nothing is typed in. Usage:

    uv run python scripts/gen_statistical_guarantees.py            # rewrite the document
    uv run python scripts/gen_statistical_guarantees.py --check    # fail if it is out of date
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bench.provenance import datum, note, number, show  # noqa: E402
from bench.sim.floor_frontier import (  # noqa: E402
    CONTINUOUS_CORRECT_HIGH,
    CONTINUOUS_CORRECT_LOW,
    DEMO3_ALPHA,
    DISCRETE_CORRECT,
)
from bench.sim.shift_check import LARGE_N_CAL, SPEC_SHIFT  # noqa: E402

from clearance.stats.provision import CONFIDENCE  # noqa: E402

RESULTS = ROOT / "bench" / "results"
TARGET = ROOT / "docs" / "statistical-guarantees.md"

STUDIES = {
    "ltt": "ltt-resplit.json",
    "mapie": "mapie-differential.json",
    "mondrian": "mondrian-resplit.json",
    "floor": "floor-frontier.json",
    "provision": "provision-check.json",
    "shift": "shift-check.json",
}


def load(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((RESULTS / STUDIES[name]).read_text(encoding="utf-8"))
    return data


def pct(x: float, digits: int = 2) -> str:
    return note(f"{100.0 * x:.{digits}f} %")


def num(x: float, digits: int = 4) -> str:
    return note(f"{x:.{digits}f}")


def table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(out)


def section_ltt(ltt: dict[str, Any]) -> str:
    cells = ltt["binormal"]["cells"]
    summary = ltt["binormal"]["summary"]
    by_delta: dict[float, list[dict[str, Any]]] = {}
    for c in cells:
        by_delta.setdefault(c["cell"]["delta"], []).append(c)
    delta_rows = []
    for delta in sorted(by_delta):
        group = by_delta[delta]
        worst = max(group, key=lambda c: c["violation_rate"])
        delta_rows.append(
            [
                f"{number(delta, 'g')}",
                show(len(group)),
                show(sum(c["passed"] for c in group)),
                pct(worst["violation_rate"]),
                pct(worst["max_violations_allowed"] / worst["resplits"]),
                pct(sum(c["certified"] for c in group) / sum(c["resplits"] for c in group)),
                num(sum(c["mean_automation_rate"] for c in group) / len(group), 3),
            ]
        )
    sweep = ltt["starts_sweep"]["summary"]["per_starts"]
    sweep_rows = [
        [
            datum(k),
            pct(v["mean_certified_fraction"]),
            num(v["mean_automation_rate"], 4),
            pct(v["max_violation_rate"]),
            "default" if int(k) == ltt["default_starts"] else "",
        ]
        for k, v in sorted(sweep.items(), key=lambda kv: int(kv[0]))
    ]
    nm = ltt["non_monotone"]
    nm_rows = [
        [
            datum(c["cell"]["tag"].split("|", 1)[1].replace("|", ", ").replace("auroc=-, ", "")),
            pct(c["violation_rate"]),
            pct(c["max_violations_allowed"] / c["resplits"]),
            pct(c["certified"] / c["resplits"]),
        ]
        for c in nm["cells"]
    ]
    grid = ltt["grid"]
    return f"""## 1. Learn-Then-Test holds its δ under resampling

Procedure: exact binomial p-values on the committed grid of {show(grid["size"])} thresholds
({number(grid["first"], ".2f")} down to {number(grid["last"], ".2f")} in steps of {
        show(grid["step"])
    }), {show(ltt["risk"])} risk,
fixed-sequence testing from {show(ltt["default_starts"])} pre-declared starts (level δ/{
        show(ltt["default_starts"])
    } per
walk, union bound). Each cell draws {
        number(ltt["resplits"], ",")
    } independent calibration sets from a binormal
scorer with known base error rate μ and AUROC, certifies a threshold on each, and looks up the
**true** selective risk at that threshold in closed form. A violation is a certified threshold whose
true risk exceeds α. The guarantee says the violation rate is at most δ.

Cells: {show(summary["cells"])} (μ × n × α × δ × AUROC). Cells passed: {
        show(summary["cells_passed"])
    }. Highest
violation rate in any cell: {pct(summary["max_violation_rate"])}; the cell closest to its δ is
`{show(summary["worst_cell"])}` at {
        pct(
            summary["max_violation_rate_minus_delta"]
            + float(summary["worst_cell"].split("delta=")[1].split("|")[0])
        )
    }
against δ = {show(summary["worst_cell"].split("delta=")[1].split("|")[0])}.

{
        table(
            [
                "δ",
                "cells",
                "passed",
                "worst violation rate",
                "its tolerance",
                "certified resplits",
                "mean automation",
            ],
            delta_rows,
        )
    }

Tolerance rule: a cell fails when its violation count exceeds the 1 − {
        show(ltt["tolerance"]["family_error"])
    }/cells
quantile of Bin({
        number(ltt["resplits"], ",")
    }, δ), so a perfectly valid procedure fails somewhere in the study with
probability at most {
        pct(ltt["tolerance"]["family_error"], 0)
    }. "Mean automation" counts an uncertified
resplit as automating nothing.

A finite test split of the same size n was also drawn for every resplit. Its realized selective
risk at the certified threshold exceeded α in up to {
        pct(summary["max_test_split_violation_rate"])
    } of
resplits in a cell whose true violation rate was {
        pct(
            max(
                c["violation_rate"]
                for c in cells
                if c["test_split_violation_rate"] == summary["max_test_split_violation_rate"]
            )
        )
    }:
a test split that small measures its own noise, not the guarantee, which is why the check above
uses the population risk.

### 1.1 Why the walk has more than one start

With selective risk the most conservative threshold clears the fewest calls, and a continuous score
never equals {number(grid["first"], ".2f")} exactly, so the single walk from λ = \
{number(grid["first"], ".2f")} that BUILD_SPEC §7 describes meets an
empty cleared set, whose p-value is the largest possible, and stops before it starts. The sweep
below runs every binormal cell at every number of starts ({
        show(ltt["starts_sweep"]["resplits"])
    } resplits per cell). One
start certifies nothing; the default was chosen as the number of starts with the largest mean
certified automation.
Every start is a level-δ/starts fixed sequence, so validity does not depend on the choice.

{table(["starts", "certified resplits", "mean automation", "worst violation rate", ""], sweep_rows)}

### 1.2 Non-monotone selective risk

A scorer whose true risk rises, falls and rises again as λ decreases
({
        ", ".join(
            f"{show(v)} sign changes at μ = {datum(k)}"
            for k, v in nm["risk_curve_sign_changes"].items()
        )
    }).
Fixed-sequence testing can only falsely certify by rejecting the first true null it meets, so
non-monotone risk costs power, never validity:

{table(["cell", "violation rate", "tolerance", "certified resplits"], nm_rows)}
"""


def section_mapie(m: dict[str, Any]) -> str:
    rows = [
        [
            b["risk"],
            show(b["starts"]),
            show(b["equal"]),
            show(b["ours_stricter"]),
            show(b["ours_more_permissive"]),
            show(b["ours_more_permissive_explained_by_ceil_artifact"]),
            show(b["both_uncertifiable"]),
            f"{show(b['correction_oracle_agreements'])}/{show(b['sets'])}",
            f"{number(b['pvalue_points_equal'], ',')}",
            f"{number(b['pvalue_points_ceil_artifact'], ',')}",
            show(b["pvalue_points_unexplained"]),
        ]
        for b in m["blocks"]
    ]
    verdict = m["verdict"]
    return f"""## 2. The MAPIE differential

MAPIE {show(m["mapie_version"])} (scikit-learn-contrib) is the test oracle. On {
        show(m["sets"])
    } random (score, label)
sets, drawn over base rates {show(m["draw"]["base_rates"])}, sizes {show(m["draw"]["sizes"])}, α {
        show(m["draw"]["alphas"])
    },
δ {show(m["draw"]["deltas"])} and AUROC in {
        show(m["draw"]["auroc_range"])
    }, three layers are compared like for like:
our p-values through MAPIE's `control_fwer` (correction oracle), MAPIE's Hoeffding-Bentkus p-values
against our exact tails (p-value oracle), and MAPIE's `BinaryClassificationController` end to end.

{
        table(
            [
                "risk",
                "starts",
                "equal",
                "ours stricter",
                "ours more permissive",
                "…explained by MAPIE's ceil artifact",
                "both uncertifiable",
                "correction oracle agrees",
                "p-value points equal",
                "…ceil artifact",
                "…unexplained",
            ],
            rows,
        )
    }

The ceil artifact: MAPIE computes its Bentkus term as `binom.cdf(ceil(n_obs · r_hat))` with
`r_hat = k / n_obs`; in floating point `ceil(n_obs · (k / n_obs))` is sometimes `k + 1`, which makes
MAPIE one error count more conservative at that grid point. Every p-value discrepancy in the table
is that artifact and nothing else, and every set where our threshold is more permissive than
MAPIE's end-to-end answer is one where the artifact stopped MAPIE's walk one step early.

Verdict: ours ever more permissive like for like — **{
        show(verdict["ours_ever_more_permissive_like_for_like"])
    }**;
correction oracle agrees on every set — **{
        show(verdict["all_correction_oracle_agree"])
    }**; every p-value
discrepancy is the ceil artifact — **{
        show(verdict["all_pvalue_discrepancies_are_ceil_artifact"])
    }**.
With one start the selective blocks are uncertifiable on every set for us *and* for MAPIE: the §1.1
finding, confirmed by the oracle.
"""


def section_mondrian(md: dict[str, Any]) -> str:
    rows = [
        [
            c["cell"]["scenario"],
            f"{number(c['cell']['delta'], 'g')}",
            c["cell"]["allocation"],
            pct(c["global_violation_rate"]),
            pct(c["sum_of_role_violation_rates"]),
            pct(c["max_violations_allowed"] / c["resplits"]),
            pct(c["all_roles_certified_fraction"]),
        ]
        for c in md["cells"]
    ]
    strict_alpha = min(v["alpha"] for v in md["roles"].values())
    strict_roles = sorted(r for r, v in md["roles"].items() if v["alpha"] == strict_alpha)
    strict = [c["roles"][r] for c in md["cells"] for r in strict_roles if r in c["roles"]]
    strict_max = max(r["certified_fraction"] for r in strict)
    strict_n = number(max(r["n"] for r in strict), ",")
    strict_rate = (
        f"never certify at\nn ≤ {strict_n} ({pct(strict_max, 1)} of resplits in every cell)"
        if strict_max == 0
        else f"certify in at most\n{pct(strict_max, 1)} of resplits in any cell at n ≤ {strict_n}"
    )
    sizes = ", ".join(
        f"{show(name)}: " + ", ".join(f"{show(r)} {show(n)}" for r, n in s.items())
        for name, s in md["scenarios"].items()
    )
    return f"""## 3. Six roles, one δ: the union bound holds

Each role has its own base rate and scorer quality ({
        ", ".join(
            f"{show(r)} μ={number(v['base_rate'], 'g')}/AUROC {number(v['auroc'], 'g')}/α "
            f"{number(v['alpha'], 'g')}"
            for r, v in md["roles"].items()
        )
    }),
its own calibration set, and a share of the global δ: equal, or weighted by
{
        ", ".join(f"{show(r)} {number(w, 'g')}" for r, w in md["weights"].items())
    } (a smaller share is a stronger certificate). Scenarios ({
        show(sizes)
    }). A global violation is any role
certified above its α; the union bound says its rate is at most δ. {
        number(md["resplits"], ",")
    } resplits per cell.

{
        table(
            [
                "scenario",
                "δ",
                "allocation",
                "global violation rate",
                "sum of role rates",
                "tolerance",
                "all roles certified",
            ],
            rows,
        )
    }

The all-roles-certified fraction is the honest price of stratification: \
{show(len(md["roles"]))} roles at δ/{show(len(md["roles"]))} and
{show(md["default_starts"])} starts put each walk at \
δ/{show(len(md["roles"]) * md["default_starts"])}, and the α = {number(strict_alpha, "g")} roles \
({", ".join(strict_roles)}) {strict_rate}. Sections 4 and 5 put the required n on that.
"""


def section_floor(f: dict[str, Any]) -> str:
    fl = f["floor"]
    fr = f["frontier"]
    demo = fl["demo3"]
    floor_rows = []
    for c in fl["cells"]:
        cell = c["cell"]
        floor_rows.append(
            [
                f"{number(cell['alpha'], 'g')}",
                f"{number(cell['delta'], 'g')}",
                show(cell["starts"]),
                cell["scorer"].replace("perfect_", ""),
                show(c["n_min"]),
                pct(c["certified_at_n_min"] / c["resplits"], 1),
                show(c["certified_below_n_min"]),
            ]
        )
    frontier_rows = [
        [
            datum(
                c["cell"]["scorer"]
                .replace("binormal_auroc=", "binormal, AUROC ")
                .replace("perfect_continuous", "perfect")
            ),
            show(c["cell"]["n"]),
            pct(c["certified"] / c["resplits"], 1),
            num(c["max_certified_automation"], 4),
            show(c["exceedances"]),
            show(c["violations"]),
            show(c["exceedances_without_violation"]),
        ]
        for c in fr["cells"]
    ]
    return f"""## 4. The certifiability floor and the feasibility frontier

**Floor.** With n calls, zero errors and one fixed-sequence walk at level δ/starts, the smallest α
any distribution-free certificate can state is `1 − (δ/starts)^(1/n)`; inverting gives the smallest
calibration set that could certify α at all. The table shows, for each (α, δ, starts) and a perfect
scorer, certification at exactly n_min and at n_min − 1 over {number(f["resplits"], ",")} resplits. The
*discrete* perfect scorer gives correct calls a score of exactly \
{number(DISCRETE_CORRECT, ".2f")}; the *continuous* one spreads
them over ({number(CONTINUOUS_CORRECT_LOW, "g")}, {number(CONTINUOUS_CORRECT_HIGH, "g")}], \
which a single walk from λ = \
{number(DISCRETE_CORRECT, ".2f")} can never certify (§1.1).

{table(["α", "δ", "starts", "perfect scorer", "n_min", "certified at n_min", "certified at n_min − 1"], floor_rows)}

Cells passed: {show(fl["summary"]["cells_passed"])}/{show(fl["summary"]["cells"])}. Certified below the floor, over
all cells: {show(fl["summary"]["max_certified_below_floor"])}.

**Demo 3, derived.** With {show(demo["n"])} labeled runs at δ = {show(demo["delta"])}, the floor is
{num(demo["floor_one_start"], 4)} with one start (the §7 form) and {num(demo["floor_default_starts"], 4)} with the
default {show(f["default_starts"])} starts. Certifying α = {number(DEMO3_ALPHA, "g")} needs \
{show(demo[f"n_needed_alpha_{DEMO3_ALPHA}_one_start"])} runs with one
start and {show(demo[f"n_needed_alpha_{DEMO3_ALPHA}_default_starts"])} with \
{show(f["default_starts"])} starts. (The spec's prose says \
{datum(spec_demo3_n())}; the arithmetic says
{show(demo[f"n_needed_alpha_{DEMO3_ALPHA}_one_start"])}.)

**Frontier.** If a role's base error rate is μ, any method whose cleared calls have selective risk
≤ α must hold at least (μ − α)/(1 − α) of calls, so automation is capped at (1 − μ)/(1 − α):
with μ = {show(fr["base_rate"])} and α = {show(fr["alpha"])}, hold ≥ {num(fr["min_hold_fraction"], 4)} and automate ≤
{num(fr["max_automation_rate"], 4)}. Over {number(f["resplits"], ",")} resplits per scorer the certified automation
never exceeds the ceiling except in resplits where the certificate itself is violated, which the
derivation says is the only way it can:

{table(["scorer", "n", "certified", "max certified automation", "above ceiling", "certificate violated", "above ceiling without violation"], frontier_rows)}

Population curves of every scorer satisfy R(λ) ≤ α ⟹ automation(λ) ≤ ceiling on all grid points:
**{show(fr["summary"]["all_population_curves_consistent"])}**.
"""


def section_provision(p: dict[str, Any]) -> str:
    rows = []
    for s in p["scenarios"]:
        exp = s["provision"]["expected"]
        fresh = s["fresh"]
        rows.append(
            [
                f"{number(s['alpha'], 'g')}",
                f"{number(s['base_rate'], 'g')}",
                f"{number(s['auroc'], 'g')}",
                show(s["provision"]["floor"]["n_floor"]),
                show(exp["n_expected"]) if exp["n_expected"] is not None else "out of reach",
                pct(fresh["success_rate"], 1) if fresh else "—",
                num(fresh["mean_automation_when_certified"], 3) if fresh else "—",
                pct(fresh["violation_rate"]) if fresh else "—",
            ]
        )
    return f"""## 5. The provisioning calculator keeps its word

For an assumed base rate and scorer AUROC the calculator returns the floor and the expected n at
which certification succeeds in at least {pct(p["target_success"], 0)} of resamples (criterion: the
one-sided {pct(CONFIDENCE, 0)} Clopper-Pearson lower bound on the resample success proportion). \
Fresh data, from a
different seed, is then drawn {number(p["resplits"], ",")} times at the recommended n. δ = {show(p["delta"])}, {show(p["default_starts"])} starts.

{table(["α", "μ", "AUROC", "floor n", "recommended n", "fresh success", "automation when certified", "violation rate"], rows)}

Scenarios: {show(p["summary"]["scenarios"])}; reachable: {show(p["summary"]["reachable"])}; passed: {show(p["summary"]["passed"])}. Lowest
fresh success at a recommended n: {pct(p["summary"]["min_fresh_success_rate"], 1)}.
"""


def section_shift(s: dict[str, Any]) -> str:
    stable = [c for c in s["cells"] if c["shift"] == 0.0]
    stable_rows = [
        [
            show(c["n_calibration"]),
            f"μ={number(c['base_rate'], 'g')}, AUROC {number(c['auroc'], 'g')}",
            pct(c["fire_rate"]),
            pct(c["p_at_least_one_fire_over_horizon"], 1),
        ]
        for c in stable
    ]
    shifts = sorted({c["shift"] for c in s["cells"]})
    det_rows = []
    for n_cal in sorted({c["n_calibration"] for c in s["cells"]}):
        for scorer in sorted({(c["base_rate"], c["auroc"]) for c in s["cells"]}):
            row = [show(n_cal), f"μ={number(scorer[0], 'g')}, AUROC {number(scorer[1], 'g')}"]
            for shift in shifts:
                cell = next(
                    c
                    for c in s["cells"]
                    if c["n_calibration"] == n_cal
                    and (c["base_rate"], c["auroc"]) == scorer
                    and c["shift"] == shift
                )
                row.append(pct(cell["fire_rate"], 1))
            det_rows.append(row)
    return f"""## 6. The shift monitor is a smoke detector, measured

Per role, the last {show(s["window"])} runtime scores are compared with the calibration scores by a
two-sample Kolmogorov-Smirnov test at α_shift = {show(s["alpha_shift"])}; a rejection recommends RECERTIFY.
This is a heuristic early warning with a per-window false-fire rate of about α_shift. It is **not**
an anytime-valid guarantee: nothing controls the error of watching an open-ended stream and stopping
when something looks off. Teams who need that should use a streaming monitor built on anytime-valid
confidence sequences, such as Benchlock. It also cannot see a shift in P(wrong | score) that leaves
the score distribution alone, because it never sees labels. {number(s["streams"], ",")} streams per cell.

**False fires on stable streams** (shift {number(stable[0]["shift"], "g")}; horizon = {show(s["horizon_windows"])} windows = the default
{number(s["horizon_windows"] * s["window"], ",")}-call certificate):

{table(["calibration n", "scorer", "false-fire rate per window", "P(any false RECERTIFY over the horizon)"], stable_rows)}

**Detection within the first window after the shift** ({show(s["shift_model"])}):

{table(["calibration n", "scorer"] + [f"shift {number(sh, 'g')}" for sh in shifts], det_rows)}

The spec's {number(SPEC_SHIFT, "g")} shift is caught at least \
{pct(s["summary"]["detection_rate_at_0.15_min"], 1)} of the time in every
cell and at least {pct(s["summary"]["detection_rate_at_0.15_min_n_cal_1000_plus"], 1)} once the calibration set has
{number(LARGE_N_CAL, ",")} scores. Mean false-fire rate across stable cells: {pct(s["summary"]["false_fire_rate_mean"])} against the
declared {pct(s["alpha_shift"])}.
"""


def render() -> str:
    data = {name: load(name) for name in STUDIES}
    sources = "\n".join(
        f"- `bench/results/{show(STUDIES[name])}` — generated {show(d['generated_at'])}"
        + (
            f" from commit `{show(d['generated_from_commit'])}`"
            if d.get("generated_from_commit")
            else ""
        )
        for name, d in data.items()
    )
    return f"""# Statistical guarantees: our own measured numbers

<!-- GENERATED by scripts/gen_statistical_guarantees.py from bench/results/*.json. Do not edit. -->

This page is generated from the committed results of Clearance's own simulation studies. It
contains no citations and no typed-in numbers: every figure below is read from one of these files,
each of which is produced by a script under `bench/sim/` with SHA-256-derived seeds and can be
regenerated with the command in its docstring.

{show(sources)}

The claim being checked throughout is the one every certificate makes: **P(true selective risk at
the certified threshold ≤ α) ≥ 1 − δ**, finite-sample, distribution-free, under exchangeability of
calibration and deployment calls for the role. Where the claim has limits, they are measured too.

{section_ltt(data["ltt"])}
{section_mapie(data["mapie"])}
{section_mondrian(data["mondrian"])}
{section_floor(data["floor"])}
{section_provision(data["provision"])}
{section_shift(data["shift"])}
---

Regenerate with `uv run python scripts/gen_statistical_guarantees.py`; `--check` fails when this
page and the JSON disagree, and `tests/test_generated_docs.py` runs that check in the suite.
"""


def spec_demo3_n() -> str:
    """The Demo 3 sample size BUILD_SPEC's prose quotes, read from the spec itself."""
    text = (ROOT / "BUILD_SPEC.md").read_text(encoding="utf-8")
    match = re.search(r"minimum (\d+) labeled runs with zero observed errors", text)
    if match is None:
        raise SystemExit("BUILD_SPEC.md no longer quotes the Demo 3 minimum; update this generator")
    return match.group(1)


def page() -> str:
    """The page as committed: what `main` writes."""
    return render()


def main(argv: list[str]) -> int:
    text = render()
    if "--check" in argv:
        current = TARGET.read_text(encoding="utf-8") if TARGET.exists() else ""
        if current != text:
            print(
                f"{TARGET.relative_to(ROOT)} is out of date; run scripts/gen_statistical_guarantees.py",
                file=sys.stderr,
            )
            return 1
        print(f"{TARGET.relative_to(ROOT)} is up to date")
        return 0
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(text, encoding="utf-8")
    print(f"wrote {TARGET.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

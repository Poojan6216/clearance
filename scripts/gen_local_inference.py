"""Generate docs/local-inference.md from the committed measurements in bench/results/.

Every number in the document comes from ``bench/results/local-inference.json`` (the checker
smoke measurement: load time, latency, peak memory, memory pressure for each pinned checker)
or ``bench/results/channels-priorauth.json`` (the full channel benchmark, including the
baseline's and the agreement channel's full passes over the synthetic corpus and the per-role
AUROC table behind the Phase 3 Gate); the default channel lists shown are read from
``clearance.yaml.example``. Nothing is typed in. Usage:

    uv run python scripts/gen_local_inference.py            # rewrite the document
    uv run python scripts/gen_local_inference.py --check    # fail if it is out of date
"""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path
from typing import Any

from bench.channels.metrics import CI_LEVEL
from bench.provenance import datum, note, number, show

from clearance.config import load_config
from clearance.model.calls import ArgumentRole

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench" / "results"
TARGET = ROOT / "docs" / "local-inference.md"
EXAMPLE_CONFIG = ROOT / "clearance.yaml.example"

SOURCES = {
    "smoke": "local-inference.json",
    "bench": "channels-priorauth.json",
    "two_pass": "two-pass.json",
    "hosted": "hosted-vs-local.json",
}
BLIND_SPOT_AUROC = 0.6
"""A model-backed channel scoring an argument below this AUROC is listed as a blind spot."""
GREEN = "normal"
"""The macOS memory-pressure level name that counts as green."""


def load(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((RESULTS / SOURCES[name]).read_text(encoding="utf-8"))
    return data


def hosted_measured(tp: dict[str, Any]) -> dict[str, Any] | None:
    """The Phase 6.5 hosted pass over the run the cost table priced, once it is measured."""
    path = RESULTS / SOURCES["hosted"]
    if not path.is_file():
        return None
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if data.get("status") != "measured":
        return None
    run_id = tp["source"]["run_id"]
    return next((r for r in data["runs"] if r["run_id"] == run_id), None)


def sentence(text: str) -> str:
    """``text`` with its first letter capitalised and nothing else touched (``str.capitalize``
    lowercases the rest: "Phase 6.5" would print as "phase 6.5")."""
    return text[:1].upper() + text[1:]


def prose(*fragments: str) -> str:
    """One paragraph from fragments, re-wrapped at 100 columns, at spaces only: a model id such as
    ``mlx:mlx-community/...`` inside backticks is never split at its hyphen."""
    text = " ".join(" ".join(fragments).split())
    return textwrap.fill(text, width=100, break_on_hyphens=False, break_long_words=False)


def num(x: float | None, digits: int = 2) -> str:
    return note("—" if x is None else f"{x:.{digits}f}")


def short(revision: str) -> str:
    return revision[:8]


def table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(out)


def pressure(block: dict[str, Any] | None) -> str:
    if not block or block.get("level_name") is None:
        return note("not sampled")
    free = block.get("free_percent")
    tail = f", {free:.0f} % free" if isinstance(free, (int, float)) else ""
    return note(f"{block['level_name']} (level {block['level']}{tail})")


def usd(x: float | None) -> str:
    return note("—" if x is None else f"${x:,.2f}")


def section_real_latency(tp: dict[str, Any]) -> str:
    """Phase 6.4: per-channel and per-model latency over a real agent's run, from the scoring
    pass's own manifest."""
    p1 = tp["pass_1_capture"]
    rows = []
    for channel_id, block in sorted(p1["channels"].items()):
        lat = block.get("latency") or {}
        rows.append(
            [
                f"`{show(channel_id)}`",
                show(block["calls"]),
                show(block["arguments"]),
                num(block["seconds"], 1),
                num(block.get("seconds_per_call"), 3),
                f"{num(lat.get('p50_seconds'), 3)} / {num(lat.get('p95_seconds'), 3)}",
            ]
        )
    channels = table(
        ["Channel", "Calls", "Arguments", "Total (s)", "Per call (s)", "p50 / p95 per prompt (s)"],
        rows,
    )
    model_rows = []
    for key, block in sorted(p1["models"].items()):
        lat = block.get("latency") or {}
        model_rows.append(
            [
                f"`{show(key)}`",
                show(block.get("kind", "")),
                show(lat.get("prompts", 0)),
                f"{num(lat.get('p50_seconds'), 2)} / {num(lat.get('p95_seconds'), 2)}",
                num(lat.get("total_seconds"), 1),
            ]
        )
    models = table(
        ["Model (resident, one at a time)", "Kind", "Prompts", "p50 / p95 (s)", "Total (s)"],
        model_rows,
    )
    tokens = p1["tokens"]
    agreement = tokens.get("agreement")
    verbalized = tokens.get("verbalized")
    token_line = prose(
        "Tokens the local tokenizer counted:",
        (
            f"agreement channel {number(agreement['input'], ',')} in / "
            f"{number(agreement['output'], ',')} out over"
            f" {number(agreement['calls'], ',')} prompts;"
            if agreement
            else "the agreement channel did not run in this pass;"
        ),
        (
            f"verbalized baseline {number(verbalized['input'], ',')} in / "
            f"{number(verbalized['output'], ',')} out over"
            f" {number(verbalized['arguments'], ',')} prompts."
            if verbalized
            else "the verbalized baseline did not run in this pass."
        ),
    )
    memory = prose(
        f"Peak model memory while resident: {num(p1.get('peak_memory_gb'))} GB; pressure",
        f"{pressure(p1.get('memory_pressure_while_resident'))}.",
    )
    return "\n\n".join([channels, models, token_line, memory])


def section_two_pass(tp: dict[str, Any]) -> str:
    p1, p2 = tp["pass_1_capture"], tp["pass_2_certify"]
    cert = p2["certificate"]
    gate = p2["gate"]
    verdicts = ", ".join(f"{show(k)} {show(v)}" for k, v in sorted(gate["verdicts"].items()))
    rows = [
        [
            "Pass 1 — capture, checker resident",
            (
                f"{num(p1['wall_seconds'], 1)} s for {number(p1['calls'], ',')} calls "
                f"({num(p1.get('calls_per_minute'), 1)} calls/min)"
            ),
            (
                f"peak model memory {num(p1.get('peak_memory_gb'))} GB, pressure "
                f"{pressure(p1.get('memory_pressure_while_resident'))}"
            ),
        ],
        [
            "Pass 2 — certify, no model resident",
            (
                f"ledger {num(p2['ledger_build_seconds'], 2)} s + certify "
                f"{num(p2['certify_seconds'], 2)} s over {number(p2['calibration_calls'], ',')} "
                f"calibration calls ({number(p2['calibration_labels'], ',')} labels)"
            ),
            f"peak RSS {num(p2['peak_rss_gb'])} GB",
        ],
        [
            "Pass 2 — gate the test half",
            (
                f"{num(gate['seconds'], 2)} s for {number(gate['test_calls'], ',')} calls "
                f"({num(gate.get('calls_per_second'), 0)} calls/s; {show(verdicts)})"
            ),
            "",
        ],
        [
            "Pass 2 — report",
            f"{num(p2['report_seconds'], 2)} s over {number(p2['report_records'], ',')} records",
            "",
        ],
        [
            "**Two-pass total (capture + ledger + certify)**",
            f"**{num(tp['two_pass_wall_seconds'], 1)} s**",
            "",
        ],
    ]
    certified = ", ".join(cert["certified_roles"]) or "none"
    uncertified = ", ".join(cert["uncertified_roles"]) or "none"
    budgets = ", ".join(
        f"{show(role)} {number(alpha, 'g')}"
        for role, alpha in tp["source"]["demo_budgets"].items()
        if alpha
    )
    return "\n\n".join(
        [
            table(["Pass", "Wall clock", "Memory"], rows),
            prose(
                f"The certificate: status `{show(cert['status'])}`; certified {show(certified)};",
                f"uncertifiable {show(uncertified)}. Budgets are the demo's (the smallest grid "
                "budget",
                f"the calibration half certifies per role: {budgets or 'none certified'}).",
            ),
        ]
    )


def section_cost(tp: dict[str, Any], measured: dict[str, Any] | None = None) -> str:
    cost = tp["cost"]
    p1 = tp["pass_1_capture"]
    per = cost["tokens_per_call"]
    token_rows = [
        [
            "agreement channel (one prompt per call)",
            num(per["agreement_input"], 0),
            num(per["agreement_output"], 0),
        ],
        [
            "verbalized baseline (one prompt per argument)",
            num(per["verbalized_input"], 0),
            num(per["verbalized_output"], 0),
        ],
    ]
    local = cost["local"]
    m = local.get("machine") or {}
    rows = [
        [
            (
                f"local: {datum(str(m.get('chip') or 'this machine'))}, "
                f"{num(m.get('memory_gb'), 0)} GB"
            ),
            usd(local["usd"]),
            usd(local["usd"]),
            (
                f"{num(local.get('machine_minutes'), 1)} machine-minutes at "
                f"{num(p1.get('calls_per_minute'), 1)} calls/min; {show(local['basis'])}"
            ),
        ]
    ]
    for model, block in cost["hosted"].items():
        rows.append(
            [
                f"hosted: `{show(model)}`",
                usd(block["usd_agreement"]),
                usd(block["usd_agreement_and_verbalized"]),
                block["basis"],
            ]
        )
    return "\n\n".join(
        [
            prose(
                f"Throughput: {num(p1.get('calls_per_minute'), 1)} calls scored per minute",
                f"({num(p1.get('seconds_per_call'), 2)} s per call,",
                f"{num(p1.get('arguments_per_call'), 1)} arguments per call) with the checker",
                f"resident. {sentence(cost['run_definition'])}.",
            ),
            table(["Tokens per call", "Input", "Output"], token_rows),
            table(
                [
                    f"Scoring {number(cost['runs'], ',')} runs",
                    "Agreement channel only",
                    "With the verbalized baseline",
                    "Basis",
                ],
                rows,
            ),
            prose(sentence(cost["hosted_note"]) + "."),
            *([] if measured is None else [measured_hosted(cost, measured)]),
        ]
    )


def measured_hosted(cost: dict[str, Any], run: dict[str, Any]) -> str:
    """Phase 6.5's measurement of the hosted checker on the same run: its own token counts,
    thinking included, priced at the same list price, beside the estimate in the table."""
    hosted = run["hosted"]
    checker = hosted["checker"]
    tokens = hosted["agreement_tokens_per_call"]
    latency = checker.get("latency") or {}
    estimate = (cost["hosted"].get(checker["model"]) or {}).get("usd_agreement")
    per_call = hosted["cost_per_call_usd"]
    return prose(
        "Measured since (Phase 6.5): the same run's agreement prompts, sent to",
        f"`{show(checker['model'])}`, took {num(tokens['input'], 0)} input and",
        f"{num(tokens['output'], 0)} output tokens per call by its own count, thinking included:",
        f"{usd(None if per_call is None else per_call * cost['runs'])} for",
        f"{number(cost['runs'], ',')} runs at the same list price, against the {usd(estimate)}",
        f"estimated above, at a median of {num(latency.get('p50_seconds'), 2)} s per prompt",
        f"(p95 {num(latency.get('p95_seconds'), 2)} s). Automation, realized error and cost side",
        "by side: RESULTS.md, Hosted vs local checker (6.5).",
    )


def section_ram(tp: dict[str, Any]) -> str:
    ram = tp["ram_tier"]
    fits = "fits" if ram["fits"] else "does not fit"
    level = ram["pass_1_pressure_while_resident"]
    # the kernel's pressure level is read on macOS only (bench.channels.priorauth_bench)
    pressure_while_resident = (
        f"with pressure `{show(level)}` while resident"
        if level is not None
        else "with memory pressure not sampled on this platform"
    )
    return prose(
        f"**{datum(ram['tier']) if ram['tier'] else 'unknown'} tier.** Machine memory",
        f"{num(ram['machine_memory_gb'], 0)} GB.",
        f"Pass 1 peak model memory {num(ram['pass_1_peak_model_memory_gb'])} GB",
        f"{pressure_while_resident}; Pass 2 peak RSS",
        f"{num(ram['pass_2_peak_rss_gb'])} GB with no model loaded. Verdict: the two-pass",
        f"certification {show(fits)} on this tier. A larger tier buys a larger or second resident "
        "model,",
        "not a different guarantee.",
    )


def section_machine(smoke: dict[str, Any]) -> str:
    m = smoke["machine"]
    rows = [
        ["Chip", datum(str(m.get("chip") or "unknown"))],
        ["Memory", f"{num(m['memory_gb'], 0)} GB"],
        ["GPU recommended working set", f"{num(m['gpu_max_recommended_working_set_gb'])} GB"],
        ["OS", datum(m["os"])],
        ["Python", show(m["python"])],
        [
            "mlx / mlx-lm / mlx-embeddings",
            f"{show(m['mlx'])} / {show(m['mlx_lm'])} / {show(m['mlx_embeddings'])}",
        ],
        ["Memory pressure before any model loaded", pressure(smoke["memory_pressure_idle"])],
    ]
    return table(["Reference machine", ""], rows)


def section_checkers(smoke: dict[str, Any]) -> str:
    rows = []
    for c in smoke["checkers"]:
        if not c["measured"]:
            rows.append(
                [
                    c["role"],
                    f"`{show(c['model'])}`",
                    datum(short(c["revision"])),
                    "not measured",
                    c["why_not"],
                    "",
                    "",
                    "",
                    "",
                    "",
                ]
            )
            continue
        lat = c["latency"]
        counters = c["counters"]
        rows.append(
            [
                c["role"],
                f"`{show(c['model'])}`",
                datum(short(c["revision"])),
                num(c["load_seconds"], 1),
                num(c["memory_after_load_gb"], 2),
                num(c["peak_memory_gb"], 2),
                f"{num(lat['p50_seconds'], 1)} / {num(lat['p95_seconds'], 1)}",
                num(c["output_tokens_per_second"], 0),
                f"{show(counters['unparsed'])} / {show(counters['missing_arguments'])}",
                pressure(c["memory_pressure_while_resident"]),
            ]
        )
    headers = [
        "Role",
        "Model",
        "Commit",
        "Load (s)",
        "After load (GB)",
        "Peak (GB)",
        "Latency p50 / p95 (s)",
        "Output tok/s",
        "Unparsed / missing args",
        "Pressure while resident",
    ]
    return table(headers, rows)


def verdict(smoke: dict[str, Any]) -> str:
    by_role = {c["role"]: c for c in smoke["checkers"]}
    default = by_role.get("checker")
    alt = by_role.get("checker_2")
    if default is None or not default["measured"]:
        return "The default checker was not measured, so no memory verdict is recorded."
    level = default["memory_pressure_while_resident"].get("level_name")
    calls = smoke["calls_per_checker"]
    memory = num(smoke["machine"]["memory_gb"], 0)
    working_set = num(smoke["machine"]["gpu_max_recommended_working_set_gb"], 2)
    if level == GREEN:
        text = prose(
            f"With `{show(default['model'])}` resident and generating, macOS memory pressure "
            "stayed",
            f"**{show(level)}** (green) on the {show(memory)} GB machine, peaking at",
            f"{num(default['peak_memory_gb'], 2)} GB of the GPU's {show(working_set)} GB "
            "recommended",
            "working set. **The 8B stays the default checker; the 4B is the option.**",
            "(BUILD_SPEC Phase 3.5: the 4B would become the default only if pressure left green.)",
        )
    else:
        text = prose(
            f"With `{show(default['model'])}` resident and generating, macOS memory pressure "
            "reached",
            f"**{show(level)}** on the {show(memory)} GB machine. **The 4B becomes the default "
            "checker and",
            "the 8B the option** (BUILD_SPEC Phase 3.5).",
        )
    if alt is not None and alt["measured"]:
        text += "\n\n" + prose(
            f"Over the same {show(calls)} calls the 4B `{show(alt['model'])}` answered in",
            f"{num(alt['latency']['p50_seconds'], 1)} s at the median against the 8B's",
            f"{num(default['latency']['p50_seconds'], 1)} s, peaked at",
            f"{num(alt['peak_memory_gb'], 2)} GB, and left "
            f"{show(alt['counters']['missing_arguments'])}",
            f"of {show(alt['arguments'])} arguments out of its JSON against the 8B's",
            f"{show(default['counters']['missing_arguments'])}; speed is not the only cost of the",
            "smaller checker.",
        )
    return text


def section_full_runs(bench: dict[str, Any]) -> str:
    models = bench.get("models", {})
    rows = []
    for name, data in bench["channels"].items():
        lat = data.get("latency")
        if not lat:
            continue
        counters = data.get("counters") or {}
        failed = sum(int(counters.get(k, 0)) for k in ("refused", "unparsed"))
        per_prompt = (
            f"{num(lat['mean_seconds'], 2)} / {num(lat['p50_seconds'], 2)} / "
            f"{num(lat['p95_seconds'], 2)}"
        )
        rows.append(
            [
                name,
                f"`{show(data['model']['model'])}`" if data.get("model") else "—",
                show(lat["prompts"]),
                num(lat["total_seconds"] / 60.0, 1),
                per_prompt,
                num(data["peak_memory_gb"], 2),
                show(failed),
                show(counters.get("missing_arguments", "—")),
            ]
        )
    headers = [
        "Channel",
        "Model",
        "Prompts",
        "Wall clock (min)",
        "Per prompt mean / p50 / p95 (s)",
        "Peak (GB)",
        "Refused + unparsed",
        "Missing arguments",
    ]
    lines = [table(headers, rows)]
    checker = models.get("checker")
    embedder = models.get("embedder")
    grounding = bench["channels"]["grounding"]
    if checker:
        lines.append(
            "\n"
            + prose(
                f"The checker loaded in {num(checker['load_seconds'], 1)} s to",
                f"{num(checker['memory_after_load_gb'], 2)} GB; memory pressure after both passes,",
                "with the checker still resident:",
                f"{pressure(checker.get('memory_pressure_while_resident'))}. After `unload()` MLX",
                f"reported {num(checker.get('memory_after_unload_gb'), 2)} GB active.",
            )
        )
    if embedder:
        # The pin in ``models`` was described before any text was embedded, so its dimension can
        # be unset; the grounding channel's pin was described after the pass.
        dimension = embedder.get("dimension") or (grounding.get("model") or {}).get("dimension")
        lines.append(
            "\n"
            + prose(
                f"The embedder `{show(embedder['model'])}` ({show(dimension)}-d) loaded in",
                f"{num(embedder['load_seconds'], 2)} s; the grounding pass over",
                f"{show(grounding['scored_arguments'])} arguments took "
                f"{num(grounding['seconds'], 1)} s",
                f"({num(1000 * grounding['seconds_per_argument'], 2)} ms each).",
            )
        )
    return "\n".join(lines)


def auroc_cell(est: dict[str, Any] | None) -> str:
    if not est or est.get("auroc") is None:
        return "—"
    auroc = number(est["auroc"], ".3f")
    low = number(est["ci95_low"], ".3f")
    high = number(est["ci95_high"], ".3f")
    return f"{auroc} [{low}, {high}]"


def section_gate(bench: dict[str, Any]) -> str:
    """Channel AUROC per role against the verbalized baseline, the Phase 3 Gate's measurement,
    and which channels the example configuration lists for each role as a result."""
    roles: list[str] = list(bench["roles"])
    channels: dict[str, Any] = bench["channels"]
    verdicts: dict[str, Any] = bench["beats_baseline"]
    names = [n for n in channels if n != "verbalized"]
    headers = ["Role", "n (wrong)", "verbalized (baseline)", *names]
    rows = []
    for role in roles:
        base = channels["verbalized"]["auroc_by_role"].get(role)
        row = [
            role,
            f"{show(base['n'])} ({show(base['n_wrong'])})" if base else "—",
            auroc_cell(base),
        ]
        for name in names:
            est = channels[name]["auroc_by_role"].get(role)
            text = auroc_cell(est)
            if verdicts[role]["channels"].get(name) == "beats":
                text = f"**{show(text)}**"
            row.append(text)
        rows.append(row)
    lines = [
        table(headers, rows),
        "",
        prose(
            "Bold: the channel's AUROC is above the baseline's point estimate for that role, the",
            f"gate's test. Brackets are {note(f'{100 * CI_LEVEL:.0f} %')} bootstrap intervals over "
            "the labelled arguments. The",
            "baseline here is the checker model rating the agent's value, the only model present;",
            "a real agent's own stated confidence is Phase 6.",
        ),
        "",
    ]
    config = load_config(EXAMPLE_CONFIG)
    default_lines = []
    for role in roles:
        listed = [c.value for c in config.channels.for_role(ArgumentRole(role))]
        parts = []
        for name in listed:
            verdict = verdicts[role]["channels"].get(name, "not scored")
            est = channels[name]["auroc_by_role"].get(role) if name in channels else None
            base = channels["verbalized"]["auroc_by_role"].get(role)
            if verdict == "beats":
                parts.append(f"`{show(name)}` (beats)")
            elif est and base and est.get("auroc") is not None and base.get("auroc") is not None:
                parts.append(
                    f"`{show(name)}` (does not beat: {number(est['auroc'], '.3f')} against "
                    f"{number(base['auroc'], '.3f')};"
                    " kept as the best-measured channel because the role must have one)"
                )
            else:
                parts.append(f"`{show(name)}` ({show(verdict)})")
        default_lines.append(f"- **{show(role)}**: " + ", ".join(parts))
    unmeasured = [
        r.value for r in ArgumentRole if r.value not in roles and config.channels.for_role(r)
    ]
    lines.append(
        prose(
            "Default channel lists in `clearance.yaml.example` after the gate (a channel that did",
            "not beat the baseline for a role was removed from that role's list, and the loss is",
            "the table above):",
        )
    )
    lines.append("")
    lines.extend(default_lines)
    if unmeasured:
        lines.append(
            f"- unmeasured: {', '.join(f'`{show(r)}`' for r in unmeasured)} (no argument of that "
            "role"
            " in the corpus; the list is unchanged)"
        )
    lines.append("")
    weak = []
    for name in names:
        if channels[name].get("model") is None:
            continue
        for argument, est in sorted(channels[name]["auroc_by_argument"].items()):
            if (
                est.get("auroc") is not None
                and est["auroc"] < BLIND_SPOT_AUROC
                and est["n_wrong"] > 0
            ):
                weak.append(
                    f"`{show(name)}` on `{show(argument)}` {number(est['auroc'], '.3f')} "
                    f"({show(est['n_wrong'])} wrong)"
                )
    if weak:
        lines.append(
            prose(
                "Per-argument blind spots of the model-backed channels (AUROC below "
                f"{number(BLIND_SPOT_AUROC, 'g')}):",
                "; ".join(weak) + ".",
            )
        )
        lines.append("")
    visibility = []
    for name in ("grounding", "agreement", "verbalized"):
        block = channels[name].get("auroc_by_error_visibility") or {}
        absent = block.get("wrong_absent_vs_correct", {}).get("auroc")
        distractor = block.get("wrong_distractor_vs_correct", {}).get("auroc")
        if absent is not None and distractor is not None:
            visibility.append(
                f"`{show(name)}` {number(absent, '.3f')} / {number(distractor, '.3f')}"
            )
    if visibility:
        lines.append(
            prose(
                "AUROC when the wrong value is absent from the context / when it is present as a",
                "distractor: " + ", ".join(visibility) + ".",
            )
        )
    return "\n".join(lines).rstrip()


def render() -> str:
    smoke = load("smoke")
    bench = load("bench")
    two_pass = load("two_pass")
    if bench.get("format_version") != 2:
        raise SystemExit(
            f"{show(SOURCES['bench'])} is format_version {bench.get('format_version')}; this page "
            "needs 2"
            " (run bench/channels/priorauth_bench.py with --embedder --verbalized --agreement)"
        )
    parts = [
        "# Local inference on the reference machine",
        "",
        "<!-- GENERATED by scripts/gen_local_inference.py from bench/results/local-inference.json,",
        "bench/results/channels-priorauth.json, bench/results/two-pass.json and",
        "bench/results/hosted-vs-local.json. Do not edit by hand; rerun the script. -->",
        "",
        prose(
            "Clearance runs its checker and embedder locally with MLX. One language model is",
            "resident at a time (`inference.resident: "
            f"{show(load_config(EXAMPLE_CONFIG).inference.resident)}`): capture the agent's calls, "
            "unload, load",
            "the checker, score the ledger. The numbers below were measured on the machine named",
            "here, on the synthetic prior-authorization corpus (`bench/real/priorauth`), one run",
            "each. They are not a claim about any other machine, model build or workload.",
        ),
        "",
        prose(
            f"Sources: `bench/results/{show(SOURCES['smoke'])}` (generated "
            f"{show(smoke['generated_at'])},",
            f"commit `{show(smoke['generated_from_commit'])}`, Clearance "
            f"{show(smoke['clearance_version'])})",
            f"`bench/results/{show(SOURCES['bench'])}` (generated {show(bench['generated_at'])}, "
            "commit",
            f"`{show(bench['generated_from_commit'])}`) and "
            f"`bench/results/{show(SOURCES['two_pass'])}`",
            f"(generated {show(two_pass['generated_at'])}, commit "
            f"`{show(two_pass['generated_from_commit'])}`,",
            f"over the real run `{show(two_pass['source']['run_id'])}`).",
        ),
        "",
        "## Machine",
        "",
        section_machine(smoke),
        "",
        "## Pinned checkers",
        "",
        prose(
            "Each pinned checker was loaded from the Hugging Face cache at its pinned commit,",
            "timed, and asked the agreement prompt (context, tool name, schema; produce the",
            f"arguments as JSON) for the first {show(smoke['calls_per_checker'])} calls of the "
            "corpus;",
            "then unloaded. Peak memory is MLX's peak active memory; pressure is the kernel's",
            "`kern.memorystatus_vm_pressure_level` sampled while the model was resident after",
            "generating.",
        ),
        "",
        section_checkers(smoke),
        "",
        "## Memory verdict",
        "",
        verdict(smoke),
        "",
        "## Full passes over the corpus",
        "",
        prose(
            f"The channel benchmark scored {show(bench['labeled_arguments'])} labelled arguments "
            "over",
            f"{show(bench['calls'])} calls. The verbalized baseline asks one prompt per argument; "
            "the",
            "agreement channel asks one prompt per call. Both ran with the same resident checker.",
        ),
        "",
        section_full_runs(bench),
        "",
        "## Phase 3 Gate: channel AUROC per role against the baseline",
        "",
        section_gate(bench),
        "",
        "## A real agent run: latency per channel per call",
        "",
        prose(
            f"Phase 6 ran a local agent (`{show(two_pass['source']['agent']['pin'])}`) over the",
            f"prior-authorization corpus and scored its {number(two_pass['source']['calls'], ',')} "
            "tool calls",
            f"with the configured channels and the checker `{show(two_pass['source']['checker'])}`",
            f"resident (`{show(two_pass['source']['scored_dir'])}`). Below, what each channel and "
            "each",
            "resident model cost in wall clock, from that pass's own manifest.",
        ),
        "",
        section_real_latency(two_pass),
        "",
        "## Two passes for Demo 1: capture, then certify",
        "",
        prose(
            "One model is resident at a time, so certification is two passes: capture (score every",
            "call with the checker resident), then certify (no model: the ledger, Learn-Then-Test",
            "per role, the gate, the report). The second pass is CPU arithmetic over the ledger;",
            "it was timed in `bench/local/two_pass.py` over Demo 1's calibration half (the intake",
            "agent's submissions of the run above; [demo.md](demo.md) has the split), with its",
            "test half gated under the sealed certificate.",
        ),
        "",
        section_two_pass(two_pass),
        "",
        f"## Calibration throughput and the cost of {number(two_pass['cost']['runs'], ',')} runs",
        "",
        section_cost(two_pass, hosted_measured(two_pass)),
        "",
        "## RAM tier",
        "",
        section_ram(two_pass),
        "",
        "## What these numbers do not say",
        "",
        "- The checker tables above (Pinned checkers, Full passes) are one machine, one run each,",
        "  synthetic prompts of one shape; the real-run section is one agent's run, once.",
        "- Peak memory is MLX's own counter, not the process's resident set; the OS pressure",
        "  level is the measurement that matters for the memory verdict.",
        "- The 4B alternative is a different model family on purpose (Phase 7.2 measures",
        "  correlated errors); its missing-argument count is a quality cost, not a speed one.",
        "- The AUROC table is one corpus with a simulated agent whose error rates were chosen;",
        "  the gate's verdicts are point estimates on that corpus, and several intervals overlap.",
        "  Real agents' errors (Phase 6) decide whether the default lists hold.",
        *(
            [
                "- The hosted costs in the table are list prices applied to the local tokenizer's",
                "  counts of the same prompts; the measured hosted pass is the paragraph under it.",
                "  Local is free per token; the machine's time is the cost, and electricity is not",
                "  metered here.",
            ]
            if hosted_measured(two_pass) is not None
            else [
                "- The hosted costs are list prices applied to the local tokenizer's counts of the",
                "  same prompts; no hosted request was made. A hosted checker's own tokenizer,",
                "  latency and answers are Phase 6.5. Local is free per token; the machine's time",
                "  is the cost, and electricity is not metered here.",
            ]
        ),
        "",
    ]
    return "\n".join(parts)


def page() -> str:
    """The page as `main` writes it, for scripts/check_numbers.py."""
    return render()


def main(argv: list[str]) -> int:
    text = render()
    if "--check" in argv:
        current = TARGET.read_text(encoding="utf-8") if TARGET.exists() else ""
        if current != text:
            print(
                f"{TARGET.relative_to(ROOT)} is out of date; run {show(Path(__file__).name)}",
                file=sys.stderr,
            )
            return 1
        return 0
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(text, encoding="utf-8")
    print(f"wrote {TARGET.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

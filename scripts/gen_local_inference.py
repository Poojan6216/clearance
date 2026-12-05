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

from clearance.config import load_config
from clearance.model.calls import ArgumentRole

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench" / "results"
TARGET = ROOT / "docs" / "local-inference.md"
EXAMPLE_CONFIG = ROOT / "clearance.yaml.example"

SOURCES = {
    "smoke": "local-inference.json",
    "bench": "channels-priorauth.json",
}
GREEN = "normal"
"""The macOS memory-pressure level name that counts as green."""


def load(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((RESULTS / SOURCES[name]).read_text(encoding="utf-8"))
    return data


def prose(*fragments: str) -> str:
    """One paragraph from fragments, re-wrapped at 100 columns."""
    return textwrap.fill(" ".join(" ".join(fragments).split()), width=100)


def num(x: float | None, digits: int = 2) -> str:
    return "—" if x is None else f"{x:.{digits}f}"


def short(revision: str) -> str:
    return revision[:8]


def table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(out)


def pressure(block: dict[str, Any] | None) -> str:
    if not block or block.get("level_name") is None:
        return "not sampled"
    free = block.get("free_percent")
    tail = f", {free:.0f} % free" if isinstance(free, (int, float)) else ""
    return f"{block['level_name']} (level {block['level']}{tail})"


def section_machine(smoke: dict[str, Any]) -> str:
    m = smoke["machine"]
    rows = [
        ["Chip", str(m["chip"])],
        ["Memory", f"{num(m['memory_gb'], 0)} GB"],
        ["GPU recommended working set", f"{num(m['gpu_max_recommended_working_set_gb'])} GB"],
        ["OS", str(m["os"])],
        ["Python", str(m["python"])],
        ["mlx / mlx-lm / mlx-embeddings", f"{m['mlx']} / {m['mlx_lm']} / {m['mlx_embeddings']}"],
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
                    f"`{c['model']}`",
                    short(c["revision"]),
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
                f"`{c['model']}`",
                short(c["revision"]),
                num(c["load_seconds"], 1),
                num(c["memory_after_load_gb"], 2),
                num(c["peak_memory_gb"], 2),
                f"{num(lat['p50_seconds'], 1)} / {num(lat['p95_seconds'], 1)}",
                num(c["output_tokens_per_second"], 0),
                f"{counters['unparsed']} / {counters['missing_arguments']}",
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
            f"With `{default['model']}` resident and generating, macOS memory pressure stayed",
            f"**{level}** (green) on the {memory} GB machine, peaking at",
            f"{num(default['peak_memory_gb'], 2)} GB of the GPU's {working_set} GB recommended",
            "working set. **The 8B stays the default checker; the 4B is the option.**",
            "(BUILD_SPEC Phase 3.5: the 4B would become the default only if pressure left green.)",
        )
    else:
        text = prose(
            f"With `{default['model']}` resident and generating, macOS memory pressure reached",
            f"**{level}** on the {memory} GB machine. **The 4B becomes the default checker and",
            "the 8B the option** (BUILD_SPEC Phase 3.5).",
        )
    if alt is not None and alt["measured"]:
        text += "\n\n" + prose(
            f"Over the same {calls} calls the 4B `{alt['model']}` answered in",
            f"{num(alt['latency']['p50_seconds'], 1)} s at the median against the 8B's",
            f"{num(default['latency']['p50_seconds'], 1)} s, peaked at",
            f"{num(alt['peak_memory_gb'], 2)} GB, and left {alt['counters']['missing_arguments']}",
            f"of {alt['arguments']} arguments out of its JSON against the 8B's",
            f"{default['counters']['missing_arguments']}; speed is not the only cost of the",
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
                f"`{data['model']['model']}`" if data.get("model") else "—",
                str(lat["prompts"]),
                num(lat["total_seconds"] / 60.0, 1),
                per_prompt,
                num(data["peak_memory_gb"], 2),
                str(failed),
                str(counters.get("missing_arguments", "—")),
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
                f"The embedder `{embedder['model']}` ({dimension}-d) loaded in",
                f"{num(embedder['load_seconds'], 2)} s; the grounding pass over",
                f"{grounding['scored_arguments']} arguments took {num(grounding['seconds'], 1)} s",
                f"({num(1000 * grounding['seconds_per_argument'], 2)} ms each).",
            )
        )
    return "\n".join(lines)


def auroc_cell(est: dict[str, Any] | None) -> str:
    if not est or est.get("auroc") is None:
        return "—"
    return f"{est['auroc']:.3f} [{est['ci95_low']:.3f}, {est['ci95_high']:.3f}]"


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
        row = [role, f"{base['n']} ({base['n_wrong']})" if base else "—", auroc_cell(base)]
        for name in names:
            est = channels[name]["auroc_by_role"].get(role)
            text = auroc_cell(est)
            if verdicts[role]["channels"].get(name) == "beats":
                text = f"**{text}**"
            row.append(text)
        rows.append(row)
    lines = [
        table(headers, rows),
        "",
        prose(
            "Bold: the channel's AUROC is above the baseline's point estimate for that role, the",
            "gate's test. Brackets are 95 % bootstrap intervals over the labelled arguments. The",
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
                parts.append(f"`{name}` (beats)")
            elif est and base and est.get("auroc") is not None and base.get("auroc") is not None:
                parts.append(
                    f"`{name}` (does not beat: {est['auroc']:.3f} against {base['auroc']:.3f};"
                    " kept as the best-measured channel because the role must have one)"
                )
            else:
                parts.append(f"`{name}` ({verdict})")
        default_lines.append(f"- **{role}**: " + ", ".join(parts))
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
            f"- unmeasured: {', '.join(f'`{r}`' for r in unmeasured)} (no argument of that role"
            " in the corpus; the list is unchanged)"
        )
    lines.append("")
    weak = []
    for name in names:
        if channels[name].get("model") is None:
            continue
        for argument, est in sorted(channels[name]["auroc_by_argument"].items()):
            if est.get("auroc") is not None and est["auroc"] < 0.6 and est["n_wrong"] > 0:
                weak.append(f"`{name}` on `{argument}` {est['auroc']:.3f} ({est['n_wrong']} wrong)")
    if weak:
        lines.append(
            prose(
                "Per-argument blind spots of the model-backed channels (AUROC below 0.6):",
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
            visibility.append(f"`{name}` {absent:.3f} / {distractor:.3f}")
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
    if bench.get("format_version") != 2:
        raise SystemExit(
            f"{SOURCES['bench']} is format_version {bench.get('format_version')}; this page needs 2"
            " (run bench/channels/priorauth_bench.py with --embedder --verbalized --agreement)"
        )
    parts = [
        "# Local inference on the reference machine",
        "",
        "<!-- GENERATED by scripts/gen_local_inference.py from bench/results/local-inference.json",
        "and bench/results/channels-priorauth.json. Do not edit by hand; rerun the script. -->",
        "",
        prose(
            "Clearance runs its checker and embedder locally with MLX. One language model is",
            "resident at a time (`inference.resident: 1`): capture the agent's calls, unload, load",
            "the checker, score the ledger. The numbers below were measured on the machine named",
            "here, on the synthetic prior-authorization corpus (`bench/real/priorauth`), one run",
            "each. They are not a claim about any other machine, model build or workload.",
        ),
        "",
        prose(
            f"Sources: `bench/results/{SOURCES['smoke']}` (generated {smoke['generated_at']},",
            f"commit `{smoke['generated_from_commit']}`, Clearance {smoke['clearance_version']})",
            f"and `bench/results/{SOURCES['bench']}` (generated {bench['generated_at']}, commit",
            f"`{bench['generated_from_commit']}`).",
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
            f"arguments as JSON) for the first {smoke['calls_per_checker']} calls of the corpus;",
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
            f"The channel benchmark scored {bench['labeled_arguments']} labelled arguments over",
            f"{bench['calls']} calls. The verbalized baseline asks one prompt per argument; the",
            "agreement channel asks one prompt per call. Both ran with the same resident checker.",
        ),
        "",
        section_full_runs(bench),
        "",
        "## Phase 3 Gate: channel AUROC per role against the baseline",
        "",
        section_gate(bench),
        "",
        "## What these numbers do not say",
        "",
        "- One machine, one run each, synthetic prompts of one shape. Real agent contexts are",
        "  longer and slower to prefill.",
        "- Peak memory is MLX's own counter, not the process's resident set; the OS pressure",
        "  level is the measurement that matters for the 16 GB verdict.",
        "- The 4B alternative is a different model family on purpose (Phase 7.2 measures",
        "  correlated errors); its missing-argument count is a quality cost, not a speed one.",
        "- The AUROC table is one corpus with a simulated agent whose error rates were chosen;",
        "  the gate's verdicts are point estimates on that corpus, and several intervals overlap.",
        "  Real agents' errors (Phase 6) decide whether the default lists hold.",
        "",
    ]
    return "\n".join(parts)


def main(argv: list[str]) -> int:
    text = render()
    if "--check" in argv:
        current = TARGET.read_text(encoding="utf-8") if TARGET.exists() else ""
        if current != text:
            print(
                f"{TARGET.relative_to(ROOT)} is out of date; run {Path(__file__).name}",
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

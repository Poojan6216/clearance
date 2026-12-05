"""``clearance init``: detect the project shape and write a commented ``clearance.yaml``.

Detects an MCP client config (``mcpServers``), a LangGraph project, and bare universal-shape
JSONL traces. Writes the default configuration with a header naming what was found and the next
command to run. Never overwrites an existing config without a byte-for-byte backup. Adds
``.clearance/`` to ``.gitignore`` because the ledger and certificates are per-deployment state.

``clearance.yaml.example`` in the repository is ``render_config(None)``; a test keeps them equal.
"""

from __future__ import annotations

import json
import shlex
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from clearance.config import CONFIG_FILENAME, load_config_text
from clearance.logs import get_logger

log = get_logger("init")

MCP_CONFIG_CANDIDATES: tuple[str, ...] = (
    ".mcp.json",
    "mcp.json",
    "mcp_config.json",
    "claude_desktop_config.json",
    ".cursor/mcp.json",
    ".vscode/mcp.json",
    ".codeium/windsurf/mcp_config.json",
)
LANGGRAPH_MARKERS: tuple[str, ...] = ("langgraph.json",)
DEPENDENCY_FILES: tuple[str, ...] = ("pyproject.toml", "requirements.txt", "requirements-dev.txt")
JSONL_GLOBS: tuple[str, ...] = ("*.jsonl", "traces/*.jsonl", "data/*.jsonl")
GITIGNORE_ENTRY = ".clearance/"
STATE_DIRS: tuple[str, ...] = (".clearance", ".clearance/certs")


class ProjectShape(StrEnum):
    MCP = "mcp"
    LANGGRAPH = "langgraph"
    JSONL = "jsonl"


@dataclass(frozen=True, slots=True)
class Finding:
    """One piece of evidence about the project, with the command it suggests."""

    shape: ProjectShape
    evidence: str
    next_steps: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Detection:
    root: Path
    findings: tuple[Finding, ...]

    @property
    def shapes(self) -> tuple[ProjectShape, ...]:
        seen: list[ProjectShape] = []
        for finding in self.findings:
            if finding.shape not in seen:
                seen.append(finding.shape)
        return tuple(seen)

    @property
    def primary(self) -> ProjectShape | None:
        return self.shapes[0] if self.shapes else None


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


def _mcp_findings(root: Path) -> list[Finding]:
    findings: list[Finding] = []
    for relative in MCP_CONFIG_CANDIDATES:
        path = root / relative
        if not path.is_file():
            continue
        try:
            doc: object = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        servers = doc.get("mcpServers") if isinstance(doc, Mapping) else None
        if not isinstance(servers, Mapping) or not servers:
            continue
        names = [str(name) for name in servers]
        steps: list[str] = []
        for name in names[:2]:
            spec = servers[name]
            command = spec.get("command") if isinstance(spec, Mapping) else None
            args = spec.get("args", []) if isinstance(spec, Mapping) else []
            if isinstance(command, str) and command:
                parts = [command, *(str(a) for a in args)] if isinstance(args, list) else [command]
                steps.append(
                    f"clearance capture --mcp-upstream {shlex.quote(' '.join(parts))} "
                    f"--upstream-name {shlex.quote(name)}"
                )
        steps.append("then point your MCP client at the proxy instead of the server it wraps")
        steps.append(
            "once certified, swap `capture` for `gate --certificate <certificate.json>` with the "
            "same --mcp-upstream: every call is decided before it reaches the server"
        )
        findings.append(
            Finding(
                ProjectShape.MCP,
                f"MCP client config {relative} (servers: {', '.join(names)})",
                tuple(steps),
            )
        )
    return findings


def _langgraph_findings(root: Path) -> list[Finding]:
    evidence: list[str] = [marker for marker in LANGGRAPH_MARKERS if (root / marker).is_file()]
    for dependency_file in DEPENDENCY_FILES:
        path = root / dependency_file
        if path.is_file():
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            if "langgraph" in text.lower():
                evidence.append(f"{dependency_file} depends on langgraph")
    if not evidence:
        return []
    return [
        Finding(
            ProjectShape.LANGGRAPH,
            "LangGraph project (" + "; ".join(evidence) + ")",
            (
                "wrap your graph with clearance.adapters.langgraph once Phase 4.3 lands, or",
                (
                    "export tool calls as JSONL ({tool, arguments, context} per line) and run "
                    "clearance capture <file>.jsonl"
                ),
            ),
        )
    ]


def _is_universal_jsonl(path: Path) -> bool:
    try:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                obj: object = json.loads(line)
                return isinstance(obj, Mapping) and "tool" in obj and "arguments" in obj
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    return False


def _jsonl_findings(root: Path) -> list[Finding]:
    files: list[Path] = []
    for pattern in JSONL_GLOBS:
        files.extend(sorted(p for p in root.glob(pattern) if p.is_file()))
    traces = [p for p in files if _is_universal_jsonl(p)]
    if not traces:
        return []
    names = [str(p.relative_to(root)) for p in traces]
    return [
        Finding(
            ProjectShape.JSONL,
            f"trace file(s) in the universal shape: {', '.join(names)}",
            tuple(f"clearance capture {shlex.quote(name)}" for name in names[:3]),
        )
    ]


def detect_project(root: Path) -> Detection:
    """Look for MCP configs, LangGraph markers and universal JSONL traces under ``root``."""
    findings = _mcp_findings(root) + _langgraph_findings(root) + _jsonl_findings(root)
    return Detection(root=root, findings=tuple(findings))


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

GENERIC_HEADER = """\
# clearance.yaml — Clearance configuration, schema version 1.
#
# `roles.*.alpha` is the product in six lines of YAML: your team states its error budget per
# argument role out loud. Clearance either certifies a threshold that meets it, or says it
# cannot (UNCERTIFIABLE) and tells you how many more labeled runs you need. Nobody types 0.9.
#
# Unknown keys are errors. Every validation problem names the field and the line.
"""

CONFIG_BODY = """\
version: 1

# Probability that the certificate as a whole is wrong (some role's realized error exceeds
# its alpha). The global certificate holds with probability >= 1 - delta.
delta: 0.05

# Which error rate the certificate bounds.
#   selective: P(wrong | CLEARed)   — what compliance asks. Default.
#   marginal:  P(wrong and CLEARed) — monotone in the threshold; coincides with MAPIE's LTT.
risk: selective

# Below this automation rate a role is reported UNCERTIFIABLE_RATE rather than given a
# vacuous certificate (feasibility frontier).
min_useful_automation: 0.10

# How delta is split across roles: equal (delta / #roles) or weighted by roles.*.weight.
# Either way the global guarantee is a union bound and is conservative.
delta_allocation: equal

# Per-role selective error budgets. These are YOUR policy. All six roles are required.
roles:
  target:     { alpha: 0.010 }   # recipient, account, record id, URL
  credential: { alpha: 0.005 }   # tokens, member ids, NPIs, auth material
  command:    { alpha: 0.005 }   # SQL, shell, API verb
  selector:   { alpha: 0.020 }   # filters, codes, dates, enum choices
  control:    { alpha: 0.020 }   # dry_run, force, limits, amount caps
  content:    { alpha: 0.050 }   # free-text payloads

# How arguments get roles. Tool-schema hints win; then these patterns, first match wins;
# then `default`. Falling to the default is LOGGED as a warning naming the argument, never
# silent: a mis-roled target is the primary attack (BUILD_SPEC Phase 7.3).
role_assignment:
  by_name:
    - { pattern: "(to|recipient|account_id|url|member_id)$", role: target }
    - { pattern: "(token|api_key|npi|secret)$",             role: credential }
    - { pattern: "(query|sql|cmd|command)$",                 role: command }
    - { pattern: "(code|date|id|filter|status)$",           role: selector }
    - { pattern: "(dry_run|force|limit|amount)$",           role: control }
  default: content

# Score channels per role. Channels produce numbers; none of them asks a model whether the
# argument is right. `verbalized` is a baseline and never belongs here.
# The defaults are the channels that beat the verbalized baseline on AUROC for the role on the
# synthetic prior-auth corpus (BUILD_SPEC Phase 3 Gate; the table is in docs/local-inference.md).
# Where none did, the single best-measured channel is the default. `command` had no argument in
# that corpus, so its list is unmeasured. `schema` and `allowlist` are validity gates: a wrong
# value in a valid format, or inside the legal set, passes them. List them for a role when your
# tool declares formats or legal sets; they then fail the values that break those.
channels:
  target:     [grounding, agreement]
  credential: [schema, grounding, agreement]
  command:    [schema, grounding, agreement]
  selector:   [agreement]
  control:    [agreement]
  content:    [grounding]
  # min | mean | weighted — FIXED before calibration and hashed into the certificate.
  # Changing it afterwards invalidates the certificate.
  combine: min
  # Legal values for the allowlist channel, keyed "tool.argument". The tool schema's `enum`
  # counts too. A control-role argument with neither is a configuration error, not a 0.5.
  # These sets are part of the certificate's channel hash.
  # allowlists:
  #   submit_prior_auth.units: [1, 2, 3, 4]
  # How grounding's three sub-scores (exact, normalised, embed) combine. `max` is the default
  # and stays out of the certificate's channel hash while it is; any other choice is hashed.
  # grounding:
  #   combine: max                                        # max | mean | weighted
  #   weights: { exact: 0.5, normalised: 0.3, embed: 0.2 }   # weighted only; positive, renormalised

# Local inference (Apple Silicon via MLX by default). One model resident at a time on the
# 16 GB reference machine; capture and certify are separate passes by design.
# Every model is pinned to a Hugging Face commit; a cached snapshot at any other commit is
# refused. Measured load time, latency and peak memory: docs/local-inference.md.
inference:
  checker:
    provider: mlx
    model: "mlx-community/Qwen3-8B-4bit"
    revision: "545dc4251c05440727734bcd94334791f6ab0192"
  checker_2:                                          # a different family from the checker
    provider: mlx
    model: "mlx-community/gemma-3-4b-it-4bit"
    revision: "93724907d4ed1745d2fe50baadf3b0b01a65abf2"
  embedder:
    provider: mlx
    model: "mlx-community/bge-small-en-v1.5-bf16"
    revision: "0e415031434cdf5f1b89d584e11be33b82abfc8d"
  resident: 1

certificate:
  horizon_calls: 5000                               # expires after this many gated calls
  shift_monitor: { enabled: true, window: 200, alpha_shift: 0.01 }

# What happens on HOLD: exit_code (CI), callback (in-process), queue_file (JSONL for humans).
hold:
  mode: exit_code
  # queue_file: .clearance/holds.jsonl
"""


def _detected_header(detection: Detection, today: str) -> str:
    lines = [
        "# clearance.yaml — Clearance configuration, schema version 1.",
        f"# Written by `clearance init` on {today}.",
        "#",
    ]
    if detection.findings:
        for finding in detection.findings:
            lines.append(f"# Detected: {finding.evidence}")
            for i, step in enumerate(finding.next_steps):
                lines.append(("#   Next: " if i == 0 else "#         ") + step)
    else:
        lines.append(
            "# Detected: nothing recognisable (no MCP config, LangGraph project, or JSONL traces)."
        )
        lines.append("#   Next: export your agent's tool calls as JSONL, one object per line:")
        lines.append('#         {"tool": "send_message", "arguments": {...},')
        lines.append('#          "context": "user turn + retrieved context"}')
        lines.append("#         then run: clearance capture <file>.jsonl")
    lines.append("#")
    body_lines = GENERIC_HEADER.splitlines()[2:]  # reuse the explanation, drop the title lines
    lines.extend(body_lines)
    return "\n".join(lines) + "\n"


def render_config(detection: Detection | None, today: str | None = None) -> str:
    """The full ``clearance.yaml`` text. ``None`` renders the generic example."""
    if detection is None:
        header = GENERIC_HEADER
    else:
        header = _detected_header(detection, today or datetime.now(UTC).date().isoformat())
    text = header + "\n" + CONFIG_BODY
    load_config_text(text, source="<rendered>")  # the template must always validate
    return text


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


class GitignoreAction(StrEnum):
    CREATED = "created"
    APPENDED = "appended"
    UNCHANGED = "unchanged"


@dataclass(frozen=True, slots=True)
class InitResult:
    root: Path
    detection: Detection
    config_path: Path
    config_written: bool
    backup_path: Path | None
    gitignore_path: Path
    gitignore_action: GitignoreAction
    created_dirs: tuple[Path, ...] = field(default=())


def _backup_path(config_path: Path, now: datetime) -> Path:
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    candidate = config_path.with_name(f"{config_path.name}.bak.{stamp}")
    counter = 1
    while candidate.exists():
        candidate = config_path.with_name(f"{config_path.name}.bak.{stamp}.{counter}")
        counter += 1
    return candidate


def _ensure_gitignore(root: Path) -> tuple[Path, GitignoreAction]:
    path = root / ".gitignore"
    block = (
        "# Clearance runtime state: ledger and certificates are per-deployment, never committed.\n"
        f"{GITIGNORE_ENTRY}\n"
    )
    if not path.exists():
        path.write_text(block, encoding="utf-8")
        return path, GitignoreAction.CREATED
    existing = path.read_text(encoding="utf-8")
    entries = {line.strip().rstrip("/") for line in existing.splitlines()}
    if GITIGNORE_ENTRY.rstrip("/") in entries:
        return path, GitignoreAction.UNCHANGED
    separator = "" if existing.endswith("\n") or not existing else "\n"
    path.write_text(existing + separator + "\n" + block, encoding="utf-8")
    return path, GitignoreAction.APPENDED


def init_project(root: Path, clock: Callable[[], datetime] | None = None) -> InitResult:
    """Detect, render, back up, write. Idempotent apart from the backup it leaves behind."""
    now = (clock or (lambda: datetime.now(UTC)))()
    detection = detect_project(root)
    text = render_config(detection, today=now.date().isoformat())
    config_path = root / CONFIG_FILENAME

    backup: Path | None = None
    written = True
    if config_path.exists():
        existing = config_path.read_bytes()
        if existing == text.encode("utf-8"):
            written = False
        else:
            backup = _backup_path(config_path, now)
            backup.write_bytes(existing)
            log.warning(
                "existing config backed up before rewrite",
                extra={"event": "init.backup", "backup": str(backup)},
            )
    if written:
        config_path.write_text(text, encoding="utf-8")

    gitignore_path, action = _ensure_gitignore(root)

    created: list[Path] = []
    for relative in STATE_DIRS:
        directory = root / relative
        if not directory.exists():
            directory.mkdir(parents=True)
            created.append(directory)

    log.info(
        "init complete",
        extra={
            "event": "init.done",
            "shapes": [s.value for s in detection.shapes],
            "config_written": written,
            "gitignore": action.value,
        },
    )
    return InitResult(
        root=root,
        detection=detection,
        config_path=config_path,
        config_written=written,
        backup_path=backup,
        gitignore_path=gitignore_path,
        gitignore_action=action,
        created_dirs=tuple(created),
    )

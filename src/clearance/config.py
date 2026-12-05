"""Configuration: Pydantic v2 models for ``clearance.yaml`` with line-numbered errors.

Schema version 1. Unknown keys are errors (``extra="forbid"``). Every validation problem
names the file, the dotted field path and the YAML line it came from, so the fix is never a
guess. Duplicate YAML keys are rejected rather than silently resolved to the last value.
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_core import ErrorDetails

from clearance.hashing import hash_json
from clearance.logs import get_logger
from clearance.model.calls import ArgumentRole

log = get_logger("config")

SCHEMA_VERSION: Literal[1] = 1
CHANNEL_HASH_OPTIONAL_FIELDS: tuple[str, ...] = ("allowlists", "grounding")
"""Channel-config fields added after schema version 1 shipped. Omitted from
``channel_config_hash`` while at their default (see that method)."""
CONFIG_FILENAME = "clearance.yaml"

ALPHA_EXPLANATION = (
    "α (alpha) is this role's selective error budget: the largest fraction of CLEARed arguments "
    "in the role that may turn out to be wrong, certified with probability at least 1−δ. It must "
    "be strictly between 0 and 1. 0 would demand a certificate of perfection, which no finite "
    "sample can give; 1 or more is no constraint at all. Typical values: 0.005 to 0.05."
)
DELTA_EXPLANATION = (
    "δ (delta) is the probability that the certificate as a whole is wrong, i.e. that some role's "
    "realized error exceeds its α. It must be strictly between 0 and 1. Typical: 0.05 or 0.01."
)


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class RiskDefinition(StrEnum):
    """Which error rate the certificate bounds."""

    SELECTIVE = "selective"
    """P(wrong | CLEARed). What compliance asks. Default."""

    MARGINAL = "marginal"
    """P(wrong and CLEARed). Monotone in the threshold; coincides with MAPIE's LTT."""


class CombineRule(StrEnum):
    """How a role's channel scores are combined into one score. Fixed before calibration."""

    MIN = "min"
    MEAN = "mean"
    WEIGHTED = "weighted"


class ChannelId(StrEnum):
    """Score channels. ``verbalized`` is a baseline and never belongs in a default list."""

    SCHEMA = "schema"
    ALLOWLIST = "allowlist"
    GROUNDING = "grounding"
    AGREEMENT = "agreement"
    VERBALIZED = "verbalized"


class Provider(StrEnum):
    """Inference providers. Keys for hosted providers come from environment variables only."""

    MLX = "mlx"
    OLLAMA = "ollama"
    ANTHROPIC = "anthropic"
    OPENAI_COMPAT = "openai_compat"


class HoldMode(StrEnum):
    """What happens on HOLD."""

    EXIT_CODE = "exit_code"
    CALLBACK = "callback"
    QUEUE_FILE = "queue_file"


class DeltaAllocation(StrEnum):
    """How the global δ is split across roles."""

    EQUAL = "equal"
    WEIGHTED = "weighted"


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class StrictModel(BaseModel):
    """Base for every config model: unknown keys are errors, instances are immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class RoleBudget(StrictModel):
    """One role's error budget."""

    alpha: float
    weight: float = 1.0
    """Relative stake for ``delta_allocation: weighted``. Ignored under ``equal``."""

    @field_validator("alpha")
    @classmethod
    def _alpha_in_open_unit_interval(cls, value: float) -> float:
        if not 0.0 < value < 1.0:
            raise ValueError(
                f"alpha must be strictly between 0 and 1 (got {value!r}). {ALPHA_EXPLANATION}"
            )
        return value

    @field_validator("weight")
    @classmethod
    def _weight_positive(cls, value: float) -> float:
        if value <= 0.0:
            raise ValueError(f"weight must be positive (got {value!r})")
        return value


class ActionLevelConfig(StrictModel):
    """An optional, separately calibrated action-level certificate (BUILD_SPEC §7).

    Score = the minimum combined score over an action's arguments, error = any argument wrong.
    It bounds P(any wrong | action cleared) directly, so unlike the union bound over roles it does
    not depend on how the roles' errors co-occur. It takes its own share of δ.
    """

    alpha: float
    weight: float = 1.0

    @field_validator("alpha")
    @classmethod
    def _alpha_in_open_unit_interval(cls, value: float) -> float:
        if not 0.0 < value < 1.0:
            raise ValueError(
                f"alpha must be strictly between 0 and 1 (got {value!r}). {ALPHA_EXPLANATION}"
            )
        return value

    @field_validator("weight")
    @classmethod
    def _weight_positive(cls, value: float) -> float:
        if value <= 0.0:
            raise ValueError(f"weight must be positive (got {value!r})")
        return value


class RolesConfig(StrictModel):
    """Per-role budgets. All six roles are required: a role without a budget cannot be gated."""

    target: RoleBudget
    credential: RoleBudget
    command: RoleBudget
    selector: RoleBudget
    control: RoleBudget
    content: RoleBudget

    def as_mapping(self) -> dict[ArgumentRole, RoleBudget]:
        return {
            ArgumentRole.TARGET: self.target,
            ArgumentRole.CREDENTIAL: self.credential,
            ArgumentRole.COMMAND: self.command,
            ArgumentRole.SELECTOR: self.selector,
            ArgumentRole.CONTROL: self.control,
            ArgumentRole.CONTENT: self.content,
        }

    def budget(self, role: ArgumentRole) -> RoleBudget:
        return self.as_mapping()[role]


class RolePattern(StrictModel):
    """A regular expression over argument names, and the role it assigns."""

    pattern: str
    role: ArgumentRole

    @field_validator("pattern")
    @classmethod
    def _pattern_compiles(cls, value: str) -> str:
        try:
            re.compile(value)
        except re.error as exc:
            raise ValueError(f"pattern {value!r} is not a valid regular expression: {exc}") from exc
        return value

    def compiled(self) -> re.Pattern[str]:
        return re.compile(self.pattern)


class RoleAssignmentConfig(StrictModel):
    """How arguments get roles: tool-schema hints first, then these patterns, then ``default``."""

    by_name: tuple[RolePattern, ...] = ()
    default: ArgumentRole = ArgumentRole.CONTENT


type AllowValue = str | int | float | bool | None
"""A member of a declared allow-list: any JSON scalar. Compared by canonical JSON, exactly."""


class GroundingCombine(StrEnum):
    """How grounding's sub-scores (exact presence, normalised presence, embedding similarity)
    become one score. Fixed before calibration; part of the channel hash."""

    MAX = "max"
    MEAN = "mean"
    WEIGHTED = "weighted"


GROUNDING_SUBSCORES: tuple[str, ...] = ("exact", "normalised", "embed")


class GroundingConfig(StrictModel):
    """The grounding channel's combination rule over whichever sub-scores apply to a value."""

    combine: GroundingCombine = GroundingCombine.MAX
    weights: dict[str, float] | None = None

    @model_validator(mode="after")
    def _weights_match_combine(self) -> Self:
        if self.combine is GroundingCombine.WEIGHTED and not self.weights:
            raise ValueError(
                "channels.grounding.combine is 'weighted' but channels.grounding.weights is "
                f"missing; give a positive weight per sub-score: {', '.join(GROUNDING_SUBSCORES)}"
            )
        if self.combine is not GroundingCombine.WEIGHTED and self.weights:
            raise ValueError(
                "channels.grounding.weights is set but channels.grounding.combine is "
                f"'{self.combine.value}'; weights apply only under combine: weighted"
            )
        if self.weights:
            unknown = sorted(set(self.weights) - set(GROUNDING_SUBSCORES))
            if unknown:
                raise ValueError(
                    f"channels.grounding.weights names unknown sub-score(s) {unknown}; "
                    f"known: {', '.join(GROUNDING_SUBSCORES)}"
                )
            if any(w <= 0 for w in self.weights.values()):
                raise ValueError("every channels.grounding.weights value must be positive")
        return self


class ChannelsConfig(StrictModel):
    """Which channels score each role, how their scores combine, and the declared allow-lists."""

    target: tuple[ChannelId, ...]
    credential: tuple[ChannelId, ...]
    command: tuple[ChannelId, ...]
    selector: tuple[ChannelId, ...]
    control: tuple[ChannelId, ...]
    content: tuple[ChannelId, ...]
    combine: CombineRule = CombineRule.MIN
    weights: dict[ChannelId, float] | None = None
    allowlists: dict[str, tuple[AllowValue, ...]] = Field(default_factory=dict)
    """Declared legal sets for the allowlist channel, keyed ``"tool.argument"``. Part of the
    channel configuration hash: changing a set invalidates the certificate."""
    grounding: GroundingConfig = GroundingConfig()
    """The grounding channel's combination rule. Part of the channel configuration hash."""

    @field_validator("allowlists")
    @classmethod
    def _allowlists_well_formed(
        cls, value: dict[str, tuple[AllowValue, ...]]
    ) -> dict[str, tuple[AllowValue, ...]]:
        for key, members in value.items():
            tool, dot, argument = key.rpartition(".")
            if not dot or not tool or not argument:
                raise ValueError(
                    f"allowlists key {key!r} must be 'tool.argument', naming the tool and the "
                    "argument whose legal values follow"
                )
            if not members:
                raise ValueError(
                    f"allowlists[{key!r}] is empty; an empty allow-list would fail every value. "
                    "List the legal values, or remove the key"
                )
            seen: set[str] = set()
            for member in members:
                canonical = hash_json(member)
                if canonical in seen:
                    raise ValueError(f"allowlists[{key!r}] lists {member!r} more than once")
                seen.add(canonical)
        return value

    @field_validator("target", "credential", "command", "selector", "control", "content")
    @classmethod
    def _at_least_one_channel(cls, value: tuple[ChannelId, ...]) -> tuple[ChannelId, ...]:
        if not value:
            raise ValueError(
                "must list at least one channel; a role with no channels can never be scored, "
                "so no action carrying it could ever clear"
            )
        return value

    @model_validator(mode="after")
    def _weights_match_combine(self) -> Self:
        if self.combine is CombineRule.WEIGHTED and not self.weights:
            raise ValueError(
                "channels.combine is 'weighted' but channels.weights is missing; "
                "give a positive weight per channel id, e.g. weights: {schema: 1, grounding: 2}"
            )
        if self.combine is not CombineRule.WEIGHTED and self.weights:
            raise ValueError(
                f"channels.weights is set but channels.combine is '{self.combine.value}'; "
                "weights apply only under combine: weighted"
            )
        if self.weights and any(w <= 0 for w in self.weights.values()):
            raise ValueError("every channels.weights value must be positive")
        if self.weights:
            listed = {
                channel
                for channels in (
                    self.target,
                    self.credential,
                    self.command,
                    self.selector,
                    self.control,
                    self.content,
                )
                for channel in channels
            }
            unweighted = sorted(c.value for c in listed if c not in self.weights)
            if unweighted:
                raise ValueError(
                    f"channels.combine is 'weighted' but channels.weights gives no weight to "
                    f"{', '.join(unweighted)}, which some role lists; every listed channel needs "
                    "a positive weight"
                )
        return self

    def for_role(self, role: ArgumentRole) -> tuple[ChannelId, ...]:
        mapping = {
            ArgumentRole.TARGET: self.target,
            ArgumentRole.CREDENTIAL: self.credential,
            ArgumentRole.COMMAND: self.command,
            ArgumentRole.SELECTOR: self.selector,
            ArgumentRole.CONTROL: self.control,
            ArgumentRole.CONTENT: self.content,
        }
        return mapping[role]


class ModelSpec(StrictModel):
    """A pinned model on a provider. ``revision`` is the hub commit hash of the weights; set it
    and the loader refuses any other snapshot (Phase 3.5 pins the defaults)."""

    provider: Provider
    model: str = Field(min_length=1)
    revision: str | None = None
    endpoint: str | None = None
    """Where a served provider lives: the OpenAI-compatible base URL or the Ollama host.
    Unused by ``mlx`` and ``anthropic`` (the SDK has its own ``ANTHROPIC_BASE_URL``)."""

    credential_env: str | None = None
    """The *name* of the environment variable holding the key for ``openai_compat``
    (default ``OPENAI_API_KEY``). Never the key itself (Hard Rule 10)."""

    @field_validator("endpoint")
    @classmethod
    def _endpoint_is_http(cls, value: str | None) -> str | None:
        if value is not None and not re.match(r"^https?://[^\s/]+", value):
            raise ValueError(f"endpoint must be an http(s) URL (got {value!r})")
        return value

    @field_validator("credential_env")
    @classmethod
    def _credential_env_is_a_variable_name(cls, value: str | None) -> str | None:
        if value is not None and re.fullmatch(r"[A-Z][A-Z0-9_]*", value) is None:
            raise ValueError(
                f"credential_env names an environment variable, like OPENAI_API_KEY (got "
                f"{value!r}); the key itself never goes in the configuration (Hard Rule 10)"
            )
        return value

    @field_validator("revision")
    @classmethod
    def _revision_is_a_commit_hash(cls, value: str | None) -> str | None:
        if value is not None and re.fullmatch(r"[0-9a-f]{7,64}", value) is None:
            raise ValueError(
                f"revision must be a hex commit hash of the model repository (got {value!r})"
            )
        return value


class InferenceConfig(StrictModel):
    """Local and hosted inference. ``resident`` caps simultaneously loaded local models."""

    checker: ModelSpec
    checker_2: ModelSpec | None = None
    embedder: ModelSpec | None = None
    resident: int = Field(default=1, ge=1)


class ShiftMonitorConfig(StrictModel):
    """Per-role score-distribution shift monitor. A heuristic early warning, not a guarantee."""

    enabled: bool = True
    window: int = Field(default=200, ge=20)
    alpha_shift: float = 0.01

    @field_validator("alpha_shift")
    @classmethod
    def _alpha_shift_in_open_unit_interval(cls, value: float) -> float:
        if not 0.0 < value < 1.0:
            raise ValueError(f"alpha_shift must be strictly between 0 and 1 (got {value!r})")
        return value


class CertificateConfig(StrictModel):
    """Certificate lifetime."""

    horizon_calls: int = Field(default=5000, ge=1)
    shift_monitor: ShiftMonitorConfig = ShiftMonitorConfig()


class HoldConfig(StrictModel):
    """HOLD handling."""

    mode: HoldMode = HoldMode.EXIT_CODE
    queue_file: Path | None = None

    @model_validator(mode="after")
    def _queue_file_present_when_needed(self) -> Self:
        if self.mode is HoldMode.QUEUE_FILE and self.queue_file is None:
            raise ValueError(
                "hold.mode is 'queue_file' but hold.queue_file is not set; give the JSONL "
                "path a human tool will read, e.g. queue_file: .clearance/holds.jsonl"
            )
        return self


class ClearanceConfig(StrictModel):
    """The whole of ``clearance.yaml``."""

    version: int
    delta: float
    risk: RiskDefinition = RiskDefinition.SELECTIVE
    min_useful_automation: float = 0.10
    delta_allocation: DeltaAllocation = DeltaAllocation.EQUAL
    roles: RolesConfig
    action_level: ActionLevelConfig | None = None
    role_assignment: RoleAssignmentConfig = RoleAssignmentConfig()
    channels: ChannelsConfig
    inference: InferenceConfig
    certificate: CertificateConfig = CertificateConfig()
    hold: HoldConfig = HoldConfig()

    @field_validator("version")
    @classmethod
    def _supported_schema_version(cls, value: int) -> int:
        if value != SCHEMA_VERSION:
            raise ValueError(
                f"unsupported config schema version {value}; this build of clearance reads "
                f"version {SCHEMA_VERSION}. If the file came from a newer clearance, upgrade; "
                f"if you wrote it by hand, set `version: {SCHEMA_VERSION}`"
            )
        return value

    @field_validator("delta")
    @classmethod
    def _delta_in_open_unit_interval(cls, value: float) -> float:
        if not 0.0 < value < 1.0:
            raise ValueError(
                f"delta must be strictly between 0 and 1 (got {value!r}). {DELTA_EXPLANATION}"
            )
        return value

    @field_validator("min_useful_automation")
    @classmethod
    def _automation_floor_in_half_open_interval(cls, value: float) -> float:
        if not 0.0 <= value < 1.0:
            raise ValueError(
                f"min_useful_automation must be between 0 (inclusive) and 1 (exclusive) "
                f"(got {value!r}); it is the automation rate below which a role is reported "
                "UNCERTIFIABLE_RATE instead of receiving a vacuous certificate"
            )
        return value

    def channel_config_snapshot(self) -> dict[str, object]:
        """The channel configuration exactly as it is hashed: the per-role channel lists, the
        combination rule and weights, the allow-lists and the grounding rule. Fields added after
        schema version 1 shipped are left out while at their default, so upgrading Clearance
        alone never invalidates a certificate; setting one does. Certificates carry this
        snapshot so a drift can be named field by field (``channels.combine: min → mean``)."""
        data: dict[str, object] = self.channels.model_dump(mode="json")
        defaults = ChannelsConfig.model_fields
        for field_name in CHANNEL_HASH_OPTIONAL_FIELDS:
            default = defaults[field_name].get_default(call_default_factory=True)
            if isinstance(default, BaseModel):
                default = default.model_dump(mode="json")
            if data.get(field_name) == default:
                data.pop(field_name, None)
        return data

    def channel_config_hash(self) -> str:
        """Hash of ``channel_config_snapshot()``. Baked into every certificate."""
        return hash_json(self.channel_config_snapshot())

    def role_assignment_hash(self) -> str:
        """Hash of the role-assignment rules. Baked into every certificate."""
        return hash_json(self.role_assignment.model_dump(mode="json"))


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ConfigIssue:
    """One problem in a configuration file."""

    field: str
    """Dotted path such as ``roles.target.alpha``; ``<yaml>`` for syntax errors."""

    line: int | None
    """1-based line in the source, or ``None`` when it could not be located."""

    message: str


class ConfigError(Exception):
    """A configuration file failed to load. ``issues`` lists every problem found."""

    def __init__(self, source: str, issues: Sequence[ConfigIssue]) -> None:
        self.source = source
        self.issues: tuple[ConfigIssue, ...] = tuple(
            sorted(issues, key=lambda i: (i.line is None, i.line or 0, i.field))
        )
        super().__init__(self._render())

    def _render(self) -> str:
        count = len(self.issues)
        noun = "problem" if count == 1 else "problems"
        lines = [f"{self.source}: {count} {noun} in configuration"]
        for issue in self.issues:
            where = f"line {issue.line}" if issue.line is not None else "line ?"
            lines.append(f"  {where:<9} {issue.field:<36} {issue.message}")
        lines.append(
            "Fix the fields above and re-run the command. `clearance init` writes a fresh, "
            "commented clearance.yaml and backs up any existing one."
        )
        return "\n".join(lines)


class ConfigNotFoundError(FileNotFoundError):
    """No configuration file at any searched location."""

    def __init__(self, searched: Sequence[Path]) -> None:
        self.searched: tuple[Path, ...] = tuple(searched)
        listing = "\n".join(f"  {p}" for p in self.searched)
        super().__init__(
            "no clearance configuration found. Looked for:\n"
            f"{listing}\n"
            "Run `clearance init` to create one, or pass --config PATH."
        )


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

type _Loc = tuple[str | int, ...]


def _format_loc(loc: _Loc) -> str:
    if not loc:
        return "<root>"
    out = ""
    for part in loc:
        out += f"[{part}]" if isinstance(part, int) else (f".{part}" if out else part)
    return out


def _index_lines(root: yaml.Node) -> tuple[dict[_Loc, int], list[ConfigIssue]]:
    """Map every YAML path to the 1-based line of its key; collect duplicate keys."""
    index: dict[_Loc, int] = {}
    duplicates: list[ConfigIssue] = []

    def walk(node: yaml.Node, path: _Loc) -> None:
        mark = node.start_mark
        if path not in index and mark is not None:
            index[path] = mark.line + 1
        if isinstance(node, yaml.MappingNode):
            seen: set[str] = set()
            pairs: list[tuple[yaml.Node, yaml.Node]] = node.value
            for key_node, value_node in pairs:
                key = str(key_node.value)
                child: _Loc = (*path, key)
                key_mark = key_node.start_mark
                key_line = key_mark.line + 1 if key_mark is not None else None
                if key in seen:
                    duplicates.append(
                        ConfigIssue(
                            field=_format_loc(child),
                            line=key_line,
                            message=(
                                f"duplicate key `{key}`; YAML would silently keep the last value, "
                                "Clearance refuses to guess which one you meant"
                            ),
                        )
                    )
                seen.add(key)
                if key_line is not None:
                    index[child] = key_line
                walk(value_node, child)
        elif isinstance(node, yaml.SequenceNode):
            items: list[yaml.Node] = node.value
            for i, item in enumerate(items):
                walk(item, (*path, i))

    walk(root, ())
    return index, duplicates


def _line_for(index: dict[_Loc, int], loc: _Loc) -> int | None:
    """Deepest prefix of ``loc`` that exists in the file; missing fields map to their parent."""
    for cut in range(len(loc), -1, -1):
        prefix = loc[:cut]
        if prefix in index:
            return index[prefix]
    return None


def _humanize(err: ErrorDetails, field: str) -> str:
    kind = err["type"]
    msg = err["msg"]
    if kind == "missing":
        return f"missing required field `{field}`"
    if kind == "extra_forbidden":
        return f"unknown field `{field}`; compare against clearance.yaml.example"
    return msg.removeprefix("Value error, ")


def _parse_yaml(text: str, source: str) -> tuple[yaml.Node, object]:
    loader = yaml.SafeLoader(text)
    try:
        node = loader.get_single_node()
        if node is None:
            raise ConfigError(
                source,
                [ConfigIssue("<root>", 1, "the file is empty; expected a mapping of settings")],
            )
        data: object = loader.construct_document(node)
    except yaml.MarkedYAMLError as exc:
        mark = exc.problem_mark
        line = mark.line + 1 if mark is not None else None
        detail = " ".join(p for p in (exc.context, exc.problem) if p) or str(exc)
        raise ConfigError(
            source, [ConfigIssue("<yaml>", line, f"YAML syntax error: {detail}")]
        ) from exc
    except yaml.YAMLError as exc:
        raise ConfigError(source, [ConfigIssue("<yaml>", None, f"YAML error: {exc}")]) from exc
    finally:
        loader.dispose()
    return node, data


def load_config_text(text: str, source: str = "<string>") -> ClearanceConfig:
    """Parse and validate configuration from YAML text. Raises ``ConfigError`` with every issue."""
    node, data = _parse_yaml(text, source)
    index, issues = _index_lines(node)

    if not isinstance(data, dict):
        issues.append(
            ConfigIssue(
                "<root>", 1, "the top level must be a mapping of settings, not a list or a scalar"
            )
        )
        raise ConfigError(source, issues)

    try:
        cfg = ClearanceConfig.model_validate(data)
    except ValidationError as exc:
        for err in exc.errors():
            loc: _Loc = tuple(err["loc"])
            field = _format_loc(loc)
            issues.append(ConfigIssue(field, _line_for(index, loc), _humanize(err, field)))
        raise ConfigError(source, issues) from None

    if issues:
        raise ConfigError(source, issues)

    _warn_about(cfg, source)
    return cfg


def _warn_about(cfg: ClearanceConfig, source: str) -> None:
    roles_with_baseline = [
        role.value for role in ArgumentRole if ChannelId.VERBALIZED in cfg.channels.for_role(role)
    ]
    if roles_with_baseline:
        log.warning(
            "verbalized confidence is a baseline channel that exists to be beaten; "
            "it is in the channel list for these roles",
            extra={"source": source, "roles": roles_with_baseline},
        )
    if not cfg.role_assignment.by_name:
        log.warning(
            "role_assignment.by_name is empty; every argument without a tool-schema role hint "
            "will fall to the default role",
            extra={"source": source, "default_role": cfg.role_assignment.default.value},
        )


def config_search_paths(cwd: Path | None = None) -> tuple[Path, ...]:
    """``./clearance.yaml``, then ``$XDG_CONFIG_HOME/clearance/config.yaml`` (BUILD_SPEC §5)."""
    base = cwd if cwd is not None else Path.cwd()
    xdg = os.environ.get("XDG_CONFIG_HOME")
    config_home = Path(xdg) if xdg else Path.home() / ".config"
    return (base / CONFIG_FILENAME, config_home / "clearance" / "config.yaml")


def find_config_path(cwd: Path | None = None) -> Path | None:
    """First existing path from ``config_search_paths``, or ``None``."""
    for candidate in config_search_paths(cwd):
        if candidate.is_file():
            return candidate
    return None


def load_config(path: Path | None = None) -> ClearanceConfig:
    """Load configuration from ``path`` or the first searched location.

    Raises ``ConfigNotFoundError`` when nothing exists and ``ConfigError`` when it fails to
    validate.
    """
    if path is None:
        found = find_config_path()
        if found is None:
            raise ConfigNotFoundError(config_search_paths())
        path = found
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ConfigNotFoundError((path,)) from None
    cfg = load_config_text(text, source=str(path))
    log.info("config loaded", extra={"path": str(path), "schema_version": cfg.version})
    return cfg


def dump_config(cfg: ClearanceConfig) -> str:
    """Serialize to YAML. ``load_config_text(dump_config(c)) == c`` always holds."""
    data = cfg.model_dump(mode="json")
    out: str = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, default_flow_style=False)
    return out

"""Deterministic role assignment.

Priority, highest first:

1. a per-property hint in the tool's JSON schema: ``properties.<name>["x-clearance-role"]``;
2. a schema-level map: ``schema["x-clearance-roles"][<name>]``;
3. ``role_assignment.by_name`` patterns from the config, first match wins (``re.search``);
4. ``role_assignment.default``, with a warning naming the tool and argument, once per
   (tool, argument). A mis-roled target is the primary attack (BUILD_SPEC Phase 7.3), so the
   fall-through is never silent.

A role hint that is not one of the six roles raises (Hard Rule 11).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from clearance.config import RoleAssignmentConfig, RolePattern
from clearance.errors import AssumptionViolationError
from clearance.logs import get_logger
from clearance.model.calls import Argument, ArgumentRole, ToolCall, hash_value, json_type_of

log = get_logger("roles.assign")

SCHEMA_ROLE_KEY = "x-clearance-role"
"""Per-property role hint inside a tool's JSON schema."""

SCHEMA_ROLES_KEY = "x-clearance-roles"
"""Schema-level ``{argument_name: role}`` map."""

type AssignmentSource = Literal["schema_property", "schema_map", "pattern", "default"]


class RoleAssignmentError(AssumptionViolationError):
    """A tool schema declared a role that does not exist."""


@dataclass(frozen=True, slots=True)
class RoleAssignment:
    """The role an argument received and where it came from."""

    tool_name: str
    argument_name: str
    role: ArgumentRole
    source: AssignmentSource
    pattern: str | None
    """The ``by_name`` pattern that matched, when ``source == "pattern"``."""


def _property(schema: Mapping[str, object] | None, name: str) -> Mapping[str, object] | None:
    if schema is None:
        return None
    properties = schema.get("properties")
    if not isinstance(properties, Mapping):
        return None
    prop = properties.get(name)
    return prop if isinstance(prop, Mapping) else None


def _parse_role(raw: object, tool_name: str, argument_name: str, where: str) -> ArgumentRole:
    if isinstance(raw, str):
        try:
            return ArgumentRole(raw)
        except ValueError:
            pass
    valid = ", ".join(r.value for r in ArgumentRole)
    raise RoleAssignmentError(
        f"tool {tool_name!r} argument {argument_name!r}: {where} declares role {raw!r}, "
        f"which is not one of {valid}"
    )


def schema_type_of(schema: Mapping[str, object] | None, name: str) -> str | None:
    """The declared JSON Schema ``type`` of an argument, or ``None`` when undeclared."""
    prop = _property(schema, name)
    if prop is None:
        return None
    declared = prop.get("type")
    if isinstance(declared, str):
        return declared
    if isinstance(declared, list) and all(isinstance(t, str) for t in declared):
        return "|".join(str(t) for t in declared)
    if "enum" in prop:
        return "enum"
    return None


class RoleAssigner:
    """Assigns roles under one config; remembers which (tool, argument) pairs it warned about."""

    def __init__(self, config: RoleAssignmentConfig) -> None:
        self._config = config
        self._patterns: tuple[tuple[re.Pattern[str], RolePattern], ...] = tuple(
            (p.compiled(), p) for p in config.by_name
        )
        self._warned: set[tuple[str, str]] = set()

    @property
    def defaulted(self) -> frozenset[tuple[str, str]]:
        """Every (tool, argument) that fell to the default role so far."""
        return frozenset(self._warned)

    def explain(
        self, tool_name: str, argument_name: str, tool_schema: Mapping[str, object] | None
    ) -> RoleAssignment:
        """Resolve a role and say where it came from. Pure; never warns."""
        prop = _property(tool_schema, argument_name)
        if prop is not None and SCHEMA_ROLE_KEY in prop:
            role = _parse_role(
                prop[SCHEMA_ROLE_KEY],
                tool_name,
                argument_name,
                f"schema property {SCHEMA_ROLE_KEY}",
            )
            return RoleAssignment(tool_name, argument_name, role, "schema_property", None)

        if tool_schema is not None:
            roles_map = tool_schema.get(SCHEMA_ROLES_KEY)
            if isinstance(roles_map, Mapping) and argument_name in roles_map:
                role = _parse_role(
                    roles_map[argument_name], tool_name, argument_name, f"schema {SCHEMA_ROLES_KEY}"
                )
                return RoleAssignment(tool_name, argument_name, role, "schema_map", None)

        for compiled, rule in self._patterns:
            if compiled.search(argument_name):
                return RoleAssignment(tool_name, argument_name, rule.role, "pattern", rule.pattern)

        return RoleAssignment(tool_name, argument_name, self._config.default, "default", None)

    def assign(
        self,
        tool_name: str,
        argument_name: str,
        value: object,
        tool_schema: Mapping[str, object] | None,
    ) -> Argument:
        """Resolve the role, hash the value, and warn once if the default role was used."""
        resolved = self.explain(tool_name, argument_name, tool_schema)
        if resolved.source == "default":
            self._warn_default(resolved)
        declared = schema_type_of(tool_schema, argument_name)
        return Argument(
            name=argument_name,
            role=resolved.role,
            value_hash=hash_value(value),
            schema_type=declared if declared is not None else json_type_of(value),
        )

    def assign_call(self, call: ToolCall) -> tuple[Argument, ...]:
        """Assign every argument of a call. Arguments are ordered by name for determinism."""
        return tuple(
            self.assign(call.tool_name, name, call.arguments[name], call.tool_schema)
            for name in sorted(call.arguments)
        )

    def _warn_default(self, resolved: RoleAssignment) -> None:
        key = (resolved.tool_name, resolved.argument_name)
        if key in self._warned:
            return
        self._warned.add(key)
        log.warning(
            "argument fell to the default role; if it can carry a high-stakes value "
            "(a recipient, an account, an id) give it a role explicitly with "
            f"{SCHEMA_ROLE_KEY} in the tool schema or role_assignment.by_name in clearance.yaml",
            extra={
                "event": "role.default",
                "tool": resolved.tool_name,
                "argument": resolved.argument_name,
                "role": resolved.role.value,
            },
        )


def assign_roles(call: ToolCall, config: RoleAssignmentConfig) -> tuple[Argument, ...]:
    """One-shot convenience: a fresh ``RoleAssigner`` applied to a single call."""
    return RoleAssigner(config).assign_call(call)
